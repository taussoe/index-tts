#!/usr/bin/env python3
"""
Re-extract mel spectrograms at 44.1 kHz / 128 bands for S2M training.

Semantic codes from the GPT training pipeline are sample-rate-independent and
can be reused.  This script only computes new mel spectrograms with the updated
parameters (n_fft=2048, hop=512, 128 bands, sr=44100) and writes a manifest
suitable for trainers/train_s2mel.py.

Expected input manifest (JSONL) — the *single-sample* format produced by
tools/preprocess_data.py — each line must contain at least:
    id, audio_path, codes_path, emo_vec_path

Output per sample:
    {id}_mel128.npy   — float32 mel spectrogram [128, T]

Output manifests:
    train_s2mel_manifest.jsonl / val_s2mel_manifest.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch
import torchaudio
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import SeamlessM4TFeatureExtractor

from indextts.s2mel.modules.audio import mel_spectrogram
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.utils.maskgct_utils import build_semantic_model, build_semantic_codec
from huggingface_hub import hf_hub_download
import safetensors.torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-extract 128-band mels for S2M training.")
    p.add_argument("--input-manifest", type=Path, required=True,
                    help="Input JSONL manifest (single-sample format from preprocess_data.py).")
    p.add_argument("--config", type=Path, default=Path("checkpoints/config.yaml"),
                    help="Model config YAML (with updated s2mel params).")
    p.add_argument("--model-dir", type=Path, default=Path("checkpoints"),
                    help="Model checkpoints directory.")
    p.add_argument("--output-dir", type=Path, required=True,
                    help="Directory for mel .npy files and output manifests.")
    p.add_argument("--val-ratio", type=float, default=0.05,
                    help="Fraction of samples to assign to validation.")
    p.add_argument("--skip-existing", action="store_true",
                    help="Skip samples whose mel .npy already exists.")
    p.add_argument("--device", type=str, default=None,
                    help="Device (e.g. 'cuda:0', 'cpu'). Auto-detected if omitted.")
    return p.parse_args()


def assign_to_validation(sample_id: str, ratio: float) -> bool:
    if ratio <= 0.0:
        return False
    if ratio >= 1.0:
        return True
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) / 0xFFFFFFFF) < ratio


def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(str(args.config))

    # Mel parameters from config
    s2mel_cfg = cfg.s2mel
    sr = s2mel_cfg.preprocess_params.sr
    n_fft = s2mel_cfg.preprocess_params.spect_params.n_fft
    win_length = s2mel_cfg.preprocess_params.spect_params.win_length
    hop_length = s2mel_cfg.preprocess_params.spect_params.hop_length
    n_mels = s2mel_cfg.preprocess_params.spect_params.n_mels
    fmin = s2mel_cfg.preprocess_params.spect_params.get("fmin", 0)
    fmax_raw = s2mel_cfg.preprocess_params.spect_params.get("fmax", "None")
    fmax = None if str(fmax_raw) == "None" else float(fmax_raw)

    print(f"[Config] sr={sr}, n_fft={n_fft}, hop={hop_length}, n_mels={n_mels}, fmin={fmin}, fmax={fmax}")
    print(f"[Config] Frame rate: {sr / hop_length:.2f} Hz")

    # Device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda:0"
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[Device] {device}")

    # Load CAMPPlus for style embeddings
    campplus_ckpt_path = hf_hub_download("funasr/campplus", filename="campplus_cn_common.bin")
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model = campplus_model.to(device)
    campplus_model.eval()
    print("[Model] CAMPPlus loaded")

    # Load semantic codec for S_ref extraction
    semantic_codec = build_semantic_codec(cfg.semantic_codec)
    semantic_code_ckpt = hf_hub_download("amphion/MaskGCT", filename="semantic_codec/model.safetensors")
    safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
    semantic_codec = semantic_codec.to(device)
    semantic_codec.eval()
    print("[Model] Semantic codec loaded")

    # Load semantic model (w2v-bert) for cond_emb extraction
    semantic_model, semantic_mean, semantic_std = build_semantic_model(
        os.path.join(str(args.model_dir), cfg.w2v_stat))
    semantic_model = semantic_model.to(device)
    semantic_model.eval()
    semantic_mean = semantic_mean.to(device)
    semantic_std = semantic_std.to(device)
    extract_features = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    print("[Model] Semantic model (w2v-bert) loaded")

    # Create output dir
    mel_dir = args.output_dir / "mels"
    mel_dir.mkdir(parents=True, exist_ok=True)

    # Read input manifest
    manifest_path = args.input_manifest
    base_dir = manifest_path.parent

    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    print(f"[Data] Loaded {len(records)} records from {manifest_path}")

    # Open output manifests
    train_manifest = args.output_dir / "train_s2mel_manifest.jsonl"
    val_manifest = args.output_dir / "val_s2mel_manifest.jsonl"
    train_f = train_manifest.open("w", encoding="utf-8")
    val_f = val_manifest.open("w", encoding="utf-8")

    n_train = 0
    n_val = 0
    n_skipped = 0
    n_errors = 0

    for rec in tqdm(records, desc="Extracting mels"):
        sample_id = rec["id"]
        audio_path_raw = rec.get("audio_path") or rec.get("audio")
        if not audio_path_raw:
            print(f"  [WARN] No audio_path for {sample_id}, skipping")
            n_errors += 1
            continue

        audio_path = Path(audio_path_raw)
        if not audio_path.is_absolute():
            audio_path = base_dir / audio_path

        codes_path_raw = rec.get("codes_path")
        if not codes_path_raw:
            print(f"  [WARN] No codes_path for {sample_id}, skipping")
            n_errors += 1
            continue
        codes_path = Path(codes_path_raw)
        if not codes_path.is_absolute():
            codes_path = base_dir / codes_path

        emo_vec_path_raw = rec.get("emo_vec_path")
        if not emo_vec_path_raw:
            print(f"  [WARN] No emo_vec_path for {sample_id}, skipping")
            n_errors += 1
            continue
        emo_vec_path = Path(emo_vec_path_raw)
        if not emo_vec_path.is_absolute():
            emo_vec_path = base_dir / emo_vec_path

        mel_path = mel_dir / f"{sample_id}_mel128.npy"

        if args.skip_existing and mel_path.exists():
            n_skipped += 1
        else:
            try:
                # Load audio at target sample rate
                audio, orig_sr = librosa.load(str(audio_path), sr=sr)
                audio_tensor = torch.from_numpy(audio).unsqueeze(0).float()  # [1, samples]

                # Extract mel spectrogram
                with torch.no_grad():
                    mel = mel_spectrogram(
                        audio_tensor.to(device),
                        n_fft=n_fft,
                        num_mels=n_mels,
                        sampling_rate=sr,
                        hop_size=hop_length,
                        win_size=win_length,
                        fmin=fmin,
                        fmax=fmax,
                        center=False,
                    )
                # mel shape: [1, 128, T]
                mel_np = mel.squeeze(0).cpu().numpy()  # [128, T]
                np.save(str(mel_path), mel_np)

            except Exception as e:
                print(f"  [ERROR] {sample_id}: {e}")
                n_errors += 1
                continue

        # Extract style embedding (CAMPPlus) — needed for training manifest
        # We also need it to write the style path
        style_path = mel_dir / f"{sample_id}_style.npy"
        if not (args.skip_existing and style_path.exists()):
            try:
                audio_16k, _ = librosa.load(str(audio_path), sr=16000)
                audio_16k_tensor = torch.from_numpy(audio_16k).unsqueeze(0).float()
                feat = torchaudio.compliance.kaldi.fbank(
                    audio_16k_tensor.to(device),
                    num_mel_bins=80,
                    dither=0,
                    sample_frequency=16000,
                )
                feat = feat - feat.mean(dim=0, keepdim=True)
                with torch.no_grad():
                    style = campplus_model(feat.unsqueeze(0))  # [1, 192]
                style_np = style.squeeze(0).cpu().numpy()  # [192]
                np.save(str(style_path), style_np)
            except Exception as e:
                print(f"  [ERROR] style extraction {sample_id}: {e}")
                n_errors += 1
                continue

        # Load mel to get frame count for manifest
        if mel_path.exists():
            mel_np = np.load(str(mel_path))
            mel_frames = mel_np.shape[1]
        else:
            continue

        # Load codes to get code length
        codes_np = np.load(str(codes_path))
        code_len = codes_np.shape[0] if codes_np.ndim == 1 else codes_np.shape[-1]

        # Write manifest entry
        out_rec = {
            "id": sample_id,
            "audio_path": str(audio_path),
            "codes_path": str(codes_path),
            "mel_path": str(mel_path),
            "style_path": str(style_path),
            "emo_vec_path": str(emo_vec_path),
            "code_len": int(code_len),
            "mel_frames": int(mel_frames),
        }

        if assign_to_validation(sample_id, args.val_ratio):
            val_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_val += 1
        else:
            train_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_train += 1

    train_f.close()
    val_f.close()

    print(f"\n[Done] train={n_train}, val={n_val}, skipped={n_skipped}, errors={n_errors}")
    print(f"  Train manifest: {train_manifest}")
    print(f"  Val manifest:   {val_manifest}")
    print(f"  Mel dir:        {mel_dir}")


if __name__ == "__main__":
    main()
