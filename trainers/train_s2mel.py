#!/usr/bin/env python3
"""
Training script for IndexTTS2 S2M (Semantic-to-Mel) DiT module.

This trainer retrains the S2M DiT with updated mel parameters (e.g. 128 bands
at 44.1 kHz) while keeping the T2S/GPT model completely frozen.  Warm-start
from existing S2M weights is supported — layers whose shapes match are loaded
directly, while mismatched layers (x_embedder, skip_linear,
cond_x_merge_linear, conv2) are freshly initialised.

The training objective is Conditional Flow Matching (CFM) loss, computed by
the existing BASECFM.forward() method.

Input manifests are the JSONL files produced by tools/preprocess_s2mel_44k.py,
with fields: id, codes_path, mel_path, style_path, emo_vec_path, code_len,
mel_frames.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torch.nn.utils.rnn import pad_sequence
from transformers import get_cosine_schedule_with_warmup
from omegaconf import OmegaConf

from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
from indextts.s2mel.modules.audio import mel_spectrogram
from indextts.utils.maskgct_utils import build_semantic_codec
from huggingface_hub import hf_hub_download
import safetensors.torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train IndexTTS2 S2M DiT module.")
    p.add_argument("--train-manifest", type=Path, required=True, help="Training manifest JSONL.")
    p.add_argument("--val-manifest", type=Path, required=True, help="Validation manifest JSONL.")
    p.add_argument("--config", type=Path, default=Path("checkpoints/config.yaml"), help="Model config YAML.")
    p.add_argument("--base-checkpoint", type=Path, default=Path("checkpoints/s2mel.pth"),
                    help="Existing S2M checkpoint for warm-start.")
    p.add_argument("--model-dir", type=Path, default=Path("checkpoints"), help="Model checkpoints directory.")
    p.add_argument("--output-dir", type=Path, default=Path("trained_s2mel_ckpts"), help="Output directory.")
    p.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    p.add_argument("--grad-accumulation", type=int, default=1, help="Gradient accumulation steps.")
    p.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    p.add_argument("--learning-rate", type=float, default=1e-4, help="LR for new layers.")
    p.add_argument("--lr-pretrained", type=float, default=1e-5, help="LR for pretrained (transferred) layers.")
    p.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    p.add_argument("--warmup-steps", type=int, default=500, help="LR warmup steps.")
    p.add_argument("--max-steps", type=int, default=0, help="Max optimizer steps (0=unlimited).")
    p.add_argument("--log-interval", type=int, default=50, help="Steps between log entries.")
    p.add_argument("--val-interval", type=int, default=0, help="Validation frequency in steps (0=per epoch).")
    p.add_argument("--save-interval", type=int, default=1000, help="Steps between checkpoint saves.")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clipping.")
    p.add_argument("--amp", action="store_true", help="Enable mixed precision (AMP).")
    p.add_argument("--resume", type=str, default="", help="Checkpoint to resume from, or 'auto'.")
    p.add_argument("--seed", type=int, default=1234, help="Random seed.")
    p.add_argument("--max-mel-frames", type=int, default=4000,
                    help="Maximum mel frames per sample (skip longer).")
    return p.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@dataclass
class S2MelSample:
    id: str
    codes_path: Path
    mel_path: Path
    style_path: Path
    emo_vec_path: Path
    code_len: int
    mel_frames: int


class S2MelDataset(Dataset):
    """Dataset for S2M training: loads (semantic_codes, mel, style) triples."""

    def __init__(self, manifest_path: Path, max_mel_frames: int = 4000):
        self.samples: List[S2MelSample] = []
        self.bad_indices: Set[int] = set()
        base_dir = manifest_path.parent

        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                mel_frames = int(rec["mel_frames"])
                if mel_frames > max_mel_frames:
                    continue
                self.samples.append(S2MelSample(
                    id=rec["id"],
                    codes_path=Path(rec["codes_path"]),
                    mel_path=Path(rec["mel_path"]),
                    style_path=Path(rec["style_path"]),
                    emo_vec_path=Path(rec["emo_vec_path"]),
                    code_len=int(rec["code_len"]),
                    mel_frames=mel_frames,
                ))
        print(f"[Dataset] Loaded {len(self.samples)} samples from {manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        if idx in self.bad_indices:
            return None

        sample = self.samples[idx]
        try:
            codes = np.load(str(sample.codes_path))  # [code_len] int
            mel = np.load(str(sample.mel_path))       # [n_mels, mel_frames] float
            style = np.load(str(sample.style_path))   # [192] float
            return {
                "id": sample.id,
                "codes": torch.from_numpy(codes).long(),
                "mel": torch.from_numpy(mel).float(),
                "style": torch.from_numpy(style).float(),
                "code_len": sample.code_len,
                "mel_frames": sample.mel_frames,
            }
        except Exception as e:
            print(f"  [WARN] Error loading sample {sample.id}: {e}")
            self.bad_indices.add(idx)
            return None


def collate_fn(batch):
    """Collate with None filtering and padding."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    # Pad codes to same length
    codes_list = [b["codes"] for b in batch]
    codes_padded = pad_sequence(codes_list, batch_first=True, padding_value=0)  # [B, max_code_len]

    # Pad mels to same length (pad along time dim)
    mel_list = [b["mel"] for b in batch]
    max_mel_t = max(m.shape[1] for m in mel_list)
    n_mels = mel_list[0].shape[0]
    mels_padded = torch.zeros(len(batch), n_mels, max_mel_t)
    for i, m in enumerate(mel_list):
        mels_padded[i, :, :m.shape[1]] = m

    styles = torch.stack([b["style"] for b in batch])  # [B, 192]
    mel_lens = torch.tensor([b["mel_frames"] for b in batch], dtype=torch.long)
    code_lens = torch.tensor([b["code_len"] for b in batch], dtype=torch.long)

    return {
        "ids": [b["id"] for b in batch],
        "codes": codes_padded,
        "mel": mels_padded,
        "style": styles,
        "mel_lens": mel_lens,
        "code_lens": code_lens,
    }


# ---------------------------------------------------------------------------
# Warm-start logic
# ---------------------------------------------------------------------------

# Layers that change shape when in_channels changes (80 → 128).
# These will be freshly initialised rather than loaded from checkpoint.
REINIT_LAYER_PREFIXES = (
    "estimator.x_embedder",
    "estimator.skip_linear",
    "estimator.cond_x_merge_linear",
    "estimator.conv2",
    "estimator.final_mlp",  # only exists if final_layer_type != wavenet
)


def warm_start_s2mel(model: MyModel, old_ckpt_path: Path) -> Tuple[List[str], List[str]]:
    """Load old S2M weights into the new model, skipping mismatched layers.

    Returns (loaded_keys, skipped_keys).
    """
    state = torch.load(str(old_ckpt_path), map_location="cpu")
    params = state["net"]

    loaded_keys = []
    skipped_keys = []

    for module_name in model.models:
        if module_name not in params:
            print(f"  [warm-start] Module '{module_name}' not in checkpoint, skipping entirely")
            continue

        old_state = params[module_name]
        new_state = model.models[module_name].state_dict()

        # Strip DDP prefix if present
        for k in list(old_state.keys()):
            if k.startswith("module."):
                old_state[k[len("module."):]] = old_state[k]
                del old_state[k]

        filtered = {}
        for k, v in old_state.items():
            if k not in new_state:
                skipped_keys.append(f"{module_name}.{k} (not in new model)")
                continue
            if v.shape != new_state[k].shape:
                skipped_keys.append(f"{module_name}.{k} (shape {v.shape} → {new_state[k].shape})")
                continue
            filtered[k] = v
            loaded_keys.append(f"{module_name}.{k}")

        model.models[module_name].load_state_dict(filtered, strict=False)
        print(f"  [warm-start] {module_name}: loaded {len(filtered)}/{len(new_state)} params")

    return loaded_keys, skipped_keys


def get_param_groups(model: MyModel, lr_new: float, lr_pretrained: float,
                     loaded_keys: List[str], weight_decay: float):
    """Create two optimizer param groups: new vs pretrained layers."""
    new_params = []
    pretrained_params = []

    for module_name, module in model.models.items():
        for param_name, param in module.named_parameters():
            full_key = f"{module_name}.{param_name}"
            if not param.requires_grad:
                continue
            if full_key in loaded_keys:
                pretrained_params.append(param)
            else:
                new_params.append(param)

    print(f"  [param groups] new={len(new_params)} (lr={lr_new}), "
          f"pretrained={len(pretrained_params)} (lr={lr_pretrained})")

    return [
        {"params": new_params, "lr": lr_new, "weight_decay": weight_decay},
        {"params": pretrained_params, "lr": lr_pretrained, "weight_decay": weight_decay},
    ]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_epoch(
    model: MyModel,
    semantic_codec,
    length_regulator,
    dataloader: DataLoader,
    optimizer: Optional[AdamW],
    scheduler,
    scaler: Optional[torch.amp.GradScaler],
    device: str,
    epoch: int,
    global_step: int,
    writer: Optional[SummaryWriter],
    args,
    is_train: bool = True,
    ratio_code_to_mel: float = 1.72,
) -> Tuple[float, int]:
    """Run one epoch of training or validation."""
    model.train() if is_train else model.eval()
    total_loss = 0.0
    n_batches = 0
    tag = "train" if is_train else "val"

    for batch_idx, batch in enumerate(dataloader):
        if batch is None:
            continue

        codes = batch["codes"].to(device)       # [B, max_code_len]
        mel = batch["mel"].to(device)            # [B, n_mels, max_mel_t]
        style = batch["style"].to(device)        # [B, 192]
        mel_lens = batch["mel_lens"].to(device)  # [B]
        code_lens = batch["code_lens"].to(device)  # [B]

        # Compute semantic embeddings from codes via the frozen codec
        with torch.no_grad():
            S_infer = semantic_codec.quantizer.vq2emb(codes.unsqueeze(1))  # [B, 1, T, D] → ...
            S_infer = S_infer.transpose(1, 2)  # [B, T, D]

        # Length regulate: expand semantic codes to mel frame rate
        target_lengths = (code_lens.float() * ratio_code_to_mel).long()
        # Clamp to actual mel lengths (avoid exceeding)
        target_lengths = torch.min(target_lengths, mel_lens)

        with torch.no_grad():
            cond = length_regulator(S_infer, ylens=target_lengths, n_quantizers=3, f0=None)[0]
            # cond: [B, mel_frames, 512]

        # For training, we need to construct prompt regions.
        # During training we use a random portion of the mel as prompt (10-30% of frames).
        B = mel.shape[0]
        max_mel_t = mel.shape[2]

        prompt_lens = torch.zeros(B, dtype=torch.long, device=device)
        for i in range(B):
            # Use 10-30% of mel frames as prompt
            prompt_frac = random.uniform(0.1, 0.3)
            prompt_lens[i] = max(1, int(mel_lens[i].item() * prompt_frac))

        # Prepend prompt to condition (same as inference: cat prompt_cond + target_cond)
        # Actually, in the BASECFM.forward(), the prompt is embedded *within* the mel:
        # prompt[bib, :, :prompt_lens[bib]] = x1[bib, :, :prompt_lens[bib]]
        # So we just pass the full mel and the cfm.forward handles prompt extraction.

        # Trim mel and cond to match (use target_lengths as the actual valid length)
        # The CFM forward expects: x1 [B, n_mels, T], x_lens [B], prompt_lens [B], mu [B, T, dim], style [B, 192]
        # where mu is the condition with same time length as mel.
        # We need to ensure cond time dim matches mel time dim.
        # Pad or trim cond to max_mel_t
        if cond.shape[1] < max_mel_t:
            pad_len = max_mel_t - cond.shape[1]
            cond = F.pad(cond, (0, 0, 0, pad_len))
        elif cond.shape[1] > max_mel_t:
            cond = cond[:, :max_mel_t, :]

        use_amp = args.amp and device.startswith("cuda")

        with torch.amp.autocast("cuda", enabled=use_amp):
            loss, _ = model.models["cfm"](
                mel,           # x1: target mel [B, n_mels, T]
                mel_lens,      # x_lens [B]
                prompt_lens,   # prompt_lens [B]
                cond,          # mu: semantic condition [B, T, dim]
                style,         # style [B, 192]
            )

        if is_train:
            loss_scaled = loss / args.grad_accumulation
            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            if (batch_idx + 1) % args.grad_accumulation == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.grad_clip,
                )

                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if writer and global_step % args.log_interval == 0:
                    lr_current = optimizer.param_groups[0]["lr"]
                    writer.add_scalar(f"{tag}/loss", loss.item(), global_step)
                    writer.add_scalar(f"{tag}/grad_norm", grad_norm, global_step)
                    writer.add_scalar(f"{tag}/lr", lr_current, global_step)
                    print(f"  [{tag}] epoch={epoch} step={global_step} loss={loss.item():.4f} "
                          f"grad_norm={grad_norm:.3f} lr={lr_current:.2e}")

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
        else:
            if writer:
                writer.add_scalar(f"{tag}/loss", loss.item(), global_step)

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, global_step


def save_checkpoint(model: MyModel, optimizer, scheduler, epoch: int, global_step: int,
                    output_dir: Path, keep_latest: int = 3):
    """Save checkpoint in the same format as the original S2M checkpoint."""
    ckpt_path = output_dir / f"s2mel_step{global_step}.pth"

    # Build state dict in original format
    net_state = {}
    for key, module in model.models.items():
        net_state[key] = module.state_dict()

    state = {
        "net": net_state,
        "epoch": epoch,
        "iters": global_step,
        "optimizer": optimizer.state_dict(),
    }
    torch.save(state, str(ckpt_path))
    print(f"  [save] Checkpoint saved: {ckpt_path}")

    # Keep only latest N checkpoints
    ckpts = sorted(output_dir.glob("s2mel_step*.pth"), key=lambda p: p.stat().st_mtime)
    while len(ckpts) > keep_latest:
        old = ckpts.pop(0)
        old.unlink()
        print(f"  [save] Removed old checkpoint: {old}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Device
    if torch.cuda.is_available():
        device = "cuda:0"
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[Device] {device}")

    # Load config
    cfg = OmegaConf.load(str(args.config))
    print(f"[Config] in_channels={cfg.s2mel.DiT.in_channels}, "
          f"sr={cfg.s2mel.preprocess_params.sr}, "
          f"n_mels={cfg.s2mel.preprocess_params.spect_params.n_mels}")

    # Build model with new config (128 channels)
    model = MyModel(cfg.s2mel, use_gpt_latent=True)

    # Warm-start from old checkpoint
    if args.base_checkpoint.exists():
        print(f"[Warm-start] Loading from {args.base_checkpoint}")
        loaded_keys, skipped_keys = warm_start_s2mel(model, args.base_checkpoint)
        print(f"  Loaded: {len(loaded_keys)} params")
        print(f"  Skipped: {len(skipped_keys)} params")
        for k in skipped_keys:
            print(f"    - {k}")
    else:
        print(f"[Warning] No base checkpoint found at {args.base_checkpoint}, training from scratch")
        loaded_keys = []

    model = model.to(device)

    # Load frozen semantic codec (for converting codes → embeddings)
    semantic_codec = build_semantic_codec(cfg.semantic_codec)
    semantic_code_ckpt = hf_hub_download("amphion/MaskGCT", filename="semantic_codec/model.safetensors")
    safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
    semantic_codec = semantic_codec.to(device)
    semantic_codec.eval()
    for p in semantic_codec.parameters():
        p.requires_grad = False
    print("[Model] Semantic codec loaded (frozen)")

    # Length regulator is part of the S2M model — we keep it frozen too
    length_regulator = model.models["length_regulator"]
    for p in length_regulator.parameters():
        p.requires_grad = False
    print("[Model] Length regulator frozen")

    # Also freeze gpt_layer (it's only used during inference to project GPT latents)
    if "gpt_layer" in model.models:
        for p in model.models["gpt_layer"].parameters():
            p.requires_grad = False
        print("[Model] gpt_layer frozen")

    # Setup optimizer with differential learning rates
    param_groups = get_param_groups(
        model, args.learning_rate, args.lr_pretrained, loaded_keys, args.weight_decay
    )
    optimizer = AdamW(param_groups)

    # Datasets
    train_dataset = S2MelDataset(args.train_manifest, max_mel_frames=args.max_mel_frames)
    val_dataset = S2MelDataset(args.val_manifest, max_mel_frames=args.max_mel_frames)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )

    # Scheduler
    total_steps = (len(train_loader) // args.grad_accumulation) * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps,
    )

    # AMP scaler
    scaler = torch.amp.GradScaler("cuda") if (args.amp and device.startswith("cuda")) else None

    # Output
    args.output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.output_dir / "logs"))

    # Resume
    global_step = 0
    start_epoch = 0
    if args.resume:
        resume_path = args.resume
        if resume_path == "auto":
            ckpts = sorted(args.output_dir.glob("s2mel_step*.pth"), key=lambda p: p.stat().st_mtime)
            if ckpts:
                resume_path = str(ckpts[-1])
                print(f"[Resume] Auto-detected: {resume_path}")
            else:
                resume_path = ""
                print("[Resume] No checkpoints found, starting fresh")

        if resume_path:
            ckpt = torch.load(resume_path, map_location="cpu")
            # Load model weights
            for key in model.models:
                if key in ckpt["net"]:
                    model.models[key].load_state_dict(ckpt["net"][key])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = ckpt.get("epoch", 0)
            global_step = ckpt.get("iters", 0)
            # Fast-forward scheduler
            for _ in range(global_step):
                scheduler.step()
            print(f"[Resume] epoch={start_epoch}, step={global_step}")

    # Training loop
    print(f"\n[Training] epochs={args.epochs}, batch_size={args.batch_size}, "
          f"grad_accum={args.grad_accumulation}, total_steps≈{total_steps}")
    print(f"[Training] lr_new={args.learning_rate}, lr_pretrained={args.lr_pretrained}")

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"{'='*60}")

        train_loss, global_step = run_epoch(
            model=model,
            semantic_codec=semantic_codec,
            length_regulator=length_regulator,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            global_step=global_step,
            writer=writer,
            args=args,
            is_train=True,
        )
        print(f"  [train] epoch {epoch+1} avg loss: {train_loss:.4f}")
        writer.add_scalar("epoch/train_loss", train_loss, epoch)

        # Validation
        with torch.no_grad():
            val_loss, _ = run_epoch(
                model=model,
                semantic_codec=semantic_codec,
                length_regulator=length_regulator,
                dataloader=val_loader,
                optimizer=None,
                scheduler=None,
                scaler=None,
                device=device,
                epoch=epoch,
                global_step=global_step,
                writer=writer,
                args=args,
                is_train=False,
            )
        print(f"  [val]   epoch {epoch+1} avg loss: {val_loss:.4f}")
        writer.add_scalar("epoch/val_loss", val_loss, epoch)

        # Save checkpoint
        save_checkpoint(model, optimizer, scheduler, epoch, global_step, args.output_dir)

        if args.max_steps > 0 and global_step >= args.max_steps:
            print(f"[Done] Reached max_steps={args.max_steps}")
            break

    writer.close()
    print(f"\n[Done] Training complete. Final step: {global_step}")
    print(f"  Checkpoints: {args.output_dir}")


if __name__ == "__main__":
    main()
