# S2M 44kHz / 128 mel-bands Upgrade Plan

## Mål
Native 44.1kHz output ved at retræne S2M-modulet (lille DiT) og swappe BigVGAN vocoder.
T2S/GPT (den dyre, danske del) forbliver helt urørt.

## Oversigt

| Komponent | Før | Efter |
|-----------|-----|-------|
| T2S (GPT) | Dansk, 1280-dim, 24 layers | **Uændret** |
| Mel-config | 80 bands, 22050 Hz, hop=256 | 128 bands, 44100 Hz, hop=512 |
| S2M DiT | `in_channels=80` | `in_channels=128` |
| BigVGAN | `22khz_80band_256x` | `44khz_128band_512x` |

**Frame rate bevares:** 22050/256 = 44100/512 = 86.13 Hz

---

## HVOR ER VI NU?

**Al kode er skrevet og klar.** Ændringerne blev lavet på Mac (uden GPU).
**Intet er testet endnu.** Vi mangler verifikation + preprocessing + træning på NVIDIA GPU.

---

## FASE 1: FÆRDIG — Kode-ændringer (lavet på Mac)

Disse 6 ændringer er allerede committet/lavet i repo:

- [x] **Step 1: `checkpoints/config.yaml`** — sr:44100, n_fft:2048, hop:512, n_mels:128, in_channels:128, vocoder→`nvidia/bigvgan_v2_44khz_128band_512x`
- [x] **Step 2: `tools/preprocess_s2mel_44k.py`** — NY fil — re-ekstraherer 128-band mels + CAMPPlus style embeddings fra audio
- [x] **Step 3: `trainers/train_s2mel.py`** — NY fil — S2M træningsscript med warm-start, differential LR, CFM loss, AMP
- [x] **Step 4: `indextts/s2mel/modules/audio.py`** — mel_spectrogram() cache keys nu inkluderer n_fft/num_mels/win_size (forhindrer stale cache ved param-skift)
- [x] **Step 5: `indextts/infer_v2.py`** — hardcoded `audio_22k`/`22050` erstattet med config-drevet `mel_sr` fra `s2mel.preprocess_params.sr`
- [x] **Step 6: `indextts/s2mel/modules/bigvgan/config.json`** — opdateret til 44kHz params (upsample_rates, num_mels, sampling_rate etc.)

## FASE 2: MANGLER — Verifikation og test (kræver NVIDIA GPU)

Start her når du er på GPU-maskinen. Kør trinene i rækkefølge:

### Trin 2.1: Verificér at koden importerer korrekt
```bash
cd /path/to/index-tts
python -c "from omegaconf import OmegaConf; cfg = OmegaConf.load('checkpoints/config.yaml'); print('config OK, n_mels:', cfg.s2mel.DiT.in_channels)"
python -c "from indextts.s2mel.modules.audio import mel_spectrogram; print('audio.py OK')"
python -c "from indextts.s2mel.modules.commons import MyModel; print('MyModel OK')"
python -c "import tools.preprocess_s2mel_44k; print('preprocess script OK')"
python -c "import trainers.train_s2mel; print('train script OK')"
```

### Trin 2.2: Test preprocessing på lille subset
```bash
# Tilpas --input-manifest til din eksisterende manifest fra preprocess_data.py
python tools/preprocess_s2mel_44k.py \
  --input-manifest data/train_manifest.jsonl \
  --config checkpoints/config.yaml \
  --model-dir checkpoints \
  --output-dir data/s2mel_44k \
  --skip-existing
```
**Forventet resultat:** Mel .npy filer med shape `[128, T]` i `data/s2mel_44k/mels/`

### Trin 2.3: Test warm-start (verificér at weights overføres)
```bash
python -c "
from omegaconf import OmegaConf
from indextts.s2mel.modules.commons import MyModel
import torch

cfg = OmegaConf.load('checkpoints/config.yaml')
model = MyModel(cfg.s2mel, use_gpt_latent=True)
state = torch.load('checkpoints/s2mel.pth', map_location='cpu')

for key in model.models:
    if key not in state['net']: continue
    old = state['net'][key]
    new = model.models[key].state_dict()
    matched = [k for k in old if k in new and old[k].shape == new[k].shape]
    skipped = [k for k in old if k not in new or old[k].shape != new[k].shape]
    print(f'{key}: {len(matched)} matched, {len(skipped)} skipped')
    for k in skipped: print(f'  SKIP: {k} {old[k].shape} -> {new[k].shape if k in new else \"missing\"}')
"
```
**Forventet:** cfm: ~4 skipped (x_embedder, skip_linear, cond_x_merge_linear, conv2), alt andet matched.

### Trin 2.4: Kør S2M træning
```bash
python trainers/train_s2mel.py \
  --train-manifest data/s2mel_44k/train_s2mel_manifest.jsonl \
  --val-manifest data/s2mel_44k/val_s2mel_manifest.jsonl \
  --config checkpoints/config.yaml \
  --base-checkpoint checkpoints/s2mel.pth \
  --output-dir trained_s2mel_ckpts \
  --batch-size 4 \
  --epochs 10 \
  --learning-rate 1e-4 \
  --lr-pretrained 1e-5 \
  --warmup-steps 500 \
  --amp
```
**Forventet:** Loss falder fra start (warm-start). Checkpoints gemmes i `trained_s2mel_ckpts/`

### Trin 2.5: Test inference med ny model
```bash
# Kopiér bedste checkpoint
cp trained_s2mel_ckpts/s2mel_stepXXXX.pth checkpoints/s2mel.pth

# Kør inference
python -c "
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path='checkpoints/config.yaml', model_dir='checkpoints')
tts.infer(spk_audio_prompt='examples/voice_01.wav', text='Hej, dette er en test af fyrre-fire kilohertz output.', output_path='test_44k.wav')
"
```
**Verificér:** `test_44k.wav` har sample rate 44100 Hz og lyder klart.

### Trin 2.6: A/B sammenligning
Generér samme tekst + speaker reference med gammel (22kHz) og ny (44kHz) pipeline.
Lyt efter klarhed i høje frekvenser og naturlighed.

---

## Ændrede filer

| Fil | Handling | Status |
|-----|----------|--------|
| `checkpoints/config.yaml` | Modificeret | DONE |
| `indextts/s2mel/modules/audio.py` | Modificeret (cache keys) | DONE |
| `indextts/infer_v2.py` | Modificeret (config-drevet sr) | DONE |
| `indextts/s2mel/modules/bigvgan/config.json` | Modificeret | DONE |
| `tools/preprocess_s2mel_44k.py` | **NY** | DONE |
| `trainers/train_s2mel.py` | **NY** | DONE |

---

## Warm-start detaljer

Kun 4 af ~30+ layers skal re-initialiseres (resten overføres direkte fra gammel checkpoint):

| Layer | Gammel shape | Ny shape | Status |
|-------|-------------|----------|--------|
| `x_embedder` | 80→512 | 128→512 | Ny init |
| `skip_linear` | 592→512 | 640→512 | Ny init |
| `cond_x_merge_linear` | 864→512 | 960→512 | Ny init |
| `conv2` | 512→80 | 512→128 | Ny init |
| Alle andre (transformer, wavenet, embedders) | — | — | Overføres |

---

## Kommandoer til GPU-maskinen

```bash
# 1. Preprocessing
python tools/preprocess_s2mel_44k.py \
  --input-manifest data/train_manifest.jsonl \
  --config checkpoints/config.yaml \
  --model-dir checkpoints \
  --output-dir data/s2mel_44k \
  --skip-existing

# 2. Træning
python trainers/train_s2mel.py \
  --train-manifest data/s2mel_44k/train_s2mel_manifest.jsonl \
  --val-manifest data/s2mel_44k/val_s2mel_manifest.jsonl \
  --config checkpoints/config.yaml \
  --base-checkpoint checkpoints/s2mel.pth \
  --output-dir trained_s2mel_ckpts \
  --batch-size 4 \
  --epochs 10 \
  --learning-rate 1e-4 \
  --lr-pretrained 1e-5 \
  --warmup-steps 500 \
  --amp

# 3. Test inference (efter træning)
# Kopiér bedste checkpoint til checkpoints/s2mel.pth og kør normal inference
```

---

## Træningsestimering

- S2M DiT: ~13M parametre (vs GPT: ~350M+)
- Dataset: 50+ timer → ~15.5M mel frames
- Warm-start → konvergerer hurtigt
- Estimeret: 5-10 epochs
