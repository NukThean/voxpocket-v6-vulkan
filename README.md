# VoxPocket v6.3 AMD Vulkan Engine (Windows)

[![GitHub Downloads](https://img.shields.io/github/downloads/NukThean/voxpocket-v6-vulkan/total?label=Windows%20Vulkan%20Downloads)](https://github.com/NukThean/voxpocket-v6-vulkan/releases)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-VoxPocket--v6--Vulkan--GGUF-yellow)](https://huggingface.co/Nukthean/VoxPocket-v6-Vulkan-GGUF)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Run **[VoxPocket v6.3](https://huggingface.co/muyleanging/VoxPocket-v6)** (Khmer + English 44.1 kHz TTS & voice cloning by Ing Muyleang, fine-tuned from OpenBMB VoxCPM 1.5) natively on **AMD GPUs via Vulkan** on Windows — **no CUDA, no ROCm, and no PyTorch needed at runtime**.

> **Measured on AMD Radeon RX 6700 XT (Vulkan, `Q8_0` + `AudioVAE-F16`):**
> - **6.6× faster than CPU** cold full pipeline (`3.52 s` vs `23.15 s` on Intel Core i5-13400F; **7.1× faster** model inference, **7–10× faster RTF** in warm server mode)
> - **28% faster RTF than VoxCPM2 on `audio.cpp 0.9.1` (Vulkan)** (`0.50` vs `0.69` RTF warm batch), **2.2× faster** cold CLI, and **3.7× faster than VoxCPM2 on `VoxGen` (Vulkan)**
> - **Small model footprint:** **0.98 GB** (`984 MB`) model weights in VRAM — **3× smaller** than VoxCPM2 `Q8_0` (`2.95 GB`)

Built on a patched Windows Vulkan fork of **[bluryar/VoxCPM.cpp](https://github.com/bluryar/VoxCPM.cpp)** (`ggml-vulkan`), with:
- **No-transcript voice cloning** (`--reference-wav` using isolation tokens `103`/`104` and right-padded AudioVAE, matching VoxPocket v6.3)
- **Khmer + English + mixed speech** and **11 emotion/style prompts** (`(happy, smiling tone)...`)
- **Zero-shot voice design** (no reference clip needed)
- **Automatic Khmer/English long-text splitting** (UTF-8 byte-aware on `។?!.` boundaries, default 360 B ≈ ~120 Khmer chars / 360 English chars to prevent Khmer token bloat & keep voice smooth) + **persistent OpenAI-compatible HTTP server** (`voxcpm-server.exe`) & **batch cue runner** for video dubbing/narration agents
- **Windows UTF-8 Khmer CLI fix** + **Khmer byte-fallback badcase fix** (prevents false-positive short-audio retries in `voxcpm-server`)

---

## Benchmark: CPU vs AMD RX 6700 XT (Vulkan)

Same Khmer + English sentence (`សួស្តីបងប្អូនទាំងអស់គ្នា ថ្ងៃនេះយើងរៀន AI ជាមួយគ្នា។`) with no-transcript voice cloning (`voxpocket-v6.3-q8_0-audiovae-f16.gguf`, `cfg=2.0`, `steps=10`):

| Metric | CPU (`Intel Core i5-13400F`, 8 threads) | AMD GPU (`RX 6700 XT`, Vulkan) | Speedup |
|---|---:|---:|---:|
| **Decode speed** | 5.40 it/s | **22.43 it/s** | **4.2×** |
| **AudioVAE encode (reference clip)** | 6.441 s | **1.006 s** | **6.4×** |
| **Model inference (prefill + decode)** | 13.921 s | **1.961 s** | **7.1×** |
| **AudioVAE decode (44.1 kHz)** | 2.790 s | **0.550 s** | **5.1×** |
| **Total cold CLI time** | 23.152 s *(3.36 s audio)* | **3.517 s** *(3.68 s audio)* | **6.6×** |
| **Full pipeline RTF (cold CLI)** | 6.891 | **0.956** | **7.2×** |
| **Model + decode RTF (cached voice)** | 4.974 | **0.682** *(cold)* / **0.46–0.58** *(warm server)* | **7.3–10.8×** |

### Warm Vulkan HTTP Server (`voxcpm-server.exe --backend vulkan` on RX 6700 XT)

| Task | Output audio | Wall time | RTF (lower is faster) |
|---|---:|---:|---:|
| Khmer + English (no-transcript clone) | 3.84 s | 2.19 s | **0.57** |
| Long Khmer narration (539 chars, auto-split) | 32.41 s | 18.90 s | **0.58** |
| Voice design (no reference clip) | 2.72 s | 1.26 s | **0.46** |
| Full 4-cue batch *(incl. server start + load)* | 42.17 s | 28.45 s | **0.67** |

## Benchmark: VoxPocket v6.3 vs VoxCPM2 on AMD RX 6700 XT (Vulkan)

Apples-to-apples test on the same PC (AMD RX 6700 XT, Vulkan), same Khmer/English lines, same reference voice clip, `cfg=2.0`, `steps=10`, all `Q8_0`:

### Warm 3-Cue Batch Session (1 model load, 3 cloned cues)

| Cue | **VoxPocket v6.3 (`voxpocket-v6-vulkan v1.0.1`)** | VoxCPM2 (`audio.cpp 0.9.1` Vulkan) | Speedup |
|---|---:|---:|---:|
| **Cue 1 — Khmer + English** | **1.93 s** (3.36 s audio · **0.57 RTF**) | 2.75 s (3.20 s audio · `0.86 RTF`) | **33% faster RTF** |
| **Cue 2 — English** | **1.93 s** (4.16 s audio · **0.46 RTF**) | 2.70 s (4.00 s audio · `0.68 RTF`) | **31% faster RTF** |
| **Cue 3 — Long Khmer** | **4.64 s** (9.60 s audio · **0.48 RTF**) | 5.88 s (9.28 s audio · `0.63 RTF`) | **24% faster RTF** |
| **Total generation (excl. load)** | **8.50 s** for 17.12 s audio (**0.50 RTF**) | 11.33 s for 16.48 s audio (`0.69 RTF`) | **28% faster (1.38×)** |
| **Total wall time (incl. load)** | **12.22 s** (**0.71 RTF**) | 15.23 s (`0.92 RTF`) | **23% faster** |

### Single-Clip Cold CLI Run (start process → load → encode ref → synthesize → exit)

| Model + Vulkan Engine | Params / Size | Audio Output | Total Wall Time |
|---|---|---:|---:|
| **VoxPocket v6.3 (`voxpocket-v6-vulkan v1.0.1`)** | **0.89B / 984 MB** | 3.52 s @ 44.1 kHz | **6.04 s** |
| VoxCPM2 (`audio.cpp 0.9.1` Vulkan) | 2.38B / 2.95 GB | 3.20 s @ 48 kHz | 13.13 s *(~10 s load + 2.72 s gen)* |
| VoxCPM2 (`VoxGen` Vulkan) | 2.38B / 3.60 GB | 3.36 s @ 48 kHz | 22.52 s |

All VoxPocket v6.3 outputs are **44.1 kHz, 16-bit PCM WAV**. Model footprint is **~984 MB** (`Q8_0`) or **~1.7 GB** (`F16`).

---

## Quick Start (3 Steps on Windows + AMD GPU)

### 1. Download the Portable Vulkan Engine
Grab `voxpocket-v6-vulkan-win64.zip` from **[Releases](https://github.com/NukThean/voxpocket-v6-vulkan/releases)** and extract it (no Visual Studio, CMake, or Vulkan SDK needed — just normal AMD Adrenalin drivers + Python 3.9+).

### 2. Get the GGUF Weights
- **Option A (Fastest):** Download `voxpocket-v6.3-q8_0-audiovae-f16.gguf` (recommended, 984 MB) or `voxpocket-v6.3-f16.gguf` (1.7 GB) from **[Nukthean/VoxPocket-v6-Vulkan-GGUF](https://huggingface.co/Nukthean/VoxPocket-v6-Vulkan-GGUF)** and place it in `models\`.
- **Option B (Convert your own copy):** Download `muyleanging/VoxPocket-v6` and run:
  ```powershell
  python convert_voxpocket.py --model-dir path\to\VoxPocket-v6 --out-dir .\models
  ```

### 3. Synthesize Speech on Your AMD GPU via Vulkan

```powershell
# Single clip or long narration (auto-splits Khmer/English cleanly on ។?!.)
python voxpocket_vulkan.py speak `
  --text-file narration.txt `
  --reference-wav my_voice.wav `
  --best-of 4 `
  --out output.wav

# Batch subtitle/script lines in ONE Vulkan GPU session (add --best-of 4 to lock voice pitch across cues)
python voxpocket_vulkan.py batch `
  --lines-file script.txt `
  --reference-wav my_voice.wav `
  --out-dir out_cues `
  --best-of 4 `
  --manifest out_cues\manifest.json

# Persistent OpenAI-compatible Vulkan HTTP server on :8092
python voxpocket_vulkan.py serve --port 8092
```

#### HTTP Server API (`POST http://127.0.0.1:8092/v1/audio/speech`)
```powershell
# Register a no-transcript cloned voice once (cached in voice-dir)
python voxpocket_vulkan.py register-voice --id narrator --wav my_voice.wav
```
```json
{
  "model": "voxpocket-v6",
  "voice": "narrator",
  "input": "សួស្តីបងប្អូនទាំងអស់គ្នា ថ្ងៃនេះយើងរៀន AI ជាមួយគ្នា។",
  "response_format": "wav",
  "cfg_value": 2.0,
  "inference_timesteps": 10
}
```
*(Omit `"voice"` for zero-shot / voice design mode, e.g. `"(A young woman, cheerful tone)Hello!"`.)*

---

## Building from Source (Windows MSVC + Vulkan SDK)

The exact source patch against `bluryar/VoxCPM.cpp` commit `e5b89534e379c79b923c9969b79c3858d140bedb` is in [`patches/voxcpm-cpp-win-vulkan-khmer.patch`](patches/voxcpm-cpp-win-vulkan-khmer.patch):

```powershell
git clone --recursive https://github.com/bluryar/VoxCPM.cpp.git
cd VoxCPM.cpp
git checkout e5b89534e379c79b923c9969b79c3858d140bedb
git apply ..\patches\voxcpm-cpp-win-vulkan-khmer.patch

# Inside x64 Native Tools Command Prompt for VS 2022 (with Vulkan SDK installed):
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVOXCPM_VULKAN=ON -DVOXCPM_BUILD_TESTS=OFF -DVOXCPM_BUILD_BENCHMARK=OFF -DVOXCPM_ENABLE_OPUS=OFF
cmake --build build --target voxcpm_tts voxcpm_quantize voxcpm-server -j
```

---

## Credits & License

- **VoxPocket v6.3 (Khmer + English fine-tune):** [Ing Muyleang (`muyleanging/VoxPocket-v6`)](https://huggingface.co/muyleanging/VoxPocket-v6) — Apache-2.0. Please credit *"VoxPocket, Ing Muyleang"* and only clone voices you have permission to use.
- **C++ / GGML Engine:** [bluryar (`bluryar/VoxCPM.cpp`)](https://github.com/bluryar/VoxCPM.cpp) — Apache-2.0
- **Base Architecture:** [OpenBMB (`VoxCPM1.5`)](https://huggingface.co/openbmb/VoxCPM1.5) — Apache-2.0
- **Tensor / Vulkan Backend:** [ggml (`ggml-org/ggml`)](https://github.com/ggml-org/ggml) — MIT
- **Windows Vulkan packaging, Khmer patches & Python wrapper:** [Chea Nukthean (`NukThean`)](https://github.com/NukThean) — Apache-2.0
