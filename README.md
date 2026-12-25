# VoxPocket v6.3 AMD Vulkan Engine (Windows)

[![GitHub Downloads](https://img.shields.io/github/downloads/NukThean/voxpocket-v6-vulkan/total?label=Windows%20Vulkan%20Downloads)](https://github.com/NukThean/voxpocket-v6-vulkan/releases)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-VoxPocket--v6.3--Vulkan--GGUF-yellow)](https://huggingface.co/Nukthean/VoxPocket-v6.3-Vulkan-GGUF)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Run **[VoxPocket v6.3](https://huggingface.co/muyleanging/VoxPocket-v6)** (Khmer + English 44.1 kHz TTS & voice cloning by Ing Muyleang, fine-tuned from OpenBMB VoxCPM 1.5) natively on **AMD GPUs via Vulkan** on Windows — **no CUDA, no ROCm, and no PyTorch needed at runtime**.

Built on a patched Windows Vulkan fork of **[bluryar/VoxCPM.cpp](https://github.com/bluryar/VoxCPM.cpp)** (`ggml-vulkan`), with:
- **No-transcript voice cloning** (`--reference-wav` using isolation tokens `103`/`104` and right-padded AudioVAE, matching VoxPocket v6.3)
- **Khmer + English + mixed speech** and **11 emotion/style prompts** (`(happy, smiling tone)...`)
- **Zero-shot voice design** (no reference clip needed)
- **Automatic Khmer/English long-text splitting** (`។?!.` boundaries ≤400 chars) + **persistent OpenAI-compatible HTTP server** (`voxcpm-server.exe`) & **batch cue runner** for video dubbing/narration agents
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

All outputs are **44.1 kHz, 16-bit PCM WAV**. Model footprint is **~984 MB** (`Q8_0`) or **~1.7 GB** (`F16`).

---

## Quick Start (3 Steps on Windows + AMD GPU)

### 1. Download the Portable Vulkan Engine
Grab `voxpocket-v6-vulkan-win64.zip` from **[Releases](https://github.com/NukThean/voxpocket-v6-vulkan/releases)** and extract it (no Visual Studio, CMake, or Vulkan SDK needed — just normal AMD Adrenalin drivers + Python 3.9+).

### 2. Get the GGUF Weights
- **Option A (Fastest):** Download `voxpocket-v6.3-q8_0-audiovae-f16.gguf` (recommended, 984 MB) or `voxpocket-v6.3-f16.gguf` (1.7 GB) from **[Nukthean/VoxPocket-v6.3-Vulkan-GGUF](https://huggingface.co/Nukthean/VoxPocket-v6.3-Vulkan-GGUF)** and place it in `models\`.
- **Option B (Convert your own copy):** Download `muyleanging/VoxPocket-v6` and run:
  ```powershell
  python convert_voxpocket.py --model-dir path\to\VoxPocket-v6 --out-dir .\models
  ```

### 3. Synthesize Speech on Your AMD GPU via Vulkan

```powershell
# Single clip or long narration (auto-splits Khmer/English sentences >400 chars)
python voxpocket_vulkan.py speak `
  --text-file narration.txt `
  --reference-wav my_voice.wav `
  --out output.wav

# Batch subtitle/script lines in ONE Vulkan GPU session (fastest for video creation)
python voxpocket_vulkan.py batch `
  --lines-file script.txt `
  --reference-wav my_voice.wav `
  --out-dir out_cues `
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
