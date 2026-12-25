#!/usr/bin/env python3
"""One-command converter: VoxPocket v6.3 (PyTorch) -> Quantized GGUF for AMD Vulkan.

Requires: torch, safetensors, transformers, gguf, numpy (only for conversion;
running inference afterwards needs zero Python ML packages).

Example:
    python convert_voxpocket.py --model-dir F:\VoxPocket-v6 --out-dir .\models
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_quantizer() -> Path:
    for p in [
        ROOT / "bin" / "voxcpm_quantize.exe",
        ROOT / "bin" / "voxcpm_quantize",
        ROOT / "vulkan" / "bin" / "voxcpm_quantize.exe",
    ]:
        if p.is_file():
            return p
    raise FileNotFoundError("voxcpm_quantize binary not found in bin/")


def find_converter() -> Path:
    for p in [
        ROOT / "scripts" / "convert_voxcpm_to_gguf.py",
        ROOT / "vulkan" / "VoxCPM.cpp" / "scripts" / "convert_voxcpm_to_gguf.py",
    ]:
        if p.is_file():
            return p
    raise FileNotFoundError("convert_voxcpm_to_gguf.py not found in scripts/")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert VoxPocket v6.3 checkpoint to Vulkan GGUF")
    parser.add_argument("--model-dir", required=True, help="Path to local muyleanging/VoxPocket-v6 directory")
    parser.add_argument("--out-dir", default=str(ROOT / "models"), help="Output directory for GGUF files")
    parser.add_argument(
        "--types",
        nargs="+",
        default=["Q8_0"],
        choices=["Q8_0", "F16", "Q4_K"],
        help="Quantization types to generate (AudioVAE always kept at F16)",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--keep-f32", action="store_true", help="Keep intermediate ~3.4 GB F32 GGUF")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    converter = find_converter()
    quantizer = find_quantizer()
    f32_path = out_dir / "voxpocket-v6.3-f32.gguf"

    env = dict(os.environ)
    code_dir = model_dir / "code"
    if code_dir.is_dir():
        env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    print(f"[1/2] Exporting F32 GGUF from {model_dir} ...")
    res = subprocess.run(
        [sys.executable, str(converter), str(model_dir), "--output", str(f32_path)],
        env=env,
    )
    if res.returncode != 0:
        return res.returncode

    print(f"[2/2] Quantizing to {', '.join(args.types)} (AudioVAE=F16) ...")
    for qtype in args.types:
        suffix = "f16" if qtype == "F16" else f"{qtype.lower()}-audiovae-f16"
        out_path = out_dir / f"voxpocket-v6.3-{suffix}.gguf"
        res = subprocess.run(
            [
                str(quantizer),
                "--input", str(f32_path),
                "--output", str(out_path),
                "--type", qtype,
                "--audio-vae-mode", "f16",
                "--threads", str(args.threads),
            ]
        )
        if res.returncode != 0:
            return res.returncode

    if not args.keep_f32:
        for p in [f32_path, out_dir / "voxpocket-v6.3-f32_info.json"]:
            if p.exists():
                p.unlink()

    print(f"Done! GGUF files saved in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
