#!/usr/bin/env python3
"""VoxPocket v6.3 AMD Vulkan runner (CLI, persistent HTTP server, batch, Python API).

Zero third-party Python dependencies (standard library only) so any video-creation
agent or script can call it directly without PyTorch.

Examples:
    # 1) Start persistent Vulkan HTTP server (keeps model hot in AMD GPU VRAM)
    python voxpocket_vulkan.py serve --port 8092

    # 2) Synthesize Khmer + English with no-transcript voice cloning (auto-splits long text)
    python voxpocket_vulkan.py speak \
        --text "សួស្តីបងប្អូនទាំងអស់គ្នា ថ្ងៃនេះយើងរៀន AI ជាមួយគ្នា។" \
        --reference-wav my_voice.wav \
        --out out.wav

    # 3) Direct single-process CLI mode (no HTTP server)
    python voxpocket_vulkan.py speak --direct \
        --text "(happy, smiling tone)Welcome back to my channel!" \
        --reference-wav my_voice.wav \
        --out out.wav

    # 4) Batch subtitle/script lines in ONE Vulkan model session
    python voxpocket_vulkan.py batch \
        --lines-file script.txt \
        --reference-wav my_voice.wav \
        --out-dir out_cues
"""
from __future__ import annotations

import argparse
import array
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Iterable, Optional

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

ROOT = Path(__file__).resolve().parent
VULKAN_DIR = ROOT / "vulkan"
BIN_DIR = VULKAN_DIR / "bin"
MODELS_DIR = VULKAN_DIR / "models"
DEFAULT_VOICE_DIR = VULKAN_DIR / "voices"
DEFAULT_MODEL_NAME = "voxpocket-v6"
DEFAULT_PORT = 8092

DEFAULT_MODEL_CANDIDATES = [
    MODELS_DIR / "voxpocket-v6.3-q8_0-audiovae-f16.gguf",
    MODELS_DIR / "voxpocket-v6.3-f16.gguf",
    MODELS_DIR / "voxpocket-v6.3-f32.gguf",
    ROOT / "models" / "voxpocket-v6.3-q8_0-audiovae-f16.gguf",
    ROOT / "models" / "voxpocket-v6.3-f16.gguf",
    ROOT / "voxpocket-v6.3-q8_0-audiovae-f16.gguf",
    ROOT / "voxpocket-v6.3-f16.gguf",
]


def find_binary(name: str) -> Path:
    candidates = [
        BIN_DIR / f"{name}.exe",
        BIN_DIR / name,
        ROOT / "bin" / f"{name}.exe",
        ROOT / "bin" / name,
        VULKAN_DIR / "build" / "examples" / f"{name}.exe",
        VULKAN_DIR / "build" / "examples" / "Release" / f"{name}.exe",
        VULKAN_DIR / "build" / "examples" / name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find `{name}` binary. Checked: " + ", ".join(str(p) for p in candidates)
    )


def find_default_model(explicit: Optional[str] = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        return path
    for path in DEFAULT_MODEL_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No exported VoxPocket GGUF model found. Checked: "
        + ", ".join(str(p) for p in DEFAULT_MODEL_CANDIDATES)
    )


def extract_style_prefix(text: str) -> tuple[str, str]:
    """Split an optional leading `(style description)` tag from text."""
    stripped = text.strip()
    m = re.match(r"^(\([^()]{2,120}\))\s*(.+)$", stripped, flags=re.DOTALL)
    if m:
        return m.group(1), m.group(2).strip()
    return "", stripped


def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _fit_prefix_end(text: str, max_letters: int, max_utf8_bytes: Optional[int]) -> int:
    """Return the largest char index <= max_letters whose UTF-8 length <= max_utf8_bytes."""
    end = min(len(text), max_letters)
    if max_utf8_bytes is None or max_utf8_bytes <= 0:
        return end
    b = 0
    best = 0
    for i, ch in enumerate(text[:end]):
        cb = len(ch.encode("utf-8"))
        if b + cb > max_utf8_bytes:
            break
        b += cb
        best = i + 1
    return max(1, best)


def split_sentences(
    text: str,
    max_letters: int = 400,
    style: Optional[str] = None,
    max_utf8_bytes: Optional[int] = 360,
) -> list[str]:
    """Split Khmer/English text at sentence boundaries (។?!.) into token-safe chunks.

    VoxCPM 1.5 encodes Khmer via UTF-8 byte fallback (~3 tokens/char vs ~0.25/char
    for English). Limiting combined sentences to `max_utf8_bytes` (default 360 B ≈
    ~120 Khmer chars or ~360 English chars) keeps Khmer cues naturally split on `។`
    and well under the 512-token threshold for smooth, consistent voice cloning.
    A single uninterrupted sentence is allowed up to `max(max_utf8_bytes, 440)` bytes
    before mid-sentence hard-splitting so natural clauses are preserved.
    """
    inline_style, body = extract_style_prefix(text)
    if style:
        s = style.strip()
        prefix = s if (s.startswith("(") and s.endswith(")")) else f"({s})"
    else:
        prefix = inline_style

    body = re.sub(r"\s+", " ", body.replace("\n", " ")).strip()
    if not body:
        return []

    byte_limit = max_utf8_bytes if (max_utf8_bytes is not None and max_utf8_bytes > 0) else None
    single_byte_limit = max(byte_limit, 440) if byte_limit is not None else None

    def _over(s: str, b_lim: Optional[int]) -> bool:
        return len(s) > max_letters or (b_lim is not None and _utf8_len(s) > b_lim)

    parts = [p.strip() for p in re.split(r"(?<=[។?!.])\s*", body) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for part in parts:
        # If a single sentence itself exceeds limits, hard-split on spaces or clean char boundary.
        if _over(part, single_byte_limit):
            if cur:
                chunks.append(cur)
                cur = ""
            sub = part
            while _over(sub, single_byte_limit):
                max_end = _fit_prefix_end(sub, max_letters, single_byte_limit)
                cut = sub.rfind(" ", 0, max_end)
                if cut <= max_end // 3:
                    cut = max_end
                    # Avoid splitting right before a Khmer dependent vowel/sign/coeng.
                    while cut > max_end // 2 and cut < len(sub) and "\u17b4" <= sub[cut] <= "\u17dd":
                        cut -= 1
                chunks.append(sub[:cut].strip())
                sub = sub[cut:].strip()
            if sub:
                cur = sub
            continue

        joiner = " " if (cur and not cur.endswith("។") and cur[-1].isascii() and part[0].isascii()) else ""
        candidate = f"{cur}{joiner}{part}" if cur else part
        if cur and _over(candidate, byte_limit):
            chunks.append(cur)
            cur = part
        else:
            cur = candidate

    if cur:
        chunks.append(cur)

    if prefix:
        return [f"{prefix}{c}" for c in chunks]
    return chunks


def read_wav_pcm16(wav_bytes: bytes) -> tuple[int, int, bytes]:
    """Read a WAV buffer and return (sample_rate, nchannels, pcm16_frames)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {wf.getsampwidth() * 8}-bit")
        return wf.getframerate(), wf.getnchannels(), wf.readframes(wf.getnframes())


def concat_wav_bytes(wav_chunks: Iterable[bytes], pause_s: float = 0.25) -> bytes:
    """Concatenate 16-bit PCM WAV byte buffers with a silence gap between chunks."""
    chunks = list(wav_chunks)
    if not chunks:
        raise ValueError("No WAV chunks to concatenate")
    if len(chunks) == 1:
        return chunks[0]

    sample_rate = None
    nchannels = None
    pcm_parts: list[bytes] = []
    for raw in chunks:
        sr, ch, frames = read_wav_pcm16(raw)
        if sample_rate is None:
            sample_rate, nchannels = sr, ch
        elif sr != sample_rate or ch != nchannels:
            raise ValueError(f"Mismatched WAV format: {(sr, ch)} vs {(sample_rate, nchannels)}")
        pcm_parts.append(frames)

    gap_frames = max(0, int(round(pause_s * sample_rate)))
    gap = b"\x00" * (gap_frames * nchannels * 2)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for idx, frames in enumerate(pcm_parts):
            if idx > 0 and gap:
                wf.writeframes(gap)
            wf.writeframes(frames)
    return out_buf.getvalue()


def wav_duration_seconds(wav_bytes: bytes) -> tuple[int, float]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        return sr, (n / sr if sr else 0.0)


def estimate_median_f0_wav_bytes(wav_bytes: bytes) -> float:
    """Estimate median voiced F0 (Hz) from 16-bit PCM WAV bytes using stdlib only."""
    try:
        sr, ch, frames = read_wav_pcm16(wav_bytes)
    except Exception:
        return 0.0
    if sr <= 0 or not frames:
        return 0.0

    pcm = array.array("h")
    pcm.frombytes(frames[: len(frames) - len(frames) % 2])
    if ch > 1:
        mono = [sum(pcm[i : i + ch]) / (ch * 32768.0) for i in range(0, len(pcm) - ch + 1, ch)]
    else:
        mono = [s / 32768.0 for s in pcm]

    # Decimate to ~8-16 kHz for fast, clean autocorrelation in 60-400 Hz
    decim = max(1, sr // 11025)
    if decim > 1:
        mono = [sum(mono[i : i + decim]) / decim for i in range(0, len(mono) - decim + 1, decim)]
        rate = sr / decim
    else:
        rate = float(sr)

    frame = int(rate * 0.04)
    hop = max(1, int(rate * 0.02))
    min_lag = max(1, int(rate / 400.0))
    max_lag = min(frame - 1, int(rate / 60.0))
    if frame <= min_lag + 2 or len(mono) < frame:
        return 0.0

    rms_vals: list[float] = []
    peak_rms = 0.0
    for start in range(0, len(mono) - frame, hop):
        blk = mono[start : start + frame]
        r = math.sqrt(sum(v * v for v in blk) / frame)
        rms_vals.append(r)
        if r > peak_rms:
            peak_rms = r
    if peak_rms <= 0.0:
        return 0.0

    thresh = peak_rms * 0.08
    pitches: list[float] = []
    for idx, start in enumerate(range(0, len(mono) - frame, hop)):
        if rms_vals[idx] < thresh:
            continue
        blk = mono[start : start + frame]
        mean = sum(blk) / frame
        blk = [v - mean for v in blk]
        energy = sum(v * v for v in blk)
        if energy <= 1e-12:
            continue
        best_lag, best_score = 0, 0.0
        for lag in range(min_lag, max_lag):
            acc = 0.0
            for i in range(frame - lag):
                acc += blk[i] * blk[i + lag]
            score = acc / energy
            if score > best_score:
                best_score, best_lag = score, lag
        if best_lag and best_score >= 0.35:
            pitches.append(rate / best_lag)

    if not pitches:
        return 0.0
    pitches.sort()
    mid = len(pitches) // 2
    return pitches[mid] if len(pitches) % 2 else 0.5 * (pitches[mid - 1] + pitches[mid])


def _encode_multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f"----VoxPocketBoundary{uuid.uuid4().hex}"
    body = bytearray()
    for name, val in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.extend(val.encode("utf-8"))
        body.extend(b"\r\n")
    for name, (filename, data, content_type) in files.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        body.extend(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _auto_voice_id(wav_path: Path, prompt_text: Optional[str] = None) -> str:
    st = wav_path.stat()
    key = f"sinc_v2|{wav_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{prompt_text or ''}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", wav_path.stem)[:24].strip("_") or "voice"
    mode = "cont" if prompt_text else "ref"
    return f"{stem}_{mode}_{digest}"


class VoxPocketVulkanClient:
    """HTTP client for a running `voxcpm-server` Vulkan instance."""

    def __init__(
        self,
        base_url: str = f"http://127.0.0.1:{DEFAULT_PORT}",
        model_name: str = DEFAULT_MODEL_NAME,
        api_key: Optional[str] = None,
        timeout: float = 600.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        headers = dict(extra or {})
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def is_healthy(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/healthz", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def wait_ready(self, timeout: float = 120.0, proc: Optional[subprocess.Popen] = None) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"voxcpm-server exited early with code {proc.returncode}")
            if self.is_healthy():
                return
            time.sleep(0.35)
        raise TimeoutError(f"Timed out waiting for voxcpm-server at {self.base_url}")

    def has_voice(self, voice_id: str) -> bool:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/voices/{voice_id}",
                headers=self._headers(),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def register_voice(
        self,
        voice_id: str,
        wav_path: str | Path,
        prompt_text: Optional[str] = None,
        overwrite: bool = True,
    ) -> dict:
        wav_file = Path(wav_path)
        if not wav_file.is_file():
            raise FileNotFoundError(f"Voice WAV not found: {wav_file}")
        fields = {"id": voice_id, "overwrite": "true" if overwrite else "false"}
        if prompt_text:
            fields["text"] = prompt_text
            fields["mode"] = "continuation"
        else:
            fields["mode"] = "reference"

        body, content_type = _encode_multipart(
            fields=fields,
            files={"audio": (wav_file.name, wav_file.read_bytes(), "audio/wav")},
        )
        req = urllib.request.Request(
            f"{self.base_url}/v1/voices",
            data=body,
            headers=self._headers({"Content-Type": content_type}),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST /v1/voices failed ({exc.code}): {detail}") from exc

    def ensure_voice_from_wav(self, wav_path: str | Path, prompt_text: Optional[str] = None) -> str:
        path = Path(wav_path)
        voice_id = _auto_voice_id(path, prompt_text=prompt_text)
        if not self.has_voice(voice_id):
            self.register_voice(voice_id, path, prompt_text=prompt_text, overwrite=True)
        return voice_id

    def synthesize_chunk(
        self,
        text: str,
        voice_id: Optional[str] = None,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        speed: float = 1.0,
        max_attempts: int = 3,
        seed: Optional[int] = 42,
        response_format: str = "wav",
    ) -> bytes:
        payload: dict = {
            "model": self.model_name,
            "input": text,
            "response_format": response_format,
            "speed": speed,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
            "max-attempts": max_attempts,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if voice_id:
            payload["voice"] = voice_id
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech",
            data=data,
            headers=self._headers({"Content-Type": "application/json"}),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST /v1/audio/speech failed ({exc.code}): {detail}") from exc

    def generate(
        self,
        text: str,
        reference_wav_path: Optional[str | Path] = None,
        prompt_wav_path: Optional[str | Path] = None,
        prompt_text: Optional[str] = None,
        voice_id: Optional[str] = None,
        style: Optional[str] = None,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        speed: float = 1.0,
        max_attempts: int = 3,
        seed: Optional[int] = 42,
        best_of: int = 1,
        max_letters: int = 400,
        max_utf8_bytes: Optional[int] = 360,
        pause_s: float = 0.20,
        split: bool = True,
    ) -> bytes:
        if (prompt_wav_path is None) != (prompt_text is None):
            raise ValueError("prompt_wav_path and prompt_text must both be provided or both omitted")

        resolved_voice = voice_id
        ref_f0 = 0.0
        ref_source = prompt_wav_path or reference_wav_path
        if best_of > 1 and ref_source and Path(ref_source).is_file():
            ref_f0 = estimate_median_f0_wav_bytes(Path(ref_source).read_bytes())

        if not resolved_voice:
            if prompt_wav_path:
                resolved_voice = self.ensure_voice_from_wav(prompt_wav_path, prompt_text=prompt_text)
            elif reference_wav_path:
                resolved_voice = self.ensure_voice_from_wav(reference_wav_path, prompt_text=None)

        chunks = split_sentences(
            text, max_letters=max_letters, style=style, max_utf8_bytes=max_utf8_bytes
        ) if split else [
            (f"({style.strip()}){text.strip()}" if style else text.strip())
        ]
        if not chunks:
            raise ValueError("Input text is empty after normalization")

        base_seed = 42 if seed is None else int(seed)
        seed_offsets = [0, 57, 101, 7, 19, 31, 73, 89]

        wavs: list[bytes] = []
        for chunk in chunks:
            if best_of <= 1 or ref_f0 <= 0.0:
                wavs.append(
                    self.synthesize_chunk(
                        chunk,
                        voice_id=resolved_voice,
                        cfg_value=cfg_value,
                        inference_timesteps=inference_timesteps,
                        speed=speed,
                        max_attempts=max_attempts,
                        seed=seed,
                        response_format="wav",
                    )
                )
            else:
                best_wav: Optional[bytes] = None
                best_err = float("inf")
                for k in range(best_of):
                    cand_seed = base_seed + (seed_offsets[k] if k < len(seed_offsets) else k * 37)
                    cand_wav = self.synthesize_chunk(
                        chunk,
                        voice_id=resolved_voice,
                        cfg_value=cfg_value,
                        inference_timesteps=inference_timesteps,
                        speed=speed,
                        max_attempts=max_attempts,
                        seed=cand_seed,
                        response_format="wav",
                    )
                    cand_f0 = estimate_median_f0_wav_bytes(cand_wav)
                    err = abs(cand_f0 - ref_f0) / ref_f0 if cand_f0 > 0.0 else 9.9
                    if err < best_err or best_wav is None:
                        best_err = err
                        best_wav = cand_wav
                    # Early stop once we land within 8% of the reference speaker's pitch
                    if best_err <= 0.08:
                        break
                assert best_wav is not None
                wavs.append(best_wav)
        return concat_wav_bytes(wavs, pause_s=pause_s)


def start_server_process(
    model_path: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    backend: str = "vulkan",
    threads: int = 4,
    voice_dir: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    inference_timesteps: int = 10,
    max_attempts: int = 3,
    api_key: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> subprocess.Popen:
    exe = find_binary("voxcpm-server")
    model = find_default_model(model_path)
    vdir = Path(voice_dir) if voice_dir else DEFAULT_VOICE_DIR
    vdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--model-path", str(model),
        "--model-name", model_name,
        "--voice-dir", str(vdir),
        "--host", host,
        "--port", str(port),
        "--backend", backend,
        "--threads", str(threads),
        "--inference-timesteps", str(inference_timesteps),
        "--max-attempts", str(max_attempts),
        "--max-decode-steps", "1000",
    ]
    if api_key:
        cmd += ["--api-key", api_key]
    else:
        cmd += ["--disable-auth"]

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(log_path, "wb")
        return subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    return subprocess.Popen(cmd)


def run_direct_cli(
    text: str,
    out_path: Path,
    model_path: Optional[str] = None,
    reference_wav_path: Optional[str] = None,
    prompt_wav_path: Optional[str] = None,
    prompt_text: Optional[str] = None,
    style: Optional[str] = None,
    backend: str = "vulkan",
    threads: int = 4,
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
    seed: Optional[int] = 42,
    retry_badcase: bool = True,
    max_letters: int = 400,
    max_utf8_bytes: Optional[int] = 360,
    pause_s: float = 0.20,
    split: bool = True,
) -> tuple[int, float]:
    exe = find_binary("voxcpm_tts")
    model = find_default_model(model_path)
    chunks = split_sentences(
        text, max_letters=max_letters, style=style, max_utf8_bytes=max_utf8_bytes
    ) if split else [
        (f"({style.strip()}){text.strip()}" if style else text.strip())
    ]
    if not chunks:
        raise ValueError("Input text is empty")

    wav_buffers: list[bytes] = []
    with tempfile.TemporaryDirectory(prefix="voxpocket_vk_") as tmpdir:
        prompt_text_file: Optional[Path] = None
        if prompt_wav_path and prompt_text:
            prompt_text_file = Path(tmpdir) / "prompt_text.txt"
            prompt_text_file.write_text(prompt_text, encoding="utf-8")

        for idx, chunk in enumerate(chunks):
            chunk_wav = Path(tmpdir) / f"chunk_{idx:03d}.wav"
            chunk_txt = Path(tmpdir) / f"chunk_{idx:03d}.txt"
            chunk_txt.write_text(chunk, encoding="utf-8")
            cmd = [
                str(exe),
                "--model-path", str(model),
                "--backend", backend,
                "--threads", str(threads),
                "--text-file", str(chunk_txt),
                "--output", str(chunk_wav),
                "--cfg-value", str(cfg_value),
                "--inference-timesteps", str(inference_timesteps),
            ]
            if retry_badcase:
                cmd.append("--retry-badcase")
            if seed is not None:
                cmd += ["--seed", str(int(seed))]
            if reference_wav_path:
                cmd += ["--reference-audio", str(reference_wav_path)]
            if prompt_wav_path:
                cmd += ["--prompt-audio", str(prompt_wav_path)]
                if prompt_text_file is not None:
                    cmd += ["--prompt-text-file", str(prompt_text_file)]
                else:
                    cmd += ["--prompt-text", str(prompt_text or "")]

            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if res.returncode != 0:
                raise RuntimeError(
                    f"voxcpm_tts failed (exit {res.returncode}):\n{res.stderr or res.stdout}"
                )
            wav_buffers.append(chunk_wav.read_bytes())

    merged = concat_wav_bytes(wav_buffers, pause_s=pause_s)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(merged)
    return wav_duration_seconds(merged)


class ServerSession:
    """Context manager that attaches to an existing server or starts a temporary one."""

    def __init__(
        self,
        server_url: Optional[str] = None,
        model_path: Optional[str] = None,
        backend: str = "vulkan",
        threads: int = 4,
        voice_dir: Optional[str] = None,
        port: int = DEFAULT_PORT,
        api_key: Optional[str] = None,
    ):
        self.server_url = server_url or f"http://127.0.0.1:{port}"
        self.model_path = model_path
        self.backend = backend
        self.threads = threads
        self.voice_dir = voice_dir
        self.port = port
        self.api_key = api_key
        self.proc: Optional[subprocess.Popen] = None
        self.client = VoxPocketVulkanClient(base_url=self.server_url, api_key=api_key)

    def __enter__(self) -> VoxPocketVulkanClient:
        if self.client.is_healthy():
            return self.client
        host_port = self.server_url.split("://", 1)[-1]
        host = host_port.split(":")[0]
        port = int(host_port.split(":")[1]) if ":" in host_port else self.port
        log_path = VULKAN_DIR / "server.log"
        self.proc = start_server_process(
            model_path=self.model_path,
            host=host,
            port=port,
            backend=self.backend,
            threads=self.threads,
            voice_dir=self.voice_dir,
            api_key=self.api_key,
            log_path=log_path,
        )
        self.client.wait_ready(timeout=180.0, proc=self.proc)
        return self.client

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _read_text_arg(text: Optional[str], text_file: Optional[str]) -> str:
    if text_file:
        return Path(text_file).read_text(encoding="utf-8")
    if text:
        return text
    raise SystemExit("Provide --text or --text-file")


def cmd_serve(args: argparse.Namespace) -> int:
    proc = start_server_process(
        model_path=args.model,
        host=args.host,
        port=args.port,
        backend=args.backend,
        threads=args.threads,
        voice_dir=args.voice_dir,
        inference_timesteps=args.steps,
        max_attempts=args.max_attempts,
        api_key=args.api_key,
    )
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


def cmd_register_voice(args: argparse.Namespace) -> int:
    client = VoxPocketVulkanClient(base_url=args.server, api_key=args.api_key)
    meta = client.register_voice(
        voice_id=args.id,
        wav_path=args.wav,
        prompt_text=args.prompt_text,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def cmd_speak(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text, args.text_file)
    out_path = Path(args.out)
    t0 = time.perf_counter()

    if args.direct:
        sr, dur = run_direct_cli(
            text=text,
            out_path=out_path,
            model_path=args.model,
            reference_wav_path=args.reference_wav,
            prompt_wav_path=args.prompt_wav,
            prompt_text=args.prompt_text,
            style=args.style,
            backend=args.backend,
            threads=args.threads,
            cfg_value=args.cfg,
            inference_timesteps=args.steps,
            seed=args.seed,
            retry_badcase=not args.no_retry,
            max_letters=args.max_letters,
            max_utf8_bytes=args.max_utf8_bytes,
            pause_s=args.pause,
            split=not args.no_split,
        )
    else:
        with ServerSession(
            server_url=args.server,
            model_path=args.model,
            backend=args.backend,
            threads=args.threads,
            voice_dir=args.voice_dir,
            api_key=args.api_key,
        ) as client:
            wav_bytes = client.generate(
                text=text,
                reference_wav_path=args.reference_wav,
                prompt_wav_path=args.prompt_wav,
                prompt_text=args.prompt_text,
                voice_id=args.voice,
                style=args.style,
                cfg_value=args.cfg,
                inference_timesteps=args.steps,
                speed=args.speed,
                max_attempts=1 if args.no_retry else args.max_attempts,
                seed=args.seed,
                best_of=args.best_of,
                max_letters=args.max_letters,
                max_utf8_bytes=args.max_utf8_bytes,
                pause_s=args.pause,
                split=not args.no_split,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)
            sr, dur = wav_duration_seconds(wav_bytes)

    elapsed = time.perf_counter() - t0
    rtf = elapsed / dur if dur > 0 else 0.0
    print(f"ok: {out_path} ({dur:.2f}s @ {sr} Hz, wall {elapsed:.2f}s, rtf {rtf:.2f})")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items: list[dict] = []
    if args.json_file:
        raw = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        for idx, entry in enumerate(raw):
            if isinstance(entry, str):
                items.append({"id": f"line_{idx + 1:04d}", "text": entry})
            else:
                items.append(dict(entry))
    elif args.lines_file:
        lines = [
            ln.strip()
            for ln in Path(args.lines_file).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for idx, line in enumerate(lines):
            items.append({"id": f"line_{idx + 1:04d}", "text": line})
    else:
        raise SystemExit("Provide --lines-file or --json-file")

    manifest: list[dict] = []
    t_total = time.perf_counter()
    with ServerSession(
        server_url=args.server,
        model_path=args.model,
        backend=args.backend,
        threads=args.threads,
        voice_dir=args.voice_dir,
        api_key=args.api_key,
    ) as client:
        for idx, item in enumerate(items):
            cue_id = item.get("id") or f"line_{idx + 1:04d}"
            out_file = Path(item["out"]) if "out" in item else out_dir / f"{cue_id}.wav"
            t0 = time.perf_counter()
            wav_bytes = client.generate(
                text=item["text"],
                reference_wav_path=item.get("reference_wav", args.reference_wav),
                prompt_wav_path=item.get("prompt_wav", args.prompt_wav),
                prompt_text=item.get("prompt_text", args.prompt_text),
                voice_id=item.get("voice", args.voice),
                style=item.get("style", args.style),
                cfg_value=float(item.get("cfg", args.cfg)),
                inference_timesteps=int(item.get("steps", args.steps)),
                speed=float(item.get("speed", args.speed)),
                max_attempts=1 if args.no_retry else args.max_attempts,
                seed=item.get("seed", args.seed),
                best_of=int(item.get("best_of", args.best_of)),
                max_letters=args.max_letters,
                max_utf8_bytes=args.max_utf8_bytes,
                pause_s=args.pause,
                split=not args.no_split,
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(wav_bytes)
            sr, dur = wav_duration_seconds(wav_bytes)
            elapsed = time.perf_counter() - t0
            rtf = elapsed / dur if dur > 0 else 0.0
            print(f"  [{idx + 1}/{len(items)}] {out_file.name}: {dur:.2f}s in {elapsed:.2f}s (rtf {rtf:.2f})")
            manifest.append({
                "id": cue_id,
                "text": item["text"],
                "wav": str(out_file),
                "sample_rate": sr,
                "duration_s": round(dur, 4),
                "wall_s": round(elapsed, 4),
                "rtf": round(rtf, 4),
            })

    total_wall = time.perf_counter() - t_total
    total_audio = sum(m["duration_s"] for m in manifest)
    print(
        f"batch done: {len(manifest)} clips, {total_audio:.2f}s audio in {total_wall:.2f}s "
        f"(rtf {(total_wall / total_audio) if total_audio > 0 else 0.0:.2f})"
    )
    if args.manifest:
        Path(args.manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VoxPocket v6.3 AMD Vulkan TTS runner")
    sub = p.add_subparsers(dest="command", required=True)

    # serve
    ps = sub.add_parser("serve", help="Run persistent Vulkan OpenAI-compatible HTTP server")
    ps.add_argument("--model", default=None, help="Path to GGUF model")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=DEFAULT_PORT)
    ps.add_argument("--backend", default="vulkan", choices=["vulkan", "cpu", "cuda", "auto"])
    ps.add_argument("--threads", type=int, default=4)
    ps.add_argument("--voice-dir", default=None)
    ps.add_argument("--steps", type=int, default=10)
    ps.add_argument("--max-attempts", type=int, default=3)
    ps.add_argument("--api-key", default=None)
    ps.set_defaults(func=cmd_serve)

    # register-voice
    pr = sub.add_parser("register-voice", help="Register a voice on a running Vulkan server")
    pr.add_argument("--id", required=True, help="Voice ID (e.g. narrator)")
    pr.add_argument("--wav", required=True, help="Path to 4-10s clean reference WAV")
    pr.add_argument("--prompt-text", default=None, help="Optional transcript (omit for no-transcript cloning)")
    pr.add_argument("--server", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    pr.add_argument("--api-key", default=None)
    pr.add_argument("--no-overwrite", action="store_true")
    pr.set_defaults(func=cmd_register_voice)

    # shared synth options
    def add_synth_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--model", default=None, help="Path to GGUF model")
        sp.add_argument("--backend", default="vulkan", choices=["vulkan", "cpu", "cuda", "auto"])
        sp.add_argument("--threads", type=int, default=4)
        sp.add_argument("--server", default=f"http://127.0.0.1:{DEFAULT_PORT}")
        sp.add_argument("--voice-dir", default=None)
        sp.add_argument("--api-key", default=None)
        sp.add_argument("--voice", default=None, help="Pre-registered voice ID on server")
        sp.add_argument("--reference-wav", default=None, help="Reference WAV for no-transcript voice cloning")
        sp.add_argument("--prompt-wav", default=None, help="Prompt WAV for transcript continuation cloning")
        sp.add_argument("--prompt-text", default=None, help="Transcript for --prompt-wav")
        sp.add_argument("--style", default=None, help="Optional style description (e.g. 'happy, smiling tone')")
        sp.add_argument("--cfg", type=float, default=2.0)
        sp.add_argument("--steps", type=int, default=10)
        sp.add_argument("--seed", type=int, default=42, help="RNG seed for consistent voice timbre across cues")
        sp.add_argument("--best-of", type=int, default=1, help="Generate up to N candidate seeds and pick closest pitch to reference WAV (stops early <=8%%)")
        sp.add_argument("--speed", type=float, default=1.0)
        sp.add_argument("--max-attempts", type=int, default=3)
        sp.add_argument("--no-retry", action="store_true")
        sp.add_argument("--max-letters", type=int, default=400)
        sp.add_argument(
            "--max-utf8-bytes",
            type=int,
            default=360,
            help="UTF-8 byte cap when packing sentences (default 360 ≈ ~120 Khmer chars / 360 English chars; 0 disables)",
        )
        sp.add_argument("--pause", type=float, default=0.20)
        sp.add_argument("--no-split", action="store_true")

    # speak
    pk = sub.add_parser("speak", help="Synthesize text to a 44.1 kHz WAV file")
    add_synth_args(pk)
    pk.add_argument("--text", default=None)
    pk.add_argument("--text-file", default=None)
    pk.add_argument("--out", required=True)
    pk.add_argument("--direct", action="store_true", help="Invoke voxcpm_tts directly instead of HTTP server")
    pk.set_defaults(func=cmd_speak)

    # batch
    pb = sub.add_parser("batch", help="Synthesize multiple lines/cues in one Vulkan model session")
    add_synth_args(pb)
    pb.add_argument("--lines-file", default=None, help="UTF-8 text file, one cue per line")
    pb.add_argument("--json-file", default=None, help="JSON list of cues")
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--manifest", default=None, help="Optional JSON manifest output path")
    pb.set_defaults(func=cmd_batch)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
