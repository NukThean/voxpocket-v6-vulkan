"""Unit tests for voxpocket_vulkan.py (sentence splitting, WAV concat, multipart)."""
from __future__ import annotations

import io
import struct
import sys
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import voxpocket_vulkan as vv


def _make_wav(samples: list[int], sample_rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class TestVoxPocketVulkan(unittest.TestCase):
    def test_split_sentences_khmer_and_style(self):
        text = "(happy, smiling tone)" + "សួស្តីបងប្អូនទាំងអស់គ្នា។ " * 30
        chunks = vv.split_sentences(text, max_letters=200)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertTrue(chunk.startswith("(happy, smiling tone)"))
            body = chunk[len("(happy, smiling tone)") :]
            self.assertLessEqual(len(body), 200)

    def test_split_sentences_explicit_style_overrides_inline(self):
        chunks = vv.split_sentences(
            "(sad tone)Hello world. How are you?",
            max_letters=15,
            style="calm, slow and steady",
        )
        self.assertEqual(
            chunks,
            [
                "(calm, slow and steady)Hello world.",
                "(calm, slow and steady)How are you?",
            ],
        )

    def test_concat_wav_inserts_silence_gap(self):
        w1 = _make_wav([1000] * 100, sample_rate=44100)
        w2 = _make_wav([2000] * 100, sample_rate=44100)
        merged = vv.concat_wav_bytes([w1, w2], pause_s=0.1)
        sr, dur = vv.wav_duration_seconds(merged)
        self.assertEqual(sr, 44100)
        self.assertAlmostEqual(dur, (100 + 4410 + 100) / 44100, places=4)

    def test_multipart_encoding_contains_fields_and_file(self):
        body, ct = vv._encode_multipart(
            {"id": "demo", "mode": "reference"},
            {"audio": ("ref.wav", b"RIFFDATA", "audio/wav")},
        )
        self.assertIn("multipart/form-data; boundary=", ct)
        self.assertIn(b'name="id"\r\n\r\ndemo', body)
        self.assertIn(b'name="audio"; filename="ref.wav"', body)
        self.assertIn(b"RIFFDATA", body)

    def test_estimate_median_f0_detects_sine_wave_pitch(self):
        import math
        sr = 44100
        freq = 125.0
        samples = [int(16000 * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(int(sr * 0.4))]
        wav_bytes = _make_wav(samples, sample_rate=sr)
        f0 = vv.estimate_median_f0_wav_bytes(wav_bytes)
        self.assertAlmostEqual(f0, freq, delta=5.0)

    def test_split_sentences_khmer_utf8_byte_limit(self):
        short_kh = "សួស្តីបងប្អូនទាំងអស់គ្នា ថ្ងៃនេះយើងរៀន AI ជាមួយគ្នា។"
        self.assertEqual(vv.split_sentences(short_kh), [short_kh])

        two_sent_kh = (
            "សួស្តីប្រិយមិត្តទាំងអស់គ្នា សូមស្វាគមន៍មកកាន់ឆានែលរបស់យើង។ "
            "ថ្ងៃនេះយើងនឹងនិយាយអំពីបច្ចេកវិទ្យាបញ្ញាសិប្បនិម្មិតដែលអាចបង្កើតសំឡេងភាសាខ្មែរបានយ៉ាងច្បាស់ និងធម្មជាតិ។"
        )
        chunks = vv.split_sentences(two_sent_kh)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].endswith("។"))
        self.assertTrue(chunks[1].endswith("។"))

        eng = "Welcome back to my channel! Today we build fast local voice cloning. It runs on AMD Vulkan."
        self.assertEqual(vv.split_sentences(eng), [eng])

    def test_split_sentences_hard_splits_long_unpunctuated_khmer(self):
        long_kh = "បច្ចេកវិទ្យាបញ្ញាសិប្បនិម្មិត " * 10
        chunks = vv.split_sentences(long_kh)
        self.assertGreaterEqual(len(chunks), 2)
        for c in chunks:
            self.assertLessEqual(len(c.encode("utf-8")), 440)


if __name__ == "__main__":
    unittest.main()
