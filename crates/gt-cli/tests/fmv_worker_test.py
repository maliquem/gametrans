"""Pure-Python unit tests (no torch/GPU required) for templates/fmv_align_worker.py."""
import importlib.util
import unittest
from pathlib import Path

WORKER_PATH = Path(__file__).resolve().parents[3] / "templates" / "fmv_align_worker.py"
spec = importlib.util.spec_from_file_location("fmv_align_worker", WORKER_PATH)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class FmvWorkerTests(unittest.TestCase):
    def test_pad_and_resolve_near_end_of_video_no_inversion(self):
        cues = [
            {"voice_start": 9.5, "voice_end": 9.8},
            {"voice_start": 9.82, "voice_end": 9.95},
            {"voice_start": 9.96, "voice_end": 10.0},
        ]
        w.pad_and_resolve(cues, dur=10.0, fps=15.0, pad_before=0.08, pad_after=0.18, min_gap_frames=1)
        for c in cues:
            self.assertGreaterEqual(c["start"], 0.0)
            self.assertLessEqual(c["end"], 10.0)
            self.assertLess(c["start"], c["end"], c)
        for a, b in zip(cues, cues[1:]):
            self.assertLess(a["end"], b["start"], (a, b))

    def test_pad_and_resolve_respects_frame_gap_and_short_floor(self):
        cues = [
            {"voice_start": 2.0, "voice_end": 2.2},
            {"voice_start": 5.0, "voice_end": 6.0},
        ]
        w.pad_and_resolve(cues, dur=10.0, fps=15.0, pad_before=0.08, pad_after=0.18, min_gap_frames=1)
        self.assertGreaterEqual(cues[0]["end"] - cues[0]["start"], 0.5)
        self.assertLess(round(cues[0]["end"] * 15), round(cues[1]["start"] * 15))

    def test_plan_auto_blocks_relocates_hint_from_silence(self):
        # Mirrors LoD d4_moonh: hint at 55s (silence), real Whisper speech at 85s.
        cues = [
            {"source": "ダート！あれ！", "start": 54.8, "end": 55.6},
            {"source": "あれか！", "start": 55.6, "end": 56.7},
        ]
        tr_segs = [
            {"start": 10.0, "end": 12.0, "text": "ご視聴ありがとうございました", "no_speech_prob": 0.8},
            {"start": 85.2, "end": 86.5, "text": "ダートあれ", "no_speech_prob": 0.1},
            {"start": 86.8, "end": 87.4, "text": "あれか", "no_speech_prob": 0.1},
        ]
        blocks = w.plan_auto_blocks(cues, tr_segs, dur=173.0)
        self.assertEqual(len(blocks), 1)
        cs, ce, ts, te, _raw, relocated = blocks[0]
        self.assertEqual((cs, ce), (1, 2))
        self.assertTrue(relocated)
        self.assertGreaterEqual(ts, 80.0)
        self.assertLessEqual(te, 92.0)

    def test_plan_auto_blocks_splits_on_long_gap(self):
        cues = [
            {"source": "一番目", "start": 1.0, "end": 2.0},
            {"source": "二番目", "start": 20.0, "end": 22.0},
        ]
        tr_segs = [
            {"start": 1.0, "end": 2.1, "text": "一番目", "no_speech_prob": 0.05},
            {"start": 20.0, "end": 22.1, "text": "二番目", "no_speech_prob": 0.05},
        ]
        blocks = w.plan_auto_blocks(cues, tr_segs, dur=30.0)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0][:2], (1, 1))
        self.assertEqual(blocks[1][:2], (2, 2))


if __name__ == "__main__":
    unittest.main()
