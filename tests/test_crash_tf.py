# tests/test_crash_tf.py
import unittest

import numpy as np

from modules.fitur_crash_tf import CrashTFDetector

CFG = {
    "model_path": "models/crash_tf/saved_model",
    "conf": 0.5,
    "tiap_N_frame": 5,
    "frame_konfirmasi": 3,
    "cooldown_detik": 30.0,
    "max_detections": 1,
}


def _fake_detect_fn_factory(scores):
    """Buat detect_fn palsu yang mengembalikan skor berurutan per panggilan."""
    state = {"i": 0}

    class _Box:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape

        def __getitem__(self, key):
            return _Box(self._arr[key])

        def numpy(self):
            return np.asarray(self._arr)

    class _Out(dict):
        pass

    def _fn(_tensor):
        idx = min(state["i"], len(scores) - 1)
        state["i"] += 1
        s = scores[idx]
        out = _Out()
        out["detection_scores"] = _Box(np.array([[s]], dtype=np.float32))
        out["detection_boxes"] = _Box(
            np.array([[[0.1, 0.2, 0.5, 0.6]]], dtype=np.float32)
        )
        return out

    return _fn


class TestCrashTFDetector(unittest.TestCase):
    def test_gating_tiap_5_frame(self):
        det = CrashTFDetector(CFG, detect_fn=_fake_detect_fn_factory([0.99] * 10))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        calls = 0
        orig = det._infer
        def counting_infer(f):
            nonlocal calls
            calls += 1
            return orig(f)
        det._infer = counting_infer
        for fi in range(10):
            det.update(frame, float(fi), frame_idx=fi)
        # frame 0 dan 5 saja yang diinferensi
        self.assertEqual(calls, 2)

    def test_butuh_konfirmasi_beruntun(self):
        det = CrashTFDetector(CFG, detect_fn=_fake_detect_fn_factory([0.99] * 10))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # 1 inferensi positif (frame 0) -> belum emit
        ev = det.update(frame, 0.0, frame_idx=0)
        self.assertEqual(ev, [])
        # frame 5 -> streak 2, belum emit
        ev = det.update(frame, 1.0, frame_idx=5)
        self.assertEqual(ev, [])
        # frame 10 -> streak 3 -> emit
        ev = det.update(frame, 2.0, frame_idx=10)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["tipe"], "Kecelakaan")
        self.assertIn("bbox", ev[0])

    def test_skor_rendah_reset_streak(self):
        det = CrashTFDetector(
            CFG, detect_fn=_fake_detect_fn_factory([0.99, 0.01, 0.99, 0.99, 0.99])
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det.update(frame, 0.0, frame_idx=0)   # streak 1
        det.update(frame, 1.0, frame_idx=5)   # skor rendah -> reset
        det.update(frame, 2.0, frame_idx=10)  # streak 1 lagi
        ev = det.update(frame, 3.0, frame_idx=15)  # streak 2 -> belum emit
        self.assertEqual(ev, [])

    def test_cooldown_tidak_spam(self):
        det = CrashTFDetector(CFG, detect_fn=_fake_detect_fn_factory([0.99] * 20))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        n = 0
        for k in range(6):  # 6 inferensi (frame 0..25) < 2x konfirmasi+cooldown
            n += len(det.update(frame, float(k), frame_idx=k * 5))
        self.assertLessEqual(n, 1)


if __name__ == "__main__":
    unittest.main()
