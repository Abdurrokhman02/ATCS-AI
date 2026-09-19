# modules/fitur_crash_tf.py
"""Deteksi kecelakaan visual via TensorFlow SavedModel (port dari vehicle-crash-detector).

Model: SSD MobileNetV2 FPNLite 320x320, 1 class ("vehicle crash").
Sengaja TIDAK bergantung pada paket `object_detection` (label_map_util/viz_utils):
label bersifat fix (id 1 = crash) dan parsing output dilakukan manual.

Logika port dari `vehicle_crash_detection.py`:
- inferensi `tf.convert_to_tensor(RGB)[tf.newaxis, ...]` -> detect_fn
- ambil `detection_boxes[0] / detection_scores[0]`, threshold `conf`
- debounce: butuh `frame_konfirmasi` inferensi positif beruntun sebelum emit
  (menggantikan `count == 5 / 20` pada VCD yang terikat Tkinter loop)
- TANPA `cv2.flip` (VCD me-flip frame; di sini koordinat harus konsisten
  dengan tracker YOLO), TANPA email/SMS (hanya EventLogger + snapshot).

Gating tiap-N-frame dilakukan di sini via `tiap_N_frame` agar beban CPU
terbatas (disepakati: tiap 5 frame).
"""

import numpy as np


class CrashTFDetector:
    TIPE_KECELAKAAN = "Kecelakaan"

    def __init__(self, cfg, detect_fn=None):
        self.model_path = cfg.get("model_path", "models/crash_tf/saved_model")
        self.conf = float(cfg.get("conf", 0.92))
        self.tiap_N_frame = max(1, int(cfg.get("tiap_N_frame", 5)))
        self.frame_konfirmasi = max(1, int(cfg.get("frame_konfirmasi", 3)))
        self.cooldown_detik = float(cfg.get("cooldown_detik", 30.0))
        self.max_detections = max(1, int(cfg.get("max_detections", 1)))

        self._detect_fn = detect_fn  # injeksi untuk unit test (tanpa TF)
        self._streak = 0
        self._best = None  # (score, bbox_xyxy)
        self._last_event_t = -1e9

    def _ensure_loaded(self):
        if self._detect_fn is not None:
            return self._detect_fn
        import tensorflow as tf
        self._detect_fn = tf.saved_model.load(self.model_path)
        return self._detect_fn

    def _infer(self, frame):
        """Jalankan SavedModel pada satu frame BGR. Return (score, bbox_xyxy|None)."""
        import cv2
        import tensorflow as tf

        detect_fn = self._ensure_loaded()
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = tf.convert_to_tensor(rgb)[tf.newaxis, ...]
        detections = detect_fn(input_tensor)

        n = min(self.max_detections, int(detections["detection_scores"].shape[1]))
        scores = detections["detection_scores"][0, :n].numpy()
        boxes = detections["detection_boxes"][0, :n].numpy()

        best_score = float(np.max(scores)) if n else 0.0
        best_box = None
        if n and best_score >= self.conf:
            i = int(np.argmax(scores))
            ymin, xmin, ymax, xmax = (float(v) for v in boxes[i])
            best_box = [
                int(xmin * w), int(ymin * h),
                int(xmax * w), int(ymax * h),
            ]
        return best_score, best_box

    def update(self, frame, t_sekarang, frame_idx=0):
        """Proses satu frame. Return list event (0/1 item)."""
        events = []
        if frame is None or int(frame_idx) % self.tiap_N_frame != 0:
            return events

        try:
            score, bbox = self._infer(frame)
        except Exception:
            self._streak = 0
            self._best = None
            return events

        if score >= self.conf:
            self._streak += 1
            self._best = (score, bbox)
        else:
            self._streak = 0
            self._best = None
            return events

        if self._streak >= self.frame_konfirmasi:
            if t_sekarang - self._last_event_t >= self.cooldown_detik:
                self._last_event_t = t_sekarang
                ev = {
                    "tipe": self.TIPE_KECELAKAAN,
                    "tid": -1,
                    "confidence": float(self._best[0]),
                    "t": float(t_sekarang),
                }
                if self._best[1] is not None:
                    ev["bbox"] = [int(v) for v in self._best[1]]
                events.append(ev)
            self._streak = 0
            self._best = None
        return events

    def bersihkan_memori(self, t_sekarang=None, timeout=20.0):
        self._streak = 0
        self._best = None
