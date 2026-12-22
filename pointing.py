"""Pointing-gesture detection with the MediaPipe Hand Landmarker (Tasks API).

Rule: index finger straight AND at least `min_curled_fingers` of middle/ring/pinky
curled. The pointing ray starts at the index fingertip and follows a line fitted
through the four index-finger landmarks.
"""
from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry import fit_direction, straightness

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# MediaPipe hand landmark indices: (MCP, PIP, DIP, TIP)
INDEX = [5, 6, 7, 8]
MIDDLE = [9, 10, 11, 12]
RING = [13, 14, 15, 16]
PINKY = [17, 18, 19, 20]

_RANK = {"pointing": 2, "unclear": 1, "not_pointing": 0}


@dataclass
class PointingResult:
    status: str                              # "no_hand" | "not_pointing" | "unclear" | "pointing"
    origin: np.ndarray | None = None         # index fingertip, px
    direction: np.ndarray | None = None      # unit 2D vector, px space
    landmarks_px: np.ndarray | None = None   # (21, 2), for drawing
    inplane_ratio: float | None = None
    finger_len_px: float = 0.0


def classify_hand(p3: np.ndarray, cfg) -> PointingResult:
    """Classify one hand from its (21, 3) landmarks in pixel units.

    Separate from the detector so it can be unit-tested on synthetic hands.
    """
    p2 = p3[:, :2]
    base = dict(landmarks_px=p2, finger_len_px=float(np.linalg.norm(p2[8] - p2[5])))

    # 3D straightness: robust even when the finger is angled towards the camera.
    if straightness(p3[INDEX]) < cfg.index_straight_min:
        return PointingResult("not_pointing", **base)
    curled = sum(straightness(p3[f]) < cfg.other_curled_max for f in (MIDDLE, RING, PINKY))
    if curled < cfg.min_curled_fingers:
        return PointingResult("not_pointing", **base)

    direction = fit_direction(p2[INDEX])
    # cos(out-of-plane angle) of the index finger. Our ray lives in the image
    # plane; if the finger points mostly at/away from the camera the projected
    # direction is dominated by noise, so we refuse to use it.
    len3d = float(np.linalg.norm(p3[8] - p3[5]))
    ratio = float(np.linalg.norm(p2[8] - p2[5]) / (len3d + 1e-9))
    status = "pointing" if ratio >= cfg.min_inplane_ratio else "unclear"
    return PointingResult(status, origin=p2[8].copy(), direction=direction,
                          inplane_ratio=ratio, **base)


class PointingDetector:
    def __init__(self, cfg):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        _ensure_model(cfg.hand_model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=cfg.hand_model_path),
            running_mode=vision.RunningMode.VIDEO,   # uses tracking between frames
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self.cfg = cfg
        self._last_ts = -1

    def _timestamp_ms(self) -> int:
        # VIDEO mode requires strictly increasing timestamps.
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def detect(self, frame_bgr: np.ndarray) -> PointingResult:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms())
        if not result.hand_landmarks:
            return PointingResult("no_hand")

        hands = []
        for hand in result.hand_landmarks:
            # Normalised -> pixels. MediaPipe's z is on roughly the same scale as x.
            p3 = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in hand])
            hands.append(classify_hand(p3, self.cfg))
        # Prefer a valid pointing hand; among equals, the longer visible finger.
        return max(hands, key=lambda r: (_RANK[r.status], r.finger_len_px))


def _ensure_model(path: str) -> None:
    p = Path(path)
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand landmarker model to {p} ...")
    urllib.request.urlretrieve(MODEL_URL, p)
