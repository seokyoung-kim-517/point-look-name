"""Object detection with a COCO-pretrained YOLO model (Ultralytics)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    label: str
    conf: float
    box: np.ndarray   # x1, y1, x2, y2 in px


class ObjectDetector:
    def __init__(self, cfg):
        from ultralytics import YOLO   # imported lazily so tests don't need torch
        self.model = YOLO(cfg.yolo_weights)
        self.cfg = cfg

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        result = self.model.predict(frame_bgr, conf=self.cfg.det_conf, verbose=False)[0]
        boxes = result.boxes
        out = []
        for xyxy, conf, cls in zip(boxes.xyxy.cpu().numpy(),
                                   boxes.conf.cpu().numpy(),
                                   boxes.cls.cpu().numpy().astype(int)):
            label = result.names[cls]
            if label in self.cfg.ignore_labels:
                continue
            area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
            if area > self.cfg.max_box_area_frac * w * h:
                continue
            out.append(Detection(label, float(conf), xyxy))
        return out
