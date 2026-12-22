"""Annotated camera preview: hand skeleton, pointing ray with tolerance wedge,
object boxes coloured by role, per-object angular cost, and system status."""
from __future__ import annotations

import cv2
import numpy as np

from geometry import rotate
from stabiliser import UNSURE

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

GREEN, ORANGE, GREY, RED, WHITE, CYAN = (0, 200, 0), (0, 165, 255), (160, 160, 160), (0, 0, 255), (255, 255, 255), (255, 255, 0)

STATUS_TEXT = {
    "no_hand": "No hand",
    "not_pointing": "Hand seen - not pointing",
    "unclear": "Pointing towards camera - direction unclear",
    "no_target": "Pointing - no object on the ray",
    "ambiguous": "Ambiguous - two objects equally likely",
    "target": "Pointing at object",
}


def _pt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _label(img, text, org, color, scale=0.6, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw(frame, pointing, detections, sel, committed, cfg) -> np.ndarray:
    img = frame.copy()
    cost = {id(c.det): c.cost_deg for c in sel.candidates}
    target = sel.target.det if sel.target else None
    contenders = {id(c.det) for c in sel.candidates[:2]} if sel.status == "ambiguous" else set()

    # Objects
    for det in detections:
        color = GREEN if det is target else ORANGE if id(det) in contenders else GREY
        x1, y1, x2, y2 = det.box
        cv2.rectangle(img, _pt((x1, y1)), _pt((x2, y2)), color, 3 if det is target else 2)
        text = f"{det.label} {det.conf:.2f}"
        if id(det) in cost:
            text += f" | {cost[id(det)]:.1f} deg"
        _label(img, text, _pt((x1, max(20, y1 - 8))), color)

    # Hand + ray
    if pointing.landmarks_px is not None:
        lm = pointing.landmarks_px
        for a, b in HAND_EDGES:
            cv2.line(img, _pt(lm[a]), _pt(lm[b]), CYAN, 2)
        for p in lm:
            cv2.circle(img, _pt(p), 3, WHITE, -1)
    if pointing.direction is not None:
        o, d = pointing.origin, pointing.direction
        ray_color = WHITE if pointing.status == "pointing" else RED
        cv2.line(img, _pt(o), _pt(o + 3000 * d), ray_color, 2)
        for s in (-1, 1):   # acceptance wedge = max_angle_deg either side
            cv2.line(img, _pt(o), _pt(o + 3000 * rotate(d, s * cfg.max_angle_deg)), ray_color, 1)

    # Status
    _label(img, STATUS_TEXT.get(sel.status, sel.status), (15, 35), WHITE, 0.8)
    if committed == UNSURE:
        _label(img, "Which one do you mean?", (15, img.shape[0] - 25), ORANGE, 1.2, 3)
    elif committed:
        _label(img, f"Looking at: {committed}", (15, img.shape[0] - 25), GREEN, 1.2, 3)
    return img
