"""Pure geometry used by the gesture, selection and head-mapping steps.

No MediaPipe / YOLO / robot imports here, so everything is unit-testable.
All 2D quantities are in pixel coordinates (x right, y down).
"""
from __future__ import annotations

import math

import numpy as np


def straightness(points: np.ndarray) -> float:
    """End-to-end distance divided by summed segment length along a finger chain.

    1.0 = perfectly straight; a fully curled finger is roughly 0.3-0.6.
    Ratio of lengths, so it is invariant to hand size and distance from camera.
    """
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    if seg < 1e-9:
        return 0.0
    return float(np.linalg.norm(points[-1] - points[0]) / seg)


def fit_direction(points_2d: np.ndarray) -> np.ndarray:
    """Least-squares line through the points (first principal component),
    oriented from the first point towards the last. Returns a unit vector.

    Fitting all four index landmarks is less noisy than using two of them.
    """
    centred = points_2d - points_2d.mean(axis=0)
    _, _, vt = np.linalg.svd(centred)
    d = vt[0]
    if d @ (points_2d[-1] - points_2d[0]) < 0:
        d = -d
    return d / np.linalg.norm(d)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def angular_cost_deg(origin: np.ndarray, direction: np.ndarray, box) -> tuple[float, float] | None:
    """How far (in degrees) the pointing ray misses a bounding box.

    cost = angle between ray and box centre, minus the box's angular radius as
    seen from the fingertip (radius = half the box's shorter side, i.e. the
    inscribed circle; conservative for elongated objects). Floored at 0, so any
    ray passing through that circle scores 0.

    Returns (cost, angle_to_centre), or None if the box is behind the finger.
    If the fingertip is inside the box (touching the object) the cost is 0.
    """
    x1, y1, x2, y2 = box
    if x1 <= origin[0] <= x2 and y1 <= origin[1] <= y2:
        return 0.0, 0.0
    centre = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
    to_centre = centre - origin
    dist = float(np.linalg.norm(to_centre))
    theta = angle_between_deg(direction, to_centre)
    if theta >= 90.0:
        return None
    radius = 0.5 * min(x2 - x1, y2 - y1)
    half_width = math.degrees(math.atan2(radius, dist))
    return max(0.0, theta - half_width), theta


def pixel_to_head_angles(u: float, v: float, width: int, height: int, hfov_deg: float) -> tuple[float, float]:
    """Pinhole model: pixel (u, v) -> (yaw, pitch) in degrees.

    Assumes Reachy sits where the webcam is, facing the user, so it should look
    where the camera sees the object. Image-left is the camera's (= robot's)
    left -> positive yaw. Below image centre -> positive pitch. Square pixels,
    so the same focal length is used for both axes.
    """
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    yaw = math.degrees(math.atan((width / 2.0 - u) / f))
    pitch = math.degrees(math.atan((v - height / 2.0) / f))
    return yaw, pitch


def rotate(vec: np.ndarray, deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])
