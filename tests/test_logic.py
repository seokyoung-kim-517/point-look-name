"""Unit tests for the deterministic parts (no camera, robot, or models needed).

Run:  python -m pytest tests/
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config                                          # noqa: E402
from detection import Detection                                    # noqa: E402
from geometry import fit_direction, pixel_to_head_angles, straightness  # noqa: E402
from pointing import PointingResult, classify_hand                 # noqa: E402
from selection import select_target                                # noqa: E402
from stabiliser import UNSURE, TargetStabiliser                    # noqa: E402

CFG = Config()


def ray(origin, direction):
    d = np.asarray(direction, float)
    return PointingResult("pointing", origin=np.asarray(origin, float), direction=d / np.linalg.norm(d))


def box(label, x1, y1, x2, y2):
    return Detection(label, 0.9, np.array([x1, y1, x2, y2], float))


# --- geometry ---------------------------------------------------------------
def test_straightness():
    assert abs(straightness(np.array([[0, 0], [1, 0], [2, 0], [3, 0]], float)) - 1.0) < 1e-9
    curled = np.array([[0, 0], [0, -1], [1, -1.5], [1.2, -0.5]], float)
    assert straightness(curled) < CFG.other_curled_max


def test_fit_direction_points_towards_tip():
    d = fit_direction(np.array([[0, 0], [1, 0.05], [2, -0.05], [3, 0]], float))
    assert d[0] > 0.99


def test_head_angles():
    assert pixel_to_head_angles(640, 360, 1280, 720, 65) == (0.0, 0.0)
    yaw, _ = pixel_to_head_angles(100, 360, 1280, 720, 65)
    assert yaw > 0                      # image-left -> robot turns left
    _, pitch = pixel_to_head_angles(640, 700, 1280, 720, 65)
    assert pitch > 0                    # below centre -> positive pitch
    yaw_edge, _ = pixel_to_head_angles(0, 360, 1280, 720, 65)
    assert abs(yaw_edge - 32.5) < 1e-6  # image edge = half the FOV


# --- gesture ----------------------------------------------------------------
def synthetic_hand(index_dir_3d, curl_others=True):
    """Crude hand: wrist at origin, MCPs in a row, index along index_dir_3d."""
    p = np.zeros((21, 3))
    mcp_x = {5: 0, 9: 20, 13: 40, 17: 60}
    for mcp, x in mcp_x.items():
        p[mcp] = [x, -80, 0]
    d = np.asarray(index_dir_3d, float)
    d /= np.linalg.norm(d)
    for k, i in enumerate([6, 7, 8], start=1):
        p[i] = p[5] + d * 30 * k
    for mcp in (9, 13, 17):
        if curl_others:   # fold back towards the palm
            p[mcp + 1] = p[mcp] + [0, -25, 0]
            p[mcp + 2] = p[mcp] + [0, -25, 15]
            p[mcp + 3] = p[mcp] + [0, -5, 20]
        else:
            for k in range(1, 4):
                p[mcp + k] = p[mcp] + [0, -25 * k, 0]
    return p


def test_classify_pointing_in_plane():
    r = classify_hand(synthetic_hand([1, -1, 0]), CFG)
    assert r.status == "pointing"
    assert r.direction[0] > 0 and r.direction[1] < 0


def test_classify_open_hand_is_not_pointing():
    assert classify_hand(synthetic_hand([0, -1, 0], curl_others=False), CFG).status == "not_pointing"


def test_classify_pointing_at_camera_is_unclear():
    assert classify_hand(synthetic_hand([0.2, -0.2, -1]), CFG).status == "unclear"


# --- selection --------------------------------------------------------------
def test_selects_object_on_ray():
    dets = [box("cup", 800, 300, 900, 400), box("bottle", 200, 300, 280, 450)]
    sel = select_target(ray((500, 360), (1, 0)), dets, CFG)
    assert sel.status == "target" and sel.target.det.label == "cup"
    sel = select_target(ray((500, 360), (-1, 0)), dets, CFG)
    assert sel.status == "target" and sel.target.det.label == "bottle"


def test_object_behind_finger_ignored():
    sel = select_target(ray((500, 360), (1, 0)), [box("cup", 100, 300, 200, 400)], CFG)
    assert sel.status == "no_target"


def test_pointing_between_two_objects_is_ambiguous():
    dets = [box("cup", 900, 150, 980, 230), box("book", 900, 490, 980, 570)]
    sel = select_target(ray((500, 360), (1, 0)), dets, CFG)
    assert sel.status in ("ambiguous", "no_target")


def test_collinear_objects_are_ambiguous():
    dets = [box("cup", 700, 320, 780, 400), box("book", 1000, 300, 1100, 420)]
    assert select_target(ray((500, 360), (1, 0)), dets, CFG).status == "ambiguous"


def test_non_pointing_passes_status_through():
    assert select_target(PointingResult("unclear"), [], CFG).status == "unclear"


# --- stabiliser -------------------------------------------------------------
def test_stabiliser_needs_majority():
    s = TargetStabiliser(10, 7)
    for _ in range(6):
        assert s.update("cup") == (None, False)
    assert s.update("cup") == ("cup", True)
    assert s.update("cup") == ("cup", False)


def test_stabiliser_ignores_flicker():
    s = TargetStabiliser(10, 7)
    for t in ["cup", "book"] * 10:
        committed, _ = s.update(t)
    assert committed is None


def test_stabiliser_unsure_and_release():
    s = TargetStabiliser(10, 7)
    for _ in range(7):
        committed, _ = s.update(UNSURE)
    assert committed == UNSURE
    for _ in range(7):
        committed, _ = s.update(None)
    assert committed is None
