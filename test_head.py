"""Check the simulator's head sign conventions before running main.py.

Watch the MuJoCo window and compare with the printed expectation. If the head
goes the opposite way, flip yaw_sign or pitch_sign in config.py.
"""
import time

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

MOVES = [
    ("yaw=+25   (expected: robot looks to ITS left / your right)", dict(yaw=25)),
    ("yaw=-25   (expected: robot looks to ITS right / your left)", dict(yaw=-25)),
    ("pitch=+15 (expected: robot looks DOWN)", dict(pitch=15)),
    ("pitch=-15 (expected: robot looks UP)", dict(pitch=-15)),
    ("neutral", dict()),
]

with ReachyMini(media_backend="no_media") as mini:
    for text, kw in MOVES:
        print(text)
        mini.goto_target(head=create_head_pose(degrees=True, **kw), duration=1.0)
        time.sleep(1.5)
