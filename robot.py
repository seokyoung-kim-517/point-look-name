"""Reachy Mini head control.

Runs in a background thread with a size-1 "latest command wins" queue, so a
blocking goto_target never stalls the camera loop, and a stale target is
dropped rather than executed late.
"""
from __future__ import annotations

import queue
import threading

import numpy as np


class HeadController:
    def __init__(self, cfg, enabled: bool = True):
        self.cfg = cfg
        self.enabled = enabled
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.error: Exception | None = None

    # --- API used by main.py ------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def look(self, yaw_deg: float, pitch_deg: float) -> None:
        c = self.cfg
        yaw = float(np.clip(c.yaw_sign * yaw_deg, -c.yaw_limit_deg, c.yaw_limit_deg))
        pitch = float(np.clip(c.pitch_sign * pitch_deg, -c.pitch_limit_deg, c.pitch_limit_deg))
        self._submit(("look", yaw, pitch))

    def neutral(self) -> None:
        self._submit(("look", 0.0, 0.0))

    def confused(self) -> None:
        self._submit(("confused",))

    # --- internals ----------------------------------------------------------
    def _submit(self, cmd: tuple) -> None:
        try:
            self._queue.get_nowait()       # drop any pending, now-stale command
        except queue.Empty:
            pass
        self._queue.put_nowait(cmd)

    def _next_command(self):
        try:
            return self._queue.get(timeout=0.1)
        except queue.Empty:
            return None

    def _run(self) -> None:
        if not self.enabled:
            while not self._stop.is_set():
                cmd = self._next_command()
                if cmd:
                    print(f"[robot disabled] {cmd}")
            return
        try:
            from reachy_mini import ReachyMini
            from reachy_mini.utils import create_head_pose

            # no_media: we read the laptop webcam with OpenCV ourselves.
            with ReachyMini(media_backend="no_media") as mini:
                mini.goto_target(head=create_head_pose(), antennas=[0.0, 0.0], duration=1.0)
                while not self._stop.is_set():
                    cmd = self._next_command()
                    if cmd:
                        self._execute(mini, create_head_pose, cmd)
                mini.goto_target(head=create_head_pose(), antennas=[0.0, 0.0], duration=1.0)
        except Exception as exc:   # surface connection problems instead of dying silently
            self.error = exc
            print(f"[robot] {exc!r}\n[robot] Is the simulator running?  reachy-mini-daemon --sim")

    def _execute(self, mini, create_head_pose, cmd: tuple) -> None:
        d = self.cfg.head_move_duration
        if cmd[0] == "look":
            _, yaw, pitch = cmd
            mini.goto_target(head=create_head_pose(yaw=yaw, pitch=pitch, degrees=True),
                             antennas=[0.0, 0.0], duration=d)
        elif cmd[0] == "confused":
            # Head tilt + asymmetric antennas: a legible "I'm not sure" cue.
            mini.goto_target(head=create_head_pose(roll=15, degrees=True),
                             antennas=[0.6, -0.6], duration=d)
