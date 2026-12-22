"""Point, Look, and Name - Reachy Mini (MuJoCo simulation).

Pipeline per frame:
  webcam -> hand landmarks -> pointing ray ----\
         -> YOLO object boxes ------------------> rule-based selection
  -> majority-vote stabiliser -> (on change) turn head + display + speak

Run the simulator first:  mjpython -m reachy_mini.daemon.app.main --sim
Then:                     python main.py
"""
from __future__ import annotations

import argparse

import cv2

from config import Config
from detection import ObjectDetector
from geometry import pixel_to_head_angles
from overlay import draw
from pointing import PointingDetector
from robot import HeadController
from selection import select_target
from speech import Speaker
from stabiliser import UNSURE, TargetStabiliser


def frame_token(sel) -> str | None:
    """Reduce a per-frame Selection to the token the stabiliser votes on."""
    if sel.status == "target":
        return sel.target.det.label
    if sel.status in ("ambiguous", "unclear"):
        return UNSURE
    return None


def announce(label: str) -> str:
    article = "an" if label[0] in "aeiou" else "a"
    return f"That is {article} {label}"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    p.add_argument("--hfov", type=float, default=None, help="webcam horizontal FOV in degrees")
    p.add_argument("--no-robot", action="store_true", help="run vision only, print head commands")
    p.add_argument("--no-speech", action="store_true", help="disable text-to-speech")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(camera_index=args.camera)
    if args.hfov:
        cfg.hfov_deg = args.hfov

    pointer = PointingDetector(cfg)
    objects = ObjectDetector(cfg)
    head = HeadController(cfg, enabled=not args.no_robot)
    speaker = Speaker(enabled=not args.no_speech)
    stabiliser = TargetStabiliser(cfg.vote_window, cfg.vote_min)
    head.start()

    cap = cv2.VideoCapture(cfg.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {cfg.camera_index}")

    last_box: dict[str, object] = {}   # label -> box from the latest frame it was selected
    idle = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]

            pointing = pointer.detect(frame)
            detections = objects.detect(frame)
            sel = select_target(pointing, detections, cfg)

            token = frame_token(sel)
            if sel.status == "target":
                last_box[token] = sel.target.det.box
            committed, changed = stabiliser.update(token)

            if changed and committed == UNSURE:
                head.confused()
                speaker.say("Which one do you mean?")
            elif changed and committed is not None:
                x1, y1, x2, y2 = last_box[committed]
                yaw, pitch = pixel_to_head_angles((x1 + x2) / 2, (y1 + y2) / 2, w, h, cfg.hfov_deg)
                head.look(yaw, pitch)
                speaker.say(announce(committed))

            # Re-centre the head after a period with nothing committed.
            idle = idle + 1 if committed is None else 0
            if idle == cfg.idle_frames_to_neutral:
                head.neutral()

            cv2.imshow("Point, Look, and Name  (q to quit)", draw(frame, pointing, detections, sel, committed, cfg))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        head.stop()


if __name__ == "__main__":
    main()
