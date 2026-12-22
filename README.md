# Point, Look, and Name — Reachy Mini

Point at an object in the webcam view; Reachy Mini (MuJoCo simulation) turns its head
towards it, shows its name on the preview, and says it aloud. If the pointing is
ambiguous or unclear, it tilts its head and asks "Which one do you mean?" instead of guessing.
I am using a MacBook, so all the codes given are for the MacBook terminal, not Windows or Linux.

## Setup

Python 3.10–3.12 (MediaPipe does not support every newer version).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On first run the MediaPipe hand model (`models/hand_landmarker.task`) and YOLO weights
(`yolo11n.pt`) are downloaded automatically.

## Run

Terminal 1 — start the simulator (a MuJoCo window with Reachy appears):

```bash
mjpython -m reachy_mini.daemon.app.main --sim
```

Terminal 2 — (once) check head direction conventions, then run the app:

```bash
python test_head.py        # if a move goes the wrong way, flip yaw_sign / pitch_sign in config.py
python main.py             # q to quit
```

Options: `--camera N` (webcam index), `--hfov DEG` (webcam field of view, default 65),
`--no-robot` (vision only, head commands printed), `--no-speech`.

Tests for the deterministic logic (no camera/robot needed): `python -m pytest tests/`

## How it works

| Stage | File | Method |
|---|---|---|
| Pointing gesture | `pointing.py` | MediaPipe Hand Landmarker (VIDEO mode). Pointing = index finger straight (3D straightness ≥ 0.90) and ≥ 2 of the other fingers curled (< 0.80). |
| Pointing ray | `pointing.py`, `geometry.py` | Origin at index fingertip; direction = least-squares line through the 4 index landmarks. If the finger's 2D/3D length ratio < 0.55 it points too much towards the camera → "unclear". |
| Object detection | `detection.py` | YOLO11n (COCO, 80 classes), conf ≥ 0.55; `person` and large furniture ignored. |
| Target selection | `selection.py` | Per object: angle between ray and box centre minus box's angular radius (floored at 0). Accept best if ≤ 10° **and** ≥ 5° better than the runner-up, else "ambiguous". |
| Stability | `stabiliser.py` | Commit a decision only when it wins ≥ 7 of the last 10 frames. |
| Head + naming | `robot.py`, `speech.py` | Box centre → yaw/pitch via a pinhole model (Reachy assumed co-located with the webcam), clamped to ±35° / ±20°. Commands sent from a background thread. Name shown on preview and spoken. |

All thresholds are in `config.py`.

## Preview legend

Green box = selected · Orange boxes = the two tied candidates (ambiguous) · Grey = other objects.
White ray + thin wedge = pointing direction and ±10° acceptance; red ray = unclear pointing.
Each box shows its angular cost in degrees.

## Known limitations

- The ray is 2D: objects at different depths along the same line of sight cannot be
  separated and are reported as ambiguous (by design).
- Voting is by class label, so two objects of the same class are treated as one.
- Detection is limited to the 80 COCO classes.
