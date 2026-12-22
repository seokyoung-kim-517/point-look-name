"""All tunable parameters in one place, so every threshold in the report maps to a line here."""
from dataclasses import dataclass


@dataclass
class Config:
    # --- Camera -------------------------------------------------------------
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    # Horizontal field of view of the webcam. Only used to convert a pixel
    # position into a head angle (pinhole model). ~60-70 deg for most laptops.
    hfov_deg: float = 65.0

    # --- Models -------------------------------------------------------------
    hand_model_path: str = "models/hand_landmarker.task"
    yolo_weights: str = "yolo11n.pt"          # COCO-trained, downloaded on first run
    det_conf: float = 0.55                    # YOLO confidence threshold
    # Classes that are never valid pointing targets (the user themself, furniture
    # the hand is usually resting over).
    ignore_labels: tuple = ("person", "dining table", "bed", "couch")
    max_box_area_frac: float = 0.40           # ignore boxes covering >40% of the frame

    # --- Pointing gesture (see geometry.straightness) -----------------------
    index_straight_min: float = 0.90          # index finger must be this straight
    other_curled_max: float = 0.80            # a finger below this counts as curled
    min_curled_fingers: int = 2               # of middle / ring / pinky
    # 2D length / 3D length of the index finger. Low = finger points at the
    # camera, so its 2D projection (our ray) is unreliable -> "unclear".
    min_inplane_ratio: float = 0.55

    # --- Target selection (see selection.select_target) ---------------------
    max_angle_deg: float = 10.0               # best object must be within this
    min_margin_deg: float = 5.0               # ...and beat the runner-up by this

    # --- Temporal stability (see stabiliser.TargetStabiliser) ---------------
    vote_window: int = 10                     # last N frames
    vote_min: int = 7                         # agreeing frames needed to commit
    idle_frames_to_neutral: int = 45          # head recentres after this many idle frames

    # --- Head mapping (see geometry.pixel_to_head_angles) -------------------
    yaw_limit_deg: float = 35.0
    pitch_limit_deg: float = 20.0
    yaw_sign: float = 1.0                     # flip if the head turns the wrong way
    pitch_sign: float = 1.0                   # verify with test_head.py
    head_move_duration: float = 0.6           # seconds
