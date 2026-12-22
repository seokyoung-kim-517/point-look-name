"""Rule-based (deterministic) target selection.

For every detected object compute its angular cost w.r.t. the pointing ray
(geometry.angular_cost_deg). Then:
  1. no object within `max_angle_deg`            -> "no_target"
  2. runner-up within `min_margin_deg` of best   -> "ambiguous" (refuse to guess)
  3. otherwise                                   -> "target" = lowest cost
Same input always gives the same output; no learned components.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from geometry import angular_cost_deg


@dataclass
class Candidate:
    det: object                 # detection.Detection
    cost_deg: float
    centre_angle_deg: float


@dataclass
class Selection:
    # "no_hand" | "not_pointing" | "unclear" | "no_target" | "ambiguous" | "target"
    status: str
    target: Candidate | None = None
    candidates: list[Candidate] = field(default_factory=list)


def select_target(pointing, detections, cfg) -> Selection:
    if pointing.status != "pointing":
        return Selection(pointing.status)

    candidates = []
    for det in detections:
        r = angular_cost_deg(pointing.origin, pointing.direction, det.box)
        if r is not None:                        # None = behind the fingertip
            candidates.append(Candidate(det, *r))
    # Tie-break on angle to centre so ordering is fully deterministic.
    candidates.sort(key=lambda c: (c.cost_deg, c.centre_angle_deg))

    if not candidates or candidates[0].cost_deg > cfg.max_angle_deg:
        return Selection("no_target", None, candidates)
    if len(candidates) > 1 and candidates[1].cost_deg - candidates[0].cost_deg < cfg.min_margin_deg:
        return Selection("ambiguous", None, candidates)
    return Selection("target", candidates[0], candidates)
