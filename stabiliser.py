"""Temporal stability: majority vote over the last N per-frame decisions.

Each frame contributes a token: an object label, UNSURE (ambiguous/unclear
pointing), or None (no pointing / nothing pointed at). The committed decision
only changes when one token holds >= `min_votes` of the last `window` frames.
This suppresses single-frame flicker in both the hand landmarks and YOLO boxes,
at the cost of ~window/fps seconds of latency.
"""
from __future__ import annotations

from collections import Counter, deque

UNSURE = "?unsure"


class TargetStabiliser:
    def __init__(self, window: int, min_votes: int):
        assert 0 < min_votes <= window
        self.history: deque = deque(maxlen=window)
        self.min_votes = min_votes
        self.committed: str | None = None

    def update(self, token: str | None) -> tuple[str | None, bool]:
        """Add this frame's token. Returns (committed decision, changed?)."""
        self.history.append(token)
        winner, votes = Counter(self.history).most_common(1)[0]
        if votes >= self.min_votes and winner != self.committed:
            self.committed = winner
            return winner, True
        return self.committed, False
