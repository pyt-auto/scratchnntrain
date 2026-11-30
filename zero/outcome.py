from __future__ import annotations
from rules.board import BLACK

def outcome_value(pos, color: int, score_weight: float) -> float:
    margin = pos.score() * (1 if color == BLACK else -1)
    win = 1.0 if margin > 0 else -1.0
    points = pos.n * pos.n
    return (1 - score_weight) * win + score_weight * max(-1.0, min(1.0, margin / points))
