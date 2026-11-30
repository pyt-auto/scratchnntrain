from __future__ import annotations
from .board import Position

def action_size(n: int) -> int:
    return n * n + 1

def pass_action(n: int) -> int:
    return n * n

def action_to_point(a: int, n: int) -> int:
    return Position.PASS if a == n * n else a

def point_to_action(p: int, n: int) -> int:
    return n * n if p == Position.PASS else p

def default_ply_cap(n: int) -> int:
    return 3 * n * n

def terminal_value(pos: Position, ply_cap: int):
    if not pos.is_over and pos.move_count < ply_cap:
        return None
    return 1.0 if pos.winner() == pos.to_play else -1.0
