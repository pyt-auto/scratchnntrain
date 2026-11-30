from __future__ import annotations
from nn.tensor import zeros
from rules.board import EMPTY
NUM_PLANES = 6

def encode(pos) -> list:
    n = pos.n
    me = pos.to_play
    planes = zeros(NUM_PLANES, n, n)
    planes[5] = [[1.0] * n for _ in range(n)]
    mask = pos.legal_mask()
    for p in range(n * n):
        y, x = divmod(p, n)
        c = pos.board[p]
        if c == me:
            planes[0][y][x] = 1.0
        elif c != EMPTY:
            planes[1][y][x] = 1.0
        elif not mask[p]:
            planes[2][y][x] = 1.0
    _, groups = pos.groups()
    for color, stones, libs in groups:
        if len(libs) == 1:
            plane = planes[3] if color == me else planes[4]
            for s in stones:
                y, x = divmod(s, n)
                plane[y][x] = 1.0
    return planes

def sym_xy(x: int, y: int, n: int, k: int):
    for _ in range(k % 4):
        x, y = (y, n - 1 - x)
    if k >= 4:
        x = n - 1 - x
    return (x, y)

def sym_point(p: int, n: int, k: int) -> int:
    x, y = sym_xy(p % n, p // n, n, k)
    return y * n + x

def sym_planes(planes: list, k: int) -> list:
    n = len(planes[0])
    out = zeros(len(planes), n, n)
    for c, plane in enumerate(planes):
        for y in range(n):
            for x in range(n):
                x2, y2 = sym_xy(x, y, n, k)
                out[c][y2][x2] = plane[y][x]
    return out

def sym_policy(pi: list, k: int, n: int) -> list:
    out = [0.0] * len(pi)
    for p in range(n * n):
        out[sym_point(p, n, k)] = pi[p]
    out[n * n] = pi[n * n]
    return out
