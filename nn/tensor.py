from __future__ import annotations
import math

def zeros(*dims) -> list:
    if len(dims) == 1:
        return [0.0] * dims[0]
    return [zeros(*dims[1:]) for _ in range(dims[0])]

def shape(t) -> tuple:
    dims = []
    while isinstance(t, list):
        dims.append(len(t))
        t = t[0] if t else None
    return tuple(dims)

def zeros_like(t) -> list:
    return zeros(*shape(t))

def rows(t):
    if t and isinstance(t[0], list):
        for sub in t:
            yield from rows(sub)
    else:
        yield t

def nmap(f, *ts):
    if isinstance(ts[0], list):
        return [nmap(f, *parts) for parts in zip(*ts)]
    return f(*ts)

def add(a, b):
    return nmap(lambda u, v: u + v, a, b)

def gauss(rng, std, *dims) -> list:
    t = zeros(*dims)
    for row in rows(t):
        row[:] = [rng.gauss(0.0, std) for _ in row]
    return t

def he_std(fan_in: int) -> float:
    return math.sqrt(2.0 / fan_in)
