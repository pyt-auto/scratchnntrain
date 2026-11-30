from __future__ import annotations
import math
from .tensor import nmap, rows

class Optimizer:

    def __init__(self, params, lr: float):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

class SGD(Optimizer):

    def __init__(self, params, lr: float, weight_decay: float=0.0):
        super().__init__(params, lr)
        self.weight_decay = weight_decay

    def step(self) -> None:
        for p in self.params:
            for w, g in zip(rows(p.data), rows(p.grad)):
                w[:] = [wi - self.lr * (gi + self.weight_decay * wi) for wi, gi in zip(w, g)]

class Adam(Optimizer):

    def __init__(self, params, lr: float=0.001, betas=(0.9, 0.999), eps: float=1e-08, weight_decay: float=0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [nmap(lambda _: 0.0, p.data) for p in self.params]
        self.v = [nmap(lambda _: 0.0, p.data) for p in self.params]

    def step(self) -> None:
        self.t += 1
        b1, b2, wd = (self.b1, self.b2, self.weight_decay)
        c1 = 1 - b1 ** self.t
        c2 = 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            for w, g, mr, vr in zip(rows(p.data), rows(p.grad), rows(m), rows(v)):
                for i in range(len(w)):
                    gi = g[i] + wd * w[i]
                    mr[i] = b1 * mr[i] + (1 - b1) * gi
                    vr[i] = b2 * vr[i] + (1 - b2) * gi * gi
                    w[i] -= self.lr * (mr[i] / c1) / (math.sqrt(vr[i] / c2) + self.eps)

    def state(self) -> dict:
        return {'t': self.t, 'm': self.m, 'v': self.v}

    def load_state(self, s: dict) -> None:
        self.t, self.m, self.v = (s['t'], s['m'], s['v'])
