from __future__ import annotations
import math
import random
from .tensor import add, gauss, he_std, nmap, zeros

class Param:

    def __init__(self, data):
        self.data = data
        self.grad = nmap(lambda v: 0.0, data)

    def zero_grad(self) -> None:
        self.grad = nmap(lambda v: 0.0, self.data)

class Layer:
    training = True

    def params(self) -> list:
        return []

    def train(self, mode: bool=True) -> 'Layer':
        self.training = mode
        return self

    def eval(self) -> 'Layer':
        return self.train(False)

class Conv2d(Layer):

    def __init__(self, cin: int, cout: int, k: int, bias: bool=True, rng=None):
        if k not in (1, 3):
            raise ValueError('only 1x1 and 3x3 kernels')
        rng = rng or random.Random(0)
        self.cin, self.cout, self.k, self.pad = (cin, cout, k, k // 2)
        self.w = Param(gauss(rng, he_std(cin * k * k), cout, cin, k, k))
        self.b = Param(zeros(cout)) if bias else None

    def params(self):
        return [self.w] + ([self.b] if self.b else [])

    def _pad(self, plane):
        p = self.pad
        if p == 0:
            return plane
        width = len(plane[0]) + 2 * p
        return [[0.0] * width] * p + [[0.0] * p + row + [0.0] * p for row in plane] + [[0.0] * width] * p

    def forward(self, x):
        H, W = (len(x[0][0]), len(x[0][0][0]))
        xp = [[self._pad(plane) for plane in sample] for sample in x]
        self.cache = xp
        out = []
        for sample in xp:
            maps = []
            for o in range(self.cout):
                b0 = self.b.data[o] if self.b else 0.0
                acc = [[b0] * W for _ in range(H)]
                for i in range(self.cin):
                    plane = sample[i]
                    for ky in range(self.k):
                        for kx in range(self.k):
                            wv = self.w.data[o][i][ky][kx]
                            for y in range(H):
                                src = plane[y + ky][kx:kx + W]
                                acc[y] = [a + wv * s for a, s in zip(acc[y], src)]
                maps.append(acc)
            out.append(maps)
        return out

    def backward(self, dy):
        xp = self.cache
        H, W = (len(dy[0][0]), len(dy[0][0][0]))
        k, p = (self.k, self.pad)
        dxp = [[[[0.0] * (W + 2 * p) for _ in range(H + 2 * p)] for _ in range(self.cin)] for _ in xp]
        dw, db = (self.w.grad, self.b.grad if self.b else None)
        for b, sample in enumerate(xp):
            for o in range(self.cout):
                g = dy[b][o]
                if db is not None:
                    db[o] += sum((sum(row) for row in g))
                for i in range(self.cin):
                    plane, dplane = (sample[i], dxp[b][i])
                    for ky in range(k):
                        for kx in range(k):
                            wv = self.w.data[o][i][ky][kx]
                            total = 0.0
                            for y in range(H):
                                grow = g[y]
                                total += sum((a * s for a, s in zip(grow, plane[y + ky][kx:kx + W])))
                                drow = dplane[y + ky]
                                drow[kx:kx + W] = [d + wv * a for d, a in zip(drow[kx:kx + W], grow)]
                            dw[o][i][ky][kx] += total
        if p == 0:
            return dxp
        return [[[row[p:-p] for row in plane[p:-p]] for plane in sample] for sample in dxp]

class BatchNorm2d(Layer):

    def __init__(self, ch: int, momentum: float=0.1, eps: float=1e-05):
        self.ch, self.momentum, self.eps = (ch, momentum, eps)
        self.gamma = Param([1.0] * ch)
        self.beta = Param([0.0] * ch)
        self.running_mean = [0.0] * ch
        self.running_var = [1.0] * ch

    def params(self):
        return [self.gamma, self.beta]

    def forward(self, x):
        B, C = (len(x), self.ch)
        N = B * len(x[0][0]) * len(x[0][0][0])
        means, invs = ([], [])
        for c in range(C):
            if self.training:
                vals = [v for b in range(B) for row in x[b][c] for v in row]
                mean = sum(vals) / N
                var = sum(((v - mean) ** 2 for v in vals)) / N
                m = self.momentum
                self.running_mean[c] = (1 - m) * self.running_mean[c] + m * mean
                unbiased = var * N / (N - 1) if N > 1 else var
                self.running_var[c] = (1 - m) * self.running_var[c] + m * unbiased
            else:
                mean, var = (self.running_mean[c], self.running_var[c])
            means.append(mean)
            invs.append(1.0 / math.sqrt(var + self.eps))
        xhat = [[[[(v - means[c]) * invs[c] for v in row] for row in sample[c]] for c in range(C)] for sample in x]
        self.cache = (xhat, invs, N, self.training)
        g, bt = (self.gamma.data, self.beta.data)
        return [[[[g[c] * v + bt[c] for v in row] for row in s[c]] for c in range(C)] for s in xhat]

    def backward(self, dy):
        xhat, invs, N, training = self.cache
        B, C = (len(dy), self.ch)
        dx = []
        sum_dy, sum_dy_xhat = ([], [])
        for c in range(C):
            s1 = sum((v for b in range(B) for row in dy[b][c] for v in row))
            s2 = sum((d * h for b in range(B) for drow, hrow in zip(dy[b][c], xhat[b][c]) for d, h in zip(drow, hrow)))
            self.beta.grad[c] += s1
            self.gamma.grad[c] += s2
            sum_dy.append(s1)
            sum_dy_xhat.append(s2)
        for b in range(B):
            maps = []
            for c in range(C):
                k = self.gamma.data[c] * invs[c]
                if training:
                    s1, s2 = (sum_dy[c], sum_dy_xhat[c])
                    maps.append([[k * (d - s1 / N - h * s2 / N) for d, h in zip(drow, hrow)] for drow, hrow in zip(dy[b][c], xhat[b][c])])
                else:
                    maps.append([[k * d for d in drow] for drow in dy[b][c]])
            dx.append(maps)
        return dx

class ReLU(Layer):

    def forward(self, x):
        self.cache = x
        return nmap(lambda v: v if v > 0 else 0.0, x)

    def backward(self, dy):
        return nmap(lambda d, v: d if v > 0 else 0.0, dy, self.cache)

class Tanh(Layer):

    def forward(self, x):
        y = nmap(math.tanh, x)
        self.cache = y
        return y

    def backward(self, dy):
        return nmap(lambda d, y: d * (1.0 - y * y), dy, self.cache)

class Flatten(Layer):

    def forward(self, x):
        self.cache = (len(x[0]), len(x[0][0]), len(x[0][0][0]))
        return [[v for plane in s for row in plane for v in row] for s in x]

    def backward(self, dy):
        C, H, W = self.cache
        return [[[d[(c * H + y) * W:(c * H + y + 1) * W] for y in range(H)] for c in range(C)] for d in dy]

class Linear(Layer):

    def __init__(self, nin: int, nout: int, rng=None):
        rng = rng or random.Random(0)
        self.w = Param(gauss(rng, he_std(nin), nout, nin))
        self.b = Param(zeros(nout))

    def params(self):
        return [self.w, self.b]

    def forward(self, x):
        self.cache = x
        return [[sum((wi * xi for wi, xi in zip(wrow, v))) + b0 for wrow, b0 in zip(self.w.data, self.b.data)] for v in x]

    def backward(self, dy):
        x = self.cache
        for v, d in zip(x, dy):
            for o, do in enumerate(d):
                self.b.grad[o] += do
                grow = self.w.grad[o]
                grow[:] = [g + do * xi for g, xi in zip(grow, v)]
        nin = len(x[0])
        return [[sum((self.w.data[o][i] * d[o] for o in range(len(d)))) for i in range(nin)] for d in dy]

class Sequential(Layer):

    def __init__(self, *layers):
        self.layers = list(layers)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def train(self, mode: bool=True):
        self.training = mode
        for layer in self.layers:
            layer.train(mode)
        return self

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dy):
        for layer in reversed(self.layers):
            dy = layer.backward(dy)
        return dy

class ResBlock(Sequential):

    def __init__(self, ch: int, rng=None):
        rng = rng or random.Random(0)
        super().__init__(Conv2d(ch, ch, 3, bias=False, rng=rng), BatchNorm2d(ch), ReLU(), Conv2d(ch, ch, 3, bias=False, rng=rng), BatchNorm2d(ch))
        self.out_relu = ReLU()

    def forward(self, x):
        return self.out_relu.forward(add(x, super().forward(x)))

    def backward(self, dy):
        d = self.out_relu.backward(dy)
        return add(d, super().backward(d))
