from __future__ import annotations
import json
import os
import random
from nn.layers import BatchNorm2d, Conv2d, Flatten, Linear, ReLU, ResBlock, Sequential, Tanh
from nn.losses import policy_loss, softmax, value_loss
from nn.tensor import add

class PolicyValueNet:

    def __init__(self, size: int, in_planes: int, channels: int=8, blocks: int=2, hidden: int=16, seed: int=0):
        self.config = dict(size=size, in_planes=in_planes, channels=channels, blocks=blocks, hidden=hidden, seed=seed)
        rng = random.Random(seed)
        n2 = size * size
        self.trunk = Sequential(Conv2d(in_planes, channels, 3, bias=False, rng=rng), BatchNorm2d(channels), ReLU(), *[ResBlock(channels, rng=rng) for _ in range(blocks)])
        self.policy_head = Sequential(Conv2d(channels, 2, 1, bias=False, rng=rng), BatchNorm2d(2), ReLU(), Flatten(), Linear(2 * n2, n2 + 1, rng=rng))
        self.value_head = Sequential(Conv2d(channels, 1, 1, bias=False, rng=rng), BatchNorm2d(1), ReLU(), Flatten(), Linear(n2, hidden, rng=rng), ReLU(), Linear(hidden, 1, rng=rng), Tanh())
        self.parts = [self.trunk, self.policy_head, self.value_head]

    def forward(self, x):
        h = self.trunk.forward(x)
        logits = self.policy_head.forward(h)
        values = [v[0] for v in self.value_head.forward(h)]
        return (logits, values)

    def backward(self, dlogits, dvalues) -> None:
        dh_policy = self.policy_head.backward(dlogits)
        dh_value = self.value_head.backward([[d] for d in dvalues])
        self.trunk.backward(add(dh_policy, dh_value))

    def params(self) -> list:
        return [p for part in self.parts for p in part.params()]

    def train(self, mode: bool=True) -> 'PolicyValueNet':
        for part in self.parts:
            part.train(mode)
        return self

    def eval(self) -> 'PolicyValueNet':
        return self.train(False)

    def predict(self, planes_batch) -> list:
        self.eval()
        logits, values = self.forward(planes_batch)
        return [(softmax(z), v) for z, v in zip(logits, values)]

    def _batchnorms(self) -> list:
        found = []

        def walk(layer):
            if isinstance(layer, BatchNorm2d):
                found.append(layer)
            for sub in getattr(layer, 'layers', []):
                walk(sub)
        for part in self.parts:
            walk(part)
        return found

    def state(self) -> dict:
        return {'config': self.config, 'params': [p.data for p in self.params()], 'batchnorm': [[bn.running_mean, bn.running_var] for bn in self._batchnorms()]}

    def load_state(self, s: dict) -> None:
        for p, data in zip(self.params(), s['params']):
            p.data = data
            p.zero_grad()
        for bn, (rm, rv) in zip(self._batchnorms(), s['batchnorm']):
            bn.running_mean, bn.running_var = (rm, rv)

    @classmethod
    def from_state(cls, s: dict) -> 'PolicyValueNet':
        net = cls(**s['config'])
        net.load_state(s)
        return net.eval()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.state(), f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> 'PolicyValueNet':
        with open(path) as f:
            return cls.from_state(json.load(f))

def train_step(net: PolicyValueNet, opt, x, pis, zs) -> dict:
    net.train()
    opt.zero_grad()
    logits, values = net.forward(x)
    lp, dlogits = policy_loss(logits, pis)
    lv, dvalues = value_loss(values, zs)
    net.backward(dlogits, dvalues)
    opt.step()
    return {'loss': lp + lv, 'policy': lp, 'value': lv}
