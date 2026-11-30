from __future__ import annotations
import math
import random
from rules.actions import action_to_point, terminal_value
from .outcome import outcome_value

class Node:

    def __init__(self, pos, ply_cap: int, score_weight: float=0.0):
        self.pos = pos
        self.terminal = None
        if terminal_value(pos, ply_cap) is not None:
            self.terminal = outcome_value(pos, pos.to_play, score_weight)
        self.actions = None
        self.prior = None
        self.N = None
        self.W = None
        self.children = None
        self.value = 0.0
        self.visits = 0

class MCTS:

    def __init__(self, evaluate, *, ply_cap: int, c_puct: float=1.25, fpu_reduction: float=0.25, dirichlet_alpha: float=0.5, dirichlet_eps: float=0.25, score_weight: float=0.0, rng: random.Random | None=None):
        self.evaluate = evaluate
        self.ply_cap = ply_cap
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.score_weight = score_weight
        self.rng = rng or random.Random()

    def search(self, pos, sims: int, add_noise: bool=False) -> list:
        root = Node(pos, self.ply_cap, self.score_weight)
        counts = [0] * (pos.n * pos.n + 1)
        if root.terminal is not None:
            return counts
        self._expand(root)
        if add_noise:
            self._add_noise(root)
        for _ in range(sims):
            node, path = (root, [])
            while node.terminal is None and node.actions is not None:
                i = self._select(node)
                path.append((node, i))
                if node.children[i] is None:
                    a = node.actions[i]
                    node.children[i] = Node(node.pos.play(action_to_point(a, pos.n)), self.ply_cap, self.score_weight)
                node = node.children[i]
            if node.terminal is not None:
                v = node.terminal
            else:
                v = self._expand(node)
            for parent, i in reversed(path):
                v = -v
                parent.N[i] += 1
                parent.W[i] += v
                parent.visits += 1
        for a, n in zip(root.actions, root.N):
            counts[a] = n
        return counts

    def _expand(self, node: Node) -> float:
        priors, value = self.evaluate(node.pos)
        mask = node.pos.legal_mask()
        node.actions = [a for a, ok in enumerate(mask) if ok]
        ps = [max(float(priors[a]), 0.0) for a in node.actions]
        total = sum(ps)
        node.prior = [p / total for p in ps] if total > 0 else [1.0 / len(ps)] * len(ps)
        k = len(node.actions)
        node.N, node.W, node.children = ([0] * k, [0.0] * k, [None] * k)
        node.value = float(value)
        return node.value

    def _add_noise(self, node: Node) -> None:
        k = len(node.actions)
        if k < 2:
            return
        g = [self.rng.gammavariate(self.dirichlet_alpha, 1.0) for _ in range(k)]
        z = sum(g) or 1.0
        e = self.dirichlet_eps
        node.prior = [(1 - e) * p + e * x / z for p, x in zip(node.prior, g)]

    def _select(self, node: Node) -> int:
        c = self.c_puct * math.sqrt(max(1, node.visits))
        fpu = node.value - self.fpu_reduction
        best, best_i = (-1000000000.0, 0)
        for i in range(len(node.N)):
            n = node.N[i]
            q = node.W[i] / n if n else fpu
            score = q + c * node.prior[i] / (1 + n)
            if score > best:
                best, best_i = (score, i)
        return best_i

def pick_action(counts: list, temperature: float, rng: random.Random) -> int:
    if temperature == 0:
        best = max(counts)
        return rng.choice([a for a, c in enumerate(counts) if c == best])
    weights = [c ** (1.0 / temperature) for c in counts]
    return rng.choices(range(len(counts)), weights=weights)[0]
