from __future__ import annotations
import math

def softmax(logits: list) -> list:
    m = max(logits)
    e = [math.exp(v - m) for v in logits]
    total = sum(e)
    return [v / total for v in e]

def log_softmax(logits: list) -> list:
    m = max(logits)
    log_total = m + math.log(sum((math.exp(v - m) for v in logits)))
    return [v - log_total for v in logits]

def policy_loss(logits, targets):
    B = len(logits)
    loss = 0.0
    d = []
    for z, t in zip(logits, targets):
        logp = log_softmax(z)
        loss -= sum((ti * lp for ti, lp in zip(t, logp)))
        st = sum(t)
        d.append([(math.exp(lp) * st - ti) / B for lp, ti in zip(logp, t)])
    return (loss / B, d)

def value_loss(values, outcomes):
    B = len(values)
    loss = sum(((v - z) ** 2 for v, z in zip(values, outcomes))) / B
    return (loss, [2.0 * (v - z) / B for v, z in zip(values, outcomes)])
