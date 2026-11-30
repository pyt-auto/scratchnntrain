from __future__ import annotations
import random
from rules.actions import action_to_point, default_ply_cap, terminal_value
from rules.board import BLACK, WHITE, Position
from .encode import encode
from .mcts import MCTS, pick_action
from .outcome import outcome_value
from .model import PolicyValueNet
from .players import cached_evaluator

def selfplay_game(net, cfg: dict, rng: random.Random):
    n = cfg['size']
    pos = Position(n, cfg['komi'])
    cap = default_ply_cap(n)
    temp_plies = cfg.get('temp_plies') or n * n // 3
    w = cfg.get('score_weight', 0.0)
    evaluate = cached_evaluator(net)
    records = []
    while terminal_value(pos, cap) is None:
        search = MCTS(evaluate, ply_cap=cap, score_weight=w, rng=rng)
        counts = search.search(pos, cfg['sims'], add_noise=True)
        total = sum(counts)
        records.append((encode(pos), [c / total for c in counts], pos.to_play))
        temperature = 1.0 if pos.move_count < temp_plies else 0.0
        pos = pos.play(action_to_point(pick_action(counts, temperature, rng), n))
    value_for = {c: outcome_value(pos, c, w) for c in (BLACK, WHITE)}
    examples = [(planes, pi, value_for[who]) for planes, pi, who in records]
    return (examples, {'plies': pos.move_count, 'black_won': pos.winner() == BLACK})

def play_games(job):
    state, cfg, seeds = job
    net = PolicyValueNet.from_state(state)
    return [selfplay_game(net, cfg, random.Random(s)) for s in seeds]
