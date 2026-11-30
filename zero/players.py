from __future__ import annotations
import random
from rules.actions import action_to_point, default_ply_cap
from rules.board import BLACK, Position, neighbor_table
from .encode import encode
from .mcts import MCTS, pick_action

def is_own_eye(pos, p: int, color: int) -> bool:
    n = pos.n
    if any((pos.board[q] != color for q in neighbor_table(n)[p])):
        return False
    x, y = (p % n, p // n)
    diags = [(x + dx, y + dy) for dx in (-1, 1) for dy in (-1, 1)]
    on_board = [(a, b) for a, b in diags if 0 <= a < n and 0 <= b < n]
    enemy = sum((1 for a, b in on_board if pos.board[b * n + a] == 3 - color))
    on_edge = len(on_board) < 4
    return enemy == 0 if on_edge else enemy <= 1

def random_move(pos, rng: random.Random) -> int:
    mask = pos.legal_mask()
    options = [p for p in range(pos.n * pos.n) if mask[p] and (not is_own_eye(pos, p, pos.to_play))]
    return rng.choice(options) if options else Position.PASS

def _stones(pos, color) -> int:
    return sum((1 for c in pos.board if c == color))

def capture_move(pos, rng: random.Random) -> int:
    mask = pos.legal_mask()
    opp = 3 - pos.to_play
    before = _stones(pos, opp)
    best, best_gain = ([], 0)
    for p in range(pos.n * pos.n):
        if mask[p]:
            gain = before - _stones(pos.play(p), opp)
            if gain > best_gain:
                best, best_gain = ([p], gain)
            elif gain == best_gain and gain > 0:
                best.append(p)
    return rng.choice(best) if best else random_move(pos, rng)

def cached_evaluator(net):
    cache = {}

    def evaluate(pos):
        key = (pos.hash, pos.passes)
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = net.predict([encode(pos)])[0]
        return hit
    return evaluate

def net_player(net, sims: int, seed: int=0, score_weight: float=0.0):
    evaluate = cached_evaluator(net)
    rng = random.Random(seed)

    def move(pos):
        search = MCTS(evaluate, ply_cap=default_ply_cap(pos.n), score_weight=score_weight, rng=rng)
        return action_to_point(pick_action(search.search(pos, sims), 0.0, rng), pos.n)
    return move

def play_game(black, white, size: int, komi: float, ply_cap: int | None=None):
    cap = ply_cap or default_ply_cap(size)
    pos, moves = (Position(size, komi), [])
    while not pos.is_over and pos.move_count < cap:
        p = (black if pos.to_play == BLACK else white)(pos)
        moves.append(p)
        pos = pos.play(p)
    return (pos.winner(), moves)

def match(make_a, make_b, games: int, size: int, komi: float) -> dict:
    wins = 0
    for g in range(games):
        a, b = (make_a(g), make_b(g))
        a_black = g % 2 == 0
        winner, _ = play_game(a if a_black else b, b if a_black else a, size, komi)
        wins += (winner == BLACK) == a_black
    return {'games': games, 'a_wins': wins, 'a_win_rate': wins / games}
