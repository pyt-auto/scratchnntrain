from __future__ import annotations
import json
import os
import shutil
import sys
import tarfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from zero.train import _finished_iters

def tag_prefix(name: str) -> str:
    return f'{name}-iter-' if name else 'iter-'

def latest_tag(tags, name: str) -> str:
    prefix = tag_prefix(name)
    found = {}
    for tag in tags:
        tag = tag.strip()
        rest = tag[len(prefix):]
        if tag.startswith(prefix) and rest.isascii() and rest.isdigit():
            found[int(rest)] = tag
    return found[max(found)] if found else ''

def next_iters(run_dir: str, batch: int) -> int:
    return max(0, _finished_iters(run_dir)) + batch

def package(run_dir: str, out_dir: str, name: str='') -> str:
    last = _finished_iters(run_dir)
    with open(os.path.join(run_dir, 'config.json')) as f:
        window = json.load(f)['window']
    members = ['config.json', 'log.jsonl', 'convergence.jsonl', 'optimizer.json', 'checkpoints/latest.json', 'checkpoints/iter_0000.json', f'checkpoints/iter_{last:04d}.json']
    members += [f'selfplay/iter_{j:04d}.json' for j in range(max(1, last - window + 1), last + 1)]
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(os.path.join(out_dir, 'state.tar.gz'), 'w:gz') as t:
        for m in dict.fromkeys(members):
            path = os.path.join(run_dir, m)
            if os.path.exists(path):
                t.add(path, arcname=m)
    shutil.copyfile(os.path.join(run_dir, 'checkpoints', 'latest.json'), os.path.join(out_dir, 'net.json'))
    return f'{tag_prefix(name)}{last:04d}'

def unpack(archive: str, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with tarfile.open(archive) as t:
        try:
            t.extractall(run_dir, filter='data')
        except TypeError:
            t.extractall(run_dir)

def measure(run_dir: str, prev_path: str, games: int=10, sims: int=64) -> dict:
    from rules.board import BLACK, WHITE, Position, point_to_gtp
    from zero.model import PolicyValueNet
    from zero.players import net_player, play_game
    with open(os.path.join(run_dir, 'config.json')) as f:
        cfg = json.load(f)
    n, komi, w = (cfg['size'], cfg['komi'], cfg.get('score_weight', 0.0))
    net = PolicyValueNet.load(os.path.join(run_dir, 'checkpoints', 'latest.json'))
    me = net_player(net, sims, seed=0, score_weight=w)
    _, moves = play_game(me, me, n, komi)
    pos = Position(n, komi)
    for p in moves:
        pos = pos.play(p)
    h2h = white_wins = None
    played = 0
    if os.path.exists(prev_path):
        old = PolicyValueNet.load(prev_path)
        wins = white = 0
        for g in range(games):
            a = net_player(net, sims, seed=g, score_weight=w)
            b = net_player(old, sims, seed=g, score_weight=w)
            a_black = g % 2 == 0
            winner, _ = play_game(a if a_black else b, b if a_black else a, n, komi)
            wins += (winner == BLACK) == a_black
            white += winner == WHITE
        h2h, white_wins, played = (wins / games, white, games)
    entry = {'iter': _finished_iters(run_dir), 'black_margin': pos.score(), 'first_move': point_to_gtp(moves[0], n) if moves else 'pass', 'h2h': h2h, 'white_wins': white_wins, 'games': played, 'loser_passes': round(loser_pass_share(moves, pos.winner()), 3)}
    with open(os.path.join(run_dir, 'convergence.jsonl'), 'a') as f:
        f.write(json.dumps(entry) + '\n')
    return entry
GIVES_UP = 0.5

def loser_pass_share(moves: list, winner: int) -> float:
    from rules.board import BLACK, Position
    mine = moves[1::2] if winner == BLACK else moves[0::2]
    return sum((m == Position.PASS for m in mine)) / len(mine) if mine else 0.0

def should_stop(run_dir: str, k: int=5, max_iters: int=0) -> str:
    path = os.path.join(run_dir, 'convergence.jsonl')
    if not os.path.exists(path):
        return ''
    with open(path) as f:
        entries = [json.loads(x) for x in f if x.strip()]
    last = entries[-k:]
    same_game = len({(e['black_margin'], e['first_move']) for e in last}) == 1
    colour_decides = all((e.get('games', 0) > 0 and e.get('white_wins') in (0, e['games']) for e in last))
    nobody_gave_up = all((e.get('loser_passes', 1.0) <= GIVES_UP for e in last))
    if len(last) == k and same_game and colour_decides and nobody_gave_up:
        return 'converged'
    if max_iters and entries and (entries[-1]['iter'] >= max_iters):
        return 'iteration cap'
    return ''
MARGIN = 25
MINIMUM = 20
JOB_MINUTES = 345

def budget(now, cap: float, start_hour: int, hours: float, wrapup: float=MARGIN) -> int:
    cap = min(cap, JOB_MINUTES - wrapup)
    if hours <= 0:
        return int(cap) if cap >= MINIMUM else 0
    since = (now.hour - start_hour) % 24 * 60 + now.minute + now.second / 60
    if since < hours * 60:
        return 0
    until = 24 * 60 - since
    left = min(cap, until - wrapup)
    return int(left) if left >= MINIMUM else 0

def main(argv: list) -> None:
    cmd = argv[0]
    if cmd == 'budget':
        from datetime import datetime, timezone
        wrapup = float(argv[4]) if len(argv) > 4 else MARGIN
        print(budget(datetime.now(timezone.utc), float(argv[1]), int(argv[2]), float(argv[3]), wrapup))
    elif cmd == 'latest-tag':
        print(latest_tag(sys.stdin, argv[1] if len(argv) > 1 else ''))
    elif cmd == 'measure':
        print(json.dumps(measure(argv[1], argv[2])))
    elif cmd == 'should-stop':
        reason = should_stop(argv[1], int(argv[2]), int(argv[3]) if len(argv) > 3 else 0)
        if reason:
            print(f'stopping: {reason}', file=sys.stderr)
        print('true' if reason else 'false')
    elif cmd == 'next-iters':
        print(next_iters(argv[1], int(argv[2])))
    elif cmd == 'unpack':
        unpack(argv[1], argv[2])
    elif cmd == 'package':
        print(package(argv[1], argv[2], argv[3] if len(argv) > 3 else ''))
    else:
        raise SystemExit(f'unknown command {cmd!r}')
if __name__ == '__main__':
    main(sys.argv[1:])
