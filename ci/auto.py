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

def next_iters(run_dir: str, batch: int) -> int:
    return max(0, _finished_iters(run_dir)) + batch

def package(run_dir: str, out_dir: str) -> str:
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
    return f'iter-{last:04d}'

def unpack(archive: str, run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with tarfile.open(archive) as t:
        try:
            t.extractall(run_dir, filter='data')
        except TypeError:
            t.extractall(run_dir)

def measure(run_dir: str, prev_path: str, games: int=10, sims: int=64) -> dict:
    from rules.board import Position, point_to_gtp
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
    h2h = None
    if os.path.exists(prev_path):
        old = PolicyValueNet.load(prev_path)
        wins = 0
        for g in range(games):
            a = net_player(net, sims, seed=g, score_weight=w)
            b = net_player(old, sims, seed=g, score_weight=w)
            a_black = g % 2 == 0
            winner, _ = play_game(a if a_black else b, b if a_black else a, n, komi)
            wins += (winner == 1) == a_black
        h2h = wins / games
    entry = {'iter': _finished_iters(run_dir), 'black_margin': pos.score(), 'first_move': point_to_gtp(moves[0], n) if moves else 'pass', 'h2h': h2h}
    with open(os.path.join(run_dir, 'convergence.jsonl'), 'a') as f:
        f.write(json.dumps(entry) + '\n')
    return entry

def should_stop(run_dir: str, k: int=3) -> bool:
    path = os.path.join(run_dir, 'convergence.jsonl')
    if not os.path.exists(path):
        return False
    with open(os.path.join(run_dir, 'config.json')) as f:
        cfg = json.load(f)
    n, komi = (cfg['size'], cfg['komi'])
    whole_board = n * n - komi
    centre = 'ABCDEFGHJKLMNOPQRST'[n // 2] + str(n - n // 2) if n % 2 else None
    with open(path) as f:
        entries = [json.loads(x) for x in f if x.strip()][-k:]
    return len(entries) == k and all((e['black_margin'] >= whole_board and (centre is None or e['first_move'] == centre) and (e['h2h'] is not None) and (0.4 <= e['h2h'] <= 0.6) for e in entries))
MARGIN = 25
MINIMUM = 20

def budget(now, cap: float, start_hour: int, hours: float) -> int:
    if hours <= 0:
        return int(cap)
    since = (now.hour - start_hour) % 24 * 60 + now.minute + now.second / 60
    if since < hours * 60:
        return 0
    until = 24 * 60 - since
    left = min(cap, until - MARGIN)
    return int(left) if left >= MINIMUM else 0

def main(argv: list) -> None:
    cmd = argv[0]
    if cmd == 'budget':
        from datetime import datetime, timezone
        print(budget(datetime.now(timezone.utc), float(argv[1]), int(argv[2]), float(argv[3])))
    elif cmd == 'measure':
        print(json.dumps(measure(argv[1], argv[2])))
    elif cmd == 'should-stop':
        print('true' if should_stop(argv[1], int(argv[2])) else 'false')
    elif cmd == 'next-iters':
        print(next_iters(argv[1], int(argv[2])))
    elif cmd == 'unpack':
        unpack(argv[1], argv[2])
    elif cmd == 'package':
        print(package(argv[1], argv[2]))
    else:
        raise SystemExit(f'unknown command {cmd!r}')
if __name__ == '__main__':
    main(sys.argv[1:])
