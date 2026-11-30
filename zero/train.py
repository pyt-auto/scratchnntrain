from __future__ import annotations
import json
import math
import multiprocessing as mp
import os
import random
import time
from nn.optim import Adam
from rules.board import BLACK
from .encode import NUM_PLANES, sym_planes, sym_policy
from .model import PolicyValueNet, train_step
from .players import net_player, play_game, random_move
from .selfplay import play_games
DEFAULTS = dict(size=5, komi=0.5, channels=8, blocks=2, hidden=16, seed=0, sims=32, temp_plies=None, score_weight=0.25, games_per_iter=40, iters=30, batch_size=32, reuse=2, window=6, lr=0.002, weight_decay=0.0001, workers=None, eval_every=5, eval_games=20, eval_sims=32, max_minutes=None)

def _ckpt(run_dir: str, name: str) -> str:
    return os.path.join(run_dir, 'checkpoints', name)

def _load_config(run_dir: str, cfg: dict) -> dict:
    path = os.path.join(run_dir, 'config.json')
    saved = {}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    merged = {**DEFAULTS, **saved, **cfg}
    os.makedirs(run_dir, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(merged, f, indent=1)
    return merged

def _finished_iters(run_dir: str) -> int:
    d = os.path.join(run_dir, 'checkpoints')
    if not os.path.isdir(d):
        return -1
    done = [int(f[5:-5]) for f in os.listdir(d) if f.startswith('iter_') and f.endswith('.json')]
    return max(done, default=-1)

def _selfplay(net, cfg, it, pool) -> list:
    seeds = [cfg['seed'] * 1000003 + it * 10007 + g for g in range(cfg['games_per_iter'])]
    state = net.state()
    if pool is None:
        return play_games((state, cfg, seeds))
    w = pool._processes
    jobs = [(state, cfg, seeds[i::w]) for i in range(w) if seeds[i::w]]
    return [game for chunk in pool.map(play_games, jobs) for game in chunk]

def _eval_vs_random(net, cfg, it, pool) -> float:
    job = (net.state(), cfg, it)
    games = cfg['eval_games']
    if pool is None:
        return _eval_games((job, list(range(games)))) / games
    w = pool._processes
    return sum(pool.map(_eval_games, [(job, list(range(i, games, w))) for i in range(w)])) / games

def _eval_games(arg) -> int:
    (state, cfg, it), indices = arg
    net = PolicyValueNet.from_state(state)
    wins = 0
    for g in indices:
        me = net_player(net, cfg['eval_sims'], seed=g, score_weight=cfg.get('score_weight', 0.0))
        rng = random.Random(it * 1000 + g)
        bot = lambda pos: random_move(pos, rng)
        net_black = g % 2 == 0
        winner, _ = play_game(me if net_black else bot, bot if net_black else me, cfg['size'], cfg['komi'])
        wins += (winner == BLACK) == net_black
    return wins

def run(run_dir: str, cfg: dict | None=None, log=print) -> None:
    cfg = _load_config(run_dir, cfg or {})
    if cfg['workers'] is None:
        cfg['workers'] = max(1, (os.cpu_count() or 2) - 1)
    rng = random.Random(cfg['seed'])
    started = time.time()
    last = _finished_iters(run_dir)
    opt_path = os.path.join(run_dir, 'optimizer.json')
    if last < 0:
        net = PolicyValueNet(cfg['size'], NUM_PLANES, cfg['channels'], cfg['blocks'], cfg['hidden'], cfg['seed'])
        net.save(_ckpt(run_dir, 'iter_0000.json'))
        net.save(_ckpt(run_dir, 'latest.json'))
        last = 0
    net = PolicyValueNet.load(_ckpt(run_dir, 'latest.json'))
    opt = Adam(net.params(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    if os.path.exists(opt_path):
        with open(opt_path) as f:
            opt.load_state(json.load(f))
    os.makedirs(os.path.join(run_dir, 'selfplay'), exist_ok=True)
    pool = mp.get_context('spawn').Pool(cfg['workers']) if cfg['workers'] > 1 else None
    try:
        for it in range(last + 1, cfg['iters'] + 1):
            t0 = time.time()
            games = _selfplay(net, cfg, it, pool)
            examples = [ex for exs, _ in games for ex in exs]
            with open(os.path.join(run_dir, 'selfplay', f'iter_{it:04d}.json'), 'w') as f:
                json.dump(examples, f)
            t1 = time.time()
            buffer = []
            for j in range(max(1, it - cfg['window'] + 1), it + 1):
                with open(os.path.join(run_dir, 'selfplay', f'iter_{j:04d}.json')) as f:
                    buffer.extend(json.load(f))
            steps = max(1, math.ceil(cfg['reuse'] * len(examples) / cfg['batch_size']))
            n = cfg['size']
            tot = {'loss': 0.0, 'policy': 0.0, 'value': 0.0}
            for _ in range(steps):
                batch = [buffer[rng.randrange(len(buffer))] for _ in range(cfg['batch_size'])]
                ks = [rng.randrange(8) for _ in batch]
                x = [sym_planes(planes, k) for (planes, _, _), k in zip(batch, ks)]
                pis = [sym_policy(pi, k, n) for (_, pi, _), k in zip(batch, ks)]
                zs = [z for _, _, z in batch]
                for key, v in train_step(net, opt, x, pis, zs).items():
                    tot[key] += v / steps
            net.eval()
            t2 = time.time()
            net.save(_ckpt(run_dir, f'iter_{it:04d}.json'))
            net.save(_ckpt(run_dir, 'latest.json'))
            with open(opt_path, 'w') as f:
                json.dump(opt.state(), f)
            row = {'iter': it, 'games': len(games), 'examples': len(examples), 'buffer': len(buffer), 'steps': steps, 'avg_plies': round(sum((i['plies'] for _, i in games)) / len(games), 1), 'black_win': round(sum((i['black_won'] for _, i in games)) / len(games), 2), **{k: round(v, 4) for k, v in tot.items()}, 'selfplay_s': round(t1 - t0), 'train_s': round(t2 - t1)}
            if cfg['eval_every'] and it % cfg['eval_every'] == 0:
                row['vs_random'] = round(_eval_vs_random(net, cfg, it, pool), 2)
            row['total_s'] = round(time.time() - t0)
            with open(os.path.join(run_dir, 'log.jsonl'), 'a') as f:
                f.write(json.dumps(row) + '\n')
            log(json.dumps(row))
            budget = cfg.get('max_minutes')
            if budget is not None and time.time() - started >= budget * 60 and (it < cfg['iters']):
                log(f'time budget of {budget} min used: stopping after iteration {it}; run the same command again to continue')
                break
    finally:
        if pool is not None:
            pool.close()
            pool.join()
