import argparse
from zero.train import run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    ap.add_argument('--size', type=int)
    ap.add_argument('--komi', type=float)
    ap.add_argument('--channels', type=int)
    ap.add_argument('--blocks', type=int)
    ap.add_argument('--iters', type=int)
    ap.add_argument('--games', type=int, dest='games_per_iter')
    ap.add_argument('--sims', type=int)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--eval-every', type=int, dest='eval_every')
    ap.add_argument('--score-weight', type=float, dest='score_weight')
    ap.add_argument('--max-minutes', type=float, dest='max_minutes', help='stop cleanly after the iteration that passes this many minutes')
    args = vars(ap.parse_args())
    run_dir = args.pop('run_dir')
    run(run_dir, {k: v for k, v in args.items() if v is not None}, log=lambda line: print(line, flush=True))
if __name__ == '__main__':
    main()
