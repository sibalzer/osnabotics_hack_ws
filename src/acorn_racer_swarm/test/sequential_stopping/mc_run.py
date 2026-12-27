"""Parallel driver for the N-SCORE Monte Carlo null calibration (see mc.py).

Splits the replications over worker processes, each with its own RNG seed
offset.  All data access goes through CLI arguments (external input); nothing
in this package ships recordings.
"""
import argparse
import json
import time

import numpy as np
from multiprocessing import Pool

from mc import BatchNScore, null_pairs


def get_pairs(root, a, b, a2, b2):
    pairs = null_pairs(root, a, b)
    if a2:
        if not b2:
            raise SystemExit('--series-a2 needs --series-b2')
        pairs = pairs + null_pairs(root, a2, b2)
    return pairs


def worker(task):
    seed, root, reps, batch, a, b, a2, b2, alpha, norm = task
    pairs = get_pairs(root, a, b, a2, b2)
    A = np.array([p[0] for p in pairs]) / norm
    Bv = np.array([p[1] for p in pairs]) / norm
    rng = np.random.default_rng(seed)
    bn = BatchNScore(K=101, lamgrid=100)
    anyhits = uphits = dnhits = stop_sum = 0
    done = 0
    while done < reps:
        b = min(batch, reps - done)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), (b, len(A)))
        # alpha_each = alpha (unsplit) or alpha/2 (split), chosen by the caller
        res = bn.run(A, Bv, signs, alpha_each=alpha)
        anyhits += int((res['stop_any'] > 0).sum())
        uphits += int(res['hit_up'].sum())
        dnhits += int(res['hit_dn'].sum())
        stop_sum += int(res['stop_any'].sum())
        done += b
    return anyhits, uphits, dnhits, stop_sum


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='results root directory (external input)')
    ap.add_argument('--series-a', required=True, help='first reference series name')
    ap.add_argument('--series-b', required=True, help='second reference series name (shares seeds)')
    ap.add_argument('--series-a2', default='', help='optional second null pair, series A side')
    ap.add_argument('--series-b2', default='', help='optional second null pair, series B side')
    ap.add_argument('--reps', type=int, default=10000, help='total sign-flip replications')
    ap.add_argument('--workers', type=int, default=8, help='worker processes')
    ap.add_argument('--alpha-each', type=float, default=0.05,
                    help='per-direction significance level (0.05 = unsplit, 0.025 = split)')
    ap.add_argument('--batch', type=int, default=125, help='replications per worker batch')
    ap.add_argument('--seed', type=int, default=12345,
                    help='base RNG seed; worker w uses seed + w*100003')
    ap.add_argument('--norm', type=float, default=540.0,
                    help='reward upper bound U for rescaling scores into [0,1]')
    ap.add_argument('--out', default='', help='write the JSON result here (default: print only)')
    args = ap.parse_args()
    t0 = time.time()

    pairs = get_pairs(args.root, args.series_a, args.series_b,
                       args.series_a2, args.series_b2)
    if not pairs:
        raise SystemExit('no null pairs found; check --root and series names')

    tasks = []
    base = args.reps // args.workers
    extra = args.reps % args.workers
    for w in range(args.workers):
        r = base + (1 if w < extra else 0)
        tasks.append((args.seed + w*100003, args.root, r, args.batch,
                     args.series_a, args.series_b, args.series_a2, args.series_b2,
                     args.alpha_each, args.norm))
    with Pool(args.workers) as pool:
        out = pool.map(worker, tasks)
    anyhits = sum(x[0] for x in out)
    uphits = sum(x[1] for x in out)
    dnhits = sum(x[2] for x in out)
    stop_sum = sum(x[3] for x in out)
    res = dict(reps=args.reps, n_pairs=len(pairs), alpha_each=args.alpha_each,
               any=anyhits, any_rate=anyhits/args.reps,
               up=uphits, up_rate=uphits/args.reps,
               down=dnhits, down_rate=dnhits/args.reps,
               mean_stop=stop_sum/args.reps, seconds=time.time() - t0)
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, 'w'), indent=2)
