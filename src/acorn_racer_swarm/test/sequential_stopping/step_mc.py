"""Monte Carlo null calibration for the STEP-style sign test (self-contained).

No external data needed: under the randomization null each pair's sign is an
independent fair coin, so we simply draw win/loss sequences.  Measures the
empirical size of the mirrored boundary (any / up / down) and the mean stop
step over many replications.
"""
import argparse
import json

import numpy as np

from methods import StepSignTest


def simulate(nmax, alpha=0.05, split=False, reps=10000, seed=12345):
    test = StepSignTest(alpha=alpha, n_max=nmax, split=split)
    ku = np.array([test.bound_up[t] for t in range(nmax+1)])
    kd = np.array([test.bound_down[t] for t in range(nmax+1)])
    rng = np.random.default_rng(seed)
    anyhit = uphit = downhit = 0
    stop_sum = 0
    done = 0
    batch = 1000
    while done < reps:
        b = min(batch, reps - done)
        signs = rng.integers(0, 2, size=(b, nmax))  # 1=win, 0=loss
        wins = np.cumsum(signs, axis=1)
        losses = np.cumsum(1 - signs, axis=1)
        # active flags
        alive = np.ones(b, dtype=bool)
        stop_track = np.zeros(b, dtype=np.int32)
        decisions = np.zeros(b, dtype=np.int8)  # 1 up, -1 down
        for t in range(1, nmax+1):
            up = (wins[:, t-1] >= ku[t]) & alive
            dn = (losses[:, t-1] >= kd[t]) & alive
            newly = (up | dn) & alive
            stop_track[newly] = t
            decisions[newly & up & np.logical_not(dn)] = 1
            decisions[newly & dn & np.logical_not(up)] = -1
            alive &= np.logical_not(newly)
        anyhit += int((stop_track > 0).sum())
        uphit += int((decisions == 1).sum())
        downhit += int((decisions == -1).sum())
        stop_sum += int(stop_track.sum())
        done += b
    return dict(nmax=nmax, alpha=alpha, split=split, reps=reps,
                any=anyhit, any_rate=anyhit/reps,
                up=uphit, up_rate=uphit/reps,
                down=downhit, down_rate=downhit/reps,
                mean_stop=stop_sum/reps)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nmax', type=int, default=192, help='maximum number of pairs')
    ap.add_argument('--reps', type=int, default=10000, help='number of replications')
    ap.add_argument('--split', action='store_true',
                    help='split the budget: each direction gets alpha/2')
    ap.add_argument('--alpha', type=float, default=0.05, help='significance level')
    ap.add_argument('--seed', type=int, default=12345, help='RNG seed')
    ap.add_argument('--out', default='', help='write the JSON result here (default: print only)')
    args = ap.parse_args()
    res = simulate(args.nmax, alpha=args.alpha, split=args.split,
                   reps=args.reps, seed=args.seed)
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, 'w'), indent=2)
