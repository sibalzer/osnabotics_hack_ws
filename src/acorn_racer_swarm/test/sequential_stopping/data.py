"""Load per-run results from an external results tree and score paired sets.

Raw recordings are EXTERNAL input and are NOT part of this package.  Expected
layout under a user-supplied results root (all names relative to the root):

    <root>/<series name>/run_NN/summary.json    runs[0].{score, progress_m, ...}
    <root>/<series name>/cfg/run_NN.json        runs[0].{seed, track_length}

`score` falls back to `progress_m` when the summary carries no score.
Series names, seeds and all per-run numbers live only in the external tree;
this module is parameterized by them (CLI arguments), never hard-coded.
"""
import argparse
import glob
import json
import math
import os
import statistics as S

import numpy as np


def load_series(root, name):
    """Return {run index: dict(seed, L, score, prog, pen, sheep, shpen, ot)} for one series."""
    d = os.path.join(root, name)
    out = {}
    for rd in sorted(glob.glob(os.path.join(d, 'run_[0-9][0-9]'))):
        rn = int(os.path.basename(rd)[-2:])
        sp = os.path.join(rd, 'summary.json')
        cp = os.path.join(d, 'cfg', 'run_%02d.json' % rn)
        if not (os.path.exists(sp) and os.path.exists(cp)):
            continue
        try:
            s = json.load(open(sp))
            cfg = json.load(open(cp))['runs'][0]
            r = s['runs'][0]
        except Exception:
            continue
        sc = r.get('score')
        pr = r.get('progress_m')
        sc = pr if sc is None else sc
        out[rn] = dict(seed=cfg['seed'], L=cfg['track_length'],
                      score=float(sc), prog=float(pr),
                      pen=float(r.get('penalty', 0)), sheep=r.get('sheep_touched', 0),
                      shpen=r.get('sheep_penalty', 0), ot=r.get('other_objects_touched', 0))
    return out


def pair_rand(D, cands, refs):
    """Pair each candidate run against the mean of the reference runs sharing its seed."""
    ds = []
    for c in cands:
        for i in sorted(D[c]):
            cs = D[c][i]
            seed = cs['seed']
            refvals = []
            ok = True
            for r in refs:
                # find the run with the same seed in this reference series
                match = [v for v in D[r].values() if v['seed'] == seed]
                if len(match) != 1:
                    ok = False
                    break
                refvals.append(match[0]['score'])
            if not ok:
                continue
            ds.append((seed, cs['score'] - S.mean(refvals), cs['score'], S.mean(refvals)))
    return ds


def pair_loop(D, cand, refs):
    """Pair candidate run_i against reference run_i; seeds must match."""
    ds = []
    for i in sorted(D[cand]):
        cs = D[cand][i]
        vals = [D[r][i]['score'] for r in refs if i in D[r]]
        if len(vals) < len(refs):
            continue
        if not all(D[r][i]['seed'] == cs['seed'] for r in refs if i in D[r]):
            print('seed mismatch', cand, i)
            break
        ds.append((cs['seed'], cs['score'] - S.mean(vals), cs['score'], S.mean(vals)))
    return ds


def pair_same(D, cand, ref):
    """Pair candidate run_i against one reference run_i; seed and length must match."""
    ds = []
    for i in sorted(D[cand]):
        if i not in D[ref]:
            continue
        cs = D[cand][i]
        rs = D[ref][i]
        if cs['seed'] != rs['seed'] or abs(cs['L'] - rs['L']) > 1e-6:
            print('mismatch', cand, i)
            continue
        ds.append((cs['seed'], cs['score'] - rs['score'], cs['score'], rs['score']))
    return ds


def pair_seed_mean(D, cand, refs):
    """Pair candidate run_i against the mean of ALL reference reps with its seed."""
    rm = {}
    for nm in refs:
        for v in D[nm].values():
            rm.setdefault(v['seed'], []).append(v['score'])
    ds = []
    for i in sorted(D[cand]):
        cs = D[cand][i]
        if cs['seed'] in rm:
            ds.append((cs['seed'], cs['score'] - S.mean(rm[cs['seed']]),
                       cs['score'], S.mean(rm[cs['seed']])))
    return ds


PAIR_FNS = dict(seed=pair_rand, index=pair_loop, same=pair_same, seed_mean=pair_seed_mean)


def paired_stats(ds, label):
    """Print n / mean diff / SE / t / median / min / max for one paired set."""
    x = np.array([d[1] for d in ds], dtype=float)
    n = len(x)
    if n == 0:
        print('%-64s n=  0 (no pairs)' % label)
        return 0, float('nan'), float('nan'), float('nan')
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else float('nan')
    se = sd / math.sqrt(n) if sd == sd else float('nan')
    t = m / se if n > 0 and se == se and se != 0 else float('nan')
    print('%-64s n=%3d meanDiff=%+7.2f SE=%5.2f t=%+6.2f medDiff=%+6.2f minD=%+.1f maxD=%+.1f'
          % (label, n, m, se if se == se else float('nan'), t,
             float(np.median(x)), float(x.min()), float(x.max())))
    return n, m, se, t


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True,
                    help='results root directory (external input, not part of this package)')
    ap.add_argument('--series', action='append', default=[], metavar='NAME',
                    help='series name under <root> to load (repeatable)')
    ap.add_argument('--pairs', action='append', default=[],
                    metavar='MODE:CAND:REF1[,REF2,...]',
                    help='paired set to score; MODE in seed|index|same|seed_mean (repeatable)')
    args = ap.parse_args()
    if not args.series:
        ap.error('at least one --series is required')

    D = {n: load_series(args.root, n) for n in args.series}
    for n in D:
        v = D[n]
        if v:
            xs = [x['score'] for x in v.values()]
            seeds = set(x['seed'] for x in v.values())
            print('%-45s n=%3d min=%7.1f mean=%7.1f max=%7.1f seeds_uniq=%d'
                  % (n, len(xs), min(xs), S.mean(xs), max(xs), len(seeds)))
        else:
            print('%-45s n=  0 (no runs found under <root>/%s)' % (n, n))

    for spec in args.pairs:
        parts = spec.split(':')
        if len(parts) != 3:
            raise SystemExit('bad --pairs spec %r (want MODE:CAND:REF1[,REF2,...])' % spec)
        mode, cand, refs = parts[0], parts[1], parts[2].split(',')
        if mode not in PAIR_FNS:
            raise SystemExit('unknown mode %r (want one of %s)' % (mode, '|'.join(PAIR_FNS)))
        if mode == 'same':
            if len(refs) != 1:
                raise SystemExit('mode same needs exactly one reference series')
            pairs = pair_same(D, cand, refs[0])
        else:
            pairs = PAIR_FNS[mode](D, [cand], refs)
        paired_stats(pairs, spec)


if __name__ == '__main__':
    main()
