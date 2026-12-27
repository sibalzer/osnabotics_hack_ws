"""Run the mirrored N-SCORE and STEP-style sequential tests on paired cases.

Cases come from a JSON spec file (see cases.py and README) or from the small
synthetic demo set (--demo).  Raw recordings are external input and are not
part of this package; only the paired candidate/reference score arrays (or a
pairing directive pointing at an external results tree) are consumed.

Decision convention used by the acceptance summary:
    sequential 'adopt'            -> adopted
    'accept_null' / no decision   -> not adopted
Acceptance criterion checked against the fixed (non-sequential) adoption rule:
    adopt iff paired mean > 0 and paired t >= 2
"""
import argparse
import json
import math

import numpy as np

from cases import load_cases, make_demo_cases
from methods import MirroredNScore, StepSignTest


def alpha_tag(a):
    """Key suffix for a per-direction alpha, e.g. 0.05 -> 'a05', 0.025 -> 'a2.5'."""
    pct = a * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return 'a%02d' % int(round(pct))
    return 'a%g' % pct


def run_nscore(c, U, alpha=0.05, split=False, grid_size=101, lambda_grid=100):
    test = MirroredNScore(alpha=alpha, grid_size=grid_size, lambda_grid=lambda_grid, split=split)
    for i in range(c['nmax']):
        test.step(c['ref'][i] / U, c['cand'][i] / U)
    return dict(stop_mean_step=test.stop_step, decision=test.decision, dec=test.decision,
                m_up=float(test.up.martingale), m_dn=float(test.down.martingale),
                crossed_up=test.up.crossed_step, crossed_down=test.down.crossed_step,
                alpha_each=test.alpha_each, cutoff=test.up.cutoff)


def run_step(c, alpha=0.05, split=False):
    test = StepSignTest(alpha=alpha, n_max=c['nmax'], split=split)
    for i in range(c['nmax']):
        test.step(c['ref'][i], c['cand'][i])
    return dict(stop_mean_step=test.stop_step, decision=test.decision,
                wins=test.wins, losses=test.losses,
                bound_at_stop=(test.bound_up[test.stop_step] if test.stop_step else None),
                bound_last=test.bound_up[c['nmax']], alpha_each=test.alpha_each)


def block_runs(s, nmax, block=16):
    """Round a stop step up to the next full evaluation block (16 runs)."""
    if s is None:
        return nmax
    b = int(math.ceil(s / block) * block)
    return min(nmax, b) if b >= 16 else min(nmax, block) if nmax >= 16 else nmax
    # for nmax < 16 only none here


def stats(c):
    x = np.array(c['diffs'], dtype=float)
    n = len(x)
    if n == 0:
        return dict(n=0, mean=float('nan'), sd=float('nan'), se=float('nan'), t=float('nan'))
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else float('nan')
    se = sd / math.sqrt(n) if sd == sd else float('nan')
    t = m / se if se == se and se != 0 else float('nan')
    return dict(n=n, mean=m, sd=sd, se=se, t=t)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--cases', help='path to a case spec JSON (see README)')
    g.add_argument('--demo', action='store_true',
                   help='run on small synthetic cases (self-test, no external data)')
    ap.add_argument('--root', default=None,
                    help='results root for cases whose spec uses a pairing directive')
    ap.add_argument('--norm', type=float, default=540.0,
                    help='reward upper bound U used to rescale scores into [0,1] '
                         '(default 540 = max achievable total reward of the source task)')
    ap.add_argument('--alpha', type=float, default=0.05, help='per-direction significance level')
    ap.add_argument('--out', default='', help='write the JSON report here (default: print only)')
    args = ap.parse_args()

    U = args.norm
    a = alpha_tag(args.alpha)
    if args.demo:
        cases = make_demo_cases()
    else:
        cases = load_cases(args.cases, root=args.root)

    out = {'normalization': {'U': U,
                             'why': 'scores rescaled by U into [0,1] before binning; '
                                    'U is the a-priori upper bound on total reward'},
           'fixed_rule': 'adopt iff paired mean > 0 and paired t >= 2 (existing adoption rule)',
           'cases': {}, 'nulls': {}, 'summary': {}}
    for nm in cases:
        c = cases[nm]
        st = stats(c)
        entry = dict(desc=c['desc'], nmax=c['nmax'], fixed_adopt=c.get('adopt'), **st)
        entry['nscore_%s' % a] = run_nscore(c, U, alpha=args.alpha, split=False)
        entry['nscore_%s_split' % a] = run_nscore(c, U, alpha=args.alpha, split=True)
        entry['step_%s' % a] = run_step(c, alpha=args.alpha, split=False)
        entry['step_%s_split' % a] = run_step(c, alpha=args.alpha, split=True)
        # block-rounded used runs
        for meth in ['nscore_%s' % a, 'nscore_%s_split' % a, 'step_%s' % a, 'step_%s_split' % a]:
            d = entry[meth]
            d['runs_block16'] = block_runs(d['stop_mean_step'], c['nmax'])
            d['runs_mean'] = d['stop_mean_step'] if d['stop_mean_step'] is not None else c['nmax']
            d['savings_block16'] = 1.0 - d['runs_block16'] / c['nmax']
            d['savings_mean'] = 1.0 - d['runs_mean'] / c['nmax']
        if c['role'] == 'null':
            out['nulls'][nm] = entry
        else:
            out['cases'][nm] = entry
        print(nm, {k: round(st[k], 2) for k in ['n', 'mean', 'se', 't']}, 'fixed_adopt', c.get('adopt'))
        for meth in ['nscore_%s' % a, 'nscore_%s_split' % a, 'step_%s' % a, 'step_%s_split' % a]:
            d = entry[meth]
            print(' ', meth, 'decision', d['decision'], 'stop', d['stop_mean_step'],
                  'runs_block16', d['runs_block16'], 'sav', round(d['savings_block16'], 3),
                  'm_up', d.get('m_up'), 'm_dn', d.get('m_dn'))

    # Acceptance summary over non-sensitivity candidate cases only.
    # decision equivalence: sequential adopt iff fixed adopt;
    # accept_null / fail-to-decide => not adopted.
    cand_names = [nm for nm, c in cases.items() if c['role'] != 'null' and not c['sensitivity']]
    null_names = [nm for nm, c in cases.items() if c['role'] == 'null']
    for meth in ['nscore_%s' % a, 'nscore_%s_split' % a, 'step_%s' % a, 'step_%s_split' % a]:
        s16 = []
        sm = []
        eq = True
        details = []
        for nm in cand_names:
            e = out['cases'][nm]
            d = e[meth]
            seq_adopt = (d['decision'] == 'adopt')
            match = (seq_adopt == bool(e['fixed_adopt']))
            if not match:
                eq = False
            s16.append(d['savings_block16'])
            sm.append(d['savings_mean'])
            details.append((nm, d['decision'], seq_adopt, e['fixed_adopt'], match,
                            d['runs_block16'], d['stop_mean_step']))
        out['summary'][meth] = dict(
            mean_savings_block16=float(np.mean(s16)) if s16 else None,
            mean_savings_mean=float(np.mean(sm)) if sm else None,
            decision_equal=eq, details=details,
            null_triggers={nm: out['nulls'][nm][meth]['decision'] for nm in null_names})
    print('\nSUMMARY')
    print(json.dumps(out['summary'], indent=2, ensure_ascii=False))
    if args.out:
        json.dump(out, open(args.out, 'w'), indent=2, ensure_ascii=False)
        print('report written to', args.out)


if __name__ == '__main__':
    main()
