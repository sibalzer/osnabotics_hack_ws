"""Build paired candidate-vs-reference cases for the sequential stopping tests.

A case is a fixed list of paired observations plus metadata:

    {'label': {
        'desc':        human-readable description,
        'nmax':        number of pairs (optional; defaults to len of the pairs),
        'adopt':       bool or null: what the fixed (non-sequential) adoption
                       rule decided for this case,
        'role':        'candidate' (default) or 'null' (null control),
        'sensitivity': bool; sensitivity cases are excluded from the
                       acceptance summary in experiment.py,
        'diffs': [candidate - reference, ...],
        'cand':  [candidate scores, ...],
        'ref':   [reference scores, ...],
    }}

Cases come from one of two sources:

1. a JSON spec file whose cases either carry the paired arrays inline
   (diffs/cand/ref) or a 'pairing' directive that is evaluated against an
   external results tree (see data.load_series).  The raw recordings are
   EXTERNAL input and NOT part of this package; a spec can reference them by
   name without any of that data living in this repository.
2. the small synthetic demo from make_demo_cases(), for a no-data smoke test.

Pairing modes (all in data.py):
    seed      candidate run vs mean of the reference runs sharing its seed
    index     candidate run_i vs reference run_i (seeds must match)
    same      candidate run_i vs one reference run_i (seed and length must match)
    seed_mean candidate run_i vs mean of ALL reference reps with its seed
"""
import json

import numpy as np

from data import load_series, PAIR_FNS


def build_case(label, pairs, adopt=None, desc='', nmax=None, role='candidate', sensitivity=False):
    """Assemble a case dict from paired tuples (seed, diff, cand, ref)."""
    diffs = [p[1] for p in pairs]
    cand = [p[2] for p in pairs]
    ref = [p[3] for p in pairs]
    nmax = len(pairs) if nmax is None else int(nmax)
    if nmax != len(pairs):
        raise ValueError('%s: nmax %d != number of pairs %d' % (label, nmax, len(pairs)))
    return dict(desc=desc, nmax=nmax, adopt=adopt, role=role, sensitivity=sensitivity,
                diffs=diffs, cand=cand, ref=ref)


def _pairs_from_inline(d):
    return [(i, dd, d['cand'][i], d['ref'][i]) for i, dd in enumerate(d['diffs'])]


def build_cases(spec, root=None):
    """Build the cases dict from a spec (dict as in the JSON spec file).

    Cases with a 'pairing' directive require a results tree at `root`.
    """
    out = {}
    names = set()
    for d in spec.values():
        if 'pairing' in d:
            names.add(d['pairing']['cand'])
            names.update(d['pairing']['refs'])
    D = {n: load_series(root, n) for n in sorted(names)} if names else {}
    for label, d in spec.items():
        if 'pairing' in d:
            p = d['pairing']
            mode = p['mode']
            if mode not in PAIR_FNS:
                raise ValueError('%s: unknown pairing mode %r' % (label, mode))
            if mode == 'same':
                pairs = PAIR_FNS[mode](D, p['cand'], p['refs'][0])
            else:
                pairs = PAIR_FNS[mode](D, [p['cand']], p['refs'])
        else:
            pairs = _pairs_from_inline(d)
        out[label] = build_case(label, pairs, adopt=d.get('adopt'),
                                desc=d.get('desc', ''), nmax=d.get('nmax'),
                                role=d.get('role', 'candidate'),
                                sensitivity=bool(d.get('sensitivity', False)))
    return out


def load_cases(spec_path, root=None):
    """Load a case spec from a JSON file and build the cases dict."""
    spec = json.load(open(spec_path))
    return build_cases(spec, root=root)


def _mk(label, desc, cand, ref, adopt, role='candidate', sensitivity=False):
    pairs = [(i, cand[i] - ref[i], cand[i], ref[i]) for i in range(len(cand))]
    return build_case(label, pairs, adopt=adopt, desc=desc, role=role, sensitivity=sensitivity)


def make_demo_cases(seed=7, n=24):
    """Small SYNTHETIC case set (clearly not real data) for a no-data smoke test."""
    rng = np.random.default_rng(seed)
    out = {}
    ref_a = rng.uniform(50.0, 150.0, size=n)
    out['case_a'] = _mk('case_a', 'demo: %d synthetic pairs, candidate clearly better' % n,
                         ref_a + rng.uniform(5.0, 20.0, size=n), ref_a, True)
    ref_b = rng.uniform(50.0, 150.0, size=n)
    out['case_b'] = _mk('case_b', 'demo: %d synthetic pairs, no real effect' % n,
                        ref_b + rng.normal(0.0, 2.0, size=n), ref_b, False)
    ref_c = rng.uniform(50.0, 150.0, size=n)
    out['case_c'] = _mk('case_c', 'demo: %d synthetic pairs, candidate clearly worse' % n,
                        ref_c + rng.uniform(-20.0, -5.0, size=n), ref_c, False)
    ref_d = rng.uniform(50.0, 150.0, size=n)
    out['null_a'] = _mk('null_a', 'demo: %d synthetic pairs, null control' % n,
                        ref_d + rng.normal(0.0, 2.0, size=n), ref_d, None, role='null')
    return out
