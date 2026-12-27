"""Monte Carlo null calibration for the mirrored N-SCORE test (vectorized batch).

Under the randomization null, each pair's sign is an independent fair coin, so
the two rewards of a pair can be swapped with probability 1/2 without changing
the null distribution.  We draw such sign flips for many independent
replications and measure how often the mirrored N-SCORE test stops (up/down/
any) and when.

The paired null data are EXTERNAL input (two reference series sharing seeds,
supplied via CLI); this package ships no recordings.
"""
import argparse
import time

import numpy as np

from data import load_series


def load_scores(root, name):
    """Return {run index: (seed, length, score, progress)} for one series."""
    d = load_series(root, name)
    return {rn: (v['seed'], v['L'], v['score'], v['prog']) for rn, v in d.items()}


def null_pairs(root, a, b):
    """Paired (scoreA, scoreB) for two reference series sharing run index and seed."""
    A = load_scores(root, a)
    B = load_scores(root, b)
    pairs = []
    for rn in sorted(A):
        if rn in B and A[rn][0] == B[rn][0]:
            pairs.append((A[rn][2], B[rn][2]))
    return pairs


class BatchNScore:
    """Vectorized mirrored N-SCORE over many sign-flip replications at once."""

    def __init__(self, K=101, lamgrid=100, alpha=0.05):
        self.K = K
        self.alpha = alpha
        self.a = alpha  # each direction same alpha like the public README
        self.c = np.linspace(0, 1, K)
        rows, cols = np.triu_indices(K, 1)
        self.rows = rows
        self.cols = cols
        lag = cols - rows - 1
        order = np.argsort(lag, kind='stable')
        self.order = order
        self.lag_starts = np.concatenate(([0], np.cumsum(np.bincount(lag, minlength=K-1))[:-1]))
        d = np.arange(1, K) / (K-1.0)
        self.lambdas = (np.arange(lamgrid) + 0.5) / lamgrid
        self.log_plus = np.log1p(np.outer(d, self.lambdas))
        self.log_minus = np.log1p(-np.outer(d, self.lambdas))
        self.log_quad = np.log1p(-np.outer(d*d, self.lambdas**2))

    def run(self, A, B, signs, alpha_each=0.05, verbose=False):
        """A,B arrays (N,) normalized rewards; signs (B_rep,N) in +1/-1.
        Random sign flips swap the two rewards.  Returns stop steps up/down and
        any stop step, plus martingale paths only if requested no."""
        N = len(A)
        Bsz = signs.shape[0]
        K = self.K
        c = self.c
        binsA = np.clip(np.searchsorted(c, A+1e-9, side='right')-1, 0, K-1)
        binsB = np.clip(np.searchsorted(c, B+1e-9, side='right')-1, 0, K-1)
        counts0 = np.zeros((Bsz, K), dtype=np.float64)
        counts1 = np.zeros((Bsz, K), dtype=np.float64)
        # initial lam from prior: both prior means equal -> 0
        lam_up = np.zeros(Bsz, dtype=np.float64)
        lam_dn = np.zeros(Bsz, dtype=np.float64)
        m_up = np.ones(Bsz, dtype=np.float64)
        m_dn = np.ones(Bsz, dtype=np.float64)
        hit_up = np.zeros(Bsz, dtype=bool)
        hit_dn = np.zeros(Bsz, dtype=bool)
        stop_any = np.zeros(Bsz, dtype=np.int32)
        dec = np.zeros(Bsz, dtype=np.int8)  # 1 adopt, -1 accept_null, 2 both
        rows = self.rows
        cols = self.cols
        order = self.order
        starts = self.lag_starts
        logp = self.log_plus.astype(np.float64)
        logm = self.log_minus.astype(np.float64)
        logq = self.log_quad.astype(np.float64)
        lamb = self.lambdas.astype(np.float64)
        cutoff = 1.0 / alpha_each
        t0 = time.time()
        for t in range(1, N+1):
            # choose rewards for this pair according to signs[:,t-1]
            s = signs[:, t-1]
            r0 = np.where(s > 0, A[t-1], B[t-1]).astype(np.float64)
            r1 = np.where(s > 0, B[t-1], A[t-1]).astype(np.float64)
            b0 = np.where(s > 0, binsA[t-1], binsB[t-1])
            b1 = np.where(s > 0, binsB[t-1], binsA[t-1])
            # evidence update using lambda chosen at previous step
            diff = r1 - r0
            m_up = np.maximum(0.0, 1.0 + lam_up*diff) * m_up
            m_dn = np.maximum(0.0, 1.0 + lam_dn*(-diff)) * m_dn
            # record hits (only for active reps)
            new_up = np.logical_not(hit_up) & (m_up >= cutoff)
            new_dn = np.logical_not(hit_dn) & (m_dn >= cutoff)
            hit_up |= new_up
            hit_dn |= new_dn
            newly_stopped = (new_up | new_dn) & (stop_any == 0)
            stop_any[newly_stopped] = t
            dec[newly_stopped & new_up & np.logical_not(new_dn)] = 1
            dec[newly_stopped & new_dn & np.logical_not(new_up)] = -1
            dec[newly_stopped & new_up & new_dn] = 2
            # update histograms (after martingales)
            idx_ar = np.arange(Bsz)
            counts0[idx_ar, b0] += 1
            counts1[idx_ar, b1] += 1
            # compute posterior and next lambdas for all reps
            denom = t + 2.0
            p0 = (counts0 + 2.0/K) / denom
            p1 = (counts1 + 2.0/K) / denom
            mu0 = (p0*c).sum(axis=1)
            mu1 = (p1*c).sum(axis=1)
            # aggregates
            pu = p0[:, rows] * p1[:, cols]
            pl = p0[:, cols] * p1[:, rows]
            de = (pu - pl)[:, order]
            pb = np.minimum(pu, pl)[:, order]
            pos = np.add.reduceat(np.maximum(de, 0.0), starts, axis=1)
            neg = np.add.reduceat(np.maximum(-de, 0.0), starts, axis=1)
            pbar = np.add.reduceat(pb, starts, axis=1)
            # objective for up direction: pos*logp+neg*logm+pbar*logq
            # for down: neg*logp+pos*logm+pbar*logq
            # only compute for reps not stopped? We still need lambda for active;
            # but stop reps don't affect; compute all easier
            obj_up = np.einsum('bl,lm->bm', pos, logp) + np.einsum('bl,lm->bm', neg, logm) + np.einsum('bl,lm->bm', pbar, logq)
            obj_dn = np.einsum('bl,lm->bm', neg, logp) + np.einsum('bl,lm->bm', pos, logm) + np.einsum('bl,lm->bm', pbar, logq)
            iu = np.argmax(obj_up, axis=1)
            idn = np.argmax(obj_dn, axis=1)
            lam_up = np.where(mu1 > mu0, lamb[iu], 0.0)
            lam_dn = np.where(mu0 > mu1, lamb[idn], 0.0)
            # clamp lambda for stopped reps to 0 to save? no
            # freeze evidence for stopped reps? We count stop step already; no need
            # update, but they can keep; okay
            if verbose and (t % 16 == 0 or t == N):
                print('t=%d active=%d up_hits=%d dn_hits=%d t=%.1fs'
                      % (t, int((stop_any == 0).sum()), int(hit_up.sum()),
                         int(hit_dn.sum()), time.time() - t0))
        return dict(stop_any=stop_any, dec=dec, hit_up=hit_up, hit_dn=hit_dn,
                   m_up=m_up, m_dn=m_dn)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True,
                    help='results root directory (external input)')
    ap.add_argument('--series-a', required=True, help='first reference series name')
    ap.add_argument('--series-b', required=True, help='second reference series name (shares seeds)')
    ap.add_argument('--series-a2', default='', help='optional second null pair, series A side')
    ap.add_argument('--series-b2', default='', help='optional second null pair, series B side')
    ap.add_argument('--reps', type=int, default=1000, help='number of sign-flip replications')
    ap.add_argument('--batch', type=int, default=200, help='replications per vectorized batch')
    ap.add_argument('--seed', type=int, default=12345, help='RNG seed for the sign flips')
    ap.add_argument('--n', type=int, default=0, help='use only first n pairs; 0 = all')
    ap.add_argument('--alpha-each', type=float, default=0.05,
                    help='per-direction significance level (0.05 = unsplit, 0.025 = split)')
    ap.add_argument('--norm', type=float, default=540.0,
                    help='reward upper bound U for rescaling scores into [0,1]')
    args = ap.parse_args()

    pairs = null_pairs(args.root, args.series_a, args.series_b)
    if args.series_a2:
        if not args.series_b2:
            raise SystemExit('--series-a2 needs --series-b2')
        pairs = pairs + null_pairs(args.root, args.series_a2, args.series_b2)
    if args.n:
        pairs = pairs[:args.n]
    if not pairs:
        raise SystemExit('no null pairs found; check --root and series names')
    U = args.norm
    A = np.array([p[0] for p in pairs]) / U
    B = np.array([p[1] for p in pairs]) / U
    rng = np.random.default_rng(args.seed)
    total_any = 0
    total_up = 0
    total_dn = 0
    stop_sum = 0
    bn = BatchNScore(K=101, lamgrid=100)
    t0 = time.time()
    done = 0
    while done < args.reps:
        b = min(args.batch, args.reps - done)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), (b, len(A)))
        res = bn.run(A, B, signs, alpha_each=args.alpha_each)
        total_any += int((res['stop_any'] > 0).sum())
        total_up += int(res['hit_up'].sum())
        total_dn += int(res['hit_dn'].sum())
        stop_sum += int(res['stop_any'].sum())
        done += b
        print('progress %d/%d any=%d rate=%.4f up=%d down=%d time=%.1fs'
              % (done, args.reps, total_any, total_any/done, total_up, total_dn,
                 time.time() - t0), flush=True)
    print('FINAL reps=%d N=%d any=%d rate=%.4f up=%d rate=%.4f down=%d rate=%.4f mean_stop=%.4f'
          % (args.reps, len(A), total_any, total_any/args.reps,
             total_up, total_up/args.reps, total_dn, total_dn/args.reps,
             stop_sum/args.reps))
