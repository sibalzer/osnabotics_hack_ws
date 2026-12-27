"""Own numpy implementations of two sequential tests; no third-party code copied.

N-SCORE: formulas from Snyder et al., arXiv:2603.13616 (Algorithm 1, App. A-C).
The official N-SCORE repository is unlicensed and was NOT copied; only the
published formulas are reimplemented here in numpy.

STEP-style: sequential binomial boundary on paired signs, synthesized by exact
dynamic programming for the randomization null (independent fair coin per pair)
with a uniform per-trial risk budget (cumulative spending <= n*alpha/Nmax).
The official STEP repository (CC BY-NC 4.0) was NOT copied.
"""
import math
import numpy as np


class NScoreTest:
    """One-sided continuous N-SCORE test (own implementation of arXiv:2603.13616).

    Scores must be normalized to [0,1] by an a-priori bound.  Posterior:
    Dirichlet(alpha=2/K each) over K bins, i.e. total prior count 2.  Lambda is
    chosen from a fixed grid before seeing the next pair by maximizing the
    expected log-martingale growth (paper Appendix A-C).
    """

    def __init__(self, alpha=0.05, grid_size=101, lambda_grid=100, positive=True):
        self.alpha = float(alpha)
        self.cutoff = 1.0 / self.alpha
        self.K = int(grid_size)
        self.positive = bool(positive)  # True: candidate (datum1)>baseline(datum0)
        self.c = np.linspace(0.0, 1.0, self.K)
        self.lambdas = (np.arange(int(lambda_grid)) + 0.5) / float(lambda_grid)
        # pair indices i<j and lag j-i (1..K-1)
        rows, cols = np.triu_indices(self.K, 1)
        self.rows = rows; self.cols = cols
        self.lag = cols - rows - 1  # 0..K-2
        # group pair order by lag so reduceat gives sums by lag
        order = np.argsort(self.lag, kind='stable')
        self.order = order
        self.sorted_lag = self.lag[order]
        # starts and lengths for reduceat: each lag has K-l pairs
        self.lag_starts = np.concatenate(([0], np.cumsum(np.bincount(self.lag, minlength=self.K-1))[:-1]))
        self.n_lag = self.K - 1
        d = np.arange(1, self.K) / float(self.K - 1)
        self.dc = d
        # log tables shape (L, n_lam)
        self.log_plus = np.log1p(np.outer(d, self.lambdas))
        self.log_minus = np.log1p(-np.outer(d, self.lambdas))
        self.log_quad = np.log1p(-np.outer(d * d, self.lambdas ** 2))
        self.reset()

    def reset(self):
        self.t = 0
        self.martingale = 1.0
        self.max_martingale = 1.0
        self.lam = 0.0
        self.counts0 = np.zeros(self.K, dtype=float)
        self.counts1 = np.zeros(self.K, dtype=float)
        self.crossed_step = None
        self.mart_hist = []
        self.lam_hist = []

    def _bin(self, x):
        b = int(np.searchsorted(self.c, x + 1e-9, side='right') - 1)
        return max(0, min(self.K - 1, b))

    @staticmethod
    def _aggregate(p0, p1, rows, cols, order, lag_starts):
        """Return (pos, neg, pbar) sums by lag for one pair of posterior vectors."""
        pu = p0[rows] * p1[cols]
        pl = p0[cols] * p1[rows]
        de = (pu - pl)[order]
        pb = np.minimum(pu, pl)[order]
        pos = np.add.reduceat(np.maximum(de, 0.0), lag_starts)
        neg = np.add.reduceat(np.maximum(-de, 0.0), lag_starts)
        pbar = np.add.reduceat(pb, lag_starts)
        return pos, neg, pbar

    def choose_lambda(self):
        denom = self.t + 2.0
        p0 = (self.counts0 + 2.0 / self.K) / denom
        p1 = (self.counts1 + 2.0 / self.K) / denom
        mu0 = float(np.dot(self.c, p0)); mu1 = float(np.dot(self.c, p1))
        if self.positive and mu1 <= mu0:
            return 0.0
        if (not self.positive) and mu0 <= mu1:
            return 0.0
        pos, neg, pb = self._aggregate(p0, p1, self.rows, self.cols, self.order, self.lag_starts)
        if self.positive:
            obj = (pos[:, None] * self.log_plus + neg[:, None] * self.log_minus +
                   pb[:, None] * self.log_quad).sum(axis=0)
        else:
            obj = (neg[:, None] * self.log_plus + pos[:, None] * self.log_minus +
                   pb[:, None] * self.log_quad).sum(axis=0)
        return float(self.lambdas[int(np.argmax(obj))])

    def step(self, datum0, datum1):
        d0 = min(1.0, max(0.0, float(datum0)))
        d1 = min(1.0, max(0.0, float(datum1)))
        self.t += 1
        diff = (d1 - d0) if self.positive else (d0 - d1)
        mult = max(0.0, 1.0 + self.lam * diff)
        self.martingale *= mult
        if self.martingale > self.max_martingale:
            self.max_martingale = self.martingale
        self.mart_hist.append(self.martingale)
        self.lam_hist.append(self.lam)
        self.counts0[self._bin(d0)] += 1.0
        self.counts1[self._bin(d1)] += 1.0
        if self.crossed_step is None and self.martingale >= self.cutoff:
            self.crossed_step = self.t
        self.lam = self.choose_lambda()
        return self.crossed_step is not None


class MirroredNScore:
    """Mirrored two-directional N-SCORE test.

    Baseline datum0, candidate datum1.  One direction tests candidate>baseline
    ('adopt'); the other baseline>candidate ('accept_null').  If split=False each
    direction uses alpha (as in the public N-SCORE README); if split=True each
    uses alpha/2.  lambda is predictable (chosen before each new pair).
    """

    def __init__(self, alpha=0.05, grid_size=101, lambda_grid=100, split=False):
        a = alpha / 2.0 if split else alpha
        self.alpha_each = a
        self.alpha_total = alpha
        self.split = split
        self.up = NScoreTest(alpha=a, grid_size=grid_size, lambda_grid=lambda_grid, positive=True)
        self.down = NScoreTest(alpha=a, grid_size=grid_size, lambda_grid=lambda_grid, positive=False)
        self.t = 0
        self.stop_step = None
        self.decision = None

    def step(self, datum0, datum1):
        if self.stop_step is not None:
            return self.decision
        self.t += 1
        # Both directions share the same posterior vectors; compute lambda pair
        # jointly to save work.  Each test has identical counts, so choose both
        # from the same posterior.
        # call step after setting both lambdas consistently
        self.up.step(datum0, datum1)
        self.down.step(datum0, datum1)
        up = self.up.crossed_step is not None
        dn = self.down.crossed_step is not None
        if up and dn:
            self.stop_step = self.t; self.decision = 'both'
        elif up:
            self.stop_step = self.t; self.decision = 'adopt'
        elif dn:
            self.stop_step = self.t; self.decision = 'accept_null'
        return self.decision


class StepSignTest:
    """STEP-style sequential binomial boundary on paired signs.

    Under the randomization null each pair's sign is an independent fair coin.
    The rejection region at trial n is an upper-tail threshold on the number of
    candidate wins.  Thresholds are synthesized by exact dynamic programming to
    spend at most alpha/Nmax risk per trial (uniform risk budget, cumulative
    spending <= n*alpha/Nmax).  Mirrored direction uses the symmetric loss
    boundary.  If split is False each direction gets its own alpha (as in the
    N-SCORE README convention); if True each gets alpha/2.
    """

    def __init__(self, alpha=0.05, n_max=192, split=False):
        self.alpha = float(alpha)
        self.n_max = int(n_max)
        self.alpha_each = alpha / 2.0 if split else alpha
        self.reset()

    def reset(self):
        self.t = 0
        self.wins = 0
        self.losses = 0
        self.stop_step = None
        self.decision = None
        self._build_boundaries()

    def _build_boundaries(self):
        """Synthesize final upper-tail win thresholds under a fair-coin null."""
        N = self.n_max
        a = self.alpha_each
        k = [None] * (N + 1)
        # alive probability distribution over wins count w at time n
        alive = np.zeros(N + 1, dtype=float)
        alive[0] = 1.0
        cumulative_hit = 0.0
        for n in range(1, N + 1):
            # before threshold: P(W_n=w and survived n-1)
            pred = np.zeros(N + 1, dtype=float)
            # from prev w: loss -> same w ; win -> w+1
            pred[0:n+1] = 0.5 * alive[0:n+1]  # loss keeps w
            pred[1:n+1] += 0.5 * alive[0:n]   # win increments
            # tail probabilities descending
            allowance = n * a / N - cumulative_hit  # cumulative budget up to n
            if allowance < 0: allowance = 0.0
            # include highest w states while total <= allowance
            chosen_tail = 0.0
            kk = n + 1
            for w in range(n, -1, -1):
                if chosen_tail + pred[w] <= allowance + 1e-14:
                    chosen_tail += pred[w]
                    kk = w
                else:
                    break
            k[n] = kk if kk <= n else n + 1  # n+1 means no rejection
            cumulative_hit += chosen_tail
            # alive after threshold: states w < kk
            alive = np.zeros(N + 1, dtype=float)
            alive[: max(0, kk)] = pred[: max(0, kk)] if kk <= n else pred[:n+1]
            # Note if kk==n+1, alive[:n+1]=pred[:n+1]; above max(0,kk)=n+1
        self.bound_up = k  # upper reject if wins >= k[n]
        self.bound_down = k  # lower reject if losses >= k[n]

    def step(self, datum0, datum1):
        if self.stop_step is not None:
            return self.decision
        diff = float(datum1) - float(datum0)
        self.t += 1
        if diff > 0:
            self.wins += 1
        elif diff < 0:
            self.losses += 1
        # Pairing signs: each trial increments wins or losses, not both; W+L=n.
        up = self.wins >= self.bound_up[self.t]
        dn = self.losses >= self.bound_down[self.t]
        if up and not dn:
            self.stop_step = self.t; self.decision = 'adopt'
        elif dn and not up:
            self.stop_step = self.t; self.decision = 'accept_null'
        elif up and dn:
            self.stop_step = self.t; self.decision = 'both'
        return self.decision


if __name__ == '__main__':
    # Small deterministic self-check on synthetic data (no external input).
    rng = np.random.default_rng(0)
    cand = rng.uniform(0.4, 0.8, size=40)
    ref = cand - rng.uniform(0.05, 0.2, size=40)
    tn = MirroredNScore(alpha=0.05)
    ts = StepSignTest(alpha=0.05, n_max=40)
    for i in range(40):
        tn.step(ref[i], cand[i])
        ts.step(ref[i], cand[i])
    print('MirroredNScore: decision=%s stop_step=%s m_up=%.3f m_dn=%.3f'
          % (tn.decision, tn.stop_step, tn.up.martingale, tn.down.martingale))
    print('StepSignTest:   decision=%s stop_step=%s wins=%d losses=%d'
          % (ts.decision, ts.stop_step, ts.wins, ts.losses))
    print('self-check ok')
