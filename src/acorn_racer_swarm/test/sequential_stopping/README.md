# Sequential stopping proofs — own numpy implementations

Own implementations of two sequential tests for paired candidate-vs-reference
scores, used to decide *early* whether to stop evaluating a candidate
configuration. Both tests are consumed pair-by-pair (`step(ref, cand)`), which
matches the way paired evaluation runs are produced (one candidate run vs the
mean of its reference runs).

**No third-party code is included in this folder.**

- **N-SCORE** — own numpy implementation of the published formulas (Snyder
  et al., arXiv:2603.13616, Algorithm 1, Appendices A–C). The official
  N-SCORE repository is unlicensed and was **not** copied.
- **STEP-style boundary** — own synthesis of a sequential binomial
  (paired-sign) rejection boundary by exact dynamic programming under the
  randomization null (independent fair coin per pair) with a uniform
  per-trial risk budget (cumulative spending ≤ n·α/Nmax). The official STEP
  repository (CC BY-NC 4.0) was **not** copied.

## Files

| File | Purpose |
| --- | --- |
| `methods.py` | `NScoreTest`, `MirroredNScore`, `StepSignTest` (core tests; `python3 methods.py` runs a no-data self-check) |
| `data.py` | Loads per-run results from an **external** results tree; pairing helpers and paired statistics (CLI: `--root`, `--series`, `--pairs`) |
| `cases.py` | Builds the paired case dict from a JSON spec (inline arrays or a pairing directive against the external tree); small synthetic demo set |
| `experiment.py` | Runs all four test variants per case, block-16 run accounting, acceptance summary (CLI: `--cases` / `--demo`, `--norm`, `--alpha`, `--out`) |
| `mc.py` | Vectorized N-SCORE Monte-Carlo null calibration on paired null data (CLI, external input) |
| `mc_run.py` | Parallel driver for the N-SCORE Monte-Carlo run (one process per seed block) |
| `step_mc.py` | Self-contained STEP Monte-Carlo null calibration (no external data) |

## Data contract (external input — not part of this package)

The raw recordings are **not** shipped with this package; nothing here
hard-codes series names, seeds or result paths. Expected layout under a
user-supplied results root:

```
<root>/<series name>/run_NN/summary.json    runs[0].{score, progress_m, ...}
<root>/<series name>/cfg/run_NN.json        runs[0].{seed, track_length}
```

`score` falls back to `progress_m` when the summary carries no score. Pairing
modes (implemented in `data.py`): `seed` (candidate run vs mean of the
reference runs sharing its seed), `index` (run_i vs run_i, seeds must match),
`same` (one reference series, run_i vs run_i, seed and length must match),
`seed_mean` (candidate run vs mean of all reference reps with its seed).

### Case spec (JSON)

`experiment.py --cases spec.json` consumes a dict mapping case labels to:

```json
{
  "case_a": {
    "desc": "192 seed-aligned pairs, candidate vs reference mean",
    "nmax": 192,
    "adopt": true,
    "role": "candidate",
    "sensitivity": false,
    "diffs": [ /* candidate - reference */ ],
    "cand":  [ /* candidate scores   */ ],
    "ref":   [ /* reference scores   */ ]
  },
  "pairing_example": {
    "desc": "built from an external results tree",
    "pairing": { "mode": "seed", "cand": "candidate series", "refs": ["ref series 1", "ref series 2"] },
    "adopt": false,
    "role": "candidate"
  },
  "null_a": { "role": "null", "nmax": 96, "adopt": null,
              "diffs": [], "cand": [], "ref": [] }
}
```

`nmax` is optional (defaults to the number of pairs) and must match it.
`adopt` is the decision of the fixed (non-sequential) adoption rule for the
case; `role: "null"` marks null controls; `sensitivity: true` excludes a case
from the acceptance summary. A spec may also carry only a `pairing` directive
(with `--root` pointing at the external tree) instead of the arrays.

## Usage (relative paths, from this folder)

```bash
python3 methods.py                    # self-check, no data
python3 experiment.py --demo          # full pipeline on a small synthetic case set
python3 experiment.py --cases my_spec.json            # real paired data
python3 experiment.py --cases spec_pairing.json --root <results root>
python3 data.py --root <results root> --series <name> --pairs seed:<cand>:<ref1>,<ref2>
python3 step_mc.py --nmax 192 --reps 10000            # STEP null calibration, no data
python3 mc.py --root <results root> --series-a <refA> --series-b <refB> --reps 1000
python3 mc_run.py --root <results root> --series-a <refA> --series-b <refB> --reps 10000
```

### Normalization

N-SCORE bins scores into [0, 1]; rewards are rescaled by an a-priori upper
bound `U` (CLI `--norm`, default 540 = maximum achievable total reward of the
source task, i.e. speed cap 3 m/s times the 180 s episode horizon). The value
is task-specific and overridable.

## Results (own study, 2026-12)

Setup: five pre-registered candidate cases plus three null controls
(two independent repetitions of one configuration, a second configuration
pair, and a loop-style configuration pair), paired by seed/run index as
described above; 288-pair extension of case_b used as sensitivity only.
Fixed rule: *adopt iff paired mean > 0 and paired t ≥ 2*. Runs are scheduled
in blocks of 16, so a stop step is rounded up to the next full block for the
savings figures.

| case | n | mean diff | t | fixed rule | N-SCORE (stop) | N-SCORE split (stop) | STEP (stop) | STEP split (stop) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case_a | 192 | +10.25 | +3.14 | adopt | – (max M 5.26 < 20) | – | adopt @101 | adopt @105 |
| case_b | 192 | +4.79 | +1.14 | no | – (max M 1.05) | – | adopt @57 | adopt @64 |
| case_c | 32 | −41.47 | −1.34 | no | – (max M 1.50 down) | – | – | – |
| case_d | 32 | −151.85 | −5.81 | no | accept_null @17 | accept_null @20 | accept_null @21 | accept_null @22 |
| case_e | 48 | −6.15 | −0.34 | no | – (max M 0.90) | – | accept_null @8 | accept_null @8 |
| case_b_ext | 288 | +2.46 | +0.66 | no (sensitivity) | – | – | adopt @63 | adopt @65 |
| null_a | 96 | −3.21 | −0.42 | – | – | – | accept_null @26 | accept_null @28 |
| null_b | 96 | +4.79 | +0.59 | – | – | – | – | – |
| null_c | 32 | +21.98 | +0.99 | – | – | – | – | – |

Run savings over the five candidate cases (block-16 rounding): N-SCORE 0.0
(both variants), STEP 0.35 (both variants; mean-stop savings 0.45–0.47).

Monte-Carlo null calibration, 10,000 fair-coin sign-flip replications
(N-SCORE on the combined 192-pair null; STEP on synthetic fair-coin sequences):

| test | configuration | any stop | up | down |
| --- | --- | --- | --- | --- |
| N-SCORE | α_each = 0.05 (unsplit) | 0.28 % | 0.15 % | 0.13 % |
| N-SCORE | α_each = 0.025 (split) | 0.03 % | 0.02 % | 0.01 % |
| STEP | nmax = 192, unsplit | 9.51 % | 4.56 % | 4.95 % |
| STEP | nmax = 192, split | 4.71 % | 2.35 % | 2.36 % |
| STEP | nmax = 96, unsplit / split | 9.58 % / 4.79 % | – | – |
| STEP | nmax = 48 / 32, split | 5.17 % / 5.10 % | – | – |

STEP's overall size is ≈ α per direction (split) or ≈ 2α (unsplit, two
independent directions), as designed by the uniform risk budget; the
N-SCORE martingale is far below its nominal rate on this empirical null
(conservative here).

### Verdict

**Acceptance criterion (decision equivalence with the fixed rule on all five
pre-registered candidate cases) missed for both tests on this data set:**

- N-SCORE (α = 0.05, unsplit and split): fails to reject even in case_a, the
  one case the fixed rule adopts (maximum martingale 5.26 vs cutoff 20) —
  underpowered at this effect size and normalization; 0/3 null triggers.
- STEP-style boundary (both variants): adopts case_a early (stop ≈ 101–105 of
  192) but also adopts case_b, where the fixed rule does not adopt; 1/3 null
  triggers (null_a).

So the sequential tests are kept as a reference implementation and calibration
study; they do not yet replace the fixed paired-t rule on this data.
