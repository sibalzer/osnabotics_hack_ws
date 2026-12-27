# Biarc motion primitives experiment

**Purpose.** Offline experiment testing whether the local corridor planner
benefits from two joined constant-curvature arcs (29 front curvatures over
0–3 m times 9 rear curvatures over 3–10 m) instead of a single arc, using
the same raster, safety scoring and balancing as the production planner.
The work was scratch tooling, not part of the controller package.

**Result.** The experiment was rejected. On curve stop windows 41.1 % of
frames steered more inward (gate at least 40 %), but outside stops 22.3 %
of frames changed the chosen front curvature by more than 0.1 1/m (gate at
most 5 %, about 4.5x too high). Full-chain median runtime was 21.44 ms
against 19.36 ms for the single-arc baseline (gate under 25 ms). Diagonal
identity with the baseline was exact on 1350/1350 frames.

**Status.** Not adopted. The extra candidate freedom changed everyday
steering rather than only stop situations. Kept for reference; the scripts
depend on local recordings and are not runnable standalone.
