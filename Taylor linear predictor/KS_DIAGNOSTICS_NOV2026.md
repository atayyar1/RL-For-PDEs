# KS (notebook 15.3): what we tried, Nov 18–21, 2026

All numbers below are measured. The exact solution was used only to report the error and the exact bound
$\sum_p |\beta_p \delta_p|$, never in a reward.

**Setup:** KS with $L = 22$, nx 50, dt 0.05, 2 wall columns. Training is multi-query on
(25, 50), (15, 40), (35, 40), (25, 30), with $t^*$ = 30–50. The evaluation queries are inside that range: the training
ones and the held-out (25, 40), (20, 45), (30, 35). (25, 80) is extrapolation, so it is no longer used to judge.

**Comparison rule (decided Nov 19):** every method runs on the **same dx** (nx 50), each at its best dt. Explicit FD
is counted over the backward cone, implicit CN over full rows. For our method we count all map points plus pass 1.

---

## 1. Classical baselines (second-order central FD, same IC and walls, nx 50)

| z* | explicit RK4 (dt 0.005, the stability limit) | CN (dt 0.05) | CN (dt 0.25) |
|---|---|---|---|
| (25, 50) train | 22,913 pts, 6.7e-3 | 2,300 pts, 6.5e-3 | 460 pts, 2.0e-3 |
| (15, 40) train | 18,313 pts, 5.2e-2 | 1,840 pts, 5.3e-2 | 368 pts, 7.6e-2 |
| (25, 40) held-out | 18,313 pts, 4.9e-3 | 1,840 pts, 4.7e-3 | 368 pts, 7.1e-4 |
| (20, 45) held-out | 20,613 pts, 6.1e-3 | 2,070 pts, 6.5e-3 | 414 pts, 1.6e-2 |
| (30, 35) held-out | 16,013 pts, 4.2e-4 | 1,610 pts, 4.2e-4 | 322 pts, 7.2e-4 |

- **Spectral ETDRK4 on periodic KS:** about 80–120 points for 1e-2 to 1e-4 at (25, 50). It is out of scope: a global method,
  mentioned in the paper as a scope statement.
- **Mistakes I made, now corrected:**
  1. The first explicit-FD sweep used only small time steps.
  2. A comparison used a coarser grid for FD (nx 26).

  Both are replaced by the same-dx rule above.

## 2. The first rule-menu agent (2,178 shapes): why it failed

- Old agent (seed 1, `runs11-17/nb17_ks_menu_multi_z25-50_eps1e-03_seed1_pass1`): best return −53.7, error 5.6e-2 at (25, 50).
- **It ignored its state.** In 2,035 of 2,119 decisions (96%) it picked the same shape: −4, −1, 0, 2, 4 on the level
  below, plus +1 two levels below. Used everywhere, that one shape gives the same return as the agent (−53.6). The best
  fixed shape gets −43.6. Greedy, which varies its choice with the state, gets −1.7.
- **Network diagnosis:**
  - 82% of the input was a 2,178-wide bookkeeping block; the 15 physical numbers were drowned out;
  - the first layer looked untrained (the same weight norm for every input, including the constant ones);
  - the hidden tanh units were saturated;
  - the policy was almost uniform over about 2,000 shapes (median probability of the chosen action 0.036), and the
    choice came from a fixed bias per shape.
- **Greedy-menu test** (1,323 shapes, the ones greedy used): best return −58.7, error 8.2e-2. No better, as expected,
  since the menu barely shrank.
- **Imitation test** (supervised, predicting greedy's choice from the state): 4–5% accuracy on a held-out query. Even a
  perfect in-sample copy rolls out at −94. Greedy uses 781 different shapes in 1,733 decisions.

## 3. Simpler state, shape-feature network (the "two-tower" agent)

- **State:** 16 physical numbers (log|β|, position, distances to the walls, u and the asinh-scaled derivatives up to
  the 6th, points so far, pending points and their β, mean depth) plus each shape's new points.
- **Action:** still one of the 2,178 shapes, with $\text{logit}_k = h(\text{state})\cdot e(\text{features}_k) + c(\text{state})\cdot\text{new}_k$.
  The shape features are 16 numbers: the sorted offsets, shift, spread and depth.
- Run: `runs11-19/ks_twotower_seed1`, 10 environments, stopped at about 8.3M steps (flat after about 4M).
- **Result:** the collapse is fixed (30–50 shapes used, the most-used under 40%), and it beat the old best return
  within 2M steps (final −42). Error at (25, 50): about 7e-2, exact bound about 0.08.
- **Correction to my earlier claim:** this was not score exploitation. The exact bound fell 5× (0.45 → 0.08) during
  training. The early low errors were cancellation luck between points.

## 4. λ sweep (greedy, the current score)

| z* | λ | total points | error | exact bound |
|---|---|---|---|---|
| (25, 50) | 0.01 | 2,172 | 9.4e-2 | 0.154 |
| (25, 50) | 1 | 1,846 | 8.7e-2 | 0.143 |
| (25, 50) | 1000 | 1,230 | 5.5e-2 | 0.154 |
| (25, 80) | 0.01 | 3,608 | 2.2e-1 | 0.437 |
| (25, 80) | 1000 | 2,270 | 2.0e-1 | 0.469 |

The error does not depend on the number of points: λ can halve the points but cannot lower the error. Greedy's own
estimate $\sum|\beta| s$ is 200–300× below its exact bound.

## 5. Score diagnostics: where the error comes from

**Per point**, over all admissible shapes at 120 points of greedy's map at (25, 50). The best shape is about 1,000×
better than a typical one.

| score | pick's true error / typical shape (median) | corr(log score, log true error) |
|---|---|---|
| current (signed, weight ≤ 6, guessed derivatives) | 0.86 | 0.19 |
| all terms absolute | 0.82 | 0.25 |
| split: weight ≤ 4 signed, the rest absolute | 0.39 | 0.36 |
| exact derivatives, weight ≤ 6 (diagnostic) | 0.33 | 0.66 |
| exact derivatives, weight ≤ 8 (diagnostic) | 0.15 | 0.86 |

**Greedy maps:**

| z* | score | total points | error | exact bound |
|---|---|---|---|---|
| (25, 50) | current | 1,850 | 9.2e-2 | 0.145 |
| (25, 50) | split ≤ 4 | 2,147 | 6.0e-2 | 0.083 |
| (25, 50) | exact derivatives, weight ≤ 8 (diagnostic) | 1,910 | **2.7e-3** | 0.020 |
| (25, 80) | current | 3,308 | 2.1e-1 | 0.43 |
| (25, 80) | exact derivatives, weight ≤ 8 (diagnostic) | 3,382 | **7.8e-3** | 0.079 |

**Finding:** with accurate derivatives, the placement beats CN and explicit FD at equal points. The bottleneck is the
derivative information, not the placement.

**Literature, for the paper:** output-based adaptation estimates the local error by applying the discrete operator to a
reconstruction of an approximate solution (τ-estimation: Rubio, Ferrer, Valero, Kompenhans; Venditti & Darmofal;
Derlaga, Virginia Tech 2015), weighted by an adjoint (DWR, Becker & Rannacher). The reconstruction must be more accurate
than the scheme. I found no source that treats sign cancellation inside one point's residual.

## 6. Denser pass 1 (greedy)

The current pass 1 is a 3×6 lattice with a degree-6 fit. A 2×2 lattice costs 5× more pass-1 points. A degree-8 fit
on the sparse lattice overfits: its derivatives get worse.

| pass 1 (pass-1 points at (25, 50)) | derivative error, 3rd–6th | best greedy, (25, 50) | best greedy, (25, 80) |
|---|---|---|---|
| 3×6, degree 6 (111) | 11–12% | 6.0e-2 (split ≤ 4) | 1.4e-1 (split ≤ 4) |
| 3×6, degree 8 (111) | 20–26% | 5.7e-2 | 1.7e-1 |
| 2×4, degree 8 (247) | 12–20% | 6.0e-2 | 1.4e-1 |
| 2×2, degree 8 (523) | 6–10% | 4.6e-2 (weight-8 signed) | 1.5e-1 |
| 2×2, degree 6 (523) | 4–6% | 5.8e-2 | 1.3e-1 |

A denser pass 1 buys at most about 2×.

## 7. Refinement loop (Bakarji's passes): refit the derivatives from the computed map

The loop: pass 1 → map → refit the derivatives (local degree-8 fits of the map's computed values) → rebuild.

**Bug found and fixed:** fits with too few computed points nearby extrapolated wildly (u up to 12, and −225 at
(15, 40)). The refit now updates a point only if its fit points lie on both sides of it within 8 columns. The results
below are after the fix where stated. The earlier refinement-loop numbers were partly affected.

**Refit derivatives:** 3–10% error on the 3rd to 8th derivatives at most queries, against 11–63% from pass 1.

**Three passes** (pass 2 by the two-tower agent → refit → pass 3 by greedy with the weight-8 signed score), after the fix:

| z* | total points | error | exact bound | CN (dt 0.05) |
|---|---|---|---|---|
| (25, 50) train | 2,231 | **5.6e-3** | 0.13 | 6.5e-3 (2,300 pts) |
| (25, 40) held-out | 1,728 | 1.1e-2 | 0.068 | 4.7e-3 (1,840 pts) |

**Before the fix** (all 5 queries, best score per query):

| z* | total points | error |
|---|---|---|
| (25, 50) | 2,229 | 9.0e-3 |
| (25, 40) | 1,737 | 1.05e-2 |
| (30, 35) | 1,498 | 9.8e-4 |
| (20, 45) | 1,999 | 7.5e-2 |
| (15, 40) | 1,766 | 1.5e-1 |

At (15, 40), the agent's pass 2 alone gave 3.0e-2, better than CN (5.3e-2), but its bound is 0.46.

- One refit loop is enough: a second loop never helped.
- **Greedy pass 3 beats CN at (25, 50)** at slightly fewer points, and RK4 with 10× fewer points. Its bound is about
  23× the error, so part of the gain is real cancellation that the accurate signed score finds.

## 8. Pass-3 agent training (weight-8 signed score, refit guesses)

- **Warm start** from the two-tower agent (`runs11-20/ks_pass3_seed1`): no change in 800k steps. The policy was almost
  deterministic (median top-action probability 0.92), so it barely explored.
- **Fresh start** (`runs11-20/ks_pass3_fresh_seed1`): stopped at about 5.4M steps, flat from about 2M.

| z* | pass-3 agent at 5M: points / error / return | greedy pass 3, same env: points / error / return | CN |
|---|---|---|---|
| (25, 50) | 2,251 / 6.0e-2 / −82 | 2,231 / 5.6e-3 / −2.5 | 6.5e-3 |
| (25, 40) | 1,754 / 3.6e-2 / −45 | 1,728 / 1.1e-2 / −2.0 | 4.7e-3 |

The agent sits about 35× behind greedy on its **own reward**. The reward points the right way (greedy follows it and
gets the low error); the agent cannot learn greedy's fine per-point choices.

## 9. Where we stand

1. **What works:** three passes with refit derivatives and the weight-8 signed score. With greedy as the pass-3 rule it
   reaches CN level at (25, 50), and stays within about 2.3× of CN at (25, 40).
2. **What doesn't:** the RL agent can't match greedy's choices. The two-tower agent and the pass-3 agent both plateau
   at about 3–6e-2.
3. **The open question:** how to give the agent greedy-quality decisions without searching every shape at every point.
   Ali does not want greedy-style search inside the method.
4. **Against explicit FD at the same dx:** our best agent uses about 10× fewer points, with 2–8× the error.

## Files (scratch, not in the project)

`C:\Users\amt35\AppData\Local\Temp\claude\28f00dc8b2772474\5b3c6435-569e-4130-9d57-a9480d207b62\scratchpad`

- **Baselines:** `ks_fd.py`, `classical_q.py`
- **Agent diagnostics:** `trace.py`, `fixed.py`, `imit.py`, `statediag.py`
- **Two-tower agent:** `ks_twotower.py`, `ks_tt_env.py`, `tt_train10.py`
- **Score and pass-1 tests:** `lamsweep.py`, `diag_score.py`, `p1test.py`
- **Refinement loop:** `refine.py`, `check3.py`
- **Pass-3 agent:** `prep_pass3.py` (the refit guesses, in `pass3_guess.pkl`), `ks_p3_env.py`, `tt_train_p3f.py`
- **Figures in the project folder:** `ks_vs_classical.png`, `ks_meshes.png`, `ks_agent_stencil.png`, plus the
  per-decision trace `ks_agent_trace_z25-50.csv`.
