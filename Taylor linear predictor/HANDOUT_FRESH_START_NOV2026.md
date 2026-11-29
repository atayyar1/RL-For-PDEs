# Handout for a fresh session (Nov 23, 2026)

Project folder: `C:\Users\amt35\OneDrive - American University of Beirut\RL For PDEs\Taylor linear predictor`
Ali Tayyar (PhD student, AUB); advisor Joseph Bakarji. Target journal: JCP or SISC. The paper is a pillar of Ali's PhD
applications.

This session should start fresh. The last long session went deep into KS diagnostics and kept trying incremental fixes
(each buying 1.5–2×). Ali wants someone to **step back and look at the problem differently**. Read this, read the
files in §8, then propose a direction before running anything.

---

## 1. How to work with Ali (important)

- **Answers:** short and on topic. Give one recommendation, not a menu of options. Be candid, and don't flip your view
  under pushback.
- **Numbers:** only measured ones. Say "not measured" or "I don't know" otherwise. Check the notebooks and run files
  before quoting.
- **Before acting:** discuss decisions before writing code. Ali runs the notebook cells himself (send full cells in
  chat). Verify in a scratch copy first when it's cheap.
- **CPU:** don't run heavy scratch jobs while Ali is training. Ask first.
- **Math** goes in LaTeX. **Paper prose** uses full researcher-style sentences, not short punchy ones.
- **Fair comparison rule (decided):** every method on the **same dx**, each at its own best dt. Count explicit FD
  over the backward cone and implicit CN over full rows; for our method, count all map points plus pass 1. Move dx
  for all methods together.
- **Exact solution:** allowed in the **training reward only** (changed on Nov 23). Inference must be a-priori (no
  exact solution). If it's used, the reward is the per-point exact bound $|\beta_p||\delta_p|$, never the final error at
  z* (that is cancellation luck). It must be stated in the paper, generalization must be shown on **unseen initial
  conditions**, and the training cost must be reported.
- **Evaluate inside the training range.** Training uses t* = 30–50 on KS, so (25, 80) is extrapolation and doesn't
  count.

## 2. The method

Compute u at one query point z* = (x*, t*) of a time-dependent PDE with as few grid points as possible.

- **Backward map:** from z*, every point p gets a stencil of neighbours on lower time levels, with Taylor weights
  (min-norm, matching the frozen-operator exponential series). Points are expanded latest-t first, down to the known
  IC and walls. A forward pass computes the values, with Picard re-solves for nonlinear PDEs.
- **Influence β (discrete adjoint):** β at z* is 1, and each point passes β_p w_q to its neighbours. This gives the
  exact identity $e(z^*) = \sum_p \beta_p\,\delta_p$ ($\delta_p$ = local error) and the bound $\sum_p|\beta_p\delta_p|$.
- **A-priori score** $s_p$: the Taylor residual of the stencil, evaluated with **guessed** derivatives.
- **Pass 1:** a coarse uniform backward lattice from z* (KS: 3×6) with local polynomial fits, which gives the guess.
  Its points count in the cost.
- **RL (MaskablePPO):** the action is a stencil shape from a menu. The reward per point is
  $-|\beta_p|\,s_p/\mathrm{EPS} - \lambda\cdot\text{new points}/N_{\rm ref}$.
- **Menu (decided Nov 17):** a rule-defined pool, made of every shape in a ±4-column × 1–3-level window that is
  admissible for all u and stable. No greedy menu.
- **Claims planned:** a standalone a-priori goal-oriented method; physical evidence in the policy (characteristics,
  stiffness, β ≈ Green's function); results on 3 PDEs.

## 3. Status per PDE

- **Burgers** (notebook 15):
  - trained, seeds 1, 3, 5 on (25, 37);
  - its baseline sweep was fair (coarse grids, the largest stable dt, cone counting), but **CN is missing** and the
    final Table 2 ratios haven't been collected.
- **Advection-diffusion** (notebook 15.2):
  - trained on 4 queries;
  - DWR-CN at (25, 30): about 2,434 points for 7.2e-4;
  - the agents' final tables haven't been collected.
- **KS** (notebook 15.3): **no RL result that beats the classical methods.** Full details are in
  `KS_DIAGNOSTICS_NOV2026.md`. The essentials:
  1. **On the same dx, the classical methods sit on a grid floor**: CN, RK4 and explicit Euler all reach about
     6.7e-3 at (25, 50) and 4.9e-3 at (25, 40). Our agents are 5–20× above that floor at points similar to CN
     (dt 0.05) and about 10× fewer than explicit FD.
  2. **The placement can beat the floor when the information is accurate.** Greedy with *exact* derivatives
     (a diagnostic) gets 2.7e-3 at (25, 50) and 7.8e-3 at (25, 80).
  3. **The bottleneck is the derivative information** used by the a-priori score. The current score picks a stencil
     only about 14% better than a typical one.
  4. **Refit loop (three passes):** re-fitting the derivatives from computed map values cuts their error from 11–63%
     to 3–10%. Greedy pass 3 with the weight-8 score then reaches **5.6e-3 at (25, 50), beating CN's 6.5e-3**, but
     it's inconsistent (very bad at (15, 40) and (20, 45)).
  5. **The agents never match greedy.** The first one collapsed onto one shape; the two-tower network with shape
     features fixed the collapse but plateaus at about 7e-2. The pass-3 agent sits about 35× behind greedy on its own
     reward. Imitation tests show the state can't predict greedy's fine per-point choices (4–17% accuracy), even with
     an exact-error target.
  6. **Why KS differs from Burgers and advection (measured):**
     - Burgers and advection greedy maps cover 17–33% of the grid; KS maps cover 62–75%, about the whole cone.
     - Stiffness forces wide stencils, and the maps use **every time level**: they can't skip levels.
     - Influence concentrates in all three PDEs (90% of Σ|β| in 6–9% of the grid for advection, 10–13% for Burgers,
       20–27% for KS), so localization isn't the main difference.
  7. **Neighbours and rows** (random stencils, exact data):
     - more **neighbours** is the main lever for the best *stable* stencil: with 5 rows, going from 6 to 10
       neighbours improves it about 36× (most of the gain), with little more from 10 to 12;
     - more rows help only when there are enough neighbours;
     - stencils 2–3 levels deep are viable; 5–8 levels deep are almost never stable.
  8. **An 8-point menu** (117,275 shapes): with greedy it gives modest gains (up to 2.3×), the maps still fill every
     level, and greedy gets slow (each situation needs weights for all 117k shapes).
  9. **Exact-error oracle greedy** (training-only information) is only level with CN overall at the same dx.

## 4. What we believe now (open to challenge)

- On KS, every incremental lever gives 1.5–2×, and we need 5–20× to consistently beat CN at the same dx.
- **The method's advantage appears when the map can be much smaller than the grid** (Burgers, advection). On KS it
  can't: stiffness, wide stencils, and no level skipping.
- **The agent can't learn the fine per-point choices** that make greedy good. RL-for-AMR papers use small actions
  per element (refine or not, or a marking parameter) and leave the fine detail to an estimator. Our 2,178–117k-shape
  action is unusual.
- **Greedy's cost grows with the menu size** (weights for every shape), while the agent's barely does. That's a real
  argument for RL, but it needs timing measurements.

## 5. Ideas not yet tested (don't assume they're right)

- **A new PDE where the map can be much smaller than the grid:** 2D viscous Burgers (the saving should scale like
  the cone volume against the grid volume), or 1D advection–reaction (Fisher–KPP with advection). Run a feasibility
  check first: cone against grid size, then reference map and greedy against CN and FD at the same dx.
- **Adjoint error correction:** $\hat u(z^*) + \sum_p \beta_p \hat\delta_p$ with the signed estimate (Pierce & Giles).
  It needs no new points; test it on existing maps.
- **A residual or score-informed policy** (logits include $-\log|\beta|s$), so that RL learns only the deviations
  from the estimator.
- **Small actions in the AMR style:** RL decides the depth, coarse or fine, or a per-region λ, and the estimator
  picks the exact stencil.
- **A forward particle march** (Ali's idea, Nov 17): pass 1 gives an approximate β; particles march up from the IC
  using computed values, so the derivatives are good by construction. First test: compare pass-1 β with the fine-map β.
- **Stencils that skip the level just below** (to actually save levels on KS), and a sampled 10–12-point menu.
- **For the paper:** turn KS into the honest limitation case. "The method pays off when the map can be much smaller
  than the grid; stiff problems force full-domain maps."

## 6. Literature pointers already found

- **Output-based adaptation:** Venditti & Darmofal (JCP 2002, 2003); τ-estimation (Rubio, Ferrer, Valero, Kompenhans,
  Rueda-Ramírez); Derlaga, PhD thesis, Virginia Tech 2015; DWR (Becker & Rannacher).
- **RL for AMR:**
  - Yang et al. (arXiv 2103.01342; MARL version 2211.00801): their RL beat a ZZ-estimator greedy;
  - Foucart, Charous & Lermusiaux (JCP 2023);
  - Freymuth et al. (NeurIPS 2023; arXiv 2406.08440): per-element rewards against a finer reference;
  - Gillette, Keith & Petrides (arXiv 2207.06339): RL picks the marking parameter.
- **Fair baselines:** McGreivy & Hakim.
- **Learned discretizations trained on reference data:** Bar-Sinai et al. 2019; Kochkov et al. 2021.

## 7. Paper status

`PAPER_HANDOUT.md` describes the paper plan (Overleaf structure, method section first), but it predates everything
in §3–5. Results are not final. Burgers and advection need the fair-comparison tables, including CN.

## 8. Files

- **Notebooks:**
  - `15. Backward Burgers Standalone.ipynb`, `15.2 Backward Advection Standalone.ipynb`, `15.3 Backward KS Standalone.ipynb`;
  - early experiments: `1. linear predictor.ipynb` (weights, neighbours, PDE rows) and `4. Burger.ipynb` (forward
    random rollout).
- **Write-ups:**
  - `KS_DIAGNOSTICS_NOV2026.md`: everything tried on KS, with numbers;
  - `PAPER_HANDOUT.md`, `MAIN.tex`, `HANDOFF_4..7`, `Advisor update Nov 2026.pptx`.
- **Figures in the project folder:**
  - `ks_points_vs_error_all.png`: all methods, same dx, 5 queries;
  - `ks_map_beta.png`: KS maps coloured by β;
  - `ks_error_vs_neighbours.png`;
  - `ks_agent_stencils_now.png`, `ks_vs_classical.png`, `ks_meshes.png`.
- **Runs:**
  - `runs11-17` (rule-menu agents);
  - `runs11-18` (greedy-menu agent);
  - `runs11-19/ks_twotower_seed1` (two-tower agent);
  - `runs11-20/ks_pass3_*` (pass-3 agents).
- **Scratch scripts** (they may be cleared):
  `C:\Users\amt35\AppData\Local\Temp\claude\28f00dc8b2772474\5b3c6435-569e-4130-9d57-a9480d207b62\scratchpad`
  - KS setup chain: `ks_base.py` → `ksg2.py` → `ks_map3.py` → `ks_window.py` → `ks_greedy.py` → `ks_p1.py` → `ks_switch.py`;
  - envs: `ks_tt_env.py` (two-tower env module), `ks_p3_env.py` (pass-3 env, refit guess, weight-8 score);
  - tests: `refine.py` (refit), `exact_imit.py`, `rows_test2.py`, `nbrs_plot.py`, `w8.py` (8-point menu, shapes in
    `w8_shapes.pkl`);
  - the cached refit guesses are in `pass3_guess.pkl`.

## 9. Suggested first task for the new session

Read §1–5 and the KS write-up, then answer one question before touching code:

> **What is the cleanest version of this method that clearly beats the classical methods at the same dx, on at
> least two PDEs, and what single experiment would show it?**

Propose it to Ali and agree on it. Don't continue the KS tuning by default.
