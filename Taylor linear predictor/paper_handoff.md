# Paper handoff: writing the Results section

*Written 2026-11-29 for a new chat. Project folder: `C:\Users\amt35\OneDrive - American University of Beirut\RL For PDEs\Taylor linear predictor`.*
*Author: Ali Tayyar (PhD student, AUB). Advisor: Joseph Bakarji.*

**How to read this file.** Every number below has a tag that says where it comes from:

- **[V]**: verified. I re-read it from a saved notebook output or a run file on 2026-11-29. The source is named.
- **[C]**: from a chat record or a memory note. It was measured at the time, but I did not re-check it today. Re-measure it before it goes into the paper.
- **[P]**: planned or only discussed. Nothing has been measured.

If a number is not given, it was not computed. Do not fill the gap with an estimate (see §5.4).

---

## 1. What the paper asks

### 1.1 Research question
Can a reinforcement-learning agent build the discretization for one quantity of interest, the value $u(\mathbf z^*)$ of a time-dependent PDE at a single space–time point $\mathbf z^*=(x^*,t^*)$, so that it reaches the accuracy of classical schemes with fewer evaluated grid values? The discretization is built backward from $\mathbf z^*$, stencil by stencil, and no mesh of the whole domain is formed.

### 1.2 The contribution we agreed to claim (Introduction P4–P5)
1. **The discretization as a sequence of decisions.** Discretizing for a quantity of interest is a sequence of local choices, one stencil at a time.
2. **Exact credit assignment.** A discrete adjoint, the influence $\beta_p$, gives the exact contribution of each choice to the error:
   $$e(\mathbf z^*)=\sum_p\beta_p\,\delta_p .$$
   This turns a terminal objective into a reward for each decision. Credit assignment is the difficulty that the RL-for-AMR papers name (Yang et al. 2023; Freymuth et al. 2023).
3. **The method.** A backward map from $\mathbf z^*$ with PDE-constrained Taylor (GFDM-type) weights. The agent chooses only the geometry of each stencil, not the weights.
4. **Physical evidence.** The learned policy recovers structure it was never given: the influence follows the backward characteristic (Burgers), and on Kuramoto–Sivashinsky (KS) it chooses wide stencils. **The KS part is unconfirmed** (see §3.4).

### 1.3 What the experiments need to show
- **(a) Cost–accuracy.** At equal cost (McGreivy & Hakim 2024 rules), the learned maps beat classical explicit schemes: lower error at the same number of points, or the same error with fewer points.
  - Compare at the same $\Delta x$; each baseline runs at its own best $\Delta t$.
  - Use held-out queries.
- **(b) RL against simpler rules.** The agent must do better than the fixed wide-5 map and than the menu with no learning. Greedy is the internal gauge (see §5.1).
- **(c) Physical structure.** Show the characteristic alignment, with a null control.
- **(d) Generalization** to unseen queries. Report interpolation inside the training $t^*$ range separately from extrapolation.
- **(e) Honest limits.** KS, and the 1D setting.

### 1.4 Which manuscript draft is the latest
- **The latest text is in Ali's Overleaf project, not on disk.**
  - Since Nov 23, Ali has pasted rewritten Introduction and Methods paragraphs into Overleaf, many of them from snippets I sent in chat.
  - The local file `paper_ncs/Paper.tex` (225 lines) is **older**. It still has the NCS layout, unnumbered sections, and Results before Methods, and several Methods paragraphs have since been replaced (see §2.3).
  - **Ask Ali for the current Overleaf `.tex` before writing anything.**
- **Line 1 of the local `Paper.tex` is a stray sentence before `\input{preamble}`** (the menu sentence, pasted at the top by mistake). If it is also in Overleaf, it must be removed.
- **Other files:**
  - Older drafts: `paper/` (`body.tex`, `sec4_mdp.tex`, `tab_hyper.tex`, `paper_fig_*.py`). They predate the two-pass method.
  - Plans: `PAPER_HANDOUT.md` and `HANDOUT_FRESH_START_NOV2026.md`.
  - KS record: `KS_DIAGNOSTICS_NOV2026.md`.

---

## 2. Where the manuscript stands

### 2.1 The argument of the Introduction (six paragraphs)
1. **P1.** Accuracy against cost is decided by where a method places its points. A uniform grid ignores transport, diffusion and stiffness.
2. **P2.** AMR and goal-oriented DWR (Becker–Rannacher; Giles–Süli) are rigorous but a posteriori. They work on a full-domain mesh, with a solve–estimate–mark–refine loop.
3. **P3.** Learned discretizations (Bar-Sinai 2019; Kochkov 2021), neural surrogates, RL for closures (Novati 2021) and RL-AMR (Yang 2023; Freymuth 2023). Credit assignment is the central difficulty, and the decisions are still made on a full mesh. Learned PDE solvers often shrink against strong baselines (McGreivy & Hakim 2024).
4. **P4 (main claim).** The discretization is a sequence of local choices. The discrete adjoint gives exact credit through $e=\sum\beta_p\delta_p$; only the local errors have to be estimated. Ali asked to soften the sentences about estimation "a priori, without access to the exact solution", and that phrase was removed. This depends on the reward decision in §5.2.
5. **P5.** The most local quantity, $u(\mathbf z^*)$:
   - the backward construction, with Taylor weights constrained by the PDE;
   - no full-domain mesh;
   - a contrast with Monte Carlo, walk-on-spheres, deep BSDE/MLP and characteristic methods, which need special structure.
6. **P6.** The test problems and the headline result. The headline result is still `\TODO{headline result}`.
   - P6 currently names "the dual-weighted residual method and, for KS, an exponential time-differencing spectral solver" as comparators. Whether those comparisons stay depends on §5.3.
   - The characteristic claim cites "within 0.3 grid cells" **[C]**. That number is from the Nov 2026 advisor slides (slide 19): the multi-query agent of the **old** notebook 14.1, with the LW guess and a greedy menu. It must be re-measured on the final agent. The source comment in `Paper.tex` says so.

### 2.2 Methods details needed to read the results (notation to keep)
- **Setting.**
  - PDE: $u_t=F(u,\partial_xu,\dots,\partial_x^mu)$ on $x\in[0,1]$, $t\in[0,T]$.
  - Data: initial data $u(x,0)=u_0(x)$ and Dirichlet data at the walls.
  - Grid: $x_i=i\Delta x$, $t^n=n\Delta t$; a grid point is $p=(i,n)$.
  - Known set $\mathcal K$: the initial level, plus the outer $m/2$ columns at each wall.
  - Query: $\mathbf z^*=(i^*,n^*)$; the method returns the approximation $\hat u(\mathbf z^*)$.
  - Macros in the `.tex`: `\uhat`, `\zstar`, `\Sset`, `\Mset`, `\EPS`, `\Nref`, `\NUM{}`, `\TODO{}`.
- **Weights.**
  - The stencil is $\hat u_p=\sum_{q\in\mathcal S(p)}w_q\hat u_q$.
  - The operator is frozen at $p$: $u_t=-a\,u_x+\sum_k\ell_k\partial_x^k u$.
  - Conditions for $m=2$: $\sum w=1$, $\sum w\xi=0$, $\sum w(\tfrac12\xi^2+\alpha\Delta t)=0$, with $\xi=\Delta x-a\Delta t$. Take the minimum-norm solution.
  - **Admissible** means rank $r$, condition number $\le10^4$ and $\|w\|_1\le2$.
  - The speed is rounded to 0.02 so that weights can be cached.
  - The general-$m$ derivation, scaling, the $a'$ term and substitution against augmentation go to Appendix A **[P]**.
- **Map.**
  - Points are expanded latest level first.
  - Window: $|\Delta i|\le R$, $1\le\Delta n\le D$ ($D=3$).
  - Candidates beyond a wall or below $t=0$ are moved onto the known data.
  - The forward pass runs bottom-up, with one Picard re-solve of the weights (Burgers, KS); advection has no Picard step.
- **Influence.**
  - Update rule: $\beta_{\mathbf z^*}=1$ and $\beta_q\leftarrow\beta_q+\beta_pw_q$.
  - Local error: $\delta_p=u_p-\sum w_qu_q$, using the exact $u$.
  - Proposition: $u(\mathbf z^*)-\hat u(\mathbf z^*)=\sum_p\beta_p\delta_p$, so the **exact bound** is $\sum|\beta_p||\delta_p|$.
  - The **error** and the **bound** are reported separately throughout. The gap between them is sign cancellation between points.
- **Score.**
  - $s_p=|\sum_q w_qP_p(\Delta x_q,\Delta t_q)|$, using the Taylor polynomial to weighted degree $i+mj\le d$.
  - $d=4$ for Burgers. Advection uses total degree 4. KS uses $d=6$ or 8 (see §2.3).
  - The derivatives come from pass 1.
- **Two passes.**
  - **Pass 1:** a coarse lattice, $K_x=K_t=3$ (KS: $3\times6$), with a fixed 5-point stencil one coarse level below and a local quartic fit through the 7 nearest lattice values (KS: degree 6).
  - It uses 2 Picard iterations (advection: none, since its speed is known).
  - Its points **count in the cost**, and its values never enter $\hat u$.
  - **Pass 2:** the agent's map.
- **Menu and MDP.**
  - Action: one shape from a menu, with inadmissible shapes masked out.
  - **Reward** (`eq:reward`): $r_k=-|\beta_p|s_p/\mathrm{EPS}-\lambda N^{new}_p/N_{\rm ref}$, with EPS $=10^{-3}$, $\lambda=1$ and $\gamma=1$.
  - $N_{\rm ref}$ is the backward cone of a three-point explicit scheme on **our** grid. At the training query (25, 37), $N_{\rm ref}=1200$ **[C]**.
  - Episode cap: $3N_{\rm ref}$.
  - Training: MaskablePPO, 8 environments, n_steps 1024, batch 1024, learning rate 3e-4, GAE 1.0, entropy 0, 10M steps.
- **Cost metric.** The number of computed grid values:
  - explicit schemes: the backward cone of $\mathbf z^*$;
  - implicit schemes: every point of the levels they compute;
  - ours: the map plus pass 1.
- **Accuracy metric.** $|u(\mathbf z^*)-\hat u(\mathbf z^*)|$ against the exact or reference solution.
- **Grids.**
  - **Burgers:** $\alpha=0.1$, $T=0.5$, $n_x=50$, $\Delta x=0.0204$, $n_t=138$, $\Delta t=3.65\times10^{-3}$, $r=0.88$, $\nu_{\max}=0.32$, $2r+\nu^2=1.86$ **[V]** (nb 15, cell 3).
  - **Advection:** $a(x)=-3(x-0.5)$, $\alpha=0.01$, $T=0.5$, $n_x=50$, $n_t=56$, $\Delta t=9.09\times10^{-3}$, $r=0.22$, $\nu_{\max}=0.67$, $2r+\nu^2=0.88$ **[V]** (nb 15.2, cell 3).
  - **KS:** $L=22$, $T=10$, $n_x=50$, $\Delta t=0.05$. The notebook prints "explicit FD-RK4 limit ~0.0068 → our dt is 7x it" **[V]** (nb 15.3, cell 3).
- **Baseline names.**
  - FTCS (forward Euler with central FD2), FD-3 (the three-point explicit scheme), Lax–Wendroff (LW), RK2 + FD2, RK4 + FD2, Crank–Nicolson (CN);
  - DWR with explicit FD-3 or CN, with time slabs;
  - ETDRK4 spectral (KS reference only).
- **Internal rules.**
  - **wide-5:** a fixed 5-point row one level below, offsets −2…2.
  - **lowest score:** $\lambda=0$ greedy.
  - **greedy:** at each point, the best one-step reward over all admissible stencils.

### 2.3 Discrepancies between the local `Paper.tex` and decisions made in chat (flag them in the new chat)
1. **Time step wording.**
   - `Paper.tex` says Burgers runs at "twice the stability limit".
   - The correct statement is **1.8×** the limit: `DT_FACTOR = 2` times the 0.9 safety margin, measured $2r+\nu^2=1.86$.
   - Ali also wants the test-problem paragraphs to give only the PDE specification. The $\Delta t$ rationale moves to the baselines paragraph.
2. **Advection runs *inside* the explicit stability limit** (`DT_FACTOR = 1`, $2r+\nu^2=0.88$). Explicit schemes are stable at the same $\Delta t$, so advection shows **no large-$\Delta t$ advantage** and tests placement only. This was undecided at handoff (see §5.3).
3. **Window size.**
   - The menu paragraph says $R=4$. That is the KS menu (±4 columns).
   - The Burgers and advection notebooks use **21 window cells, $|\Delta i|\le3$**, so $R=3$ (nb 15, cell 13 **[V]**).
   - The reduced state ($2N_c+12=54$ with $N_c=21$) also implies $R=3$.
   - The text must give $R$ per PDE.
4. **The menu is not the rule menu for Burgers and advection.**
   - The Methods text describes a rule-built menu: every admissible, von-Neumann-stable shape.
   - The trained Burgers and advection agents used **greedy-derived menus**:
     - Burgers: 521 shapes from greedy at (25, 37) **[V]**;
     - Burgers obs54: 1016 shapes from 4 queries **[V]**;
     - advection: 918 shapes **[V]**.
   - Only KS has the rule menu (2178 shapes **[V]**).
   - Either the Burgers and advection agents are retrained on the rule menu, or the text is changed. **Unresolved.**
5. **State description.**
   - The local `Paper.tex` lists the old state, which includes the per-shape new-point block.
   - Ali has since rewritten the state paragraph for the **reduced 54-entry state**: the `exists` and `known` window masks (2×21) plus 12 global features.
   - Only the obs54 Burgers runs use it. The advection and KS agents used the old, larger state.
6. **Reward and exact solution.**
   - `Paper.tex` says "the exact solution plays no role in training or model selection".
   - True for every trained Burgers and advection agent.
   - Ali allowed (Nov 23) the exact per-point $|\beta_p||\delta_p|$ in the **training** reward, but no agent in the paper was trained that way yet.
   - Keep the sentence only if the final agents use the a-priori score (§5.2).
7. **Abstract.**
   - The abstract claims "never uses the exact solution", "match the accuracy of classical **and goal-oriented** adaptive schemes with X-fold fewer points", and "widens them where the equation is stiff".
   - The first part depends on §5.2.
   - The DWR claim holds only for advection **[V]**.
   - The stiffness claim is unsupported (KS has no working agent).
8. **KS score degree.** `Paper.tex` says $d=8$. Notebook 15.3 uses `W_DEG = 6` **[V]** (cell 16 prints `6 9`). Weight 8 was used only in scratch diagnostics.
9. **Section order.**
   - I recommended a JCP-style numbered layout: Intro (with a roadmap) → Method → Experiments/Results → Discussion → Conclusion → Appendices.
   - Ali has not confirmed a switch away from the NCS skeleton in the local file.
   - **Target journal undecided.** Ali: "forget about the NCS or JCP, I wanna write a top paper".

---

## 3. What the experiments actually show

All maps use $n_x=50$. Points include pass 1 unless stated. The "9 unseen" queries are $i\in\{12,25,38\}\times n\in\{25,50,75\}$ for Burgers. For advection they are $n\in\{15,35,50\}\times i\in\{12,25,38\}$, as set in the notebook.

### 3.1 Burgers (notebook `15. Backward Burgers Standalone.ipynb`, the reduced copy `15. Backward Burgers Standalone state reduced.ipynb`)

**E1: the error identity holds to machine precision.**
- Purpose: Fig. 1 / Methods sanity check.
- At (10, 20), wide-5, 555 points: $e(\mathbf z^*)=-6.178917\times10^{-4}$ and $\sum\beta\delta=-6.178917\times10^{-4}$ **[V]** (cell 11).
- At (25, 37), wide-5, 1476 points: $-9.119682\times10^{-4}$ on both sides **[V]**.
- The same holds with stops (cell 19) **[V]** and in advection (cell 12) **[V]**.

**E2: the score tracks the true local error.**
- 300 random admissible stencils with exact derivatives: corr(log score, log true error) = 0.92, median relative deviation 0.04 **[V]** (cell 7).
- Advection: 0.98 / 0.03 **[V]** (nb 15.2, cell 7).
- KS: weight ≤ 8 gives 1.00 / 0.01 (99% within 2×); weight ≤ 6 gives 0.98 / 0.05 (93% within 2×) **[V]** (nb 15.3, cell 9).

**E3: pass 1 can replace the background LW guess.**
- At (25, 37): pass 1 uses 172 points; the LW guess up to $t^*$ uses 170.
- Median relative error of pass 1: $u$ 0.001, $u_x$ 0.005, $u_{xx}$ 0.012, $u_{xxx}$ 0.049, $u_{xxxx}$ 0.222 **[V]** (cell 9).
- Over the 9 unseen queries (geometric mean), pass 1 against LW: lowest score gives points 0.98, error 1.09, bound 1.07; greedy gives points 0.99, error 2.34, bound 1.08 **[V]** (cell 16).
- An exact-derivative guess improves the bound by only 6–11% **[C]** (memory, Nov 12).
- Reading: the quality of the guess barely matters for Burgers.

**E4: rules inside the framework at the training query (25, 37), with the LW guess** **[V]** (cell 15):

| rule | points (map) | error | exact bound |
|---|---|---|---|
| wide-5 | 1476 | 1.09e-3 | 1.13e-3 |
| lowest score | 1354 | 1.16e-4 | 4.56e-4 |
| greedy, λ = 1 | 628 | 1.34e-5 | 4.58e-4 |

- With pass 1 instead: pass 1 uses 172 points, and greedy uses 633 points with error 1.02e-4 and bound 4.01e-4 **[V]** (cell 17).
- Greedy's 1.3e-5 under the LW guess is cancellation luck: its bound is the same as lowest score's.
- Greedy's cold build takes about 1.25M weight solves and 10 s; with a warm cache, 0.2 s **[V]**.

**E5: a larger Δt is the selling point** **[C]** (memory "notebook-14-plan", scratch `dt_run.py`, LW-guess era; also advisor slide 4):
- Greedy geometric mean over 10 queries (points + guess / error / bound):
  - Δt: 1835 / 3.4e-5 / 2.3e-4;
  - 2Δt: 960 / 3.8e-5 / 3.9e-4;
  - 3Δt: 698 / 1.1e-4 / 5.7e-4.
- FD-3 and LW are stable only up to about 1.15Δt and blow up at 2Δt. CN at 2Δt gives about 1e-2.
- Re-measure on notebook 15 before using it.

**E6: trained agents.** These are deterministic training snapshots, re-read from `snapshots.json` **[V]**.
- The "points" in the snapshots are what the environment counts. I did not confirm whether that includes pass-1's 172 points at (25, 37); check `snapshot` in cell 25.
- (25, 75) is the "watch" query, never trained on.

| run (folder) | best step | train (25,37): pts / error / bound | watch (25,75) at that step: pts / error / bound |
|---|---|---|---|
| `runs11-12/nb15_menu_z25-37_eps1e-03_seed1_2dt_pass1` | 10.0M | 1170 / 5.5e-4 / 5.8e-4 | 2939 / 4.8e-4 / 5.4e-4 |
| `…seed3_2dt_pass1` | 9.8M | 811 / 5.5e-4 / 6.1e-4 | 2177 / 2.1e-4 / 6.8e-4 |
| `…seed5_2dt_pass1` (log ends at 8.6M) | 8.5M | 966 / 1.6e-4 / 2.9e-4 | 2338 / 3.9e-4 / 5.0e-4 |
| `runs11-26/…seed1_2dt_pass1_obs54` | 10.0M | 843 / 5.9e-4 / 6.3e-4 | 2101 / 7.1e-4 / 7.7e-4 |
| `…seed3_2dt_pass1_obs54` | 9.2M | 1097 / 7.5e-4 / 7.9e-4 | 2906 / 5.0e-4 / 7.9e-4 |
| `…seed5_2dt_pass1_obs54` | 9.7M | 904 / 3.3e-4 / 3.7e-4 | 2252 / 4.4e-4 / 8.3e-4 |

Best training returns: the originals reach −1.162, −0.899 and −1.093; obs54 reaches −0.889, −1.157 and −0.960. **The reduced state is inside the original seed spread**, but obs54 also changed the menu (1016 instead of 521 shapes), so the two effects are confounded.

**E7: classical explicit schemes at the same Δx, each at its largest stable Δt** **[C]** (chat records Nov 26, scratch). Counts are cone points; each RK stage widens the cone.

| z* | method | Δt | points | error |
|---|---|---|---|---|
| (25, 37) | FTCS | 2.14e-3 | 2448 | 3.6e-4 |
| (25, 37) | LW | 2.11e-3 | 2496 | 2.4e-3 |
| (25, 37) | RK2 + FD2 | 2.11e-3 | 5568 | 3.5e-4 |
| (25, 37) | RK4 + FD2 | 2.94e-3 | 8256 | 3.7e-4 |
| (25, 75) | FTCS | own max | 5568 | 1.6e-3 |
| (25, 75) | LW | own max | 5664 | 2.7e-3 |
| (25, 75) | RK2 + FD2 | own max | 11,808 | 4.3e-4 |

- RK2 and RK4 stay at about 3.6e-4 as Δt is refined. That level is the FD2 spatial floor at this Δx.
- Two "lucky" refined results were set aside as cancellation at that point: FTCS at Δt/2 gave 4.2e-6, and LW at Δt/8 gave 2.1e-5.
- **Reading so far (not final):**
  - The agents beat FTCS and LW on both points and error.
  - They roughly match the RK2/RK4 floor with fewer points.
  - **Greedy is still better than every agent** on both points and error. At (25, 75), greedy uses 1609 points with error 1.6e-4.
- **CN is missing for Burgers.** No final table over the 9 unseen queries exists for notebook 15.

**E8: older Burgers results (notebook 14.1, LW guess, 517-shape greedy menu)** **[C]** (memory "overnight-2026-11-04"):
- Error ratio against the best explicit scheme at the same points, geometric mean over 9 unseen queries: seeds 1–6 gave 0.211, 0.320, 0.087, 0.143, 0.078 and 0.146, a **4× seed spread**.
- The multi-query agent gave 0.087.
- **These are superseded by pass 1 and must not be quoted as final.** They show that seed spread is large: report ≥ 3 seeds.

**E9: the influence follows the characteristic** **[C]** (advisor slide 19; 14.1 multi-query agent at (25, 37)):
- β-weighted centre per level against the backward characteristic $dx/dt=u$:

  | level | 33 | 25 | 17 | 9 | 1 |
  |---|---|---|---|---|---|
  | β-weighted centre | 23.7 | 21.9 | 19.8 | 17.8 | 16.8 |
  | characteristic | 23.7 | 21.8 | 19.7 | 17.5 | 15.3 |

- The spread grows from 0 to about 6.7 cells (diffusion).
- **Caveat (Oct 20 analysis [C]):** the mass, centre and width of β on the IC are partly built in by the Taylor conditions. That makes this weak evidence of *learning* unless it is compared with a null control (wide-5 or a random admissible policy).
- Not re-measured on the notebook-15 agents.

**E10: negative or neutral Burgers findings that shape the story** **[C]**:
- **Stops** (reusing existing points) were learned only with shaping. Without shaping, the agents learned 0 stops.
- **Small menus** (10–50 shapes) buy accuracy but no point savings. Savings need shape diversity.
- **Earlier, without score features**, the agent's gain was "found one good fixed stencil" rather than per-point adaptivity (Oct 15).
- **A "global" points cost** (terminal or average-Δt variants) ran on the broken score; it is not a valid comparison.

### 3.2 Advection–diffusion (notebook `15.2 Backward Advection Standalone.ipynb`)

**Setup.**
- Grid as in §2.2. Pass 1 is $3\times3$: 124 points at (25, 30) **[V]**. Menu: 918 shapes **[V]**.
- Training is multi-query on (25, 30), (15, 25), (35, 25), (25, 20).
- `best.zip` is selected on (25, 30). The watch query is (25, 50).
- Runs: `runs11-13/nb16_adv_ou_menu_multi_z25-30_eps1e-03_seed{1,3,5}_pass1`.

**E11: rules at (25, 37), LW guess** **[V]** (cell 16):
- wide-5: 1476 points, 2.68e-3 / 2.70e-3;
- lowest score: 1339 points, 1.45e-4 / 4.18e-4;
- greedy: 566 points, 2.12e-4 / 4.54e-4.

**E12: comparison against explicit schemes** **[V]** (cell 28 output). Columns 5–6 compare each method with greedy over the 9 unseen queries.

| method | (25,30) total pts | error | bound | 9 unseen: error / best explicit at the same points (wins) | pts / greedy | bound / greedy |
|---|---|---|---|---|---|---|
| wide-5 | 1140 | 1.72e-3 | 1.74e-3 | ×2.800 (9/9) | 2.25 | 3.47 |
| lowest score | 1096 | 2.36e-4 | 3.50e-4 | ×0.263 (9/9) | 2.18 | 0.79 |
| greedy | 531 | 1.60e-4 | 4.80e-4 | ×0.119 (9/9) | 1.00 | 1.00 |
| agent seed 1 | 729 | 2.34e-4 | 7.38e-4 | ×0.778 (9/9) | 1.44 | 2.13 |
| agent seed 3 | 704 | 9.66e-5 | 2.23e-4 | ×0.268 (9/9) | 1.32 | 1.30 |
| agent seed 5 | 576 | 4.94e-5 | 4.89e-4 | ×0.344 (9/9) | 1.38 | 1.69 |

- "Best explicit" means FD-3 and LW at their own stable Δt.
- **Caveat:** advection runs at 0.9 of the explicit limit, so this measures placement alone.
- The exact definition of "(9/9)" should be checked in cell 28. I read it as "wins on 9 of 9 queries".

**E13: comparison against DWR, Becker–Rannacher, J(u) = u(x\*, t\*)** **[V]** (cells 29–30).
- **Global-mesh DWR at (25, 30)**, error against points over the whole loop: 72 → 1.53e-2; 508 → 5.58e-3; 2664 → 1.32e-3; 13,950 → 3.95e-4; 139,536 → 2.96e-4.
- **Time-slab DWR at (25, 30):** 1204 → 7.65e-4; 2434 → 7.16e-4; 4422 → 5.30e-4; 12,838 → 2.36e-4; 21,360 → 1.96e-4.

Error / DWR error at the same points, over the 9 unseen queries (whole loop):

| method | DWR global, explicit | DWR slabs, explicit | DWR slabs, CN |
|---|---|---|---|
| wide-5 | 0.294 (9/9) | 0.226 (9/9) | 0.886 (9/9) |
| lowest score | 0.028 | 0.021 | 0.084 |
| greedy | 0.014 | 0.013 | 0.033 (7/9) |
| agent seed 1 | 0.085 | 0.067 | 0.176 |
| agent seed 3 | 0.032 | 0.025 | 0.063 |
| agent seed 5 | 0.036 | 0.029 | 0.074 |

- This is the strongest measured result: every agent seed beats DWR-CN (time slabs) by 6–16× at equal points on 9/9 unseen queries.
- **Caveat:** greedy and lowest score beat the agents.

**E14: generalization in t\*.** At the watch query (25, 50), the agents' errors are 6.9e-4 to 2.6e-3 **[V]** (snapshots), about 10× their training-query errors. Not yet compared with baselines at (25, 50).

**E15: localization** **[C]**:
- 90% of $\sum|\beta|$ lies in 6–9% of the grid for advection, 10–13% for Burgers and 20–27% for KS.
- Greedy maps cover 17–33% of the grid for Burgers and advection, against 62–75% for KS.

### 3.3 Buckley–Leverett (notebook `15.4 Backward Black scholes.ipynb`, misnamed; it is Buckley–Leverett) **[C]** (memory "bl-test", Nov 26)
- **Setup:** α = 0.04, M = 0.5, $n_x=50$, $n_t=66$, Δt = 2× explicit.
- **Score bug fixed:** `score_derivs` passed the speed in place of $u$.
- **Greedy (λ = 1, pass 1), at (12|25|38, 50):**
  - greedy: 1113 / 1268 / 1161 points; errors 2.6e-3 / 1.9e-3 / 3.9e-2;
  - best explicit (RK4 + FD2), about 2680 points: 7.7e-4 / 8.8e-4 / 1.0e-2.
- **Verdict:** about 2.3× fewer points but 2–4× worse error. **Not a clean win.** No agent was trained.
- **Status:** a candidate fourth PDE, not in the paper.

### 3.4 Kuramoto–Sivashinsky (notebook `15.3 Backward KS Standalone.ipynb`): no working result
- **Setup:** $n_x=50$, Δt = 0.05, 2 wall columns from the reference; 5 Taylor rows and 6 neighbours.
  - Rule menu: 2160 window shapes, 16 wide rows and 2 wall shapes, 2178 in total **[V]** (cell 15).
  - Pass 1: $3\times6$, 111 points at (25, 50) **[V]**.
- **Rules at (25, 50)** **[V]** (cells 15, 18):
  - reference map (every 2nd column, one level down): 1935 points, 6.81e-2 / 8.19e-2;
  - lowest score: 2083 points, 2.33e-2;
  - greedy: 1816 points, 2.60e-2.
- **Trained agents** **[V]** (snapshots; `runs11-17/nb17_ks_menu_multi_z25-50_eps1e-03_seed{1,3,5}_pass1`): at (25, 50), errors of 5.6e-2, 6.5e-2 and 1.0e-1 with about 2061–2121 points.
- **Classical baselines at the same Δx** **[C]** (`KS_DIAGNOSTICS_NOV2026.md` §1):
  - CN at Δt = 0.05: 2300 points, 6.5e-3 at (25, 50);
  - RK4 at its limit: 22,913 points, 6.7e-3.
  - **The agents are 5–20× worse than CN at similar points.**
- **What works only as a diagnostic** **[C]**:
  - Greedy with exact derivatives and a weight-8 score: 2.7e-3 at (25, 50).
  - A three-pass refit loop with greedy: 5.6e-3, beating CN's 6.5e-3 at (25, 50) but not at (25, 40).
- **The agent cannot match greedy.** The two-tower and pass-3 agents plateau at about 3–6e-2.
- **Finding usable in the paper** **[C]**: at Δt = 0.05, compact stencils are admissible but **unstable** (up to 1.6× growth per step). That is why the menu has a stability filter. Admissible fractions **[V]** (cell 5) at Δt = 0.05: 84.5% with 3 rows, 12.2% with 5 rows.
- **Agreed framing** **[C]**: KS is the honest limitation case. The method pays off when the map can be much smaller than the grid; stiffness forces full-cone maps (62–75% coverage) and every time level.
- **The Abstract's "widens stencils where the equation is stiff" claim has no agent evidence.**

### 3.5 Fisher–KPP feasibility (scratch, Nov 23) **[C]**
- With an oracle score, greedy reaches about RK4-2nd accuracy with about 8× fewer points, but is 200× worse than RK4-4th.
- With an a-priori score: no win, even against 2nd order.
- The frozen nonlinearity caps the order. **Dropped as a test PDE.**

---

## 4. How we intended to tell the Results story

### 4.1 What exists in the local draft (NCS layout, one subsection per main figure)
1. **Computing the solution at one point.** Fig. 1: query → backward map → influence β; the error identity.
2. **An agent that builds the map.** Fig. 2: two passes plus an MDP schematic.
3. **Fewer points at equal accuracy.** Fig. 3: error at $\mathbf z^*$ against points, three PDEs, against baselines.
4. **The learned stencils follow the characteristics.** Fig. 4: β and stencil shifts against the characteristic and adjoint, with a null control.
5. **Stiffness sets the stencil width.** Fig. 5: KS.
6. **Generalization to unseen queries.** Fig. 6: interpolation against extrapolation in $t^*$.

The order was set in the NCS skeleton (Nov 17). Since then, the evidence has changed: KS failed, and advection is the strongest PDE.

### 4.2 Proposed revision (my proposal; not agreed with Ali)
Under the JCP-style layout, Sections 1–2 of the old Results move into Methods. Fig. 1 (full grid against backward map) is cited in Introduction P4.

| # | subsection (proposal) | question | display item | claim the evidence supports | caveats |
|---|---|---|---|---|---|
| R1 | Setup and protocol | how is the comparison made fair? | table: grids, Δt, Δt / explicit limit, pass-1 points, menus, training queries, seeds | — | Burgers at 1.8×, advection at 0.9× the explicit limit (§5.3) |
| R2 | Error identity and score | is credit assignment exact, and is the score trustworthy? | small figure: identity to machine precision (E1); score against true local error (E2) | identity exact; score corr 0.92–0.98 with exact derivatives | the score is exploited under argmin when derivatives are guessed (KS) |
| R3 | Cost–accuracy on Burgers and advection | does the learned map beat classical schemes at equal cost? | Fig.: error against points, matched Δx, explicit curves + CN + DWR, agent seeds as markers | advection: agents beat FD-3/LW (error ×0.27–0.78) and DWR-CN (×0.06–0.18) on 9/9 unseen (E12, E13). Burgers: beats FTCS/LW, ~RK2/RK4 floor with fewer points (E7, **to be finalized**) | ≥ 3 seeds, show the spread; greedy is better than the agents; Burgers CN missing |
| R4 | RL against rules | what does learning add? | table: wide-5, lowest score, greedy, agent | the agent ≫ wide-5; greedy still ahead; the agent's cost per decision is a forward pass, not a search over ~18k stencils | needs timing numbers to argue greedy's cost |
| R5 | Physical structure | does the policy recover physics? | Fig.: β centre against the characteristic (Burgers), lean flip with the sign-changing speed (advection), with a null control | characteristic within ~0.3 cells (**old agent; re-measure**) | Taylor conditions build in part of it; the null control is required |
| R6 | Generalization | unseen queries and $t^*$ | Fig.: ratio against $t^*$, inside and outside the training range | advection watch (25,50) errors ~10× the training ones | report interpolation and extrapolation separately |
| R7 | Limitation: a stiff PDE (KS) | where does the method stop paying off? | Fig.: map coverage (17–33% against 62–75%), compact-stencil instability, KS points against error with CN | the method pays off when the map ≪ grid; on KS the agents are 5–20× worse than CN | goes in the Results or the Discussion, Ali's call |

### 4.3 Claims we narrowed or dropped (do not reintroduce them)
- **Comparison class.** Claim only against **2nd-order explicit** schemes (RK4/RK2 + FD2, FTCS, LW), stated openly. Show 4th-order and CN rows honestly as references, since reviewers will ask, but do not claim to beat them.
- **No wall-clock claim.** Cost is the number of computed grid values. The argument:
  - placement is what is learned, and point count is the standard dof measure in AMR/DWR (Becker–Rannacher; Yang 2023; Freymuth 2023);
  - wall time depends on the implementation;
  - our method costs more per point (5–6 weights against 3), weights are cached, and the training cost is reported separately as `\NUM` placeholders.
  - Ali's framing: a proof of concept that a learned stencil placement beats the usual one; speed is engineering.
  - McGreivy & Hakim are cited for the equal-cost protocol only.
- **Greedy is an internal gauge, not a comparator** (Ali). I disagree in part: a reviewer will compare, so report greedy honestly in R4.
- **"Without access to the exact solution":** removed from the Introduction pending §5.2.
- **Spectral ETDRK4 for KS:** only a scope statement, a global method that is out of scope. It needs about 80–120 points for 1e-2 to 1e-4 **[C]** and would beat everything.
- **GFDM on scattered points:** parked, future work.
- **Bakarji's iterative refinement** (repeatedly adding points to a coarse placement): future work. The two-pass method is one step of it.

---

## 5. Decisions and unfinished work

### 5.1 Decisions made, and why
- **Fair comparison** (Ali, Nov 19):
  - the same Δx for all methods, each at its own best Δt;
  - refine Δx for all methods together;
  - count cone points for explicit schemes, full rows for implicit schemes, and map + pass 1 for ours.
  - Why: earlier comparisons on a coarser grid had to be retracted twice.
- **Pass 1 instead of an external LW guess** (Nov 11–12; $K_x=K_t=3$): the method must be standalone. Pass-1 points count in the cost.
- **Training (Burgers):** single-query training on (25, 37) for Burgers; single-query generalized better than multi-query in October **[C]**. Advection and KS train multi-query.
- **One change at a time** in experiments.
- **Evaluate inside the training $t^*$ range.** Extrapolation is reported separately.
- **Report error and exact bound side by side.** Single-query errors can be cancellation luck.
- **Seeds:** the 4× spread across seeds means **≥ 3 seeds**, with the spread shown.

### 5.2 Unresolved: the reward
Every trained agent used the **a-priori score** reward. Ali allowed (Nov 23) the exact per-point $|\beta_p||\delta_p|$ in the **training reward only**, as Freymuth et al. do with a reference solution. Deployment stays a priori.

If the exact reward is adopted, the following must change:
- the Methods "Reward" and "Training" paragraphs;
- the Abstract's "never uses the exact solution";
- the metrics phrase "used only for this evaluation";
- unseen-IC tests become required.

Ask Ali which agents go into the paper.

### 5.3 Unresolved: the advection time step
Two options:
1. **Rerun at `DT_FACTOR = 2`** (my recommendation). This needs a menu rebuild ($\nu_{\max}\approx1.2$, so check how many shapes survive) and retraining of 3 seeds.
2. **Keep it** and state it as a placement-only test:
   > at a time step where the explicit schemes are stable, so that any gain comes from the placement of points alone

The time-step sentence for the metrics paragraph, as sent (correct for the current runs):
```latex
For Burgers' equation, our method operates at $1.8$ times the stability limit of the explicit three-point schemes, and for the advection--diffusion problem at $0.9$ times that limit, within the stable range; for Kuramoto--Sivashinsky, $\Delta t=\NUM{0.005}$.
```
**Inconsistency:** this says KS Δt = 0.005, but notebook 15.3 and all KS agents use Δt = 0.05. The value 0.005 was the Nov 24 "same Δt" plan for KS, which was never trained. Fix the sentence once KS's final status is known.

### 5.4 Missing runs and numbers
1. **Burgers final evaluation.** The final evaluation of the notebook-15 agents (original seeds 1/3/5 and obs54 seeds 1/3/5) over the 9 unseen queries, against the matched-Δx explicit curves. **Include CN.** There is no such table yet.
2. **Burgers obs54 confound.** One rerun with the 521-shape menu, so that only the state differs.
3. **Menu decision.** Retrain Burgers and advection with the **rule menu**, or keep the greedy menus and change the Methods text.
4. **The advection time step** (§5.3).
5. **Physical-evidence measurements** on the final agents:
   - the β centre against the characteristic (Burgers);
   - the lean flip with the sign-changing speed (advection);
   - **null controls** (wide-5 and random admissible).
6. **Generalization figure:** ratio against $t^*$, interpolation against extrapolation.
7. **Training cost** (wall time, steps) and inference cost (warm against cold cache) for the `\NUM` placeholders.
8. **KS:** decide between the limitation section and dropping KS from the PDE list (the Abstract and P6 currently promise it).
9. **Open reviewer questions** I flagged:
   - does RL beat greedy at equal cost?
   - why compute one point?
   - 1D only (2D Burgers was suggested).

### 5.5 Figures that exist and figures to make
- **Exists:**
  - `paper_ncs/figures/fig_mechanism.{pdf,png,svg}` and `make_fig_mechanism.py` (the mechanism figure; check that it matches the two-pass method);
  - training snapshots `snap_train_*.png` and `snap_watch_*.png` in every run folder;
  - KS figures in the project root (`ks_points_vs_error_all.png`, `ks_map_beta.png`, `ks_meshes.png`, `ks_vs_classical.png`, `ks_error_vs_neighbours.png`);
  - advection comparison figures `comparison_adv_ou*.png` and `mesh_dwr*_vs_maps_ou.png`;
  - old figure scripts in `paper/paper_fig_*.py`.
- **To make:**
  - the cost–accuracy figure (R3);
  - the rules table (R4);
  - the characteristic figure with a null control (R5);
  - the generalization figure (R6);
  - the KS limitation figure (R7);
  - the setup table (R1).
- `paper_ncs/tables/` holds only a README.

### 5.6 Files to give the new chat
- **The current Overleaf `.tex`**: the most important; the local file is stale.
- `paper_ncs/reference.bib`.
- **Notebooks:** `15. Backward Burgers Standalone.ipynb`, `15. Backward Burgers Standalone state reduced.ipynb`, `15.2 Backward Advection Standalone.ipynb`, `15.3 Backward KS Standalone.ipynb`.
- **Run folders:**
  - `runs11-12/` (Burgers), `runs11-26/` (Burgers obs54), `runs11-13/` (advection);
  - `runs11-17/`, `runs11-19/`, `runs11-20/` (KS);
  - each has a `snapshots.json`.
- **Records:** `KS_DIAGNOSTICS_NOV2026.md`, `HANDOUT_FRESH_START_NOV2026.md`, `PAPER_HANDOUT.md`, `Advisor update Nov 2026.pptx`.
- **Thesis:** `RL_for_PDEs__Ali_Tayyar.md`, for the Appendix A weights derivation (FTCS recovered as a worked example; the substitution-against-augmentation table with $\|w\|_1$ = 1.000 / 9.482 / 1.443).

### 5.7 Citations still to verify online (never cite from memory)
- `zheng22`: Ali's GFDM citation, not in my local bib.
- Benito et al. 2001 and Liszka & Orkisz 1980 (standard GFDM references).
- Possibly Bakarji & Tartakovsky, JCP 2021, after checking its content.
- Verified earlier:
  - Yang et al. 2023 (AISTATS);
  - Freymuth et al. 2023 (NeurIPS);
  - Bar-Sinai et al. 2019 (PNAS);
  - Bakarji's papers: NCS 2022 (Buckingham Pi), NCS 2024 (sole author), JCP 2021, JCP 2017.

### 5.8 Writing preferences (Ali's rules)
- **How to deliver.** Ali writes in Overleaf; send LaTeX snippets **in chat** for him to paste. Do not edit `Paper.tex` unless asked. When asked, "tell me the sentences and their change": give the old sentence and its replacement.
- **Numbers.** Only measured numbers. Otherwise use `\NUM{}` / `\TODO{}`, or say "I don't know". Never round, interpolate or predict a result.
- **Sentence style.** No short, title-like sentences ("We take a different view."). Merge them into full researcher-style sentences.
- **Register.** Write like a researcher in the field. Model the methods on the RL-AMR papers and Bar-Sinai: one paragraph plus a key equation in the main text, derivations in appendices. Avoid derivations that are more complicated than they need to be.
- **Bakarji's style:**
  - long sentences (20–40 words), "we", measured hedging;
  - an introduction that goes broad → gap ("However, …") → "In this study, we…", with a roadmap at its end;
  - worked examples before general methods;
  - named Remarks; theorems cited rather than proved.
- **Reviewers.** Be honest about weaknesses. Reviewers increasingly run papers through AI, so hidden weaknesses get found. State limits plainly, in a way that leaves nothing to "catch".
- **Notation.** Consistent and "flowy".
  - β is defined by its **update rule** (Ali preferred it to the summed form).
  - $e_p$ appears only inside the proof; $\delta_p$ is the local error.
  - The adjoint sentence comes before the Proposition.
- **Test-problem paragraphs** contain only the PDE specification (equation, data, exact or reference solution, grid). The rationale goes in the baselines and metrics paragraph.
- **How to give feedback.** Give candid verdicts and do not flip under pushback; concede only the part that is wrong. The paper is the pillar of Ali's PhD applications.
- **CPU.** Do not run heavy scratch jobs while Ali is training. Ask first.
