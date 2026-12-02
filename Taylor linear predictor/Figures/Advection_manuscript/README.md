# Advection–diffusion figure set

Same figures as `../Burgers_manuscript`, for u_t + a(x) u_x = α u_xx with a(x) = −3(x − 0.5) and α = 0.01 (notebook
`16. Backward Advection Standalone reduced state machine 2dt.ipynb`). The agents run at dt = 0.5/27, twice the
explicit step of the notebook grid: 1.48× the largest stable dt of Lax–Wendroff and 4.6× that of FTCS on n_x = 50,
inside the limits of RK2 + FD2 (0.81×) and RK4 + FD2 (0.63×).

| File stem | Comparison |
|---|---|
| 00_cost_accuracy | Classical grid refinement and the three checkpoints at (12,7), (25,17) and (38,25) |
| 01_error_vs_points | Absolute errors and total evaluated points on the 50-node grid, all nine queries |
| 02_paired_comparisons | Point and error ratios relative to each classical baseline |
| 03_space_time_maps | Lowest-score rule and learned maps at (25,17), coloured by solution value |
| 04_stencil_choices | Where the policy used its four most frequent shapes |
| 05_characteristic_and_spread | Centre and width of the discrete influence against the characteristic |
| 06_cost_accuracy_zoom | Refinement curves with an enlarged view of the policy budgets |
| 07_space_time_maps_lw | Lax–Wendroff's dependence cone at its stable dt next to the two backward maps |
| 08_training_curves | Episode cost, and points/error at the training and an unseen query, against training steps |
| 09_greens_function | Influence of the initial data at (25,17) against the exact Green's function (backward OU Gaussian) |

## Reproduce

1. After training, copy each seed's `best.zip` to `agents/advection_multi_2dt_wall_seed{1,3,5}_best.zip`
   (the scripts also find them in `runs*/..._2dt_wall_pass1_obs66/`).
2. From this folder: `python evaluate_classical.py`, then `python evaluate_advection.py`.
3. `python plot_advection.py`, `python plot_budget_zoom.py`, `python plot_space_time_lw.py`,
   `python plot_training.py`, `python plot_greens_function.py`.

## Paper Fig. 1, advection row (`fig1_advection_t031`)

Same dx as the agent (n_x = 50); each classical scheme from its largest stable dt (ringed) refined to dt/16.

1. Scan t* = 0.31 (it = 17) at ix = 6, 8, ..., 44, one process per seed:
   `python evaluate_queries.py query_metrics_t031_scan.csv 6,17 8,17 ... 44,17`
2. Smallest seed spread (max/min error) in each region: `python pick_low_spread.py data/query_metrics_t031_scan.csv`
   gives (14,17), (24,17), (40,17).
3. `python plot_same_dx_sweep.py query_metrics_t031_scan.csv fig1_advection_t031 14,17 24,17 40,17`
   (no arguments: all 9 test queries, `11_same_dx_sweep_all_queries`).

## Differences from the Burgers set

- **No fixed five-point map.** At 2x dt the characteristic moves about 1.3 cells per step next to the inflow walls,
  so a stencil on the level below cannot surround its foot there. The no-learning control is the lowest-score
  rule: every point takes the admissible stencil with the smallest local score, with no point cost.
- **Wall cells at the current level.** Points next to a wall may use the wall value at their own level (exact
  Dirichlet data, so the map stays explicit). The stencil panels therefore show a level-0 row.
- **Closed-form characteristic.** x(s) = 0.5 + (x* − 0.5) exp(−3 (s − t*)); traced back, it can leave the domain
  through a wall, where the dependence comes from the boundary data.
- **Classical curves computed directly.** Each scheme's largest stable dt is found by bisection on each grid
  (N, N+1, N+3, N+7 steps all stable with max error < 0.05) and stored in `data/classical_dt.json`.
