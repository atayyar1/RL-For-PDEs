# Kuramoto–Sivashinsky figure set

Same figures as `../Burgers_manuscript` and `../Advection_manuscript`, for u_t + u u_x + u_xx + u_xxxx = 0 on
[0, 22] rescaled to x ∈ [0, 1] (notebook `17. Backward KS Standalone reduced state.ipynb`; 3× IC, n_x = 50, two
known wall columns per side). The agents (seeds 1, 3, 5, 10M steps) run at dt = 0.025, about 3.1× RK4 + FD2's
largest stable dt on the same grid. Training queries: (25,10), (15,8), (35,8), (25,6), i.e. x* = 0.31–0.71,
t* ≤ 0.25. Training reward: exact local error |β δ| (training only); maps at inference use the pass-1 guess.

| File stem | Content |
|---|---|
| 00_cost_accuracy | Paper row: error vs points at (25,6), (38,14), (25,14) (or the queries given on the command line) |
| 11_same_dx_sweep_all_queries | Error vs points at all nine test queries; RK4 + FD2 and FTCS from their largest stable dt (ringed) to dt/16 |
| 02_paired_comparisons | Agent / classical ratios of points and error, against the stable dt and the converged (dt/16) error |
| 04_stencil_choices_seed{s} | Where each policy used its four most frequent shapes at (25,10) |
| 05_characteristic_and_spread | Centre and width of the influence per level at (25,10) |
| 07_space_time_maps_seed{s} | RK4 + FD2's dependence cone, the fixed-stencil map (REF5) and the learned map at (25,10) |
| 07_space_time_maps_t05_seed3 | Paper figure: RK4 + FD2 cone (largest dt with converged error, 66 steps), fixed stencil and learned map (seed 3) at (25,20), t* = 0.5 |
| 07b_space_time_later_queries | The same at t* = 0.35 and 0.5 (beyond the training range in t*) |
| 07c_space_time_top_zoom | The top 0.065 time units of each mesh at (25,10) |
| 08_training_curves | Episode cost; points and error of the snapshots at (25,10) and the unseen (25,14) |
| 10_maps_and_characteristics | Learned maps at five test-grid queries with the characteristic of the advective term (dx/dt = u/L) |
| 10b_maps_and_characteristics_moving | The same where the characteristic moves most (x* = 0.12, 0.37) |

## Reproduce (from this folder)

1. `python evaluate_ks.py` — classical sweep (`data/classical.json`), fixed-stencil and greedy maps, all finished
   seeds on the 3×3 test grid (`data/query_metrics.csv`), the RK4 cone. About 15 min on one core.
2. `python evaluate_later.py`, `python evaluate_example_t05.py`, `python evaluate_off_centre.py`, `python save_menu.py`.
3. `python plot_ks.py`, `python plot_space_time.py 1|3|5`, `python plot_space_time.py 3 late`, `python plot_later.py 1 3 5`, `python plot_characteristics.py`.

## Notes

- **Classical schemes** (`classical_ks.py`): FD2 in space (u_xxxx on 5 points), RK4 or forward Euler in time, the
  same two known wall columns as the map. Largest stable dt by bisection: N, N+1, N+3, N+7 steps all within 2× of the
  converged max error over x. Points = the computed points of z*'s dependence cone counted per stage (±2 columns
  per stage; RK4 has 4 stages per step, FTCS 1), the stage-cone convention of the Burgers/advection sets. The RK4
  cone in the space-time figures is drawn per step (±8 columns), but its point count is per stage.
- **Dips at the largest stable dt** (e.g. RK4 at (25,10): 6.9e-4, converged 3.3e-3) are time/space error
  cancellations, not accuracy; the sweeps show each scheme's whole refinement curve.
- **x* = 0.24 and 0.78 are outside the training range in x** (0.31–0.71); errors there are 5–58× RK4's converged error.
