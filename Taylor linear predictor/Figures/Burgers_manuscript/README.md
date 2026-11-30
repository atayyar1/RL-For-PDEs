# Viscous Burgers figure set

The PDFs are vector graphics with embedded fonts. The PNGs are 450 dpi. The figure environments in `figure_captions.tex` can be used individually in Overleaf.

| File stem | Comparison |
|---|---|
| 00_cost_accuracy | Classical grid refinement and three multi-query checkpoints at three test queries (12,25), (25,50) and (38,75) |
| 01_error_vs_points | Absolute errors and total evaluated points on the 50-node grid, separately for all nine queries |
| 02_paired_comparisons | Point and error ratios relative to each classical baseline, with one geometric mean per seed |
| 03_space_time_maps | The fixed and learned space–time graphs coloured by solution value |
| 04_stencil_choices | Where the policy selected each of its four most frequent shapes and their offsets |
| 05_characteristic_and_spread | Centre and width of the discrete influence, including the fixed-stencil control |

## Reproduce the figures

Run `python plot_burgers.py` from any working directory using Python 3.11+, NumPy and Matplotlib 3.8+. The packaged data are sufficient to redraw every figure. Mesh and stencil figures show the middle test query (25,50) for each seed at identical scales. The original unsuffixed filenames denote seed 1. Shape colours denote frequency rank within each policy. All three seeds contribute to the performance and influence comparisons.

To replay the policies and numerical solvers, keep this folder under the project's `Figures` directory and run `python evaluate_burgers.py` and `python evaluate_classical.py` before plotting. Replay uses the project's notebook 15 reduced-state environment, notebook 15.9 baseline implementation, three files in `agents`, and the classical stage budgets in `Figures/burgers_fig3_data.json`. It also requires the notebook's SciPy, PyTorch, Gymnasium and sb3-contrib dependencies. Checkpoint hashes and recorded optimization steps are in `data/checkpoints.json`.

The performance panels compare FTCS, Lax–Wendroff, RK2 + FD2, and RK4 + FD2. These explicit baselines use second-order spatial differences. The classical data file also contains RK4 + FD4 for reference.

## Definitions

- The nine test queries are the Cartesian product of spatial indices 12, 25 and 38 with time indices 25, 50 and 75. The physical coordinates are obtained using dx = 1/49 and dt = 0.5/137.
- Learned cost counts the coarse evaluations plus the computed nodes in the learned map. Graphs display the second pass and its known initial and boundary data. Counts printed on the maps exclude known data. The final solution colouring uses the notebook's forward evaluation with Picard correction.
- Classical costs follow the notebook's stage-wise dependency-cone convention. The seven resolutions are 13, 17, 25, 33, 50, 99 and 148 spatial nodes. The baseline script recovers the solver step counts from the original stage budgets, evaluates the solution at the physical query time, and samples the exact grid node or uses local cubic interpolation from four nodes. When interpolation is needed, its four source nodes are included in the cone. These are grid-value counts, rather than measurements of wall-clock time.
- In the stencil map, the four percentages use only the policy's explicit menu decisions as their denominator. The shapes are the selected menu offsets before clipping to known data at the boundaries. Forced expansions are tracked separately. The influence figure uses final stencil weights held fixed and includes only unknown interior nodes in each level's moments. The characteristic is integrated backward through the reference velocity field. This diagnostic describes the discrete graph; it does not identify a nonlinear Green's function.
