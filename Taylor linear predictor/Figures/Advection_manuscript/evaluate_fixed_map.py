"""Fixed-stencil backward map at the example query (as the Burgers figure): every point uses the five points one level
below (wide-5); where that stencil is not admissible at 2x dt (next to the inflow walls) the point takes its
lowest-score stencil. Saves data/fixed_map.npz for plot_space_time_lw.py."""
from evaluate_advection import EXAMPLE, notebook_environment, save_map

env = notebook_environment()
fallback = []

def fixed(m, p):
    nbs = env["wide"](m, p)
    if env["weights"](p, nbs) is not None:
        return nbs
    fallback.append(p)
    return env["lowest_score"](m, p)

mesh = env["build_map"](EXAMPLE, fixed)
save_map(env, mesh, env["evaluate"](mesh), {}, "fixed_map.npz")
rep = env["report"](mesh)
print(f"fixed stencil at {EXAMPLE}: {rep['points']} points, error {rep['error']:.2e}, "
      f"{len(fallback)} wall points with the lowest-score stencil instead")
