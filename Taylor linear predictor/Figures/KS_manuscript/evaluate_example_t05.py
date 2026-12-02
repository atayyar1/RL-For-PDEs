"""RK4 + FD2 cone for the results figure at z* = (25, 20) (t* = 0.5). The bisection limit there (64 steps) sits at the
onset of instability (max error over x 1.6x its converged value, error at z* 7.4e-2), so the figure uses the largest dt
whose max error over x is within 1% of the converged one (67 steps)."""
import json

import numpy as np

import classical_ks as C
from ks_env import DATA, notebook_environment

Z = (25, 20)


def main():
    env = notebook_environment()
    walls, T = C.wall_data(env), Z[1] * env["dt"]
    exact = env["u_true"](env["x_grid"], T)
    converged = np.abs(C.solve(env, "RK4 + FD2", 4096, T, walls)[-1] - exact)
    N = C.largest_stable_steps(env, "RK4 + FD2", T, walls)
    while True:
        field = C.solve(env, "RK4 + FD2", N, T, walls)
        if field is not None and np.abs(field[-1] - exact).max() <= 1.01 * converged.max():
            break
        N += 1
    nodes, edges, computed = C.cone(env, "RK4 + FD2", Z, N)
    np.savez_compressed(DATA / "rk4_cone_25-20_converged.npz", nodes=np.array(nodes), edges=np.array(edges),
                        u=np.array([field[j][i] for i, j in nodes]), n_computed=computed, dt=T / N,
                        error=abs(field[-1][Z[0]] - exact[Z[0]]), converged=converged[Z[0]])
    print(N, computed, abs(field[-1][Z[0]] - exact[Z[0]]), converged[Z[0]])


if __name__ == "__main__":
    main()
