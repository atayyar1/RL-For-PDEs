"""Discrete influence of each map on the initial data at z* = (25,17), against the exact Green's function.

The PDE is linear and a(x) = C_OU (x - X0), so u(x*, t*) = int G(y) u0(y) dy with G the backward
Ornstein-Uhlenbeck density: a Gaussian with mean X0 + (x* - X0) exp(-C_OU t*) (the characteristic foot) and
variance alpha (exp(-2 C_OU t*) - 1) / (-C_OU). The map's influences beta on the t = 0 nodes, divided by dx,
are its discrete version; Lax-Wendroff's kernel at its own largest stable dt is shown for contrast.
"""
import io
import json
from contextlib import redirect_stdout

import numpy as np
import matplotlib.pyplot as plt

from plot_advection import DATA, DT, DX, INK, SEEDS, SEED_COLORS, MARKERS, Z, grid, panel, save

with redirect_stdout(io.StringIO()):
    from evaluate_classical import pde_env, schemes
    ENV = pde_env()
POINTS = {}
NX = ENV["nx"]
X, TSTAR = Z[0] * DX, Z[1] * DT


def exact(y):
    k = -ENV["C_OU"]
    mean = ENV["X0"] + (X - ENV["X0"]) * np.exp(k * TSTAR)
    var = ENV["alpha"] * (np.exp(2 * k * TSTAR) - 1) / k
    return np.exp(-(y - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def map_kernel(name):
    """beta on the interior t = 0 nodes, indexed by ix."""
    m = np.load(DATA / f"{name}_map.npz")
    POINTS[name] = int(m["n_computed"])
    kernel = np.zeros(NX)
    for (i, j), b in zip(m["nodes"], m["beta"]):
        if j == 0 and 0 < i < NX - 1:
            kernel[i] += b
    return kernel


def lw_kernel():
    """d u(x*, t*) / d u0 for Lax-Wendroff at its largest stable dt (walls set to zero: linear part only)."""
    dt_lw = json.loads((DATA / "classical_dt.json").read_text())["stable_dt"]["LW"][str(NX)]
    steps = int(np.ceil(TSTAR / dt_lw))
    tau, step = TSTAR / steps, schemes(ENV, NX)["LW"][0]
    u = np.eye(NX)                                                # column k = response to a unit value at node k
    for j in range(steps):
        u = np.column_stack([step(u[:, k], tau, j * tau) for k in range(NX)])
        u[[0, -1]] = 0
    POINTS["LW"] = sum(min(NX - 2, Z[0] + j) - max(1, Z[0] - j) + 1 for j in range(steps))   # its dependence cone
    kernel = u[Z[0]].copy()
    kernel[[0, -1]] = 0
    return kernel, tau


NODES = np.arange(NX) * DX
distance = lambda k: np.abs(k - exact(NODES) * DX).sum()


def learned_panel(ax, focus=None):
    """Exact Green's function and the three learned maps' influence on the t = 0 nodes (other seeds faded if focus)."""
    y = np.linspace(0, 1, 801)
    ax.plot(y, exact(y), color=INK, lw=1.3, label="Exact Green's function", zorder=1)
    for seed, color, marker in zip(SEEDS, SEED_COLORS, MARKERS):
        k = map_kernel(f"seed{seed}")
        faded = focus is not None and seed != focus
        ax.plot(NODES, k / DX, color=color, marker=marker, ms=3 if faded else 3.6, lw=.8, alpha=.3 if faded else 1,
                zorder=3 if seed == focus else 2,
                label=f"Learned, seed {seed}: {POINTS[f'seed{seed}']} points, L1 {distance(k):.2f}")


def main():
    nodes, y = NODES, np.linspace(0, 1, 801)
    lw, tau = lw_kernel()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, layout="constrained")
    learned_panel(axes[0])
    axes[1].plot(y, exact(y), color=INK, lw=1.3, label="Exact Green's function", zorder=1)
    for ax in axes:
        grid(ax)
    rule = map_kernel("rule")
    axes[1].plot(nodes, rule / DX, color="#757D82", marker="D", ms=3.2, lw=.8, ls=":",
                 label=f"Lowest-score rule: {POINTS['rule']} points, L1 {distance(rule):.2f}")
    axes[1].plot(nodes, lw / DX, color="#DD8400", marker="x", ms=3.8, lw=.8,
                 label=f"Lax–Wendroff, $\\Delta t = {tau / DT:.2f}\\,\\Delta t_{{\\mathrm{{map}}}}$: {POINTS['LW']} points, L1 {distance(lw):.2f}")
    panel(axes[0], "a", "Learned backward maps")
    panel(axes[1], "b", "No-learning rule and Lax–Wendroff")
    axes[0].set_ylabel(r"Influence of $u_0(y)$ on $u(x^*, t^*)$, $\beta/\Delta x$")
    for ax in axes:
        ax.set(xlabel="Position at $t = 0$, $y$", xlim=(0, 1))
        ax.legend(loc="upper left", fontsize=6.5)
    print("L1 to exact:", {s: round(distance(map_kernel(f"seed{s}")), 3) for s in SEEDS},
          "rule", round(distance(rule), 3), "LW", round(distance(lw), 3), "LW negative mass", round(-lw[lw < 0].sum(), 3))
    save(fig, "09_greens_function")


if __name__ == "__main__":
    main()
