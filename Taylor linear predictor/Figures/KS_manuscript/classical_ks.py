"""Explicit KS schemes on the agent's grid (n_x = 50): FD2 in space (u_x, u_xx central 3-point, u_xxxx 5-point),
RK4 or forward Euler (FTCS) in time. The 2 outer columns on each side are known data (reference, spline in t), as for
the backward map. Points = the computed points in z*'s dependence cone counted per stage (each stage reaches +-2
columns; RK4 has 4 stages per step, FTCS 1), the stage-cone convention of the Burgers/advection sets."""
import numpy as np
from scipy.interpolate import CubicSpline

STAGES, WIDTH = {"RK4 + FD2": 4, "FTCS (Euler + FD2)": 1}, 2
REACH = {k: WIDTH * n for k, n in STAGES.items()}    # columns per step (for drawing the cone)


def wall_data(env):
    """Cubic spline in t of the 4 known columns (0, 1, nx-2, nx-1) from the reference."""
    nx, x = env["nx"], env["x_grid"]
    cols = [0, 1, nx - 2, nx - 1]
    ts = np.arange(0.0, env["T"] + 1e-12, env["DT_REF"])
    vals = np.array([env["u_true"](x[cols], t) for t in ts])
    return cols, CubicSpline(ts, vals)


def rhs(env, u):
    """u_t = -C1 u u_x - C2 u_xx - C4 u_xxxx on the interior columns 2..nx-3 (zero elsewhere)."""
    dx, f = env["dx"], np.zeros_like(u)
    i = np.arange(2, env["nx"] - 2)
    ux = (u[i + 1] - u[i - 1]) / (2 * dx)
    uxx = (u[i + 1] - 2 * u[i] + u[i - 1]) / dx**2
    uxxxx = (u[i + 2] - 4 * u[i + 1] + 6 * u[i] - 4 * u[i - 1] + u[i - 2]) / dx**4
    f[i] = -env["C1"] * u[i] * ux - env["C2"] * uxx - env["C4"] * uxxxx
    return f


def solve(env, scheme, steps, t_end, walls=None):
    """u(x, t_end) with `steps` equal steps; the field at every step (steps + 1, nx). None if it blows up."""
    cols, spline = walls or wall_data(env)
    h = t_end / steps
    u = env["u0"](env["x_grid"]).astype(float)
    u[cols] = spline(0.0)
    field = [u.copy()]
    def stage(v, t):
        v = v.copy(); v[cols] = spline(t); return v
    for n in range(steps):
        t = n * h
        if scheme == "FTCS (Euler + FD2)":
            u = u + h * rhs(env, u)
        else:
            k1 = rhs(env, u)
            k2 = rhs(env, stage(u + h / 2 * k1, t + h / 2))
            k3 = rhs(env, stage(u + h / 2 * k2, t + h / 2))
            k4 = rhs(env, stage(u + h * k3, t + h))
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        u[cols] = spline(t + h)
        if not np.all(np.isfinite(u)) or np.abs(u).max() > 1e3:
            return None
        field.append(u.copy())
    return np.array(field)


def stage_points(env, scheme, ix, steps):
    """Computed points of the stage cone of column ix: every stage level, +-WIDTH per stage, walls and t = 0 known."""
    nx, cur, count = env["nx"], {ix}, 0
    for _ in range(STAGES[scheme] * steps):
        cur = {i for i in cur if 2 <= i <= nx - 3}
        count += len(cur)
        cur = {k for i in cur for k in range(max(0, i - WIDTH), min(nx - 1, i + WIDTH) + 1)}
    return count


def cone(env, scheme, z, steps):
    """Dependence cone of z on a `steps`-step solve, drawn per step: nodes (ix, level), edges (user, used), and the
    computed points counted per stage (stage_points)."""
    nx, r = env["nx"], REACH[scheme]
    root = (z[0], steps)
    nodes, ids, edges = [root], {root: 0}, []
    for i, j in nodes:
        if j == 0 or i < 2 or i > nx - 3:                        # IC or known wall columns
            continue
        for k in range(max(0, i - r), min(nx - 1, i + r) + 1):
            parent = (k, j - 1)
            if parent not in ids:
                ids[parent] = len(nodes)
                nodes.append(parent)
            edges.append((ids[i, j], ids[parent]))
    return nodes, edges, stage_points(env, scheme, z[0], steps)


def largest_stable_steps(env, scheme, t_end, walls):
    """Fewest steps (largest dt) whose solves at N, N+1, N+3, N+7 steps all stay bounded and close to the reference."""
    exact = env["u_true"](env["x_grid"], t_end)
    tol = 2 * np.abs(solve(env, scheme, 4096, t_end, walls)[-1] - exact).max()   # within 2x of the converged error (KS errors ~1e-3: the advection floor 0.05 lets growing runs through)
    ok = lambda N: all((u := solve(env, scheme, M, t_end, walls)) is not None and np.abs(u[-1] - exact).max() < tol
                       for M in (N, N + 1, N + 3, N + 7))
    lo, hi = 1, 8
    while not ok(hi):
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi
