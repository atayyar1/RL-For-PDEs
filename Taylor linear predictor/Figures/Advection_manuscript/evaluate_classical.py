"""Classical explicit schemes for the advection-diffusion problem on the matched grids, each at its own largest stable dt.

Writes data/classical.json: {"ix,it": {scheme: [(points, error) for n in SIZES]}} and data/classical_dt.json
(largest stable dt per scheme and grid). Error at the exact query (x*, t*): the grid node if x* is one, otherwise
a local cubic through the 4 nearest nodes, whose stage cones are then included in the point count.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK = ROOT / "16. Backward Advection Standalone reduced state machine 2dt.ipynb"
SIZES = (13, 17, 25, 33, 50, 99, 148)
QUERIES = [(i, n) for n in (7, 17, 25) for i in (12, 25, 38)]
SCHEMES = ("FTCS", "LW", "RK2+FD2", "RK4+FD2")


def pde_env():
    """The notebook's problem cell (PDE, grid, exact solution, wall data), without its pictures."""
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    source = "".join(cells[1]["source"])
    env = {"np": np}
    exec(source[:source.index("# ── Pictures")], env)
    return env


def schemes(env, n):
    """name -> (one step u -> u_next, stages per step) on n nodes, for u_t + a(x) u_x = alpha u_xx."""
    alpha, A_PRIME, g_left, g_right = env["alpha"], env["A_PRIME"], env["g_left"], env["g_right"]
    h = 1.0 / (n - 1)
    A = env["speed"](np.linspace(0, 1, n))
    rhs = lambda u: np.r_[0.0, alpha * (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2 - A[1:-1] * (u[2:] - u[:-2]) / (2 * h), 0.0]

    def bc(v, t):
        v = v.copy(); v[0], v[-1] = g_left(t), g_right(t); return v

    def lw(u, tau, t):                                            # Lax-Wendroff with the a a' term (notebook cell 17)
        r, nu = alpha * tau / h**2, A[1:-1] * tau / h
        v = u.copy()
        v[1:-1] = u[1:-1] + (r + nu**2 / 2) * (u[2:] - 2 * u[1:-1] + u[:-2]) - nu * (1 - A_PRIME * tau / 2) * (u[2:] - u[:-2]) / 2
        return v

    def rk2(u, tau, t):
        return u + tau * rhs(bc(u + tau / 2 * rhs(u), t + tau / 2))

    def rk4(u, tau, t):
        k1 = rhs(u); k2 = rhs(bc(u + tau / 2 * k1, t + tau / 2))
        k3 = rhs(bc(u + tau / 2 * k2, t + tau / 2)); k4 = rhs(bc(u + tau * k3, t + tau))
        return u + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return {"FTCS": (lambda u, tau, t: u + tau * rhs(u), 1), "LW": (lw, 1), "RK2+FD2": (rk2, 2), "RK4+FD2": (rk4, 4)}


def run(env, step, n_steps, t_end, X):
    """u at t_end after n_steps equal steps (exact wall data), or None if it blows up."""
    tau, u = t_end / n_steps, env["u0"](X)
    for j in range(n_steps):
        u = step(u, tau, j * tau)
        u[0], u[-1] = env["g_left"]((j + 1) * tau), env["g_right"]((j + 1) * tau)
        if not np.all(np.isfinite(u)) or np.abs(u).max() > 10:
            return None
    return u


def stable_steps(env, step, X):
    """Fewest steps over [0, T] such that N, N+1, N+3, N+7 steps all stay stable, with max error below
    max(0.05, twice the same scheme's error at a very small dt on this grid): coarse grids are judged against
    their own spatial error, which alone exceeds 0.05 there."""
    T, uT = env["T"], env["u_true"](X, env["T"])
    tol = max(0.05, 2 * np.abs(run(env, step, 4096, T, X) - uT).max())
    ok = lambda N: all((u := run(env, step, M, T, X)) is not None and np.abs(u - uT).max() < tol for M in (N, N + 1, N + 3, N + 7))
    hi = 1
    while not ok(hi):
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def query_value(sol, X, x):
    """Value at x (grid node or local cubic) and the nodes it reads."""
    nearest = int(np.argmin(abs(X - x)))
    if abs(X[nearest] - x) < 1e-12:
        return sol[nearest], [nearest]
    roots = np.argsort(abs(X - x))[:4]
    return np.polyval(np.polyfit(X[roots], sol[roots], 3), x), list(roots)


def main():
    env = pde_env()
    T, dx, dt = env["T"], env["dx"], env["dt"]
    result = {f"{i},{t}": {} for i, t in QUERIES}
    stable = {}
    for n in SIZES:
        X = np.linspace(0, 1, n)
        for name, (step, stages) in schemes(env, n).items():
            N_T = stable_steps(env, step, X)
            stable.setdefault(name, {})[n] = T / N_T
            for i, t in QUERIES:
                x, ts = i * dx, t * dt
                steps = int(np.ceil(ts * N_T / T))
                sol = run(env, step, steps, ts, X)
                if sol is None:
                    raise RuntimeError(f"Unstable solution at {(i, t)}, {name}, n={n}")
                value, roots = query_value(sol, X, x)
                left, right = min(roots), max(roots)
                pts = sum(min(n - 2, right + j) - max(1, left - j) + 1 for j in range(steps * stages))
                result[f"{i},{t}"].setdefault(name, []).append((int(pts), float(abs(value - env["u_true"](x, ts)[0]))))
        print("Classical grid", n, flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/classical.json").write_text(json.dumps(result, indent=1))
    (HERE / "data/classical_dt.json").write_text(json.dumps({"agent_dt": dt, "stable_dt": stable}, indent=1))


if __name__ == "__main__":
    main()
