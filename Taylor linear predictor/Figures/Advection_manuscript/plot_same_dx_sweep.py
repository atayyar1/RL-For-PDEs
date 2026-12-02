"""Paper Fig. 1 style for advection: error vs points on the agent's grid (n_x = 50) for every test query.

Classical schemes start at their own largest stable dt (ringed) and are refined to dt_max / f for f in FACTORS;
agents are the 2x-dt checkpoints from data/query_metrics.csv (points include the pass-1 guess).
"""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

with redirect_stdout(io.StringIO()):
    from evaluate_classical import pde_env, schemes, run, stable_steps, QUERIES
    ENV = pde_env()

HERE = Path(__file__).resolve().parent
HERE_DATA = HERE / "data"
N = 50
FACTORS = (1, 2, 3, 4, 6, 8, 16)                                 # dt = dt_max / f; f = 1 is the ringed point
NAMES = {"FTCS": "FTCS", "LW": "LW", "RK2+FD2": "RK2+FD2", "RK4+FD2": "RK4+FD2"}
COLORS = {"FTCS": "#eb6834", "LW": "#1baf7a", "RK2+FD2": "#eda100", "RK4+FD2": "#e87ba4"}
AGENT, SEED_MK = "#2a78d6", {1: "o", 3: "s", 5: "^"}
mpl.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": .4, "pdf.fonttype": 42})


def curves(queries=QUERIES):
    X = np.linspace(0, 1, N)
    out = {z: {} for z in queries}
    for name, (step, stages) in schemes(ENV, N).items():
        n_t = stable_steps(ENV, step, X)
        for z in queries:
            ix, ts = z[0], z[1] * ENV["dt"]                       # x* = ix * dx is a node of the n_x = 50 grid
            for f in FACTORS:
                steps = int(np.ceil(ts * n_t * f / ENV["T"]))
                u = run(ENV, step, steps, ts, X)
                err = abs(u[ix] - ENV["u_true"](ix * ENV["dx"], ts)[0])
                pts = sum(min(N - 2, ix + k) - max(1, ix - k) + 1 for k in range(steps * stages))
                out[z].setdefault(name, []).append((pts, float(err)))
    return out


def agents(metrics="query_metrics.csv"):
    rows = list(csv.DictReader(open(f"{HERE_DATA}/{metrics}")))
    return {(int(r["seed"]), int(r["ix"]), int(r["it"])): (int(r["total"]), float(r["error"])) for r in rows}


def summary(cl, ag, queries):
    """Per query: agents with fewer points AND lower error than every scheme at its stable dt; agents below the
    dt-refined floor (each scheme's most refined dt)."""
    wins = floor_wins = 0
    for z in queries:
        ring = [v[0] for v in cl[z].values()]
        floor = min(v[-1][1] for v in cl[z].values())
        best_p, best_e = min(p for p, _ in ring), min(e for _, e in ring)
        runs = [ag[s, *z] for s in SEED_MK]
        w = sum(p < best_p and e < best_e for p, e in runs)
        f = sum(e < floor for _, e in runs)
        wins, floor_wins = wins + w, floor_wins + f
        print(z, f"classical@stable: fewest pts {best_p}, best err {best_e:.1e}; refined floor {floor:.1e} |",
              "  ".join(f"{p}/{e:.1e}" for p, e in runs), f"| beat all@stable {w}/3, below floor {f}/3")
    print(f"TOTAL beat all@stable {wins}/{3 * len(queries)}, below floor {floor_wins}/{3 * len(queries)}")


def main(queries=QUERIES, metrics="query_metrics.csv", name="11_same_dx_sweep_all_queries"):
    cl, ag = curves(queries), agents(metrics)
    summary(cl, ag, queries)
    json.dump({f"{z[0]},{z[1]}": v for z, v in cl.items()}, open(f"{HERE_DATA}/{name}.json", "w"))
    rows = (len(queries) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(7.2, 2.15 * rows + .4), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, z in zip(axes.flat, queries):
        for scheme in COLORS:
            P, E = zip(*cl[z][scheme])
            ax.plot(P, E, color=COLORS[scheme], lw=.9, ls="-.", marker=".", ms=2.5, zorder=2)
            ax.scatter(P[0], E[0], s=40, facecolor="none", edgecolor=COLORS[scheme], lw=.9, zorder=3,
                       label=NAMES[scheme])
        for seed, marker in SEED_MK.items():
            p, e = ag[seed, *z]
            ax.scatter(p, e, s=22, color=AGENT, marker=marker, edgecolor="white", lw=.4, zorder=4,
                       label=f"agent, seed {seed}")
        ax.set(xscale="log", yscale="log")
        ax.set_title(rf"$x^*={z[0] * ENV['dx']:.2f},\ t^*={z[1] * ENV['dt']:.2f}$", loc="left")
    for ax, letter in zip(axes.flat, "abcdefghi"):
        ax.text(-.02, 1.035, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
    for ax in axes[-1]:
        ax.set_xlabel("points evaluated")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"error at $z^*$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=7)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:                       # python plot_same_dx_sweep.py metrics.csv name 18,13 25,13 32,13
        main([tuple(map(int, q.split(","))) for q in sys.argv[3:]], sys.argv[1], sys.argv[2])
    else:
        main()
