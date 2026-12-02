"""(1) Space-time maps at later queries (rows t* = 0.35, 0.5): RK4 + FD2 cone, fixed stencil, learned seeds.
(2) Zoom on the top of each mesh at z* = (25, 10): the last 0.06 time units below z*, x* +- 0.25."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from plot_space_time import DATA, INK, save, sci

DX, DT = 1 / 49, 0.025


def draw(ax, m, dt, norm, z, alpha=.24, size=3.3):
    xy = m["nodes"] * [DX, dt]
    ax.add_collection(LineCollection(xy[m["edges"]], colors="#607782", linewidths=.28, alpha=alpha))
    sc = ax.scatter(*xy.T, c=m["u"], s=size, cmap="plasma", norm=norm, linewidths=0, zorder=2)
    ax.scatter(z[0] * DX, z[1] * DT, s=80, marker="*", color="white", edgecolor=INK, lw=.9, zorder=5)
    return sc


def later(seeds):
    info = json.loads((DATA / "later_queries.json").read_text())
    rows = [(25, 14), (25, 20)]
    cols = ["RK4", "reference"] + [f"seed{s}" for s in seeds]
    titles = {"RK4": "RK4 + FD2 (largest stable $\\Delta t$)", "reference": "Backward map, fixed stencil"}
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.4 * len(cols), 6.6), sharex=True, layout="constrained")
    for r, z in enumerate(rows):
        tag = f"{z[0]}-{z[1]}"
        maps = {"RK4": np.load(DATA / f"rk4_cone_{tag}.npz"), "reference": np.load(DATA / f"reference_map_{tag}.npz")}
        maps.update({f"seed{s}": np.load(DATA / f"seed{s}_map_{tag}.npz") for s in seeds})
        norm = Normalize(min(m["u"].min() for m in maps.values()), max(m["u"].max() for m in maps.values()))
        tau = float(maps["RK4"]["dt"])
        for c, key in enumerate(cols):
            ax, m = axes[r, c], maps[key]
            dt = tau if key == "RK4" else DT
            sc = draw(ax, m, dt, norm, z, alpha=.1 if key == "RK4" else .24)
            ax.set(xlim=(-.018, 1.018), ylim=(-.005, z[1] * DT * 1.04))
            n, n1, err = info[tag][key][:3]
            pts = f"{n:,} + {n1} pass-1" if n1 else f"{n:,}"
            extra = f"\nconverged error ${sci(info[tag]['RK4'][3])}$" if key == "RK4" else ""
            ax.set_title(f"{titles.get(key, 'Learned, seed ' + key[4:])}\n$z^*$ = {z}, {pts} pts, error ${sci(err)}${extra}",
                         fontsize=7.5, loc="left")
            if r == len(rows) - 1:
                ax.set_xlabel("$x$")
            if c == 0:
                ax.set_ylabel(f"$t^*$ = {z[1] * DT:.2f}\n$t$")
        fig.colorbar(sc, ax=axes[r], label="$u$", shrink=.84, pad=.02, aspect=20)
    save(fig, "07b_space_time_later_queries")


def zoom(seed):
    z = (25, 10)
    rk4, fixed, learned = (np.load(DATA / f) for f in ("rk4_cone.npz", "reference_map.npz", f"seed{seed}_map.npz"))
    tau = float(rk4["dt"])
    norm = Normalize(min(m["u"].min() for m in (rk4, fixed, learned)), max(m["u"].max() for m in (rk4, fixed, learned)))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True, layout="constrained")
    for ax, m, dt, title in zip(axes, (rk4, fixed, learned), (tau, DT, DT),
                                ("RK4 + FD2", "Backward map, fixed stencil", f"Backward map, learned (seed {seed})")):
        sc = draw(ax, m, dt, norm, z, alpha=.45, size=18)
        ax.set(xlim=(z[0] * DX - .25, z[0] * DX + .25), ylim=(z[1] * DT - .065, z[1] * DT + .008), xlabel="$x$")
        ax.set_title(f"{title}: top of the mesh", fontsize=8.5, loc="left")
    axes[0].set_ylabel("$t$")
    fig.colorbar(sc, ax=axes, label="$u$", shrink=.84, pad=.02, aspect=20)
    save(fig, "07c_space_time_top_zoom")


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [1, 3]
    later(seeds)
    zoom(seeds[0])
