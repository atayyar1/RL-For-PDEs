"""Space-time maps, Burgers (top row) and advection (bottom row): Lax-Wendroff at its largest stable dt, the fixed-stencil
backward map, and the learned backward map (seed SEED, named in the caption). Reuses each folder's plot_space_time_lw.py."""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
SEED = 5
ROWS = [("Burgers_manuscript", "fixed_map.npz", "Burgers"), ("Advection_manuscript", "fixed_map.npz", "Advection")]


def load(folder, fixed_name):
    """LW cone, fixed and learned maps of one problem, with its grid and z*."""
    for name in ("plot_space_time_lw", "evaluate_classical", "plot_burgers", "plot_advection"):
        sys.modules.pop(name, None)
    path = str(HERE / folder)
    sys.path.insert(0, path)
    cwd = os.getcwd()
    os.chdir(path)
    try:
        mod = importlib.import_module("plot_space_time_lw")
        lw, tau, reference = mod.lw_map()
    finally:
        os.chdir(cwd)
        sys.path.remove(path)
    fixed = np.load(mod.DATA / fixed_name)
    learned = np.load(mod.DATA / f"seed{SEED}_map.npz")
    return dict(maps=[lw, fixed, learned], tau=tau, reference=reference, DX=mod.DX, DT=mod.DT, Z=mod.Z,
                INK=mod.INK, sci=mod.sci, save=mod.save)


def main():
    rows = [load(folder, fixed) for folder, fixed, _ in ROWS]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.9), sharex=True, layout="constrained")
    titles = ["Lax–Wendroff (largest stable $\\Delta t$)", "Backward map, fixed stencil", "Backward map, learned"]
    for r, (row, (_, _, problem)) in enumerate(zip(rows, ROWS)):
        DX, DT, Z, tau = row["DX"], row["DT"], row["Z"], row["tau"]
        norm = Normalize(min(m["u"].min() for m in row["maps"]), max(m["u"].max() for m in row["maps"]))
        for c, (m, title) in enumerate(zip(row["maps"], titles)):
            ax, dt = axes[r, c], (tau if c == 0 else DT)
            xy = m["nodes"] * [DX, dt]
            ax.add_collection(LineCollection(xy[m["edges"]], colors="#607782", linewidths=.28, alpha=.24))
            sc = ax.scatter(*xy.T, c=m["u"], s=3.3, cmap="plasma", norm=norm, linewidths=0)
            ax.scatter(Z[0] * DX, Z[1] * DT, s=80, marker="*", color="white", edgecolor=row["INK"], lw=.9, zorder=5)
            ax.set(xlim=(-.018, 1.018), ylim=(-.005, Z[1] * DT * 1.04))
            ax.set_title(f"{'abcdef'[3 * r + c]}   {title}", loc="left", pad=17, fontweight="semibold")
            root = np.all(m["nodes"] == (Z[0], round(Z[1] * DT / dt)), axis=1)
            error = abs(m["u"][root].item() - row["reference"])
            ax.text(0, 1.015, rf'{int(m["n_computed"]):,} points$\;\cdot\;\Delta t = {dt / tau:.2f}\,\Delta t_{{\mathrm{{LW}}}}'
                    rf'\;\cdot\;$error ${row["sci"](error)}$', transform=ax.transAxes, va="bottom", fontsize=7, color="#4A5A66")
            if c:
                ax.tick_params(labelleft=False)
            if r == 1:
                ax.set_xlabel("$x$")
        axes[r, 0].set_ylabel(f"{problem}\n$t$")
        fig.colorbar(sc, ax=axes[r], label=r"Solution value $u$", shrink=.84, pad=.025, aspect=18)
    rows[0]["save"].__globals__["HERE"] = HERE                    # save next to this script
    rows[0]["save"](fig, "07_space_time_maps_burgers_advection")


if __name__ == "__main__":
    main()
