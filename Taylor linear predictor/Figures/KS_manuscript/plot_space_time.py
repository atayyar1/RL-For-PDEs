"""KS space-time maps, as the Burgers/advection figure 07: RK4 + FD2's dependence cone, the fixed-stencil (reference)
backward map and the learned map. Usage: python plot_space_time.py [seed] [late]
  default: z* = (25, 10), RK4 at its largest stable dt           -> 07_space_time_maps_seed{s}
  late:    z* = (25, 20) (t* = 0.5), RK4 at its largest dt with converged error (evaluate_example_t05.py)
           -> 07_space_time_maps_t05_seed{s}"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Burgers_manuscript"))
from plot_burgers import INK                                    # noqa: E402  (also sets the shared rcParams)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
Z = (25, 10)


def sci(v):
    e = int(np.floor(np.log10(v)))
    return rf"{v / 10**e:.1f}\times10^{{{e}}}"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=450, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def load(seed, late):
    """The three maps and their (points, pass-1 points, error)."""
    if late:
        z, tag = (25, 20), "25-20"
        rk4 = np.load(DATA / f"rk4_cone_{tag}_converged.npz")
        fixed, learned = np.load(DATA / f"reference_map_{tag}.npz"), np.load(DATA / f"seed{seed}_map_{tag}.npz")
        info = json.loads((DATA / "later_queries.json").read_text())[tag]
        stats = [(int(rk4["n_computed"]), 0, float(rk4["error"]))] + [tuple(info[k][:3]) for k in ("reference", f"seed{seed}")]
        return z, (rk4, fixed, learned), stats, "RK4 + FD2"
    rk4, fixed, learned = (np.load(DATA / f) for f in ("rk4_cone.npz", "reference_map.npz", f"seed{seed}_map.npz"))
    rows = {r["method"]: r for r in csv.DictReader(open(DATA / "query_metrics.csv")) if (int(r["ix"]), int(r["it"])) == Z}
    rk4_err = json.loads((DATA / "classical.json").read_text())["queries"][f"{Z[0]},{Z[1]}"]["RK4 + FD2"][0][2]
    stats = [(int(rk4["n_computed"]), 0, rk4_err)] + [(int(m["n_computed"]), int(rows[k]["coarse"]), float(rows[k]["error"]))
                                                      for m, k in ((fixed, "reference"), (learned, f"seed{seed}"))]
    return Z, (rk4, fixed, learned), stats, "RK4 + FD2 (largest stable $\\Delta t$)"


def main(seed, late=False):
    z, (rk4, fixed, learned), stats, rk4_title = load(seed, late)
    DX, DT, tau = float(fixed["dx"]), float(fixed["dt"]), float(rk4["dt"])
    tstar = z[1] * DT
    maps = [rk4, fixed, learned]
    norm = Normalize(min(m["u"].min() for m in maps), max(m["u"].max() for m in maps))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45), sharex=True, sharey=True, layout="constrained")
    panels = [(rk4, tau, rk4_title), (fixed, DT, "Backward map, fixed stencil"),
              (learned, DT, "Backward map, learned")]
    for ax, letter, (m, dt, title), (n, n1, error) in zip(axes, "abc", panels, stats):
        xy = m["nodes"] * [DX, dt]
        ax.add_collection(LineCollection(xy[m["edges"]], colors="#607782", linewidths=.28, alpha=.12 if m is rk4 else .24))
        sc = ax.scatter(*xy.T, c=m["u"], s=3.3, cmap="plasma", norm=norm, linewidths=0)
        ax.scatter(z[0] * DX, tstar, s=80, marker="*", color="white", edgecolor=INK, lw=.9, zorder=5)
        ax.set(xlim=(-.018, 1.018), ylim=(-.005, tstar * 1.04), xlabel="$x$")
        ax.set_title(f"{letter}   {title}", loc="left", pad=17, fontweight="semibold")
        pts = f"{n:,} + {n1} pass-1" if n1 else f"{n:,}"
        ax.text(0, 1.015, rf'{pts} points$\;\cdot\;\Delta t = {dt / tau:.2f}\,\Delta t_{{\mathrm{{RK4}}}}'
                rf'\;\cdot\;$error ${sci(error)}$', transform=ax.transAxes, va="bottom", fontsize=7, color="#4A5A66")
    axes[0].set_ylabel("$t$")
    fig.colorbar(sc, ax=axes, label=r"Solution value $u$", shrink=.84, pad=.025, aspect=26)
    save(fig, f"07_space_time_maps{'_t05' if late else ''}_seed{seed}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, "late" in sys.argv[2:])
