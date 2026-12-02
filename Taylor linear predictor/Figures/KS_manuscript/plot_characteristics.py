"""Learned KS maps at centre and off-centre queries with the characteristic through z* (advective term, dx/dt = C1 u, exact solution)
and the influence centre per level (as the advection figure 10). Data: evaluate_off_centre.py."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from plot_space_time import DATA, INK, save
DX, DT, SEEDS = 1 / 49, 0.025, (1, 3, 5)

SETS = {"10_maps_and_characteristics": [(12, 6), (38, 6), (12, 10), (25, 10), (38, 10)],          # the test grid
        "10b_maps_and_characteristics_moving": [(6, 10), (18, 10), (6, 20), (18, 20), (25, 20)]}   # where it moves most
COLUMNS = [z for cols in SETS.values() for z in cols]


def load(seed, z):
    name = f"seed{seed}_map_{z[0]}-{z[1]}.npz"
    return np.load(DATA / name)


def centres(m):
    """Influence-weighted mean x on each time level (computed nodes and t = 0 / wall data)."""
    xy, beta = m["nodes"], np.abs(m["beta"])
    out = []
    for it in np.unique(xy[:, 1]):
        w = beta[xy[:, 1] == it]
        if w.sum() > 1e-9:
            out.append((np.average(xy[xy[:, 1] == it, 0] * DX, weights=w), it * DT))
    return np.array(out)


def main(name, columns):
    COLUMNS = columns
    fig, axes = plt.subplots(len(SEEDS), len(COLUMNS), figsize=(11, 6.6), sharex=True, layout="constrained")
    for col, z in enumerate(COLUMNS):
        xs, ts = z[0] * DX, z[1] * DT
        char = np.loadtxt(DATA / f"characteristic_{z[0]}-{z[1]}.csv", delimiter=",", skiprows=1)
        for row, seed in enumerate(SEEDS):
            ax, m = axes[row, col], load(seed, z)
            xy = m["nodes"] * [DX, DT]
            ax.add_collection(LineCollection(xy[m["edges"]], colors="#8D9AA3", linewidths=.3, alpha=.35))
            size = 2 + 60 * np.abs(m["beta"]) / np.abs(m["beta"]).max()
            ax.scatter(*xy.T, s=size, color="#1376B8", alpha=.7, linewidths=0, zorder=2)
            ax.plot(char[:, 1], char[:, 0], color="#D93429", lw=1.6, zorder=3, label="Characteristic through $z^*$")
            c = centres(m)
            ax.plot(c[:, 0], c[:, 1], color=INK, lw=1.1, ls="--", zorder=3, label="Influence centre per level")
            ax.scatter(xs, ts, s=70, marker="*", color="white", edgecolor=INK, lw=.9, zorder=5)
            ax.set(xlim=(-.02, 1.02), ylim=(-.01, max(z[1] for z in COLUMNS) * DT * 1.04))
            if row == 0:
                ax.set_title(f"$z^*$ = {z}:  $x^*$ = {xs:.2f}, $t^*$ = {ts:.2f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"Seed {seed}\n$t$")
            if row == len(SEEDS) - 1:
                ax.set_xlabel("$x$")
            left = xs > .5                                        # keep the label away from z*
            ax.text(.02 if left else .98, .97, f"{int(m['n_computed'])} pts", transform=ax.transAxes,
                    ha="left" if left else "right", va="top", fontsize=7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, name)


if __name__ == "__main__":
    for name, columns in SETS.items():
        main(name, columns)
