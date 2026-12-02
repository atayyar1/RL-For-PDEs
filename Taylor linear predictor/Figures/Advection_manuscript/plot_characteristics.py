"""Learned maps at centre and off-centre queries with the characteristic through z* and the influence centre per level.

a(x) = C_OU (x - X0) changes sign at X0 = 0.5. Traced back in time, characteristics move away from X0:
x(t) = X0 + (x* - X0) exp(-C_OU (t* - t)). At the centre query (25,17), x* = 0.51, so it barely moves.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from plot_advection import DATA, DT, DX, INK, SEEDS, save

C_OU, X0 = -3.0, 0.5
COLUMNS = [(12, 7), (38, 7), (12, 17), (25, 17), (38, 17)]


def load(seed, z):
    name = f"seed{seed}_map.npz" if z == (25, 17) else f"seed{seed}_map_{z[0]}-{z[1]}.npz"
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


def main():
    fig, axes = plt.subplots(len(SEEDS), len(COLUMNS), figsize=(11, 6.6), sharex=True, layout="constrained")
    for col, z in enumerate(COLUMNS):
        xs, ts = z[0] * DX, z[1] * DT
        t = np.linspace(ts, 0, 400)
        char = X0 + (xs - X0) * np.exp(-C_OU * (ts - t))
        inside = (char >= 0) & (char <= 1)
        for row, seed in enumerate(SEEDS):
            ax, m = axes[row, col], load(seed, z)
            xy = m["nodes"] * [DX, DT]
            ax.add_collection(LineCollection(xy[m["edges"]], colors="#8D9AA3", linewidths=.3, alpha=.35))
            size = 2 + 60 * np.abs(m["beta"]) / np.abs(m["beta"]).max()
            ax.scatter(*xy.T, s=size, color="#1376B8", alpha=.7, linewidths=0, zorder=2)
            ax.plot(char[inside], t[inside], color="#D93429", lw=1.6, zorder=3, label="Characteristic through $z^*$")
            c = centres(m)
            ax.plot(c[:, 0], c[:, 1], color=INK, lw=1.1, ls="--", zorder=3, label="Influence centre per level")
            ax.scatter(xs, ts, s=70, marker="*", color="white", edgecolor=INK, lw=.9, zorder=5)
            ax.axvline(X0, color="#008568", lw=.7, ls=":", zorder=1, label="$a(x) = 0$")
            ax.set(xlim=(-.02, 1.02), ylim=(-.01, .33))
            if row == 0:
                ax.set_title(f"$z^*$ = {z}:  $x^*$ = {xs:.2f}, $t^*$ = {ts:.2f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"Seed {seed}\n$t$")
            if row == len(SEEDS) - 1:
                ax.set_xlabel("$x$")
            left = xs > .5                                        # keep the label away from z*
            ax.text(.02 if left else .98, .97, f"{int(m['n_computed'])} pts", transform=ax.transAxes,
                    ha="left" if left else "right", va="top", fontsize=7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "10_maps_and_characteristics")


if __name__ == "__main__":
    main()
