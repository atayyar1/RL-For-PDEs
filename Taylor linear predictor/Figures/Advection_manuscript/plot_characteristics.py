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


def draw_query(ax, seed, z, count=True):
    """Map at z* with |beta|-sized nodes, the characteristic through z* and the influence centre per level."""
    xs, ts = z[0] * DX, z[1] * DT
    t = np.linspace(ts, 0, 400)
    char = X0 + (xs - X0) * np.exp(-C_OU * (ts - t))
    inside = (char >= 0) & (char <= 1)
    m = load(seed, z)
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
    if not count:
        return
    left = xs > .5                                        # keep the label away from z*
    ax.text(.02 if left else .98, .97, f"{int(m['n_computed'])} pts", transform=ax.transAxes,
            ha="left" if left else "right", va="top", fontsize=7)


def main():
    fig, axes = plt.subplots(len(SEEDS), len(COLUMNS), figsize=(11, 6.6), sharex=True, layout="constrained")
    for col, z in enumerate(COLUMNS):
        for row, seed in enumerate(SEEDS):
            ax = axes[row, col]
            draw_query(ax, seed, z)
            if row == 0:
                ax.set_title(f"$z^*$ = {z}:  $x^*$ = {z[0] * DX:.2f}, $t^*$ = {z[1] * DT:.2f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"Seed {seed}\n$t$")
            if row == len(SEEDS) - 1:
                ax.set_xlabel("$x$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "10_maps_and_characteristics")


def row_figure(seed, queries=((12, 17), (25, 17), (38, 17))):
    """One seed, left / centre / right queries at t* = 0.31."""
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.75), sharey=True, layout="constrained")
    for ax, letter, z in zip(axes, "abc", queries):
        draw_query(ax, seed, z, count=False)
        ax.set_title(f"{letter}   $x^*$ = {z[0] * DX:.2f}", loc="left", fontweight="semibold")
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("$t$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, f"10b_characteristics_t031_seed{seed}")


if __name__ == "__main__":
    main()
    for s in SEEDS:
        row_figure(s)
