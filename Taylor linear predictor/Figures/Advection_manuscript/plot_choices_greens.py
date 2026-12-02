"""Stencil choices of one seed (figure 04) above the learned maps' influence on the initial data against the exact
Green's function at z* = (25, 17) (left panel of figure 09). Usage: python plot_choices_greens.py -> one file per seed."""
import numpy as np
import matplotlib.pyplot as plt

from plot_advection import DATA, SEEDS, draw_choices, grid, panel, save
from plot_greens_function import learned_panel


def main(seed, maps, row=False):
    if row:                                           # one row: choice map | smaller shapes | panel b
        fig = plt.figure(figsize=(10.2, 3.3), layout="constrained")
        cells = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
        draw_choices(fig, cells[0], maps, seed, ratios=(1, .32), column=True, title="Stencil choices")
    else:
        fig = plt.figure(figsize=(7.05, 5.6), layout="constrained")
        cells = fig.add_gridspec(2, 1, height_ratios=[3.3, 2.3])
        draw_choices(fig, cells[0], maps, seed, title="Stencil choices")
    ax = fig.add_subplot(cells[1])
    learned_panel(ax, focus=seed)
    grid(ax)
    panel(ax, "b", "Influence of the initial data")
    ax.set(xlabel="Position at $t = 0$, $y$", ylabel=r"$\beta/\Delta x$", xlim=(0, 1))
    ax.legend(loc="upper left", fontsize=6 if row else 7)
    if row:
        ax.set_ylim(-.15, 4.7)                        # room for the legend above the curves
    save(fig, f"13_choices_greens_seed{seed}{'_row' if row else ''}")


if __name__ == "__main__":
    maps = {s: np.load(DATA / f"seed{s}_map.npz") for s in SEEDS}
    for seed in SEEDS:
        main(seed, maps)
        main(seed, maps, row=True)
