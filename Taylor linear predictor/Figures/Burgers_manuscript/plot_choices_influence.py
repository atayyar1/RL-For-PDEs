"""Stencil choices of one seed (figure 04) above the centre of influence per time level at z* = (25, 50) for the three
seeds and the fixed stencil, with the characteristic (left panel of figure 05). Usage: python plot_choices_influence.py"""
import numpy as np
import matplotlib.pyplot as plt

from plot_burgers import DATA, SEEDS, SEED_COLORS, draw_choices, grid, influence_profile, panel, save

STYLE = {"fixed": ":", 1: "-", 3: "--", 5: "-."}


def main(seed, maps, row=False):
    char = np.loadtxt(DATA / "characteristic.csv", delimiter=",", skiprows=1)
    if row:                                           # one row: choice map | smaller shapes | panel b
        fig = plt.figure(figsize=(10.2, 3.3), layout="constrained")
        cells = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
        draw_choices(fig, cells[0], maps, seed, ratios=(1, .32), column=True, title="Stencil choices")
    else:
        fig = plt.figure(figsize=(7.05, 5.6), layout="constrained")
        cells = fig.add_gridspec(2, 1, height_ratios=[3.3, 2.3])
        draw_choices(fig, cells[0], maps, seed, title="Stencil choices")
    ax = fig.add_subplot(cells[1])
    for key, color in zip(("fixed", *SEEDS), ("#757D82", *SEED_COLORS)):
        times, centres, _ = influence_profile(maps[key])
        faded = key not in ("fixed", seed)
        ax.plot(centres, times, color=color, lw=1.25, ls=STYLE[key], alpha=.3 if faded else 1, zorder=3 if key == seed else 2,
                label="Fixed five-point" if key == "fixed" else f"Seed {key}")
    ax.plot(char[:, 1], char[:, 0], color="#007F83", ls="--", lw=1.15, label="Characteristic")
    grid(ax)
    panel(ax, "b", "Centre of influence")
    ax.set(xlabel="Position, $x$", ylabel="$t$")
    ax.legend(loc="upper left", ncols=1)
    save(fig, f"11_choices_influence_seed{seed}{'_row' if row else ''}")


if __name__ == "__main__":
    maps = {s: np.load(DATA / f"seed{s}_map.npz") for s in SEEDS}
    maps["fixed"] = np.load(DATA / "fixed_map.npz")
    for seed in SEEDS:
        main(seed, maps)
        main(seed, maps, row=True)
