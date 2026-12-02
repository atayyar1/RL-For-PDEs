"""KS cost/accuracy and policy figures (same set as advection), from data/ written by evaluate_ks.py.

Same dx for every method (n_x = 50). Classical schemes: RK4 + FD2 and FTCS (Euler + FD2) from their own largest
stable dt (ringed) refined to dt/16. Agents and rule maps: total points include the pass-1 guess.
  11_same_dx_sweep_all_queries   error vs points, all nine test queries (the cost/accuracy figure)
  00_cost_accuracy               the paper row: (25,6), (38,14), (25,14); CLI: python plot_ks.py 25,6 38,14 25,14
  02_paired_comparisons          agent / classical: points and error, at the stable dt and at the converged (dt/16) error
  04_stencil_choices_seed{s}     where the policy used its four most frequent shapes at z* = (25, 10)
  05_characteristic_and_spread   centre and width of the influence per level at (25, 10), reference map and seeds
  08_training_curves             episode cost, points and error of the snapshots against training steps
"""
import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Burgers_manuscript"))
from plot_burgers import INK, MARKERS, SEED_COLORS, SHAPES, grid, panel   # noqa: E402  (shared style)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parents[1]
DX, DT = 1 / 49, 0.025
SEEDS = (1, 3, 5)
Z = (25, 10)
QUERIES = [(i, n) for n in (6, 10, 14) for i in (12, 25, 38)]
SCHEMES = {"RK4 + FD2": "#e87ba4", "FTCS (Euler + FD2)": "#eb6834"}
RULES = {}                                                       # classical + agents only (as the Burgers/advection rows)
AGENT = "#2a78d6"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=450, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def load():
    cl = json.loads((DATA / "classical.json").read_text())["queries"]
    cl = {tuple(map(int, k.split(","))): {s: [(p, e) for _, p, e in v] for s, v in d.items()} for k, d in cl.items()}
    rows = {(r["method"], int(r["ix"]), int(r["it"])): (int(r["total"]), float(r["error"]))
            for r in csv.DictReader(open(DATA / "query_metrics.csv"))}
    return cl, rows


def sweep(cl, rows, queries, name):
    nrow = (len(queries) + 2) // 3
    fig, axes = plt.subplots(nrow, 3, figsize=(7.2, 2.15 * nrow + .45), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, z in zip(axes.flat, queries):
        for scheme, color in SCHEMES.items():
            P, E = zip(*cl[z][scheme])
            ax.plot(P, E, color=color, lw=.9, ls="-.", marker=".", ms=2.5, zorder=2)
            ax.scatter(P[0], E[0], s=40, facecolor="none", edgecolor=color, lw=.9, zorder=3, label=scheme)
        for key, (label, color, marker) in RULES.items():
            ax.scatter(*rows[key, *z], s=20, color=color, marker=marker, edgecolor="white", lw=.4, zorder=4, label=label)
        for seed, marker in zip(SEEDS, MARKERS):
            ax.scatter(*rows[f"seed{seed}", *z], s=24, color=AGENT, marker=marker, edgecolor="white", lw=.4, zorder=5,
                       label=f"Agent, seed {seed}")
        ax.set(xscale="log", yscale="log")
        ax.set_title(rf"$x^*={z[0] * DX:.2f},\ t^*={z[1] * DT:.2f}$", loc="left", fontsize=7.5)
        grid(ax)
    for ax, letter in zip(axes.flat, "abcdefghi"):
        ax.text(-.02, 1.035, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
    for ax in axes[-1]:
        ax.set_xlabel("Points evaluated")
    for ax in axes[:, 0]:
        ax.set_ylabel("Error at $z^*$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, name)


def paired(cl, rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.1), sharey=True, layout="constrained")
    cases = [(s, ref) for s in SCHEMES for ref in ("stable", "converged")]
    labels = [f"{s.split(' (')[0]}, {ref} $\\Delta t$" if ref == "stable" else f"{s.split(' (')[0]}, $\\Delta t$/16"
              for s, ref in cases]
    for j, ax in enumerate(axes):
        for m, (scheme, ref) in enumerate(cases):
            for k, (seed, mark, color) in enumerate(zip(SEEDS, MARKERS, SEED_COLORS)):
                base = lambda z: cl[z][scheme][0 if ref == "stable" else -1]
                ratios = [rows[f"seed{seed}", *z][j] / base(z)[j] for z in QUERIES]
                y = m + (k - 1) * .17
                ax.scatter(ratios, [y] * len(ratios), s=8, c=color, alpha=.3, linewidths=0)
                ax.scatter(np.exp(np.mean(np.log(ratios))), y, s=30, marker=mark, color=color, edgecolor="white",
                           lw=.45, zorder=3)
        ax.axvline(1, color=INK, ls="--", lw=.8)
        ax.set(xscale="log", yticks=range(len(cases)), yticklabels=labels, xlabel="Agent / classical scheme")
        ax.grid(axis="x", lw=.45, color="#DCE3E6")
        panel(ax, "ab"[j], ("Point count", "Absolute error")[j])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker=m, color=c, ls="", ms=5, label=f"Seed {s}") for s, m, c in zip(SEEDS, MARKERS, SEED_COLORS)]
    axes[0].legend(handles=handles, ncols=3, loc="upper left", bbox_to_anchor=(0, -.2))
    save(fig, "02_paired_comparisons")


def stencils(seed):
    menu = [np.array(s) for s in json.loads((DATA / "menu.json").read_text())]
    m = np.load(DATA / f"seed{seed}_map.npz")
    ids = m["actions"]
    counter = Counter(int(i) for i in ids if i >= 0)
    fig = plt.figure(figsize=(7.05, 3.65), layout="constrained")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.03, 1])
    ax = fig.add_subplot(outer[0]); forms = outer[1].subgridspec(2, 2)
    xy = m["nodes"][:len(ids)] * [DX, DT]
    ax.scatter(*xy.T, s=5, c="#BAC6CC", linewidths=0)
    ax.scatter(*xy[ids < 0].T, s=6, c="#697783", marker="x", lw=.5)
    reach = max(abs(o[:, 0]).max() for o in menu)
    for k, ((idx, count), color) in enumerate(zip(counter.most_common(4), SHAPES)):
        ax.scatter(*xy[ids == idx].T, c=color, s=8, linewidths=0)
        bx = fig.add_subplot(forms[k // 2, k % 2]); offsets = menu[idx]
        cand = np.array([(i, j) for i in range(-reach, reach + 1) for j in (-3, -2, -1, 0) if (i, j) != (0, 0)])
        bx.scatter(*cand.T, c="#C9D3D8", s=6, linewidths=0)
        bx.add_collection(LineCollection([[o, (0, 0)] for o in offsets], colors=color, lw=1, alpha=.7))
        bx.scatter(*offsets.T, c=color, s=20, zorder=3, linewidths=0)
        bx.scatter(0, 0, marker="*", s=40, color=INK)
        bx.set(xlim=(-reach - .5, reach + .5), ylim=(-3.4, .6), xticks=[-reach, 0, reach], yticks=[-3, -2, -1, 0])
        bx.set_title(f"Shape {k + 1}   {count / sum(counter.values()):.1%}", loc="left", fontsize=8, color=color)
        if k >= 2: bx.set_xlabel(r"$\Delta i$")
        if k % 2 == 0: bx.set_ylabel(r"$\Delta n$")
    ax.set(xlabel="$x$", ylabel="$t$", xlim=(-.015, 1.015), ylim=(-.005, Z[1] * DT * 1.05))
    panel(ax, "a", f"Stencil choices · seed {seed}")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#BAC6CC", label="Other choices", ms=4),
                       Line2D([], [], marker="x", ls="", color="#697783", label="Forced", ms=4)], loc="upper right")
    save(fig, f"04_stencil_choices_seed{seed}")


def spread():
    char = np.loadtxt(DATA / "characteristic_25-10.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.15), sharey=True, layout="constrained")
    for key, color, ls in [("reference", "#757D82", ":")] + [(f"seed{s}", c, l) for s, c, l in zip(SEEDS, SEED_COLORS, ("-", "--", "-."))]:
        d = np.load(DATA / f"{key}_map.npz"); n = int(d["n_computed"]); xy = d["nodes"][:n]
        w_all = np.abs(d["beta"][:n]); rows = []
        for it in np.unique(xy[:, 1]):
            which = xy[:, 1] == it; w = w_all[which]; x = xy[which, 0] * DX
            if w.sum() == 0: continue
            c = np.average(x, weights=w)
            rows.append((c, np.sqrt(np.average((x - c) ** 2, weights=w)), it * DT))
        c, s, t = np.array(rows).T
        label = "Fixed stencil" if key == "reference" else f"Seed {key[4:]}"
        axes[0].plot(c, t, color=color, ls=ls, lw=1.25, label=label)
        axes[1].plot(s, t, color=color, ls=ls, lw=1.25)
    axes[0].plot(char[:, 1], char[:, 0], color="#007F83", ls="--", lw=1.15, label="Characteristic ($dx/dt = u/L$)")
    axes[0].set(xlabel="Position, $x$", ylabel="Time, $t$"); axes[1].set_xlabel("Weighted standard deviation in $x$")
    for ax, letter, title in zip(axes, "ab", ("Centre of influence", "Width of influence")):
        panel(ax, letter, title); grid(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    save(fig, "05_characteristic_and_spread")


def training(cl):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    later = json.loads((DATA / "later_queries.json").read_text())
    ref = {(25, 10): cl[25, 10]["RK4 + FD2"][-1][1], (25, 14): later["25-14"]["RK4"][3]}
    fig, ax = plt.subplot_mosaic([["cost", "p_train", "e_train"], ["cost", "p_watch", "e_watch"]],
                                 figsize=(11, 5.2), layout="constrained")
    for seed, color in zip(SEEDS, SEED_COLORS):
        folder = sorted(glob.glob(str(ROOT / f"runs*/nb17_ks_menu_multi_z25-10_eps1e-03_seed{seed}_dt025_reduced")))[-1]
        ev = EventAccumulator(glob.glob(folder + "_1/events.*")[0]); ev.Reload()
        cost = np.array([(r.step, -r.value) for r in ev.Scalars("rollout/ep_rew_mean")])
        ax["cost"].plot(cost[:, 0] / 1e6, cost[:, 1], color=color, lw=1.2, label=f"seed {seed}")
        snaps = json.load(open(folder + "/snapshots.json"))
        for z, key in (((25, 10), "train"), ((25, 14), "watch")):
            s = np.array([(d["steps"], d["points"], d["error"]) for d in snaps if tuple(d["z"]) == z])
            ax[f"p_{key}"].plot(s[:, 0] / 1e6, s[:, 1], color=color, lw=1.2)
            ax[f"e_{key}"].plot(s[:, 0] / 1e6, s[:, 2], color=color, lw=1.2)
    ax["cost"].set(yscale="log", xlabel="Training steps (millions)", ylabel="Episode cost (−return, rolling mean)",
                   title="Training cost (all training queries)")
    ax["cost"].legend(frameon=False)
    for z, key in (((25, 10), "train"), ((25, 14), "watch")):
        name = "training query" if key == "train" else "unseen query"
        ax[f"p_{key}"].set(ylabel="Points (pass 2)", title=f"Points, {name} $z^*$ = {z}")
        ax[f"e_{key}"].set(yscale="log", ylabel="Error at $z^*$", title=f"Error, {name} $z^*$ = {z}")
        ax[f"e_{key}"].axhline(ref[z], color=INK, ls="--", lw=.9, label="RK4 + FD2, converged in $\\Delta t$")
        ax[f"e_{key}"].legend(frameon=False, fontsize=7)
    for key in ("p_watch", "e_watch"):
        ax[key].set_xlabel("Training steps (millions)")
    save(fig, "08_training_curves")


if __name__ == "__main__":
    cl, rows = load()
    if len(sys.argv) > 1:
        sweep(cl, rows, [tuple(map(int, q.split(","))) for q in sys.argv[1:]], "00_cost_accuracy")
    else:
        sweep(cl, rows, QUERIES, "11_same_dx_sweep_all_queries")
        sweep(cl, rows, [(25, 6), (38, 14), (25, 14)], "00_cost_accuracy")       # paper row (chosen Dec 2)
        paired(cl, rows)
        for seed in SEEDS:
            stencils(seed)
        spread()
        training(cl)
