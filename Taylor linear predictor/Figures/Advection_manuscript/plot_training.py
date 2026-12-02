"""Training curves of the 2x-dt advection runs: episode cost, and points/error of the deterministic policy
at the training query (25,15) and the watch query (25,25), against training steps."""
import glob
import json

import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from plot_advection import HERE, INK, SEEDS, SEED_COLORS, save

ROOT = HERE.parents[1]
RUN = "runs*/nb16_adv_ou_menu_multi_z25-15_eps1e-03_seed{s}_2dt_wall_pass1_obs66"
# Classical schemes at their own largest stable dt on n_x = 50 (error at the query).
CLASSICAL = {(25, 15): {"Lax–Wendroff": 1.66e-3, "RK2 + FD2": 5.05e-4},
             (25, 25): {"Lax–Wendroff": 2.66e-3, "RK2 + FD2": 1.63e-3}}


def load(seed):
    folder = sorted(glob.glob(str(ROOT / RUN.format(s=seed))))[-1]
    events = EventAccumulator(glob.glob(folder + "_1/events.*")[0])
    events.Reload()
    reward = events.Scalars("rollout/ep_rew_mean")
    snaps = json.load(open(folder + "/snapshots.json"))
    return np.array([(r.step, -r.value) for r in reward]), snaps


def main():
    fig, ax = plt.subplot_mosaic([["cost", "p_train", "e_train"], ["cost", "p_watch", "e_watch"]],
                                 figsize=(11, 5.2), layout="constrained")
    for seed, color in zip(SEEDS, SEED_COLORS):
        cost, snaps = load(seed)
        ax["cost"].plot(cost[:, 0] / 1e6, cost[:, 1], color=color, lw=1.2, label=f"seed {seed}")
        for z, key in (((25, 15), "train"), ((25, 25), "watch")):
            s = np.array([(d["steps"], d["points"], d["error"]) for d in snaps if tuple(d["z"]) == z])
            ax[f"p_{key}"].plot(s[:, 0] / 1e6, s[:, 1], color=color, lw=1.2)
            ax[f"e_{key}"].plot(s[:, 0] / 1e6, s[:, 2], color=color, lw=1.2)
    ax["cost"].set(yscale="log", xlabel="Training steps (millions)", ylabel="Episode cost (−return, rolling mean)",
                   title="Training cost (all training queries)")
    ax["cost"].yaxis.set_major_formatter(plt.ScalarFormatter())
    ax["cost"].yaxis.set_minor_formatter(plt.ScalarFormatter())
    ax["cost"].legend(frameon=False)
    for z, key in (((25, 15), "train"), ((25, 25), "watch")):
        name = "training query" if key == "train" else "unseen query"
        ax[f"p_{key}"].set(ylabel="Points (pass 2)", title=f"Points, {name} $z^*$ = {z}")
        ax[f"e_{key}"].set(yscale="log", ylabel="Error at $z^*$", title=f"Error, {name} $z^*$ = {z}")
        for (label, value), style in zip(CLASSICAL[z].items(), ("--", ":")):
            ax[f"e_{key}"].axhline(value, color=INK, ls=style, lw=.9, label=label)
        ax[f"e_{key}"].legend(frameon=False, fontsize=7)
    for key in ("p_watch", "e_watch"):
        ax[key].set_xlabel("Training steps (millions)")
    save(fig, "08_training_curves")


if __name__ == "__main__":
    main()
