"""Learned KS maps at centre and off-centre queries and the characteristic of the advective term through each z*
(dx/dt = C1 u, exact solution, Heun steps on the reference time grid), as the Burgers/advection figure 10."""
import numpy as np
import torch

from ks_env import DATA, SEEDS, load_agent, notebook_environment, play, run_folder, save_map

SETS = {"10_maps_and_characteristics": [(12, 6), (38, 6), (12, 10), (25, 10), (38, 10)],          # the test grid
        "10b_maps_and_characteristics_moving": [(6, 10), (18, 10), (6, 20), (18, 20), (25, 20)]}   # where it moves most
COLUMNS = [z for cols in SETS.values() for z in cols]


def characteristic(env, z):
    h, x = env["DT_REF"], z[0] * env["dx"]
    t = z[1] * env["dt"]
    speed = lambda x, t: env["C1"] * env["u_true"](x, round(t / h) * h)[0]
    out = [(t, x)]
    while t > 1e-12:
        k1 = speed(x, t)
        k2 = speed(x - h * k1, t - h)
        x, t = x - h * (k1 + k2) / 2, t - h
        out.append((max(t, 0.0), x))
    return np.array(out)


def main():
    torch.set_num_threads(1)
    env = notebook_environment()
    for z in COLUMNS:
        np.savetxt(DATA / f"characteristic_{z[0]}-{z[1]}.csv", characteristic(env, z), delimiter=",",
                   header="t,x", comments="")
    for seed in SEEDS:
        if not (run_folder(seed) / "final.zip").exists():
            print(f"seed {seed}: still training, skipped"); continue
        model = load_agent(env, seed)
        for z in COLUMNS:
            episode, decisions = play(env, model, z)
            save_map(env, episode.m, env["evaluate"](episode.m), decisions, f"seed{seed}_map_{z[0]}-{z[1]}.npz")
            print(seed, z, len(episode.m["stencil"]), flush=True)


if __name__ == "__main__":
    main()
