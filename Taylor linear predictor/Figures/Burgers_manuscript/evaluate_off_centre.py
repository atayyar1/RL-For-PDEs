"""Learned maps at off-centre queries and the characteristic through each z* (as the advection figure 10).
The characteristic solves dx/dt = u(x, t) backward from z* with the exact solution."""
import numpy as np
import torch
from scipy.integrate import solve_ivp

from evaluate_burgers import DATA, ROOT, SEEDS, notebook_environment, save_map

QUERIES = [(12, 25), (38, 25), (12, 50), (38, 50)]       # (25, 50) is saved by evaluate_burgers.py


def main():
    torch.set_num_threads(1)
    env = notebook_environment()
    for seed in SEEDS:
        model = env["MaskablePPO"].load(ROOT / "agents" / f"burgers_multi_obs54_seed{seed}_best.zip", device="cpu",
                    custom_objects={"lr_schedule": lambda _: 0., "clip_range": lambda _: 0.})
        for z in QUERIES:
            episode = env["MapEnv"](queries=[z], menu=env["MENU"])
            obs, _ = episode.reset(seed=0)
            decisions, done = {}, False
            while not done:
                p = env["next_point"](episode.m)
                action, _ = model.predict(obs, action_masks=episode.action_masks(), deterministic=True)
                decisions[p] = int(action)
                obs, _, terminated, truncated, _ = episode.step(action)
                done = terminated or truncated
            save_map(env, episode.m, env["evaluate"](episode.m), decisions, f"seed{seed}_map_{z[0]}-{z[1]}.npz")
            print(seed, z, env["report"](episode.m)["points"], flush=True)
    for z in QUERIES + [(25, 50)]:
        times = np.linspace(z[1] * env["dt"], 0, 101)
        sol = solve_ivp(lambda t, x: env["u_true"](x, t), (times[0], 0.), [z[0] * env["dx"]],
                        t_eval=times, rtol=1e-8, atol=1e-10)
        assert sol.success
        np.savetxt(DATA / f"characteristic_{z[0]}-{z[1]}.csv", np.column_stack([times, sol.y[0]]),
                   delimiter=",", header="t,x", comments="")


if __name__ == "__main__":
    main()
