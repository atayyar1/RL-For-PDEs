"""Save the learned and lowest-score maps at off-centre queries, where the characteristic moves (a(x*) != 0)."""
import os

import torch

from evaluate_advection import DATA, checkpoint, notebook_environment, save_map, SEEDS

QUERIES = [(12, 7), (38, 7), (12, 17), (38, 17)]


def main():
    torch.set_num_threads(1)
    env = notebook_environment()
    for seed in SEEDS:
        model = env["MaskablePPO"].load(checkpoint(seed), device="cpu",
                    custom_objects={"lr_schedule": lambda _: 0., "clip_range": lambda _: 0.})
        for z in QUERIES:
            episode = env["MapEnv"](queries=[z], stops=False, shaping=None, points_cost="step", menu=env["MENU"])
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
    for z in QUERIES:
        rule = env["build_map"](z, env["lowest_score"])
        save_map(env, rule, env["evaluate"](rule), {}, f"rule_map_{z[0]}-{z[1]}.npz")


if __name__ == "__main__":
    main()
