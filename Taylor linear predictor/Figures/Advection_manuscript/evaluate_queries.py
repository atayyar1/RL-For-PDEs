"""Replay the 2x-dt agents at any queries, one process per seed.  Usage: python evaluate_queries.py out.csv 18,13 25,13 32,13"""
import csv
import sys
from multiprocessing import Pool

from evaluate_advection import DATA, SEEDS, checkpoint, notebook_environment


def replay(args):
    seed, queries = args
    import torch
    torch.set_num_threads(1)
    env = notebook_environment()
    model = env["MaskablePPO"].load(checkpoint(seed), device="cpu",
                custom_objects={"lr_schedule": lambda _: 0., "clip_range": lambda _: 0.})
    rows = []
    for z in queries:
        episode = env["MapEnv"](queries=[z], stops=False, shaping=None, points_cost="step", menu=env["MENU"])
        obs, _ = episode.reset(seed=0)
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=episode.action_masks(), deterministic=True)
            obs, _, terminated, truncated, _ = episode.step(action)
            done = terminated or truncated
        rep = env["report"](episode.m)
        rows.append(dict(seed=seed, ix=z[0], it=z[1], total=rep["points"] + episode.guess_points,
                         coarse=episode.guess_points, error=rep["error"], bound=rep["bound"]))
        print(seed, z, rows[-1]["total"], f"{rows[-1]['error']:.2e}", flush=True)
    return rows


if __name__ == "__main__":
    out, queries = sys.argv[1], [tuple(map(int, q.split(","))) for q in sys.argv[2:]]
    with Pool(len(SEEDS)) as pool:
        rows = [r for part in pool.map(replay, [(s, queries) for s in SEEDS]) for r in part]
    with (DATA / out).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
