"""Maps at later queries (25, 14) and (25, 20) (t* = 0.35, 0.5) for the space-time figure: RK4 + FD2's cone at its
largest stable dt, the fixed-stencil map and the finished seeds. Training used t* <= 0.25, so these extrapolate in t*."""
import json

import numpy as np
import torch

import classical_ks as C
from ks_env import DATA, SEEDS, load_agent, notebook_environment, play, rule_map, run_folder, save_map

LATER = [(25, 14), (25, 20)]


def main():
    torch.set_num_threads(1)
    env = notebook_environment()
    walls, out = C.wall_data(env), {}
    for z in LATER:
        T, tag = z[1] * env["dt"], f"{z[0]}-{z[1]}"
        exact = env["u_true"](z[0] * env["dx"], T)[0]
        N = C.largest_stable_steps(env, "RK4 + FD2", T, walls)
        field = C.solve(env, "RK4 + FD2", N, T, walls)
        conv = C.solve(env, "RK4 + FD2", 8 * N, T, walls)
        nodes, edges, computed = C.cone(env, "RK4 + FD2", z, N)
        np.savez_compressed(DATA / f"rk4_cone_{tag}.npz", nodes=np.array(nodes), edges=np.array(edges),
                            u=np.array([field[j][i] for i, j in nodes]), n_computed=computed, dt=T / N)
        out[tag] = {"RK4": [computed, 0, float(abs(field[-1][z[0]] - exact)), float(abs(conv[-1][z[0]] - exact))]}
        m, n1 = rule_map(env, z, env["wide"])
        save_map(env, m, env["evaluate"](m), {}, f"reference_map_{tag}.npz")
        out[tag]["reference"] = [len(m["stencil"]), n1, float(env["report"](m)["error"])]
        for seed in SEEDS:
            if not (run_folder(seed) / "final.zip").exists():
                continue
            episode, decisions = play(env, load_agent(env, seed), z)
            save_map(env, episode.m, env["evaluate"](episode.m), decisions, f"seed{seed}_map_{tag}.npz")
            out[tag][f"seed{seed}"] = [len(episode.m["stencil"]), episode.guess_points, float(env["report"](episode.m)["error"])]
        print(z, out[tag], flush=True)
    (DATA / "later_queries.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
