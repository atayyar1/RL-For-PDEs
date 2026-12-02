# KS a-priori test: greedy (lam 1) on the pass-1 guess vs the exact-derivative oracle, 3x IC, U +-5, nx 50, z* = (25, t* 0.25).
# Usage: python ks_apriori.py DT KX KT_TIME   (pass-1 lattice: every KX columns, every KT_TIME time units)
import sys, json, os, time
import matplotlib; matplotlib.use("Agg")
import numpy as np
DT_NEW, KX, KT_TIME = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
NB = r"C:\Users\amt35\OneDrive - American University of Beirut\RL For PDEs\Taylor linear predictor\15.3 Backward KS Standalone.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
g = {"__name__": "ks"}
t0 = time.time()
for i in (1, 3, 5, 9, 10, 11, 13, 15, 18, 19):
    src = "".join(nb["cells"][i]["source"])
    for cut in ("# ── Check", "# ── Picture", "# ── Cost of each rule"):
        k = src.find(cut)
        if k > 0:
            src = src[:k]
    if i == 3:
        src = src.replace("DT = 0.05", f"DT = {DT_NEW}").replace("T = 22.0, 10.0", "T = 22.0, 0.5")
        src = src.replace("np.cos(2 * np.pi * np.asarray(x, dtype=float)) * (1 + np.sin(2 * np.pi * np.asarray(x, dtype=float)))",
                          "3 * np.cos(2 * np.pi * np.asarray(x, dtype=float)) * (1 + np.sin(2 * np.pi * np.asarray(x, dtype=float)))")
    if i == 11:
        src = src.replace("KX, KT, P1_PICARD = 3, 6, 2", f"KX, KT, P1_PICARD = {KX}, {max(1, round(KT_TIME / DT_NEW))}, 2")
    if i == 15:
        src = src.replace("U_RANGE = np.linspace(-3, 3, 7)", "U_RANGE = np.linspace(-5, 5, 11)").replace(
            "for u in (-3.0, 0.0, 3.0):", "for u in (-5.0, 0.0, 5.0):")
    src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("%", "!"))).replace("plt.show()", "plt.close('all')")
    exec(compile(src, f"cell{i}", "exec"), g)
nt_z = int(round(0.25 / g["dt"]))
z = (25, nt_z)
out = dict(dt=g["dt"], KX=g["KX"], KT=g["KT"], menu=len(g["MENU"]))
# a priori: pass-1 guess (build_map makes z*'s guess active)
t1 = time.time()
n1 = g["use_guess"](z)
m = g["build_map"](z, g["greedy_rule"](1.0))
r = g["report"](m)
out.update(pass1=int(n1), map=int(r["points"]), total=int(r["points"] + n1), error=float(r["error"]), bound=float(r["bound"]),
           p1_fail=int(g["P1_FAIL"][0]))
# oracle: exact derivatives, same dt and menu
G = np.zeros((g["N_D"], nt_z + 1, g["nx"]))
for it in range(nt_z + 1):
    for ix in range(g["nx"]):
        G[:, it, ix] = g["ref_derivs"](ix * g["dx"], it * g["dt"])
g["_ACTIVE"]["G"] = G
mo = g["_build_map"](z, g["greedy_rule"](1.0))
ro = g["report"](mo)
out.update(oracle_points=int(ro["points"]), oracle_error=float(ro["error"]), oracle_bound=float(ro["bound"]), seconds=round(time.time() - t0))
print(json.dumps(out), flush=True)
