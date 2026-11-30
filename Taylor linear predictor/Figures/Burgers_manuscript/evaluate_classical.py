"""Recompute absolute errors at the exact policy query using the 15.9 step budgets."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIZES = (13,17,25,33,50,99,148)


def code(name, index):
    return "".join(json.loads((ROOT/name).read_text(encoding="utf8"))["cells"][index]["source"])


def stage_count(n, x, width, budget):
    centre = int(round(x*(n-1)))
    count = level = 0
    while count < budget:
        reach = width*level
        count += min(n-2,centre+reach)-max(1,centre-reach)+1
        level += 1
    if count != budget:
        raise ValueError("Saved budget incompatible with the classical stage-cone convention")
    return level


def main():
    env = {"np": np}
    pde = code("15. Backward Burgers Standalone state reduced.ipynb",3)
    exec(pde[:pde.index("r_, nu_")],env)
    exec(code("15.9 comparisons for paper.ipynb",1),env)
    source = json.loads((ROOT/"Figures/burgers_fig3_data.json").read_text())["classical"]
    result = {f"{i},{t}": {} for t in (25,50,75) for i in (12,25,38)}
    for k,n in enumerate(SIZES):
        X = np.linspace(0,1,n)
        for name,(step,stages,width) in env["schemes"](n).items():
            for t in (25,50,75):
                ts = t*env["dt"]
                cache = {}
                for i in (12,25,38):
                    key = f"{i},{t}"
                    x = i*env["dx"]
                    budget = source[key][name][k][0]
                    levels = stage_count(n,x,width,budget)
                    assert levels%stages == 0
                    steps = levels//stages
                    if steps not in cache:
                        cache[steps] = env["run"](step,steps,ts,X)
                    sol = cache[steps]
                    if sol is None:
                        raise RuntimeError(f"Unstable solution at {key}, {name}, n={n}")
                    nearest = int(np.argmin(abs(X-x)))
                    if abs(X[nearest]-x)<1e-12:
                        value = sol[nearest]
                        roots = [nearest]
                    else:
                        roots = np.argsort(abs(X-x))[:4]
                        value = np.polyval(np.polyfit(X[roots],sol[roots],3),x)
                    # Union of the stage cones of all required interpolation nodes.
                    left,right = min(roots),max(roots)
                    pts = sum(min(n-2,right+width*j)-max(1,left-width*j)+1 for j in range(levels))
                    err = abs(value-env["u_true"](x,ts)[0])
                    assert np.isfinite(err) and pts >= budget
                    result[key].setdefault(name,[]).append((int(pts),float(err)))
        print("Classical grid",n,flush=True)
    (HERE/"data").mkdir(exist_ok=True)
    (HERE/"data/classical.json").write_text(json.dumps(result,indent=1))


if __name__=="__main__":
    main()
