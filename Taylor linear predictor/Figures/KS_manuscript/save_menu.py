"""Save the agent's menu as grid offsets (data/menu.json: one list of (di, dn) per action) for the stencil figure."""
import json

from ks_env import DATA, notebook_environment

env = notebook_environment()
menu = [[list(map(int, env["WINDOW"][k])) for k in shape] for shape in env["MENU"]]
(DATA / "menu.json").write_text(json.dumps(menu))
print(len(menu), "shapes")
