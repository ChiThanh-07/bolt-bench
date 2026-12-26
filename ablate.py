"""Paired comparison of search settings: ablate.py ARM CASE SEED SECONDS MODES THETA"""
import json, os, sys, time
from finals_core import optimizer as o
from finals_core.checker import check_solution
from finals_core.pipeline import choose_theta, solve_order, THETA_SHARE
from finals_core.schema import load_instance, rotate_instance
LEAN = {"FIRST_SHARE": 0.12, "OPTIMISM": 0.3}; SHORT = {"SECONDS_PER_PIECE": 0.12, "NEST_S": (4.0, 15.0)}
LS = {"SECONDS_PER_PIECE": 0.12, "NEST_S": (4.0, 15.0), "FIRST_SHARE": 0.12, "OPTIMISM": 0.3}
ARMS = {"base": {"FINISH_SHARE": 0.05}, "fin": {}, "ls_fin": LS, "ls_fin14": {**LS, "FINISH_SHARE": 0.14}}
arm, case, seed, seconds, modes, theta_arg = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split(","), sys.argv[6]
from finals_core.pipeline import _Run
if arm == "base": _Run.finisher_pass = _Run.slp_pass
for k, v in ARMS[arm].items():
    assert hasattr(o, k); setattr(o, k, v)
for mode in modes:
    t = time.perf_counter(); inst = load_instance(f"finals_data/{case}.json"); theta, start = 0.0, []
    if theta_arg == "auto":
        theta, start = choose_theta(inst, mode, time_s=THETA_SHARE * seconds, seed=seed)
        inst = rotate_instance(inst, theta)
    done = {}
    res = solve_order(inst, mode, profile="max", seed=seed, time_budget_s=seconds - (time.perf_counter() - t), start=start,
                      progress=lambda e: e["event"] == "nest_done" and done.update({e["ratio"]: done.get(e["ratio"], 0) + 1}))
    doc = json.loads(json.dumps(res.best.solution.to_output_json()))
    r = check_solution(inst, doc, mode, strict=True)
    print("ROW " + json.dumps({"arm": arm, "case": case, "mode": mode, "seed": seed, "theta": theta, "valid": r.ok, "eta": r.metrics["order_efficiency_pct"],
          "area": inst.order_area, "wall": round(time.perf_counter() - t, 1), "nests": res.engine["n_nests"], "engine": res.engine.get("native"), "cpus": os.cpu_count(), "ratios": len(done), "top": max(done.values()), "markers": res.best.metrics["n_markers"]}), flush=True)
os._exit(0)
