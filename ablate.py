"""Sharing the plies out again after the finisher: fabric before and after inside one run. ablate.py CASE SEED ARM"""
import json, os, sys, time
from finals_core.checker import check_solution
from finals_core.pipeline import THETA_SHARE, choose_theta, solve_order
from finals_core.schema import Limits, load_instance, rotate_instance
case, seed, arm = sys.argv[1], int(sys.argv[2]), sys.argv[3]; seconds = float(os.environ.get("SECONDS_PER_ORDER", 240))
LIM = Limits(50, 6, 8000.0) if arm == "limits" else None
for mode in ("free_180", "one_way", "bundle_one_way"):
    t = time.perf_counter(); inst = load_instance(f"finals_data/{case}.json"); gain = []
    theta, start = choose_theta(inst, mode, LIM, time_s=THETA_SHARE * seconds, seed=seed); inst = rotate_instance(inst, theta)
    res = solve_order(inst, mode, LIM, profile="max", seed=seed, time_budget_s=seconds - (time.perf_counter() - t), start=start,
                      progress=lambda e: e["event"] == "replan" and gain.append(e["gain_mm"]))
    doc = json.loads(json.dumps(res.best.solution.to_output_json())); wall = round(time.perf_counter() - t, 1); r = check_solution(inst, doc, mode, LIM, strict=True)
    print("ROW " + json.dumps({"arm": arm, "case": case, "mode": mode, "seed": seed, "theta": theta, "valid": r.ok, "eta": r.metrics["order_efficiency_pct"], "area": inst.order_area, "W": inst.W, "wall": wall,
          "fabric_mm": res.best.fabric_mm, "gain_mm": gain[0] if gain else 0.0, "strategy": res.best.strategy, "errors": len(res.engine["errors"]), "markers": len(res.best.solution.markers)}), flush=True)
os._exit(0)
