"""Ten orders under shop limits: ablate.py ARM CASE SEED SECONDS MODES THETA
Every order on 1450 mm fabric, at most 80 plies, table 8 m."""
import dataclasses, json, os, sys, time
from finals_core.checker import check_solution
from finals_core.pipeline import choose_theta, solve_order, THETA_SHARE
from finals_core.schema import Limits, load_instance, rotate_instance
arm, case, seed, seconds, modes, theta_arg = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split(","), sys.argv[6]
LIM = Limits(80, None, 8000.0)
for mode in modes:
    t = time.perf_counter(); d = json.load(open(f"finals_data/{case}.json", encoding="utf-8")); d["W"] = 1450
    base = inst = load_instance(d, case); theta, start = 0.0, []
    if theta_arg == "auto":
        theta, start = choose_theta(inst, mode, LIM, time_s=THETA_SHARE * seconds, seed=seed)
        inst = rotate_instance(inst, theta)
    res = solve_order(inst, mode, LIM, profile="max", seed=seed, time_budget_s=seconds - (time.perf_counter() - t), start=start)
    doc = json.loads(json.dumps(res.best.solution.to_output_json()))
    wall = round(time.perf_counter() - t, 1)
    r = check_solution(inst, doc, mode, LIM, strict=True)
    ms = res.best.solution.markers
    print("ROW " + json.dumps({"arm": arm, "case": case, "mode": mode, "seed": seed, "theta": theta, "W": base.W, "valid": r.ok,
          "eta": r.metrics["order_efficiency_pct"], "area": inst.order_area, "wall": wall, "nests": res.engine["n_nests"],
          "engine": res.engine.get("native"), "errors": len(res.engine["errors"]), "cpus": os.cpu_count(), "plans": len(res.plans),
          "violations": [str(v)[:120] for v in r.violations][:3], "markers": r.metrics["n_markers"],
          "spreads": sum(len(m.spreads) for m in ms), "max_plies": max(max(m.spreads) for m in ms),
          "longest_mm": round(max(m.length for m in ms), 1)}), flush=True)
os._exit(0)
