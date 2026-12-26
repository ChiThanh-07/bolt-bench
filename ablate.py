"""What does more time buy? ablate.py CASE SECONDS MODES : whole orders, incumbent over time."""
import json, os, sys, time
from finals_core import optimizer as o
from finals_core.checker import check_solution
from finals_core.pipeline import choose_theta, solve_order
from finals_core.schema import load_instance, rotate_instance
o.STALE_NESTS = 10**9
case, seconds, modes, arm, seed = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(","), sys.argv[4], int(sys.argv[5])
if arm == "wide":        # a long run can afford more independent layouts before it settles on a few
    o.FRESH_NESTS, o.FRESH_EVERY, o.SURVIVORS = 16, 3, 6
for mode in modes:
    t = time.perf_counter(); inst = load_instance(f"finals_data/{case}.json"); trace = []
    theta, start = choose_theta(inst, mode, time_s=36, seed=seed); inst = rotate_instance(inst, theta); t0 = time.perf_counter() - t
    def on(e):
        if e["event"] == "incumbent": trace.append([round(t0 + e["t"]), {k: v for k, v in e.items() if isinstance(v, (int, float)) and k != "t"}])
    res = solve_order(inst, mode, profile="max", seed=seed, time_budget_s=seconds - t0, start=start, progress=on)
    doc = json.loads(json.dumps(res.best.solution.to_output_json())); r = check_solution(inst, doc, mode, strict=True)
    print("ROW " + json.dumps({"arm": arm, "case": case, "mode": mode, "seed": seed, "theta": theta, "valid": r.ok, "eta": r.metrics["order_efficiency_pct"],
          "area": inst.order_area, "wall": round(time.perf_counter() - t), "nests": res.engine["n_nests"], "markers": [[m.n_sets, round(m.length), sum(m.spreads)] for m in res.best.solution.markers], "trace": trace}), flush=True)
os._exit(0)
