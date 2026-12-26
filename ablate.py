"""Whole orders with "big pieces first" as an extra way to nest, 240 s: ablate.py CASE SEED ARM"""
import json, os, sys, time
from finals_core.checker import check_solution
from finals_core.pipeline import THETA_SHARE, choose_theta, solve_order
from finals_core.schema import load_instance, rotate_instance
case, seed, arm = sys.argv[1], int(sys.argv[2]), sys.argv[3]; seconds = float(os.environ.get("SECONDS_PER_ORDER", 240))
from finals_core import optimizer as o
o.BIG_FIRST = {"plain": 0.0, "big1": 1.0, "big2": 2.0}[arm]
scores = {}; init = o.Search.__init__
def remember(self, *a, **k): init(self, *a, **k); scores["s"] = self.variant_scores
o.Search.__init__ = remember
for mode in ("one_way", "bundle_one_way"):
    t = time.perf_counter(); inst = load_instance(f"finals_data/{case}.json")
    theta, start = choose_theta(inst, mode, time_s=THETA_SHARE * seconds, seed=seed); inst = rotate_instance(inst, theta)
    res = solve_order(inst, mode, profile="max", seed=seed, time_budget_s=seconds - (time.perf_counter() - t), start=start)
    doc = json.loads(json.dumps(res.best.solution.to_output_json())); wall = round(time.perf_counter() - t, 1); r = check_solution(inst, doc, mode, strict=True)
    ms = []
    for m in res.best.solution.markers:
        ms.append([m.n_sets, round(m.length), sum(m.spreads), round(100 * sum(inst.piece(p.size, p.piece_id).area for p in m.placements) / (m.length * inst.W), 2) if hasattr(inst, "piece") else None])
    print("ROW " + json.dumps({"arm": arm, "case": case, "mode": mode, "seed": seed, "theta": theta, "valid": r.ok, "eta": r.metrics["order_efficiency_pct"], "area": inst.order_area, "wall": wall, "nests": res.engine["n_nests"], "markers": ms, "variants": {k: [len(v), round(sum(v) / len(v), 4) if v else None] for k, v in scores["s"].items()}, "errors": len(res.engine["errors"])}), flush=True)
os._exit(0)
