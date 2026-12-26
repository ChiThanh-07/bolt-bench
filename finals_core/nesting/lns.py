"""Destroy and repair of a marker: re-nest one stretch of the fabric with the engine while the rest stays rigid.

The stock engine cannot fix pieces. Here everything left of the stretch becomes one block as tall as the fabric (its
right side is the outline of the pieces, its hollows filled from behind), everything right of it another one. A block that
tall cannot move sideways, so a normal strip packing of [left block, free pieces, right block] shortens the stretch and the right
part slides left as a whole. Two far-apart stretches run at the same time and their gains add up.

Angles are kept (one_way, bundle_one_way); in free_180 a piece may turn unless it has a custom angle. The result is
returned only if it is shorter and passes the strict checker.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import random
import time
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from ..schema import Instance, Marker, marker_length
from .fallback import check_one_marker
from .finisher import ENGINE_SEP_MM, _State
from .spyrrow_engine import _load_spyrrow

BORDER = 0.004                          # engine half clearance + float32 margin; the LP brings the edges back
SLAB_MM = 5.0                           # thickness behind the outermost piece of a block


def _shadow(polys: list[np.ndarray], x_end: float) -> Polygon:
    """Union of the polygons, each swept along x to x_end (no hollow stays open behind an outline)."""
    parts = []
    for v in polys:
        w = np.roll(v, -1, axis=0)
        parts.append(Polygon(v).buffer(0))
        quads = np.stack([v, w, np.column_stack([np.full(len(v), x_end), w[:, 1]]),
                          np.column_stack([np.full(len(v), x_end), v[:, 1]])], axis=1)
        q = shapely.polygons(quads)
        parts.append(shapely.union_all(q[shapely.area(q) > 1e-9]))
    return shapely.union_all(parts)


def _side(P: list[np.ndarray], polys: np.ndarray, member: np.ndarray, x_end: float) -> tuple[np.ndarray, Any]:
    """Grow `member` until no other piece lies behind it; returns (member, shadow)."""
    member = member.copy()
    while True:
        sh = _shadow([P[i] for i in np.nonzero(member)[0]], x_end)
        hit = (shapely.distance(polys, sh) < 0.001) & ~member    # a real neighbour is GAP_MM = 0.002 away
        if not hit.any():
            return member, sh
        member |= hit


def _block(shadow: Any, x_end: float, x_far: float, W: float, outward: float) -> np.ndarray:
    """The shadow cut to a band: from its outline to SLAB_MM behind the deepest point of the outline. Thin on purpose:
    the engine shortens in steps proportional to the strip length."""
    h = 0.002                          # within the engine's border margin: the block cannot move in y
    room = box(min(x_end, x_far), 0, max(x_end, x_far), W).difference(shadow.buffer(1e-6))
    deep = shapely.bounds(room)[0 if outward < 0 else 2]
    band = box(min(deep, x_far), -1, max(deep, x_far), W + 1)
    slab = box(min(deep, deep + outward), -h, max(deep, deep + outward), W + h)
    g = shapely.union_all([shadow.intersection(band), slab])
    g = max(shapely.get_parts(g), key=shapely.area)
    return np.asarray(Polygon(g.exterior).exterior.coords)[:-1]


def _engine(outlines: list[np.ndarray], free: list[bool], W: float, explore_s: int, compress_s: int, workers: int,
            seed: int, kwargs: dict[str, Any]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Continue a layout given as absolute outlines. Returns turn (0 / 180), t: new outline = turn * (old + off) + t."""
    sp = _load_spyrrow()
    n, H = len(outlines), W + 2 * BORDER
    x0 = min(float(v[:, 0].min()) for v in outlines)
    L = max(float(v[:, 0].max()) for v in outlines) - x0

    def cfg(**kw):
        return sp.StripPackingConfig(min_items_separation=ENGINE_SEP_MM, total_computation_time=None, **kw)

    dummy = [sp.Item("0", [(0, 0), (L + 0.05, 0), (L + 0.05, 1), (0, 1)], 1, [0.0])]
    dummy += [sp.Item(str(i), [(0, 0), (1, 0), (1, 1), (0, 1)], 1, [0.0]) for i in range(1, n)]
    start = sp.StripPackingInstance("start", H, dummy).solve(
        cfg(exploration_time=1, compression_time=1, max_evaluations=1, num_workers=1, seed=0))
    if start.width < L or start.width > L + 5.0:
        raise RuntimeError(f"throwaway solution is {start.width} wide, expected {L}")
    base = np.zeros((n, 2))
    for q in start.placed_items:
        base[int(q.id)] = q.translation
    off = np.array([0.02 - x0, BORDER]) - base
    items = [sp.Item(str(i), [(float(x), float(y)) for x, y in outlines[i] + off[i]], 1,
                     [0.0, 180.0] if free[i] else [0.0]) for i in range(n)]
    kw = dict(poly_simpl_tolerance=None, num_workers=workers, seed=seed)
    kw.update(kwargs)
    sol = sp.StripPackingInstance("window", H, items).solve(
        cfg(exploration_time=explore_s, compression_time=compress_s, **kw), None, start)
    turn, t = [0] * n, np.zeros((n, 2))
    for q in sol.placed_items:
        i = int(q.id)
        turn[i] = int(round(float(q.rotation))) % 360
        t[i] = q.translation
    t[:, 1] -= BORDER
    return turn, t, off


def _window(st: _State, ang: list[int], T: np.ndarray, a: float, b: float, explore_s: int, compress_s: int,
            workers: int, seed: int, kwargs: dict[str, Any]) -> tuple[list[int], np.ndarray, float, dict[str, Any]]:
    """Re-nest the pieces whose middle lies in [a, b]. Returns (angles, positions, gain in mm, info)."""
    W = st.W
    P = [st.shapes[st.kinds[(p.size, p.id, g)]] + t for p, g, t in zip(st.pieces, ang, T)]
    polys = shapely.buffer(np.array([Polygon(v) for v in P]), 0)
    x_lo, x_hi = min(v[:, 0].min() for v in P), max(v[:, 0].max() for v in P)
    mid = np.array([(v[:, 0].min() + v[:, 0].max()) / 2 for v in P])
    none = np.zeros(len(P), bool)
    left, right = mid < a, mid > b
    ls = rs = None
    if left.any():
        left, ls = _side(P, polys, left, x_lo)
    if right.any():
        right, rs = _side(P, polys, right, x_hi)
    if (left & right).any():
        return ang, T, 0.0, {"skip": "sides meet"}
    idx = np.nonzero(~(left | right | none))[0]
    if len(idx) < 3:
        return ang, T, 0.0, {"skip": "empty"}
    if ls is not None and rs is not None and shapely.area(shapely.intersection(ls, rs)) > 0.5:
        return ang, T, 0.0, {"skip": "blocks overlap"}
    out = [P[i] for i in idx]
    free = [st.free[i] for i in idx]
    il = ir = None
    if ls is not None:
        il = len(out); out.append(_block(ls, x_lo, x_hi, W, -SLAB_MM)); free.append(False)
    if rs is not None:
        ir = len(out); out.append(_block(rs, x_hi, x_lo, W, SLAB_MM)); free.append(False)
    try:
        turn, t, off = _engine(out, free, W, explore_s, compress_s, workers, seed, kwargs)
    except Exception as exc:  # noqa: BLE001  (rarely the engine finds the start too tight: try another window)
        return ang, T, 0.0, {"skip": f"engine: {exc}"[:90]}
    # back to the frame of the left block (or of the left end when there is none)
    if il is not None:
        x_ref = float((off[il] + t[il])[0])
    else:
        x_ref = min(float((s * (v + o))[:, 0].min() + q[0]) for v, o, q, s in
                    ((out[k], off[k], t[k], 1 if turn[k] == 0 else -1) for k in range(len(out)))) - x_lo
    ang2, T2 = list(ang), T.copy()
    ends = []
    for k, i in enumerate(idx):
        if turn[k] == 0:
            T2[i] = T[i] + off[k] + t[k]
        else:
            ang2[i] = (ang[i] + 180) % 360
            T2[i] = -(T[i] + off[k]) + t[k]
        T2[i, 0] -= x_ref
        s = 1 if turn[k] == 0 else -1
        ends.append((float((s * (out[k] + off[k]))[:, 0].max() + t[k][0] - x_ref),
                     float((s * (out[k] + off[k]))[:, 0].min() + t[k][0] - x_ref)))
    if ir is not None:
        dx = float((off[ir] + t[ir])[0]) - x_ref
        T2[right, 0] += dx
        gain = -dx
    else:
        gain = x_hi - max(e[0] for e in ends)
    if il is not None and min(e[1] for e in ends) < x_lo - 1.0 and not left.all():
        return ang, T, 0.0, {"skip": "piece outside the blocks"}
    if gain > (b - a) or gain < 0:
        return ang, T, 0.0, {"skip": f"gain {gain:.1f}"}
    return ang2, T2, gain, {"n": len(idx)}


def improve_marker(instance: Instance, marker: Marker, mode: str, *, time_s: float = 60.0, workers: int = 4,
                   seed: int = 0, custom_piece_angles: dict[str, int] | None = None, window_mm: float = 2400.0,
                   explore_s: int = 6, compress_s: int = 2, threads_per_window: int = 2,
                   spyrrow_kwargs: dict[str, Any] | None = None) -> Marker:
    """Shorter valid marker with the same pieces and set ids, or the input marker. Record: result.meta["lns"] and
    `improve_marker.last` (not thread-safe). Markers with locked pieces are not touched."""
    t0 = time.perf_counter()
    end = t0 + time_s
    pls = marker.placements
    rec: dict[str, Any] = {"input_length": marker.length, "steps": []}
    improve_marker.last = rec

    def valid(cand) -> bool:
        return check_one_marker(instance, marker.ratio, cand, mode, custom_piece_angles, marker_id=marker.marker_id,
                                spreads=marker.spreads).ok

    if len(pls) < 6 or any(p.locked for p in pls) or not valid(pls):
        rec["why"] = "nothing to do"
        return marker
    best, best_L = pls, marker_length(pls)
    rng = random.Random(seed)
    st = _State(instance, marker, mode, custom_piece_angles, workers)
    ang, T = [int(p.angle) for p in pls], np.array([[p.tx, p.ty] for p in pls], float)
    ang0 = list(ang)
    try:
        T = st.lp(ang, T, t0 + 0.2 * time_s, True, 20.0)
        cand = st.placements(ang, T)
        if marker_length(cand) < best_L - 1e-6 and valid(cand):
            best, best_L = cand, marker_length(cand)
        else:
            T = np.array([[p.tx, p.ty] for p in pls], float)
        k = 0
        par = max(1, workers // threads_per_window)
        with ThreadPoolExecutor(par) as ex:
            while end - time.perf_counter() > explore_s + compress_s + 1.0:
                T[:, 0] -= min(float(p.vertices[i][0]) for p in best for i in range(len(p.vertices)))
                L = best_L
                m = par if L > 1.6 * window_mm * par else max(1, min(par, int(L // (0.75 * window_mm))))
                w = min(window_mm, 0.8 * L / m)
                s0 = rng.uniform(-0.35 * w, L / m - 0.65 * w)
                spans = [(s0 + j * L / m, s0 + j * L / m + w) for j in range(m)]
                th = max(1, workers // m)
                seeds = [seed * 1000 + 10 * k + j for j in range(m)]
                res = list(ex.map(lambda z: _window(st, ang, T, z[0][0], z[0][1], explore_s, compress_s, th, z[1],
                                                    spyrrow_kwargs or {}), zip(spans, seeds)))
                k += 1
                # all windows together, else the best single one
                both_a, both_T = list(ang), T.copy()
                for (a2, T2, g, _), (a, b) in zip(res, spans):
                    if g > 0:
                        dT = T2 - T
                        both_T += np.where(np.array(a2) == np.array(ang), 1, 0)[:, None] * dT
                        for i in range(len(ang)):
                            if a2[i] != ang[i]:
                                both_a[i] = a2[i]
                                both_T[i] += T2[i] - T[i]
                order = sorted(res, key=lambda r: -r[2])
                tries = ([(both_a, both_T)] if sum(r[2] > 0 for r in res) > 1 else []) + [r[:2] for r in order if r[2] > 0][:1]
                ok = False
                for a2, T2 in tries:
                    T3 = st.lp(a2, T2, max(end, time.perf_counter() + 0.5), True, 10.0)
                    cand = st.placements(a2, T3)
                    L3 = marker_length(cand)
                    if L3 < best_L - 1e-6 and valid(cand):
                        best, best_L, ang, T, ok = cand, L3, list(a2), T3, True
                        break
                rec["steps"].append({"t": round(time.perf_counter() - t0, 1), "gains": [round(r[2], 2) for r in res],
                                     "info": [r[3] for r in res], "ok": ok, "L": round(best_L, 2)})
    except Exception as exc:  # noqa: BLE001  (never break a valid marker)
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    rec.update(length=best_L, gain_mm=rec["input_length"] - best_L, wall_s=time.perf_counter() - t0)
    if best is pls:
        return marker
    return Marker(marker.marker_id, dict(marker.ratio), list(marker.spreads), best, dict(marker.meta, lns=rec))


improve_marker.last = {}
