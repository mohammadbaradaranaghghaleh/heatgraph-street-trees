"""Resubmission experiments that test the paper's central claim (exposure weighting) directly.

    .\\.venv\\Scripts\\python.exe scripts/14_novelty_experiments.py --part objectives   # GPU, ~10 min
    .\\.venv\\Scripts\\python.exe scripts/14_novelty_experiments.py --part trees        # CPU, seconds

objectives  Does optimising where PEOPLE are change where trees go, compared with the objectives of
            earlier studies that optimise heat over SPACE? Greedy is run on the linear crown-shadow
            surrogate under three objectives and every layout is re-simulated with the engine:
              exposure   person-weighted dose above 26 C (this paper; flows from the gravity model)
              space_dose length-weighted dose above 26 C, every segment equally used (flow = 1)
              space_mean length-weighted mean UTCI over all segment-hours (no threshold, flow = 1),
                         the usual "minimise mean Tmrt/UTCI" objective
            For each budget we report the engine-verified reduction of the PEDESTRIAN dose achieved by each
            objective's layout, its share of the exposure layout's reduction, the reduction of the space
            objectives achieved by the exposure layout (the reverse cost), and the Jaccard overlap of planted slots.
trees       Planting needed for equal benefit (from saved engine results only): how many trees greedy needs to
            match the largest random planting and the practitioner sun x flow rule at each budget, by linear
            interpolation along greedy's engine-verified reduction-versus-trees curve.

Outputs: data/stage5/novelty_objectives.json, data/stage5/novelty_trees.json
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from heatgraph.config import DATA_DIR  # noqa: E402

TEST = ["rot_centrum", "rot_kop_van_zuid", "rot_oude_westen", "xfer_freiburg_altstadt"]
OUT = DATA_DIR / "stage5"
MEAN_THRESHOLD = -100.0      # below any UTCI: max(U - thr, 0) = U - thr, so dose is linear in mean UTCI


def write(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(f"-> {p}", flush=True)


# --------------------------------------------------------------------------- objectives
def part_objectives():
    from heatgraph.optimize.additive import AdditiveEvaluator
    from heatgraph.optimize.allocation import greedy_path, objectives_from_utci
    r2 = importlib.import_module("13_revision_round2")
    ctx = r2.Ctx(need_gnn=True)            # conformal calibration identical to Stage 5 (asserted inside)
    coef = ctx.bm.linear_coef()
    out = {"objectives": {"exposure": "person-weighted dose above 26 C",
                          "space_dose": "length-weighted dose above 26 C, uniform use of streets",
                          "space_mean": "length-weighted mean UTCI (no threshold), uniform use of streets"},
           "patches": {}}
    for pid in TEST:
        t0 = time.time()
        P = ctx.patch(pid)
        r, _ = r2.stage5(pid)
        budgets, H, E = r["budgets"], P["sg"].hours, P["E"]
        ones = np.ones(E)
        setups = {"exposure": (P["flow_e"], 26.0), "space_dose": (ones, 26.0), "space_mean": (ones, MEAN_THRESHOLD)}
        paths = {}
        for name, (fl, thr) in setups.items():
            args = ctx.args(P, fl, thr)
            ev = AdditiveEvaluator(P["sg"], coef, *args[:5], conformal=ctx.cps["linear"],
                                   hour_groups=list(range(H)), threshold_c=thr)
            paths[name] = greedy_path(ev, budgets[-1])
        names = ["none"] + [f"{o}_{b}" for o in setups for b in budgets]
        X = np.vstack([np.zeros(P["K"], int)] + [paths[o][b - 1] for o in setups for b in budgets])
        eng, seg = ctx.engine(P)
        _, _, U = ctx.bm.engine_eval(eng, P["s"], seg, X, ctx.args(P))
        # score every layout under every objective (engine UTCI, no conformal margin)
        score = {}
        for name, (fl, thr) in setups.items():
            d = objectives_from_utci(U, *ctx.args(P, fl, thr))[0]
            score[name] = 100 * (d[0] - d) / d[0]          # % reduction of that objective
        # sanity: the exposure greedy reproduces the Stage 5 greedy (same surrogate, objective and margin)
        st5 = {x["budget"]: x["engine_dose_reduction_pct"] for x in r["rows"] if x["method"] == "greedy"}
        rows = []
        for b in budgets:
            i = {o: names.index(f"{o}_{b}") for o in setups}
            ex = score["exposure"][i["exposure"]]
            assert abs(ex - st5[b]) < 1e-6, f"{pid} b={b}: exposure greedy {ex} vs Stage 5 {st5[b]}"
            sets = {o: set(np.flatnonzero(paths[o][b - 1])) for o in setups}
            jac = lambda a, c: len(sets[a] & sets[c]) / max(len(sets[a] | sets[c]), 1)
            rows.append({
                "budget": b,
                "pedestrian_reduction_pct": {o: float(score["exposure"][i[o]]) for o in setups},
                "pedestrian_share_of_exposure_pct": {o: float(100 * score["exposure"][i[o]] / ex) for o in setups},
                "space_dose_reduction_pct": {o: float(score["space_dose"][i[o]]) for o in setups},
                "space_mean_reduction_pct": {o: float(score["space_mean"][i[o]]) for o in setups},
                "jaccard_vs_exposure": {o: float(jac(o, "exposure")) for o in setups if o != "exposure"},
            })
        out["patches"][pid] = {"budgets": budgets, "rows": rows}
        print(f"{pid}: {time.time() - t0:.0f} s", flush=True)
        for x in rows:
            s = x["pedestrian_share_of_exposure_pct"]
            print(f"  b={x['budget']:3d}  pedestrian benefit of space_dose {s['space_dose']:5.1f}%  "
                  f"space_mean {s['space_mean']:5.1f}%  | overlap {x['jaccard_vs_exposure']}", flush=True)
    write("novelty_objectives.json", out)


# --------------------------------------------------------------------------- trees
def trees_for(target, budgets, red):
    """Trees greedy needs to reach `target` % reduction, by linear interpolation through (0, 0) and the
    engine-verified points; None if above the largest budget."""
    xs, ys = [0] + list(budgets), [0.0] + list(red)
    if target > ys[-1]:
        return None
    for k in range(1, len(xs)):
        if ys[k] >= target:
            f = (target - ys[k - 1]) / (ys[k] - ys[k - 1])
            return xs[k - 1] + f * (xs[k] - xs[k - 1])
    return None


def part_trees():
    out = {"patches": {}}
    for pid in TEST:
        r = json.loads((OUT / pid / "results.json").read_text())
        rev = json.loads((OUT / pid / "revision_r2r3.json").read_text())
        budgets = r["budgets"]
        g = {x["budget"]: x["engine_dose_reduction_pct"] for x in r["rows"] if x["method"] == "greedy"}
        rnd = {}
        for x in r["rows"]:
            if x["method"] == "random":
                rnd.setdefault(x["budget"], []).append(x["engine_dose_reduction_pct"])
        h = {x["budget"]: x["engine_dose_reduction_pct"] for x in rev["rows"] if x["method"] == "heur_sunflow"}
        gred = [g[b] for b in budgets]
        rows = []
        for b in budgets:
            tr = trees_for(float(np.mean(rnd[b])), budgets, gred)
            th = trees_for(h[b], budgets, gred)
            rows.append({"budget": b, "greedy_trees_to_match_random": tr, "greedy_trees_to_match_sunflow": th,
                         "saving_vs_random_pct": None if tr is None else 100 * (1 - tr / b),
                         "saving_vs_sunflow_pct": None if th is None else 100 * (1 - th / b)})
        out["patches"][pid] = {"budgets": budgets, "rows": rows}
        print(pid, [(x["budget"], round(x["saving_vs_random_pct"], 0), round(x["saving_vs_sunflow_pct"], 0))
                    for x in rows], flush=True)
    write("novelty_trees.json", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", action="append", choices=["objectives", "trees"])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for p in a.part or ["trees", "objectives"]:
        {"objectives": part_objectives, "trees": part_trees}[p]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
