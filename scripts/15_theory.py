"""When does weighting by pedestrians change where trees should go? A closed-form prediction and its test.

    .\\.venv\\Scripts\\python.exe scripts/15_theory.py            # all 18 patches, GPU
    .\\.venv\\Scripts\\python.exe scripts/15_theory.py --patch rot_centrum

For every candidate slot k, one tree alone gives
    s_k  reduction of the SPACE dose   (every segment equally used)
    v_k  reduction of the PEDESTRIAN dose (segments weighted by gravity-model flow)
If (s, v) are bivariate lognormal, ranking slots by s instead of v keeps, for a budget share q = b / K,
    share(q) = Phi(c / sigma_s - z) / Phi(sigma_v - z),      z = Phi^-1(1 - q)
    sigma_x^2 = ln(1 + CV_x^2),   c = ln(E[s v] / (E[s] E[v]))
of the pedestrian benefit of ranking by v. Moment matching is used, so slots with no effect are kept.
The prediction needs no optimisation and no re-simulation. It is tested against the same quantity measured by
greedy allocation under both objectives with every layout re-simulated by the engine (as in script 14).
`additive_share_pct` is the distribution-free counterpart (top-b by s versus top-b by v on single-tree values).

Output: data/stage5/theory.json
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
from scipy.stats import norm  # noqa: E402

from heatgraph.config import DATA_DIR  # noqa: E402

SHARES = [0.05, 0.10, 0.20, 0.30, 0.40]      # budgets as shares of candidate slots, as in Stage 5


def moments(s, v):
    sig_s2 = np.log1p(s.var() / s.mean() ** 2)
    sig_v2 = np.log1p(v.var() / v.mean() ** 2)
    c = np.log(np.mean(s * v) / (s.mean() * v.mean()))
    sig_f2 = max(sig_v2 + sig_s2 - 2 * c, 0.0)          # f = v / s, the local pedestrian flow of a slot
    rho = (c - sig_s2) / np.sqrt(sig_s2 * sig_f2) if sig_f2 > 0 else 0.0
    return dict(sigma_s=float(np.sqrt(sig_s2)), sigma_v=float(np.sqrt(sig_v2)), cov_ln=float(c),
                sigma_f=float(np.sqrt(sig_f2)), rho_sf=float(rho))


def predicted_share(m, q):
    z = norm.ppf(1 - q)
    return float(norm.cdf(m["cov_ln"] / m["sigma_s"] - z) / norm.cdf(m["sigma_v"] - z))


def run_patch(ctx, r2, pid):
    from heatgraph.optimize.additive import AdditiveEvaluator
    from heatgraph.optimize.allocation import greedy_path, objectives_from_utci

    P = ctx.patch(pid)
    H, E, K = P["sg"].hours, P["E"], P["K"]
    coef = ctx.bm.linear_coef()
    budgets = [max(1, int(round(q * K))) for q in SHARES]
    paths, single = {}, {}
    for name, flow in (("exposure", P["flow_e"]), ("space", np.ones(E))):
        args = ctx.args(P, flow, 26.0)
        ev = AdditiveEvaluator(P["sg"], coef, *args[:5], conformal=ctx.cps["linear"], hour_groups=list(range(H)),
                               threshold_c=26.0)
        d = ev(np.vstack([np.zeros(K, int), np.eye(K, dtype=int)]))[:, 0]
        single[name] = np.clip(d[0] - d[1:], 0, None)
        paths[name] = greedy_path(ev, budgets[-1])
    s, v = single["space"], single["exposure"]
    m = moments(s, v)

    X = np.vstack([np.zeros(K, int)] + [paths[o][b - 1] for o in ("exposure", "space") for b in budgets])
    eng, seg = ctx.engine(P)
    _, _, U = ctx.bm.engine_eval(eng, P["s"], seg, X, ctx.args(P))
    ped = objectives_from_utci(U, *ctx.args(P))[0]
    red = 100 * (ped[0] - ped) / ped[0]
    rows = []
    for i, (q, b) in enumerate(zip(SHARES, budgets)):
        ex, sp = red[1 + i], red[1 + len(budgets) + i]
        top_s = np.argsort(-s, kind="stable")[:b]
        top_v = np.argsort(-v, kind="stable")[:b]
        rows.append({"share_of_slots": q, "budget": b,
                     "exposure_reduction_pct": float(ex), "space_reduction_pct": float(sp),
                     "observed_share_pct": float(100 * sp / ex),
                     "predicted_share_pct": 100 * predicted_share(m, b / K),
                     "additive_share_pct": float(100 * v[top_s].sum() / v[top_v].sum())})
    return {"n_slots": K, "n_segments": E, "zero_effect_slots": int((v <= 0).sum()), **m, "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", action="append")
    ap.add_argument("--out", default="theory.json")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    frozen = json.loads((DATA_DIR / "raw" / "FROZEN.json").read_text(encoding="utf-8"))
    r2 = importlib.import_module("13_revision_round2")
    ctx = r2.Ctx(need_gnn=True)
    out = {"shares": SHARES, "patches": {}}
    path = DATA_DIR / "stage5" / a.out
    for pid in a.patch or list(frozen["patches"]):
        t0 = time.time()
        out["patches"][pid] = d = run_patch(ctx, r2, pid)
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"{pid:24s} {time.time() - t0:4.0f} s | sigma_f {d['sigma_f']:.2f} sigma_s {d['sigma_s']:.2f} "
              f"rho {d['rho_sf']:+.2f} | obs/pred " +
              " ".join(f"{x['observed_share_pct']:.0f}/{x['predicted_share_pct']:.0f}" for x in d["rows"]), flush=True)
    rows = [x for d in out["patches"].values() for x in d["rows"]]
    obs = np.array([x["observed_share_pct"] for x in rows])
    for key in ("predicted_share_pct", "additive_share_pct"):
        p = np.array([x[key] for x in rows])
        out[f"fit_{key}"] = {"n": len(rows), "pearson_r": float(np.corrcoef(p, obs)[0, 1]) if len(rows) > 2 else None,
                             "mae_pp": float(np.abs(p - obs).mean()), "bias_pp": float((p - obs).mean())}
        print(key, out[f"fit_{key}"], flush=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
