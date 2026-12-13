"""Do the Dutch-trained surrogates and the allocation findings hold in other climates?

    .\\.venv\\Scripts\\python.exe scripts/16_international.py          # after 04_generate_dataset.py for gl_*

For every international patch (never used in training, calibration or model selection):
  transfer   error of the predicted tree-induced UTCI change (GNN, linear) against the engine on the
             random plantings, with the no-change reference;
  allocation engine-verified pedestrian-dose reduction of greedy, the sun x flow rule and random layouts,
             and the trees greedy needs for equal benefit (as in script 14).
Output: data/stage5/international.json
"""
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from heatgraph.config import DATA_DIR, load_patches  # noqa: E402

N_RANDOM = 10


def change_metrics(dp, dt):
    return {"change_mae": float(np.abs(dp - dt).mean()), "zero_change_mae": float(np.abs(dt).mean()),
            "change_corr": float(np.corrcoef(dp.ravel(), dt.ravel())[0, 1])}


def run_patch(ctx, mods, pid):
    from heatgraph.optimize.additive import AdditiveEvaluator
    from heatgraph.optimize.allocation import SurrogateEvaluator, greedy_path, objectives_from_utci

    r2, r12, r14, th = mods
    P = ctx.patch(pid)
    sg, H, K = P["sg"], P["sg"].hours, P["K"]
    coef = ctx.bm.linear_coef()

    z = np.load(DATA_DIR / "processed" / pid / "labels.npz")
    X, U = z["plantings"], z["utci"].astype(float)
    true = U[1:] - U[:1]
    ev_g = SurrogateEvaluator(ctx.gnn, sg, None, None, None, None, {0: 1})
    ev_l = AdditiveEvaluator(sg, coef, None, None, None, None, {0: 1})
    transfer = {}
    for name, ev in (("gnn", ev_g), ("linear", ev_l)):
        Up = ev.predict_utci(X[1:], "point")
        transfer[name] = change_metrics(Up - U[:1], true)

    budgets = [max(1, int(round(q * K))) for q in th.SHARES]
    args = ctx.args(P)
    ev = AdditiveEvaluator(sg, coef, *args[:5], conformal=ctx.cps["linear"], hour_groups=list(range(H)))
    greedy = greedy_path(ev, budgets[-1])
    rule = r12.heuristic_path(P["s"], sg, P["flow_e"], budgets[-1], True)
    rng = np.random.default_rng(0)
    R = np.zeros((len(budgets) * N_RANDOM, K), int)
    for i, b in enumerate(budgets):
        for r in range(N_RANDOM):
            R[i * N_RANDOM + r, rng.choice(K, b, replace=False)] = 1
    Xall = np.vstack([np.zeros((1, K), int), greedy[[b - 1 for b in budgets]], rule[[b - 1 for b in budgets]], R])
    eng, seg = ctx.engine(P)
    dose = ctx.bm.engine_eval(eng, P["s"], seg, Xall, args)[0]
    red = 100 * (dose[0] - dose) / dose[0]
    n = len(budgets)
    g, h, rnd = red[1:1 + n], red[1 + n:1 + 2 * n], red[1 + 2 * n:].reshape(n, N_RANDOM).mean(1)
    rows = []
    for i, b in enumerate(budgets):
        tr, th_ = r14.trees_for(float(rnd[i]), budgets, g), r14.trees_for(float(h[i]), budgets, g)
        rows.append({"budget": b, "greedy_pct": float(g[i]), "sunflow_pct": float(h[i]), "random_pct": float(rnd[i]),
                     "sunflow_share_of_greedy_pct": float(100 * h[i] / g[i]),
                     "greedy_over_random": float(g[i] / rnd[i]),
                     "saving_vs_random_pct": None if tr is None else float(100 * (1 - tr / b)),
                     "saving_vs_sunflow_pct": None if th_ is None else float(100 * (1 - th_ / b))})
    d0 = float(dose[0])
    return {"n_slots": K, "n_segments": P["E"], "dose_none": d0,
            "mean_utci_none_c": float(U[0].mean()), "hours_above_26c_pct": float(100 * (U[0] > 26).mean()),
            "transfer": transfer, "rows": rows}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    r2 = importlib.import_module("13_revision_round2")
    mods = (r2, importlib.import_module("12_revision_experiments"), importlib.import_module("14_novelty_experiments"),
            importlib.import_module("15_theory"))
    ctx = r2.Ctx(need_gnn=True)
    out = {"patches": {}}
    path = DATA_DIR / "stage5" / "international.json"
    for p in load_patches()[1]:
        if p.kind != "global":
            continue
        t0 = time.time()
        out["patches"][p.id] = d = run_patch(ctx, mods, p.id)
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        t = d["transfer"]
        print(f"{p.id:26s} {time.time() - t0:4.0f} s | hot {d['hours_above_26c_pct']:3.0f}% | gnn MAE "
              f"{t['gnn']['change_mae']:.3f}/{t['gnn']['zero_change_mae']:.3f} r {t['gnn']['change_corr']:.3f} | lin "
              f"{t['linear']['change_mae']:.3f} | greedy/random " +
              " ".join(f"{x['greedy_over_random']:.1f}" for x in d["rows"]) + " | rule share " +
              " ".join(f"{x['sunflow_share_of_greedy_pct']:.0f}" for x in d["rows"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
