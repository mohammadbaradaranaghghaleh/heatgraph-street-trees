"""Are the international findings sensitive to the engine's cool bias in hot climates?

    .\.venv\Scripts\python.exe scripts/18_hot_calibration.py

Re-fit the three tuned radiation parameters on ONE hot patch-day (Phoenix), with the grid and score of
script 02, report the gate on the other five cities, and repeat the theory test of script 15 on all
international patches with the re-fitted engine. The paper's engine configuration is not changed.
Output: data/stage5/theory_global_hotcal.json
"""
import copy
import importlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from heatgraph.config import DATA_DIR, load_patches, load_toml  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    b = importlib.import_module("02_solweig_benchmark")
    val = importlib.import_module("17_global_validation")
    th = importlib.import_module("15_theory")
    r2 = importlib.import_module("13_revision_round2")
    cfg = load_toml("engine.toml")
    max_mae = cfg["validation"]["max_tmrt_mae_k"]
    base = {k: v for k, v in cfg["radiation"].items() if not isinstance(v, str)}

    pid, day = val.CASES[0].split(":")
    p, _, ref, parts, mask = b.prepare(pid, day, cfg)
    best = min(({**base, **dict(zip(b.GRID, c))} for c in itertools.product(*b.GRID.values())),
               key=lambda q: b.evaluate(p, ref, parts, mask, q, max_mae)[0]["all_hours"]["mae"])
    fit = {k: best[k] for k in b.GRID}
    print("FIT", val.CASES[0], fit, flush=True)
    gates = {}
    for case in val.CASES:
        q, d = case.split(":")
        p, _, ref, parts, mask = b.prepare(q, d, cfg)
        gates[case] = b.evaluate(p, ref, parts, mask, best, max_mae)[0]["gate"]
        g = gates[case]
        print(f"GATE {case:36s} MAE {g['mae_all']:.2f} bias {g['bias_all']:+.2f} {'PASS' if g['pass'] else 'FAIL'}",
              flush=True)

    hot = copy.deepcopy(cfg)
    hot["radiation"].update(fit)
    ctx = r2.Ctx(need_gnn=True)          # conformal margins stay those of the paper's engine
    ctx.cfg = hot
    plain_patch = ctx.patch

    def patch(pid_, **kw):
        P = plain_patch(pid_, scene_graph=False)
        eng, seg = ctx.engine(P)
        from heatgraph.surrogate.graphs import SceneGraph
        _, _, U = ctx.bm.engine_eval(eng, P["s"], seg, np.zeros((1, P["K"]), int), ctx.args(P))
        P["sg"] = SceneGraph(P["s"], baseline_utci=U[0].astype(np.float32), cfg=hot, device=ctx.bm.DEV)
        return P

    ctx.patch = patch
    out = {"fit_case": val.CASES[0], "params": fit, "gates": gates, "patches": {}}
    for q in load_patches()[1]:
        if q.kind != "global":
            continue
        out["patches"][q.id] = th.run_patch(ctx, r2, q.id)
        (DATA_DIR / "stage5" / "theory_global_hotcal.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    ref_ = json.loads((DATA_DIR / "stage5" / "theory_global.json").read_text())["patches"]
    a = np.array([r["observed_share_pct"] for k in out["patches"] for r in ref_[k]["rows"]])
    h = np.array([r["observed_share_pct"] for v in out["patches"].values() for r in v["rows"]])
    pr = np.array([r["predicted_share_pct"] for v in out["patches"].values() for r in v["rows"]])
    print(f"SENS observed-share change: mean {np.abs(h - a).mean():.2f} pp, max {np.abs(h - a).max():.1f} pp | "
          f"theory vs hot engine r {np.corrcoef(pr, h)[0, 1]:.3f} mae {np.abs(pr - h).mean():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
