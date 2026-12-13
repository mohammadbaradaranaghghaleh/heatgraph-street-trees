"""Engine vs SOLWEIG-GPU in other climates, with the Dutch calibration unchanged (no re-fitting).

    .\\.venv\\Scripts\\python.exe scripts/17_global_validation.py

One patch per city on that city's hottest selected day; same gate as script 02 (Tmrt MAE <= 3 K, |bias| <= 1 K).
Output: data/validation/international.json
"""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from heatgraph.config import DATA_DIR, load_toml  # noqa: E402

CASES = ["gl_phoenix_downtown:2020-07-30", "gl_losangeles_koreatown:2020-08-18", "gl_saopaulo_republica:2019-02-02",
         "gl_newyork_eastvillage:2022-08-09", "gl_vienna_josefstadt:2019-07-01", "gl_sydney_pyrmont:2020-01-04"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    b = importlib.import_module("02_solweig_benchmark")
    cfg = load_toml("engine.toml")
    base = {k: v for k, v in cfg["radiation"].items() if not isinstance(v, str)}
    out = {"params": base, "cases": {}}
    for case in CASES:
        pid, day = case.split(":")
        p, in_dir, ref, parts, mask = b.prepare(pid, day, cfg)
        rep, _ = b.evaluate(p, ref, parts, mask, base, cfg["validation"]["max_tmrt_mae_k"])
        out["cases"][case] = rep
        (DATA_DIR / "validation" / "international.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        g = rep["gate"]
        print(f"CASE {case:36s} MAE {g['mae_all']:.2f} K bias {g['bias_all']:+.2f} K "
              f"{'PASS' if g['pass'] else 'FAIL'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
