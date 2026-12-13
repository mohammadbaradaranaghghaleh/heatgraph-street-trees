"""Figure F8 (theory test) and Table T9 (international patches).

    .\.venv\Scripts\python.exe scripts/20_theory_figures.py
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "stage5"
CITY = {"losangeles": ("Los Angeles", "Csa"), "phoenix": ("Phoenix", "BWh"), "saopaulo": ("S\\~ao Paulo", "Cfa/Cwa"),
        "newyork": ("New York", "Cfa"), "vienna": ("Vienna", "Cfb/Dfb"), "sydney": ("Sydney", "Cfa")}
WINDOW = {"downtown": "downtown", "koreatown": "Koreatown", "roosevelt": "Roosevelt", "paulista": "Paulista",
          "republica": "Rep\\'ublica", "eastvillage": "East Village", "midtown": "Midtown",
          "josefstadt": "Josefstadt", "leopoldstadt": "Leopoldstadt", "cbd": "CBD", "pyrmont": "Pyrmont"}


def j(p):
    return json.loads(p.read_text(encoding="utf-8"))


def figure(th, gl):
    plt.rcdefaults()   # same output whether run alone or after the other figure scripts
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for data, label, color, marker in ((th, "Netherlands and Germany", "#4c72b0", "o"),
                                       (gl, "Other cities", "#dd8452", "s")):
        rows = [r for v in data.values() for r in v["rows"]]
        ax[0].scatter([r["predicted_share_pct"] for r in rows], [r["observed_share_pct"] for r in rows], s=16,
                      c=color, marker=marker, label=label, alpha=0.8, linewidths=0)
        ax[1].scatter([v["sigma_f"] for v in data.values()],
                      [np.mean([r["observed_share_pct"] for r in v["rows"]]) for v in data.values()], s=26, c=color,
                      marker=marker, linewidths=0)
    ax[0].plot([20, 105], [20, 105], "k--", lw=0.8)
    ax[0].set(xlabel="Predicted share (%)", ylabel="Engine-verified share (%)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[1].set(xlabel=r"Flow dispersion $\sigma_f$", ylabel="Mean share over five budgets (%)")
    q = np.linspace(0.02, 0.5, 100)
    z = norm.ppf(1 - q)
    s_s = np.median([v["sigma_s"] for v in {**th, **gl}.values()])
    for s_f, ls in ((0.4, "-"), (0.7, "--"), (1.0, ":")):
        for rho, col in ((0.0, "k"), (-0.4, "0.6")):
            sv = np.sqrt(s_s ** 2 + s_f ** 2 + 2 * rho * s_s * s_f)
            share = 100 * norm.cdf(s_s + rho * s_f - z) / norm.cdf(sv - z)
            ax[2].plot(100 * q, share, ls=ls, color=col, lw=1.4,
                       label=rf"$\sigma_f$={s_f}, $\rho$={rho}".replace("-", "−"))
    ax[2].set(xlabel="Budget (% of candidate slots)", ylabel="Predicted share (%)")
    ax[2].legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    for a, t in zip(ax, "abc"):
        a.set_title(f"({t})", loc="left", fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"F8_theory.{ext}", dpi=300)
    shutil.copy(ROOT / "figures" / "F8_theory.pdf", ROOT / "manuscript" / "figures" / "F8_theory.pdf")


def rng(x, fmt="{:.0f}"):
    return f"{fmt.format(min(x))}--{fmt.format(max(x))}"


def table(gl, intl):
    lines = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{The twelve neighbourhoods outside the development region. $\sigma_s$, $\sigma_f$ and $\rho$ are "
             r"the dispersion of shade potential, the dispersion of pedestrian flow and their correlation "
             r"(Section~\ref{sec:theory}). Shares are the pedestrian benefit of space-optimised layouts relative to "
             r"pedestrian-weighted layouts, as ranges over five budgets. GNN skill is the reduction in error of the "
             r"tree-induced UTCI change relative to predicting no change. The last column is the range of trees saved "
             r"by greedy allocation against the sun $\times$ flow rule.}",
             r"\label{tab:T9_international}", r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Neighbourhood & Climate & $\sigma_s$ & $\sigma_f$ & $\rho$ & \makecell[r]{Observed\\share (\%)} & "
             r"\makecell[r]{Predicted\\share (\%)} & \makecell[r]{GNN\\skill (\%)} & \makecell[r]{Trees\\saved (\%)} \\",
             r"\midrule"]
    for pid, v in gl.items():
        _, city, window = pid.split("_")
        name, clim = CITY[city]
        t = intl[pid]["transfer"]["gnn"]
        saved = [r["saving_vs_sunflow_pct"] for r in intl[pid]["rows"] if r["saving_vs_sunflow_pct"] is not None]
        lines.append(f"{name}, {WINDOW[window]} & {clim} & {v['sigma_s']:.2f} & {v['sigma_f']:.2f} & "
                     f"${v['rho_sf']:+.2f}$ & {rng([r['observed_share_pct'] for r in v['rows']])} & "
                     f"{rng([r['predicted_share_pct'] for r in v['rows']])} & "
                     f"{100 * (1 - t['change_mae'] / t['zero_change_mae']):.0f} & {rng(saved)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    for d in (ROOT / "tables", ROOT / "manuscript" / "tables"):
        (d / "T9_international.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    th, gl = j(S / "theory.json")["patches"], j(S / "theory_global.json")["patches"]
    figure(th, gl)
    table(gl, j(S / "international.json")["patches"])
    print("F8_theory and T9_international written")


if __name__ == "__main__":
    main()
