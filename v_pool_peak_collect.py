"""v_pool_peak の結果を集約し、表と図を作る（計画：docs/v_pool_peak_plan.md 第 2 版と 9.1 節の修正）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_pool_peak_collect.py results/2026-11-18/v_pool_peak/<HHMMSS>

出すもの：
  points_table.csv   点 × 目標の行：β*（その目標の J_N 最小、同値は大きい β）、J_N、10⁻⁹ を除く J_N、外した濃度ごとの予測の山・差、
                     10⁻⁶ を外した fold の学習側（10⁻⁹・10⁻⁸・10⁻⁵）の当てはめの山・差、RMS の比、山の時刻、
                     副：J_N が予測 0 より小さい β に限った 10⁻⁶ の山の最大
  reach.csv          問い 1：集合の最大（主・副）、J_N 上位 5% の最大、代表候補、帰無（線形の内挿）、LOO の下端、判定
  diagnostic_seeds.csv  構造 × 目標の最大の点を、診断用 seed で採点し直した山（β* の番号は固定）
  spearman.csv       問い 2：構造 × 目標の J_N と 10⁻⁶ の山の差の順位相関
  edges.csv          10⁻⁶ の山の差の上位 1% の点のうち、h の座標が範囲の端（z が 0.05 以内）にある割合
  図（英語）
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import v_aligned_target as at
import v_pool_peak as pp
from awa_vca.check_folder import run_folder
from awa_vca.plot import _pyplot

CONC = pp.CONC
F6 = CONC.index(-6.0)
LOO_LOWER = dict(R_end=2.2379708701254235, A_end=2.761929495055067)     # 10⁻⁶ の 8 記録の leave-one-out の観測の山の最小（v_aligned_target 004650）
EDGE = 0.05
TOP_J = 0.05
TOP_GAP = 0.01


def target_peaks(data: dict) -> dict:
    return {t: {c: float(data["targets"][c][k, at.PEAK].max()) for c in CONC} for k, t in enumerate(pp.TARGETS)}


def interpolation_null(peaks: dict) -> float:
    """入力の高さ（10⁻⁸ が 2、10⁻⁵ が 5）で、両隣の観測の山を 10⁻⁶（4）へ線形に内挿する。"""
    return peaks[-8.0] + (4 - 2) / (5 - 2) * (peaks[-5.0] - peaks[-8.0])


def zero_j(data: dict) -> dict:
    out = {}
    for k, t in enumerate(pp.TARGETS):
        values = [at.fold_scores(np.zeros((1, 600, 1)), data["targets"][c][k:k + 1], data["t_end"], data["a_floor"])["nrmse"][0, 0] for c in CONC]
        out[t] = float(np.mean(values))
    return out


def beta_star(nrmse: np.ndarray) -> np.ndarray:
    """nrmse (N, F, B) → 点ごとの β の番号（J_N 最小、同値は大きい β）。"""
    j = nrmse.mean(axis=1)
    return np.array([int(np.flatnonzero(row == row.min()).max()) for row in j])


def points_table(points: list, pool: dict, peaks: dict, zeros: dict) -> pd.DataFrame:
    rows = []
    n = len(points)
    for k, t in enumerate(pp.TARGETS):
        nrmse = pool["nrmse"][..., k]                     # (N, F, B)
        b = beta_star(nrmse)
        idx = np.arange(n)
        j_beta = nrmse.mean(axis=1)                       # (N, B)
        j_no9 = nrmse[:, 1:].mean(axis=1)                 # (N, B)
        good = j_beta < zeros[t]
        peak6_all = pool["peak"][:, F6, F6, :, k]         # (N, B)
        secondary = np.where(good, peak6_all, -np.inf).max(axis=1)
        for i, p in enumerate(points):
            row = dict(id=p["id"], structure=p["structure"], source=p["source"], trial=p["trial"], target=t, beta_index=int(b[i]),
                       j_n=float(j_beta[i, b[i]]), j_n_no_minus9_min=float(j_no9[i].min()),
                       peak6_secondary=float(secondary[i]) if np.isfinite(secondary[i]) else np.nan, n_beta_better_than_zero=int(good[i].sum()))
            for f, c in enumerate(CONC):
                pred = float(pool["peak"][i, f, f, b[i], k])
                row[f"held{c:+.0f}_peak"] = pred
                row[f"held{c:+.0f}_gap"] = peaks[t][c] - pred
                row[f"held{c:+.0f}_nrmse"] = float(nrmse[i, f, b[i]])
            row["held-6_peak_sd"] = float(pool["peak_sd"][i, F6, F6, b[i], k])
            row["held-6_peak_time_s"] = float(pool["peak_time"][i, F6, F6, b[i], k])
            row["held-6_rms_ratio"] = float(pool["rms_ratio"][i, F6, b[i], k])
            for f, c in enumerate(CONC):
                if c != -6.0:
                    fit = float(pool["peak"][i, F6, f, b[i], k])
                    row[f"fold-6_train{c:+.0f}_peak"] = fit
                    row[f"fold-6_train{c:+.0f}_gap"] = peaks[t][c] - fit
            if p["z"] is not None:
                row["min_edge_distance"] = float(np.min(np.minimum(np.array(p["z"]), 1 - np.array(p["z"]))))
            rows.append(row)
    return pd.DataFrame(rows)


def reach_table(table: pd.DataFrame, peaks: dict) -> pd.DataFrame:
    rows = []
    for t in pp.TARGETS:
        part = table[table.target == t]
        sobol = part[part.source == "sobol"]
        for structure in [None] + list(pp.vsa.STRUCTURES):
            s = sobol if structure is None else sobol[sobol.structure == structure]
            top = s[s.j_n <= s.j_n.quantile(TOP_J)]
            rep = part[(part.source == "representative") & (part.structure == structure)] if structure else part[part.source == "representative"]
            best = s.loc[s["held-6_peak"].idxmax()]
            rows.append(dict(target=t, structure=structure or "all", observed_peak=peaks[t][-6.0], loo_lower=LOO_LOWER[t],
                             interpolation_null=interpolation_null(peaks[t]),
                             max_peak_beta_star=float(s["held-6_peak"].max()), max_point_id=int(best.id), max_point_j_n=float(best.j_n),
                             max_peak_secondary=float(s.peak6_secondary.max()),
                             max_peak_top5pct_j=float(top["held-6_peak"].max()), representative_peak_max=float(rep["held-6_peak"].max()),
                             reached_primary=bool(s["held-6_peak"].max() >= LOO_LOWER[t]),
                             reached_secondary=bool(s.peak6_secondary.max() >= LOO_LOWER[t])))
    return pd.DataFrame(rows)


def diagnostic_rescore(points: list, table: pd.DataFrame, data: dict) -> pd.DataFrame:
    """構造 × 目標の最大の点を、診断用 seed で採点し直す（β の番号は選択用 seed での β* に固定）。"""
    rows = []
    for k, t in enumerate(pp.TARGETS):
        for structure in pp.vsa.STRUCTURES:
            s = table[(table.target == t) & (table.source == "sobol") & (table.structure == structure)]
            best = s.loc[s["held-6_peak"].idxmax()]
            res = pp.evaluate(points[int(best.id)], data["diagnostic_seeds"], data)
            b = int(best.beta_index)
            rows.append(dict(target=t, structure=structure, id=int(best.id), beta_index=b, peak_selection_seeds=float(best["held-6_peak"]),
                             peak_diagnostic_seeds=float(res["peak"][F6, F6, b, k]), j_n_selection_seeds=float(best.j_n),
                             j_n_diagnostic_seeds=float(res["nrmse"][:, b, k].mean())))
    return pd.DataFrame(rows)


def spearman_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in pp.TARGETS:
        for structure in pp.vsa.STRUCTURES:
            s = table[(table.target == t) & (table.source == "sobol") & (table.structure == structure)]
            rho, _ = spearmanr(s.j_n, s["held-6_gap"])
            rows.append(dict(target=t, structure=structure, n=len(s), spearman_j_n_vs_gap6=float(rho)))
    return pd.DataFrame(rows)


def edges_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in pp.TARGETS:
        s = table[(table.target == t) & (table.source == "sobol")]
        top = s[s["held-6_gap"] <= s["held-6_gap"].quantile(TOP_GAP)]
        rows.append(dict(target=t, n_top=len(top), fraction_near_edge=float((top.min_edge_distance < EDGE).mean()),
                         fraction_near_edge_all_points=float((s.min_edge_distance < EDGE).mean())))
    return pd.DataFrame(rows)


def pareto(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x（J_N）と y（山の差）をともに小さくする前線の番号（x の昇順）。"""
    order = np.argsort(x)
    front, best = [], np.inf
    for i in order:
        if y[i] < best:
            front.append(i)
            best = y[i]
    return np.array(front)


def figure_scatter(plt, folder, table: pd.DataFrame, peaks: dict) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), sharey="row")
    for r, t in enumerate(pp.TARGETS):
        for ax, structure in zip(axes[r], pp.vsa.STRUCTURES):
            s = table[(table.target == t) & (table.source == "sobol") & (table.structure == structure)]
            ax.scatter(s.j_n, s["held-6_gap"], s=5, color="0.6", alpha=0.6, lw=0, label="Sobol points (beta*)")
            front = pareto(s.j_n.to_numpy(), s["held-6_gap"].to_numpy())
            ax.plot(s.j_n.to_numpy()[front], s["held-6_gap"].to_numpy()[front], color="#1f77b4", lw=1.2, label="Pareto front")
            rep = table[(table.target == t) & (table.source == "representative") & (table.structure == structure)]
            ax.scatter(rep.j_n, rep["held-6_gap"], s=60, marker="*", color="#d62728", zorder=5, label="stage-A representative")
            ax.axhline(peaks[t][-6.0] - LOO_LOWER[t], color="#2ca02c", ls="--", lw=1, label="gap at LOO lower bound")
            ax.axhline(peaks[t][-6.0] - interpolation_null(peaks[t]), color="#9467bd", ls=":", lw=1.2, label="gap of interpolation null")
            ax.set_xlim(s.j_n.quantile(0.0) - 0.02, min(s.j_n.quantile(0.98), 1.5))
            ax.set_title(f"{t}: {structure}", fontsize=10)
            ax.set_xlabel("J_N at beta*")
        axes[r, 0].set_ylabel("gap of $10^{-6}$ peak (target - LOCO prediction)")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Current Sobol pool (1,024 points per structure, rep 1). Each point at its own beta* (minimum J_N). "
                 "Lower is closer to the observed $10^{-6}$ peak.", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "j_n_vs_gap6.png"), dpi=150)
    plt.close(fig)


def figure_concentrations(plt, folder, table: pd.DataFrame, peaks: dict) -> None:
    """外した濃度ごとの予測の山（β*）の分布と、10⁻⁶ を外した fold の学習側の当てはめの山。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for r, t in enumerate(pp.TARGETS):
        s = table[(table.target == t) & (table.source == "sobol")]
        ax = axes[r, 0]
        data = [s[f"held{c:+.0f}_peak"] for c in CONC]
        ax.boxplot(data, labels=[f"held {c:+.0f}" for c in CONC], showfliers=False)
        ax.scatter(range(1, 5), [peaks[t][c] for c in CONC], color="k", marker="_", s=400, zorder=5, label="target peak")
        ax.set_title(f"{t}: LOCO prediction peak of the held-out concentration (beta*)", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax = axes[r, 1]
        train = [c for c in CONC if c != -6.0]
        ax.boxplot([s[f"fold-6_train{c:+.0f}_peak"] for c in train] + [s["held-6_peak"]],
                   labels=[f"train {c:+.0f}" for c in train] + ["held -6"], showfliers=False)
        ax.scatter(range(1, 5), [peaks[t][c] for c in train] + [peaks[t][-6.0]], color="k", marker="_", s=400, zorder=5)
        ax.set_title(f"{t}: fold holding out $10^{{-6}}$, fitted peaks of training concentrations", fontsize=10)
        for a in axes[r]:
            a.set_ylabel("peak in 10-14 s [%dF/F0]")
    fig.suptitle("Boxes: 5,120 Sobol points at beta* (whiskers 1.5 IQR, no outliers drawn). Black bars: target peaks.", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "peaks_by_concentration.png"), dpi=150)
    plt.close(fig)


def main():
    source = sys.argv[1]
    meta = json.load(open(os.path.join(source, "points.json")))
    pool = dict(np.load(os.path.join(source, "pool.npz")))
    points = meta["points"]
    if list(pool["id"]) != list(range(len(points))):
        raise ValueError("pool.npz の点の番号が points.json と合わない")
    data = pp.prepare()
    peaks = target_peaks(data)
    zeros = zero_j(data)
    table = points_table(points, pool, peaks, zeros)
    reach = reach_table(table, peaks)
    diagnostic = diagnostic_rescore(points, table, data)
    rho = spearman_table(table)
    edges = edges_table(table)
    with run_folder("v_pool_peak_collect", f"v_pool_peak の集約（{source}）：到達・選択・学習側の山・診断用 seed・範囲の端") as folder:
        table.to_csv(os.path.join(folder, "points_table.csv"), index=False)
        reach.to_csv(os.path.join(folder, "reach.csv"), index=False)
        diagnostic.to_csv(os.path.join(folder, "diagnostic_seeds.csv"), index=False)
        rho.to_csv(os.path.join(folder, "spearman.csv"), index=False)
        edges.to_csv(os.path.join(folder, "edges.csv"), index=False)
        json.dump(dict(source=source, target_peaks={t: {str(c): v for c, v in p.items()} for t, p in peaks.items()}, zero_j=zeros,
                       loo_lower=LOO_LOWER, interpolation_null={t: interpolation_null(peaks[t]) for t in pp.TARGETS}),
                  open(os.path.join(folder, "summary.json"), "w"), indent=1)
        plt = _pyplot()
        figure_scatter(plt, folder, table, peaks)
        figure_concentrations(plt, folder, table, peaks)
        print(folder)


if __name__ == "__main__":
    main()
