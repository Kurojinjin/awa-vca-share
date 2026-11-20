"""Ca 経路の比較の本実行の集計（docs/ca_pathway_plan.md 第 2 版、13 節）。新しい推定はしない。

使い方：python ca_pathway_summary.py results/2026-11-10/030740_ca_pathway_compare
結果フォルダの CSV を読み、同じフォルダに summary_*.csv を新しく書く（既にあれば止める）。
開始点ごとの held の誤差は、別解の不安定さの診断にだけ使う（採用は変えない）。
"""
import os
import sys

import numpy as np
import pandas as pd

CANDIDATES = ["gated", "exp", "linear", "direct"]
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]


def write(folder: str, name: str, table: pd.DataFrame) -> None:
    path = os.path.join(folder, f"summary_{name}.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    table.to_csv(path, index=False)


def convergence(fits: pd.DataFrame) -> pd.DataFrame:
    """候補 × 状態の種類ごとの、採用解の終了状態・非収束の開始点・境界・β。"""
    rows = []
    for (m, c), g in fits.groupby(["model", "candidate"]):
        rows.append(dict(model=m, candidate=c, n_fits=len(g),
                         adopted_status=g.status.value_counts().sort_index().to_dict() if c != "direct" else "",
                         n_starts_nonconverged=int(g.n_starts_nonconverged.sum()) if c != "direct" else "",
                         adopted_at_bound=g.at_bound.fillna("なし").value_counts().to_dict() if c != "direct" else "",
                         within_1pct_median=g.n_starts_within_1pct.median() if c != "direct" else np.nan,
                         within_1pct_min=g.n_starts_within_1pct.min() if c != "direct" else np.nan,
                         beta_counts=g.beta.value_counts().sort_index().to_dict() if c == "direct" else "",
                         beta_at_edge=int(g.beta_at_grid_edge.sum()) if c == "direct" else "",
                         train_mse_median=g.train_mse.median(), seconds_median=g.seconds.median()))
    return pd.DataFrame(rows)


def held_mse(metrics: pd.DataFrame) -> pd.DataFrame:
    """濃度 × 候補 × 探索の seed 平均（最小・最大）と、4 fold の平均。"""
    t = metrics[metrics.model == "T100"]
    rows = []
    for (held, c, s), g in t.groupby(["held_out", "candidate", "search"]):
        rows.append(dict(held_out=held, candidate=c, search=s, mean=g.ca_mse.mean(), min=g.ca_mse.min(), max=g.ca_mse.max()))
    four = t.groupby(["candidate", "search", "fresh_seed"]).ca_mse.mean().groupby(["candidate", "search"]).mean()
    for (c, s), v in four.items():
        rows.append(dict(held_out="4 fold 平均", candidate=c, search=s, mean=v, min=np.nan, max=np.nan))
    b1 = metrics[metrics.model == "B1"]
    for _, r in b1.iterrows():
        rows.append(dict(held_out=r.held_out, candidate=r.candidate, search="B1", mean=r.ca_mse, min=np.nan, max=np.nan))
    for c, g in b1.groupby("candidate"):
        rows.append(dict(held_out="4 fold 平均", candidate=c, search="B1", mean=g.ca_mse.mean(), min=np.nan, max=np.nan))
    return pd.DataFrame(rows)


def versus_reference(metrics: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """濃度 × 候補ごとに、T100 の 15 設定のうち各参照より MSE が小さい数。"""
    t = metrics[metrics.model == "T100"]
    rows = []
    for (held, c), g in t.groupby(["held_out", "candidate"]):
        for _, r in refs[refs.held_out == held].iterrows():
            rows.append(dict(held_out=held, candidate=c, reference=r.reference, reference_mse=r.ca_mse,
                             n_below=int((g.ca_mse < r.ca_mse).sum()), n_total=len(g), min_mse=g.ca_mse.min()))
    return pd.DataFrame(rows)


def peaks(metrics: pd.DataFrame) -> pd.DataFrame:
    """候補ごとの T100 の 15 設定の中央値（山の値・時刻）と、遅れの数。"""
    t = metrics[metrics.model == "T100"]
    rows = []
    for (held, c), g in t.groupby(["held_out", "candidate"]):
        rows.append(dict(held_out=held, candidate=c, peak_observed=g.ca_peak_observed.iloc[0], peak_predicted_median=g.ca_peak_predicted.median(),
                         peak_predicted_min=g.ca_peak_predicted.min(), peak_predicted_max=g.ca_peak_predicted.max(),
                         time_observed=g.ca_peak_time_observed.iloc[0], time_predicted_median=g.ca_peak_time_predicted.median(),
                         delay_median=g.ca_peak_time_predicted.median() - g.ca_peak_time_observed.iloc[0],
                         n_later=int((g.ca_peak_time_predicted > g.ca_peak_time_observed).sum()), n_total=len(g)))
    return pd.DataFrame(rows)


def alternatives(starts: pd.DataFrame, fits: pd.DataFrame) -> pd.DataFrame:
    """推定ごとに、train の loss が最小の 1.01 倍以内の開始点の held の誤差の幅（診断用）と、境界の有無の混在。"""
    rows = []
    for key, g in starts.groupby(["candidate", "model", "search", "fresh_seed", "held_out"]):
        best = g.loss.min()
        near = g[g.loss <= 1.01 * best]
        adopted = g.loc[g.loss.idxmin()]
        bound = near.at_bound.fillna("")
        rows.append(dict(candidate=key[0], model=key[1], search=key[2], fresh_seed=key[3], held_out=key[4],
                         adopted_at_bound=adopted.at_bound if isinstance(adopted.at_bound, str) else "",
                         n_near=len(near), near_mixed_bound=bool((bound == "").any() and (bound != "").any()),
                         near_held_min=near.held_ca_mse.min(), near_held_max=near.held_ca_mse.max(),
                         adopted_held=adopted.held_ca_mse, near_held_ratio=near.held_ca_mse.max() / near.held_ca_mse.min()))
    return pd.DataFrame(rows)


def main():
    folder = sys.argv[1]
    fits = pd.read_csv(os.path.join(folder, "fits.csv"))
    metrics = pd.read_csv(os.path.join(folder, "fold_metrics.csv"))
    write(folder, "convergence", convergence(fits))
    write(folder, "held_mse", held_mse(metrics))
    write(folder, "versus_reference", versus_reference(metrics, pd.read_csv(os.path.join(folder, "references.csv"))))
    write(folder, "peaks", peaks(metrics))
    write(folder, "alternatives", alternatives(pd.read_csv(os.path.join(folder, "fit_starts.csv")), fits))


if __name__ == "__main__":
    main()
