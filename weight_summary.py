"""Ca の学習の濃度の重みの比較の本実行の集計（docs/ca_weight_plan.md）。新しい推定はしない。

使い方：python weight_summary.py results/2026-11-10/162034_ca_weight_compare
結果フォルダと 030740 の CSV を読み、同じフォルダに summary_*.csv を新しく書く（既にあれば止める）。
腕：individual = 個体等重み（030740 の保存解）、concentration = 濃度等重み（この実行）。主の単位は fold。15 設定は独立でない。
"""
import os
import sys

import numpy as np
import pandas as pd

PREVIOUS = "results/2026-11-10/030740_ca_pathway_compare"
CANDIDATES = ["gated", "exp", "linear", "direct"]


def write(folder: str, name: str, table: pd.DataFrame) -> None:
    path = os.path.join(folder, f"summary_{name}.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    table.to_csv(path, index=False)


def both_arms(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """030740 の表に weighting = individual を付け、この実行の表（concentration）と縦に並べる。"""
    return pd.concat([old.assign(weighting="individual"), new.assign(weighting="concentration")], ignore_index=True)


def checks(folder: str, fits: pd.DataFrame, starts: pd.DataFrame) -> pd.DataFrame:
    """件数・照合・収束・目的の不等式。"""
    saved = pd.read_csv(os.path.join(folder, "check_saved.csv"))
    ev = pd.read_csv(os.path.join(folder, "eval_objectives.csv"))
    rows = [dict(item="旧解の再計算", n=len(saved), n_passed=int(saved.passed.sum()),
                 value=float(saved[["rel_diff_train_mse", "rel_diff_held_ca_mse"]].max().max()))]
    for name in CANDIDATES:
        f, e = fits[fits.candidate == name], ev[ev.candidate == name]
        s = starts[(starts.candidate == name) & (starts.weighting == "concentration")]
        rows.append(dict(item=f"{name}：濃度等重みの推定", n=len(f), adopted_status=f.status.value_counts().sort_index().to_dict() if len(s) else "",
                         n_starts=len(s), n_starts_nonconverged=int((s.status <= 0).sum()) if len(s) else "",
                         seconds=float(f.seconds.sum()),
                         n_violate_individual=int((~e.holds_individual).sum()), min_rel_margin_individual=float(e.rel_margin_individual.min()),
                         n_violate_concentration=int((~e.holds_concentration).sum()), min_rel_margin_concentration=float(e.rel_margin_concentration.min()),
                         n_reg_violate=int((~e.reg_holds.astype(bool)).sum()) if name == "direct" else "",
                         min_reg_rel_margin=float(e.reg_rel_margin.min()) if name == "direct" else np.nan))
    return pd.DataFrame(rows)


def weight_effect(diff: pd.DataFrame) -> pd.DataFrame:
    """候補 × held の、探索ごとの seed 平均（旧・新・Δ）、15 設定の Δ の負・正の数、B1 の値。"""
    rows = []
    for (name, held), g in diff.groupby(["candidate", "held_out"], sort=False):
        t, b = g[g.model == "T100"], g[g.model == "B1"]
        row = dict(candidate=name, held_out=held, n_negative=int((t.delta < 0).sum()), n_positive=int((t.delta > 0).sum()))
        for s in (1, 2, 3):
            ts = t[t.search == s]
            row.update({f"old_s{s}": ts.ca_mse_old.mean(), f"new_s{s}": ts.ca_mse_new.mean(), f"delta_s{s}": ts.delta.mean()})
        row.update(b1_old=b.ca_mse_old.mean() if len(b) else np.nan, b1_new=b.ca_mse_new.mean() if len(b) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def versus_reference(metrics: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × held ごとに、T100 の 15 設定のうち各参照より MSE が小さい数。"""
    t = metrics[metrics.model == "T100"]
    rows = []
    for (arm, name, held), g in t.groupby(["weighting", "candidate", "held_out"]):
        for _, r in refs[refs.held_out == held].iterrows():
            rows.append(dict(weighting=arm, candidate=name, held_out=held, reference=r.reference, reference_mse=r.ca_mse,
                             n_below=int((g.ca_mse < r.ca_mse).sum()), n_total=len(g), min_mse=g.ca_mse.min(), median_mse=g.ca_mse.median()))
    return pd.DataFrame(rows)


def peaks(metrics: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × held の、T100 15 設定の山の値・時刻の中央値と遅れの数。"""
    t = metrics[metrics.model == "T100"]
    rows = []
    for (arm, name, held), g in t.groupby(["weighting", "candidate", "held_out"]):
        rows.append(dict(weighting=arm, candidate=name, held_out=held, peak_observed=g.ca_peak_observed.iloc[0],
                         peak_predicted_median=g.ca_peak_predicted.median(), time_observed=g.ca_peak_time_observed.iloc[0],
                         delay_median=g.ca_peak_time_predicted.median() - g.ca_peak_time_observed.iloc[0],
                         n_later=int((g.ca_peak_time_predicted > g.ca_peak_time_observed).sum()), n_total=len(g)))
    return pd.DataFrame(rows)


def boundaries(fits: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × held の採用解の境界の内訳（T100 と B1）と、optimality の中央値・最大。"""
    rows = []
    for (arm, name, model, held), g in fits[fits.candidate != "direct"].groupby(["weighting", "candidate", "model", "held_out"]):
        rows.append(dict(weighting=arm, candidate=name, model=model, held_out=held, n=len(g),
                         at_bound=g.at_bound.fillna("なし").value_counts().to_dict(),
                         n_sigma_lower=int(g.at_bound.fillna("").str.contains("sigma").sum())))
    return pd.DataFrame(rows)


def adopted_optimality(starts: pd.DataFrame) -> pd.DataFrame:
    """採用した開始点（loss 最小）の optimality と between（腕 × 候補）。"""
    best = starts.loc[starts.groupby(["weighting", "candidate", "model", "search", "fresh_seed", "held_out"]).loss.idxmin()]
    return best.groupby(["weighting", "candidate"]).agg(n=("loss", "size"), optimality_median=("optimality", "median"),
                                                         optimality_max=("optimality", "max"), between_median=("between", "median")).reset_index()


def near_summary(near: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × held の、σ 下限と内部の混在の数（loss・between の 1.01 倍）と、混在した推定の held の MSE の範囲（T100）。"""
    t = near[near.model == "T100"]
    rows = []
    for (arm, name, held), g in t.groupby(["weighting", "candidate", "held_out"]):
        row = dict(weighting=arm, candidate=name, held_out=held, n=len(g))
        for prefix in ("loss", "between"):
            m = g[g[f"{prefix}_mixed"]]
            row.update({f"{prefix}_n_mixed": len(m), f"{prefix}_held_min": m[f"{prefix}_held_mse_min"].min() if len(m) else np.nan,
                        f"{prefix}_held_max": m[f"{prefix}_held_mse_max"].max() if len(m) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def beta_table(fits: pd.DataFrame) -> pd.DataFrame:
    """腕 × held の direct の β の内訳（T100）と、格子の端の数。"""
    d = fits[(fits.candidate == "direct") & (fits.model == "T100")]
    return d.groupby(["weighting", "held_out"]).agg(n=("beta", "size"), beta_counts=("beta", lambda b: b.value_counts().sort_index().to_dict()),
                                                     n_edge=("beta_at_grid_edge", "sum")).reset_index()


def main():
    folder = sys.argv[1]
    read = lambda base, name: pd.read_csv(os.path.join(base, name), float_precision="round_trip")
    new_fits, old_fits = read(folder, "fits.csv"), read(PREVIOUS, "fits.csv")
    fits = both_arms(new_fits.drop(columns="weighting"), old_fits)
    starts = read(folder, "fit_starts.csv")
    metrics = both_arms(read(folder, "fold_metrics.csv").drop(columns="weighting"), read(PREVIOUS, "fold_metrics.csv"))
    write(folder, "checks", checks(folder, new_fits, starts))
    write(folder, "weight_effect", weight_effect(read(folder, "weight_differences.csv")))
    write(folder, "versus_reference", versus_reference(metrics, read(folder, "references.csv")))
    write(folder, "peaks", peaks(metrics))
    write(folder, "boundaries", boundaries(fits))
    write(folder, "optimality", adopted_optimality(starts))
    write(folder, "near_ties", near_summary(read(folder, "near_ties.csv")))
    write(folder, "beta", beta_table(fits))


if __name__ == "__main__":
    main()
