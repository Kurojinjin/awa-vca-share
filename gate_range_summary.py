"""gated の採用解のゲートの使用範囲を、保存済みの fits.csv の列だけで集計する。新しい推定はしない。

使い方：python gate_range_summary.py results/2026-11-10/030740_ca_pathway_compare
同じフォルダに summary_gate_range.csv（分類ごと）と summary_gate_range_fits.csv（推定ごと）を新しく書く（既にあれば止める）。

分類：T100 で σ が下限でない解、T100 で σ が下限の解（held の濃度別）、B1、全件。分類は採用規則（train の MSE 最小の開始点）の結果で、
10⁻⁶ fold などでは σ 下限の解と内部の解の train loss がほぼ同じ（summary_alternatives.csv）。fold 内の 15 推定は独立でない。σ の下限は at_bound に "sigma" を含むこと（探索座標で範囲の端 1 % 以内）。
z = (V̂ − θ)/σ の最大・最小、φ の最大、log A = log G0 − θ/σ は、推定ごとに保存した値（全フレームの最大・最小）。
z_rest = −θ/σ は V̂ = 0（基礎状態）での z。log_tau_c_a = log(τC·A)。z_excess = held の z 最大 − train の z 最大。
e^{z_max} は、φ(z) を e^z で置き換えたときの φ に対する相対差 (e^z − φ)/φ = e^z の、その推定の全フレームでの最大。
held の z が train の z の範囲を出たかは、同じ推定（状態の種類・探索・seed・held）の中で比べる。z の点ごとの値域だけの比較で、波形の形は比べない。
"""
import os
import sys

import numpy as np
import pandas as pd

VALUE_COLUMNS = ["sigma", "inv_sigma", "theta", "g0", "tau_c", "z_rest", "gate_z_train_max", "gate_z_held_max", "gate_z_train_min", "gate_z_held_min",
                 "gate_phi_train_max", "gate_phi_held_max", "log_a_equivalent", "log_tau_c_a", "exp_rel_diff_max", "z_excess"]


def write(folder: str, name: str, table: pd.DataFrame) -> None:
    path = os.path.join(folder, f"summary_{name}.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    table.to_csv(path, index=False)


def per_fit(fits: pd.DataFrame) -> pd.DataFrame:
    """gated の推定ごとの分類・境界・z の値域の比較。"""
    g = fits[fits.candidate == "gated"].copy()
    bound = g.at_bound.fillna("")
    g["sigma_lower"] = bound.str.contains("sigma")
    g["g0_upper"] = bound.str.contains("g0")
    lower_group = "T100・σ 下限・held " + g.held_out.map(lambda c: f"{c:g}")
    g["group"] = np.where(g.model == "B1", "B1", np.where(g.sigma_lower, lower_group, "T100・σ 内部"))
    g["inv_sigma"] = 1 / g.sigma
    g["z_rest"] = -g.theta / g.sigma                                  # V̂ = 0（基礎状態）での z
    g["log_tau_c_a"] = np.log(g.tau_c) + g.log_a_equivalent           # 指数側での Ca の振幅の尺度 log(τC·A)
    g["z_excess"] = g.gate_z_held_max - g.gate_z_train_max
    g["exp_rel_diff_max"] = np.exp(np.maximum(g.gate_z_train_max, g.gate_z_held_max))
    g["held_above_train"] = g.gate_z_held_max > g.gate_z_train_max
    g["held_below_train"] = g.gate_z_held_min < g.gate_z_train_min
    keep = ["group", "model", "search", "fresh_seed", "held_out", "fold_kind", "at_bound", "sigma_lower", "g0_upper",
            *VALUE_COLUMNS, "held_above_train", "held_below_train"]
    return g[keep]


def by_group(table: pd.DataFrame) -> pd.DataFrame:
    """分類ごと（と全件）の件数、境界の件数、各列の最小・中央値・最大、train の範囲を出た件数。"""
    groups = [(name, g) for name, g in table.groupby("group")] + [("全件", table)]
    rows = []
    for name, g in groups:
        row = dict(group=name, n=len(g), n_sigma_lower=int(g.sigma_lower.sum()), n_g0_upper=int(g.g0_upper.sum()),
                   n_both_bounds=int((g.sigma_lower & g.g0_upper).sum()),
                   n_held_above_train=int(g.held_above_train.sum()), n_held_below_train=int(g.held_below_train.sum()),
                   held_above_train_by_fold=g[g.held_above_train].held_out.value_counts().sort_index().to_dict())
        for col in VALUE_COLUMNS:
            row[f"{col}_min"], row[f"{col}_median"], row[f"{col}_max"] = g[col].min(), g[col].median(), g[col].max()
        rows.append(row)
    return pd.DataFrame(rows)


def sigma_near_ties(starts: pd.DataFrame) -> pd.DataFrame:
    """gated・exp の T100 で、train の loss が最小の 1.01 倍以内の開始点に、σ 下限の解と σ 内部の解が両方あるか（held ごと）。

    σ 下限は at_bound に "sigma" を含むこと。G0 上限は区別に使わない（summary_alternatives.csv の near_mixed_bound は
    G0 上限も境界として数えるので、gated では σ の混在を表さない）。held の MSE は診断用で、採用は変えない。
    """
    rows = []
    t = starts[(starts.model == "T100") & starts.candidate.isin(["gated", "exp"])]
    for (c, s, seed, held), g in t.groupby(["candidate", "search", "fresh_seed", "held_out"]):
        near = g[g.loss <= 1.01 * g.loss.min()]
        lower = near.at_bound.fillna("").str.contains("sigma")
        rows.append(dict(candidate=c, search=s, fresh_seed=seed, held_out=held, mixed=bool(lower.any() and (~lower).any()),
                         held_lower_median=near[lower].held_ca_mse.median(), held_interior_median=near[~lower].held_ca_mse.median()))
    table = pd.DataFrame(rows)
    mixed = table[table.mixed]
    return (table.groupby(["candidate", "held_out"]).agg(n=("mixed", "size"), n_mixed=("mixed", "sum")).reset_index()
            .merge(mixed.groupby(["candidate", "held_out"]).agg(held_lower_median=("held_lower_median", "median"),
                                                               held_interior_median=("held_interior_median", "median")).reset_index(),
                   how="left"))


def main():
    folder = sys.argv[1]
    table = per_fit(pd.read_csv(os.path.join(folder, "fits.csv")))
    if len(table) != 64:
        raise ValueError(f"gated の推定が 64 件でない：{len(table)}")
    write(folder, "gate_range_fits", table)
    write(folder, "gate_range", by_group(table))
    write(folder, "sigma_near_ties", sigma_near_ties(pd.read_csv(os.path.join(folder, "fit_starts.csv"))))


if __name__ == "__main__":
    main()
