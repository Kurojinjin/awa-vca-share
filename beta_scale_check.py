"""主成分を RMS でそろえたときに、リッジが選ぶ β の範囲（2026-12-02、利用者の指示。docs/coupled_evaluation_plan.md 6 節の未決 1）。

結合モデルの w の罰則 β を 1 つの値に固定するための目安。記述の確認で、結合モデルは当てはめない。
- 状態：N = 128、行列 seed 3 個、α × input_scale の 3 × 3 点。5 濃度の刺激だけで走らせる。
- 主成分：X (5·600, N) を中心化せずに特異値分解した上位 r 本（r ∈ {3, 5, 10, 20}）。F = X P_r。
  - raw：F のまま（054427 と同じ）。
  - rms：各成分を、刺激だけの 5 濃度 × 600 フレームでの RMS で割る（中心化しない。観測は使わない）。
- 読み出し：4 濃度（10⁻⁸〜10⁻⁵）の濃度平均への重みつきリッジ。損失は A.7 の J（1/d²）+ β‖w‖²。Ca は fold ごとの ρ で褪色を除く。
- β の選択：split_set 1 の 4 fold の外側学習 48 だけを使い、内側 3 fold の J の平均が最小の β（同値は大きい β）。外側評価は使わない。
- 目安の規則（実行の前に置いた）：rms の全セル（V・Ca × r × 点 × seed × fold）で選ばれた log10 β の中央値を、格子の最も近い値に丸めたものを候補にする。
  あわせて、その候補での内側の J が、セルの最小から 1 % 以内に入る割合を V・Ca・r ごとに記録する。
- 限界：結合モデルの w は V を直接読むのではなく、駆動 I を通して V・Ca に効く。ここで選ばれる β は罰則の大きさの目安にとどまる。
"""
import json
import os

import numpy as np
import pandas as pd

from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_scoring as rs
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.record_cv_data import load_splits, select_split
from concentration_weight_check import FOUR, SPLITS, T, T_PRE, pre_slope
from pc_readout_reconstruction import reservoir_states
import v_ca_record_covariation as covariation

N = 128
SEEDS = [20261201, 20261202, 20261203]
ALPHAS = [0.03, 0.1, 0.3]
INPUT_SCALES = [0.03, 0.1, 0.3]
RANKS = [3, 5, 10, 20]
SPLIT_SET = 1
BETAS = json.load(open("configs/record_cv_outer.json"))["candidates"]["beta_main"]
ALL_C = [-9, -8, -7, -6, -5]          # reservoir_states の濃度の順
FOUR_INDEX = [ALL_C.index(c) for c in FOUR]
BAND = 0.01


def features(x: np.ndarray, r: int) -> dict:
    """X (5, 600, N) → {raw, rms: F (4, 600, r)}。P_r は中心化しない特異値分解の上位 r 本。"""
    _, _, vt = np.linalg.svd(x.reshape(-1, x.shape[2]), full_matrices=False)
    f = x @ vt[:r].T
    scale = np.sqrt(np.mean(f.reshape(-1, r) ** 2, axis=0))
    if (scale <= 0).any():
        raise ValueError(f"主成分の RMS が 0: {scale}")
    return dict(raw=f[FOUR_INDEX], rms=(f / scale)[FOUR_INDEX])


def inner_curve(f: np.ndarray, records: np.ndarray, log10_c: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """内側 3 fold の J の平均 (len(BETAS),)。f (4, 600, r)、records (48, 600)。"""
    j = np.zeros(len(BETAS))
    for k in (1, 2, 3):
        train, val = inner != k, inner == k
        scales = ro.denominators(records[train], log10_c[train], FOUR, 1.0, 100.0)
        mean = rs.concentration_means(records[val], log10_c[val], FOUR)
        for i, w in enumerate(ro.ridge_weights(f, scales, BETAS)):
            j[i] += rs.fold_score(rs.normalized_mse(rs.window_mse(f @ w, mean), scales["d"])) / 3
    return j


def fold_data(split: pd.DataFrame, index: dict, v: np.ndarray, ca: np.ndarray, log10_c: np.ndarray) -> dict:
    train = split[split.role == "outer_train"]
    ti = [index[p] for p in train.pair_id]
    rho = float(np.median([pre_slope(r) for r in ca[ti]]))
    keep = np.isin(log10_c[ti], FOUR)
    return dict(V=v[ti][keep], Ca=(ca[ti] - rho * (T - T_PRE))[keep], c=log10_c[ti][keep],
                inner=train.inner_fold.to_numpy(int)[keep], rho=rho)


def main() -> None:
    v, ca, log10_c, ids = covariation.load()
    index = {rid: i for i, rid in enumerate(ids)}
    splits = load_splits(SPLITS)
    folds = {o: fold_data(select_split(splits, SPLIT_SET, o), index, v, ca, log10_c) for o in [1, 2, 3, 4]}
    with run_folder("beta_scale_check", "主成分を RMS でそろえたときにリッジが選ぶ β の範囲（split_set 1 の外側学習の内側 3 fold）") as folder:
        rows, curves = [], []
        for seed in SEEDS:
            for alpha in ALPHAS:
                for scale in INPUT_SCALES:
                    x = reservoir_states(N, seed, alpha, scale)
                    if not np.isfinite(x).all():
                        raise ValueError(f"状態に非有限値: seed={seed} α={alpha} input_scale={scale}")
                    for r in RANKS:
                        for kind, f in features(x, r).items():
                            for o, d in folds.items():
                                for target in ["V", "Ca"]:
                                    j = inner_curve(f, d[target], d["c"], d["inner"])
                                    best = np.flatnonzero(np.isclose(j, j.min(), rtol=1e-9, atol=1e-12)).max()
                                    key = dict(target=target, features=kind, r=r, seed=seed, alpha=alpha, input_scale=scale, outer_fold=o)
                                    rows.append(key | dict(beta=BETAS[best], log10_beta=np.log10(BETAS[best]), j_min=j[best]))
                                    curves.append(key | dict(zip([f"j_{b:.3g}" for b in BETAS], j)))
        sel, curves = pd.DataFrame(rows), pd.DataFrame(curves)
        sel.to_csv(os.path.join(folder, "selected_beta.csv"), index=False)
        curves.to_csv(os.path.join(folder, "inner_curves.csv"), index=False)

        quant = sel.groupby(["features", "target", "r"]).log10_beta.quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).unstack().reset_index()
        quant.columns = [c if isinstance(c, str) else f"q{int(c * 100)}" for c in quant.columns]
        by_point = sel.pivot_table(index=["features", "target", "alpha"], columns="input_scale", values="log10_beta", aggfunc="median").reset_index()
        by_point.columns = [f"input_scale={c}" if isinstance(c, float) else c for c in by_point.columns]

        rms = sel[sel.features == "rms"]
        candidate = BETAS[int(np.argmin(np.abs(np.log10(BETAS) - rms.log10_beta.median())))]
        col = f"j_{candidate:.3g}"
        rc = curves[curves.features == "rms"].copy()
        rc["within_band"] = rc[col] <= rc[[f"j_{b:.3g}" for b in BETAS]].min(axis=1) * (1 + BAND)
        rc["excess"] = rc[col] / rc[[f"j_{b:.3g}" for b in BETAS]].min(axis=1) - 1
        band = rc.groupby(["target", "r"]).agg(within_band=("within_band", "mean"), excess_median=("excess", "median"),
                                               excess_max=("excess", "max")).reset_index()
        band.to_csv(os.path.join(folder, "candidate_band.csv"), index=False)
        quant.to_csv(os.path.join(folder, "beta_quantiles.csv"), index=False)

        with open(os.path.join(folder, "REPORT.md"), "w") as fh:
            fh.write("\n".join([
                "# 主成分を RMS でそろえたときに、リッジが選ぶ β の範囲",
                "",
                f"- N = {N}、seed {SEEDS}、α {ALPHAS} × input_scale {INPUT_SCALES}、r {RANKS}。split_set {SPLIT_SET} の 4 fold の外側学習だけ（内側 3 fold で選択）。",
                "- raw：主成分そのまま（054427 と同じ）。rms：各成分を刺激だけの RMS で割った。損失は A.7 の 4 濃度の J（1/d²）+ β‖w‖²。Ca は褪色を除いた目標。",
                f"- β の格子：{BETAS[0]:.0e}〜{BETAS[-1]:.0e}（半桁刻み、{len(BETAS)} 点）。同値は大きい β。",
                "",
                "## 選ばれた log10 β の分位（セル = seed × 点 × fold、36 セル）",
                "",
                markdown_table(quant, 2),
                "",
                "## 点ごとの log10 β の中央値（r・seed・fold をまとめて）",
                "",
                markdown_table(by_point, 2),
                "",
                f"## 事前の規則による候補：β = {candidate:.3g}（rms の全セルの log10 β の中央値 {rms.log10_beta.median():.2f} を格子に丸めた）",
                "",
                f"- within_band：その β での内側の J が、セルの最小から {BAND:.0%} 以内のセルの割合。excess：その β での J ÷ 最小 − 1。",
                "",
                markdown_table(band, 3),
                "",
                "## 限界",
                "",
                "- 結合モデルの w は駆動 I を通して V・Ca に効くので、V・Ca を直接読むリッジとは罰則の効き方が違う。目安にとどまる。",
                "- 選択は split_set 1 の外側学習 48 だけ。第 1 段の探索に使う組と同じで、外側評価は見ていない。",
                "",
            ]))
        print(folder)


if __name__ == "__main__":
    main()
