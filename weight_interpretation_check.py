"""Ca の学習の重みの比較（本実行）の解釈の点検に使う集計。新しい推定はしない。保存した CSV だけを読む。

使い方：python weight_interpretation_check.py results/2026-11-10/162034_ca_weight_compare
同じフォルダに check_*.csv を新しく書く（既にあれば止める）。
腕：individual = 個体等重み（030740 の保存解）、concentration = 濃度等重み（この実行）。主の単位は fold。15 設定は独立でない。
"""
import os
import sys

import numpy as np
import pandas as pd

PREVIOUS = "results/2026-11-10/030740_ca_pathway_compare"
KEY = ["candidate", "model", "search", "fresh_seed", "held_out"]
LOCAL_FIT = dict(candidate="gated", model="T100", search=3, fresh_seed=20261114, held_out=-8.0)   # L_q(新) > L_q(旧) が 2.4 % の推定


def read(base: str, name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(base, name), float_precision="round_trip")


def write(folder: str, name: str, table: pd.DataFrame) -> None:
    path = os.path.join(folder, f"check_{name}.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    table.to_csv(path, index=False)


def weight_totals(weights: pd.DataFrame) -> pd.DataFrame:
    """各 fold（外側・内側）で Σ q_c n_c と個体数の合計 N を並べる。総重みを保つなら差は 0。"""
    g = weights.groupby(["held_out", "kind", "inner_held"], dropna=False)
    table = g.agg(n_total=("n", "sum"), weight_sum=("weight_sum", "sum"), n_concentrations=("n", "size")).reset_index()
    return table.assign(rel_diff=(table.weight_sum - table.n_total).abs() / table.n_total)


def solution_type(at_bound: pd.Series) -> pd.Series:
    """採用解の種類：σ が下限なら sigma_lower、そうでなければ interior（G0 の上限は区別しない）。"""
    return np.where(at_bound.fillna("").str.contains("sigma"), "sigma_lower", "interior")


def transitions(old_fits: pd.DataFrame, new_fits: pd.DataFrame, diff: pd.DataFrame) -> pd.DataFrame:
    """gated・exp の推定ごとに、旧・新の採用解の種類と Δ を並べる。"""
    nonlinear = lambda f: f[f.candidate.isin(["gated", "exp"])][KEY + ["at_bound", "sigma", "theta"]]
    pair = nonlinear(old_fits).merge(nonlinear(new_fits), on=KEY, suffixes=("_old", "_new"), validate="one_to_one")
    pair = pair.assign(type_old=solution_type(pair.at_bound_old), type_new=solution_type(pair.at_bound_new))
    pair["transition"] = pair.type_old + "→" + pair.type_new
    return pair.merge(diff[KEY + ["ca_mse_old", "ca_mse_new", "delta"]], on=KEY, validate="one_to_one")


def transition_summary(pair: pd.DataFrame) -> pd.DataFrame:
    """候補 × モデル × held × 種類の変化 ごとの、件数、Δ の負・正の数、中央値・最小・最大。"""
    g = pair.groupby(["candidate", "model", "held_out", "transition"])
    return g.agg(n=("delta", "size"), n_negative=("delta", lambda d: int((d < 0).sum())), n_positive=("delta", lambda d: int((d > 0).sum())),
                 delta_median=("delta", "median"), delta_min=("delta", "min"), delta_max=("delta", "max")).reset_index()


def same_type_parameters(pair: pd.DataFrame) -> pd.DataFrame:
    """種類が変わらなかった T100 の推定で、σ・θ が新で大きくなった数（候補 × held）。"""
    same = pair[(pair.type_old == pair.type_new) & (pair.model == "T100")]
    g = same.groupby(["candidate", "held_out"])
    return g.apply(lambda s: pd.Series(dict(n=len(s), n_sigma_up=int((s.sigma_new > s.sigma_old).sum()),
                                            n_theta_up=int((s.theta_new > s.theta_old).sum()) if s.theta_old.notna().all() else np.nan,
                                            sigma_old_median=s.sigma_old.median(), sigma_new_median=s.sigma_new.median()))).reset_index()


def local_fit_dependence(diff: pd.DataFrame, pair: pd.DataFrame) -> pd.DataFrame:
    """2.4 % の推定の Δ と、その推定の Δ の符号を逆にしたときの、同じ候補・held の負・正の数（除外・置換はしない。依存の確認だけ）。"""
    t = diff[(diff.candidate == LOCAL_FIT["candidate"]) & (diff.model == "T100") & (diff.held_out == LOCAL_FIT["held_out"])]
    is_local = np.all([t[k] == v for k, v in LOCAL_FIT.items()], axis=0)
    flipped = np.where(is_local, -t.delta, t.delta)
    row = pair[np.all([pair[k] == v for k, v in LOCAL_FIT.items()], axis=0)].iloc[0]
    search3 = t[t.search == LOCAL_FIT["search"]]
    return pd.DataFrame([dict(**LOCAL_FIT, delta=float(t.delta[is_local].iloc[0]), transition=row.transition,
                              n_negative=int((t.delta < 0).sum()), n_positive=int((t.delta > 0).sum()),
                              n_negative_if_flipped=int((flipped < 0).sum()), n_positive_if_flipped=int((flipped > 0).sum()),
                              search3_mean_delta=float(search3.delta.mean()),
                              search3_mean_delta_others=float(search3.delta[~is_local[t.search.values == LOCAL_FIT["search"]]].mean()))])


def fold_units(diff: pd.DataFrame) -> pd.DataFrame:
    """主の単位（fold）での記述：候補 × held × モデルの Δ の平均（T100 は 15 設定の平均、B1 は 1 推定）。"""
    return diff.groupby(["candidate", "model", "held_out"]).delta.agg(["size", "mean", "median"]).reset_index()


def loss_shares(split: pd.DataFrame) -> pd.DataFrame:
    """候補 × held × train 濃度の、train の二乗誤差の割合の中央値（T100）。

    within（係数によらない）は、個体等重みでは W_c、濃度等重みでは q_c W_c なので、両方の腕で正確に出せる。
    between と合計は、濃度等重みの採用解だけ（保存は濃度等重みの腕だけ）。
    q は個体数だけを補正する。濃度ごとの振幅・ばらつきの違いによる寄与の差は残る（振幅正規化はしていない）。
    """
    t = split[split.model == "T100"].copy()
    fold = ["candidate", "search", "fresh_seed", "held_out"]
    t["within_individual"] = t.within / t.q
    for col in ("sse", "between", "within", "within_individual"):
        t[f"{col}_share"] = t[col] / t.groupby(fold)[col].transform("sum")
    g = t.groupby(["candidate", "held_out", "train_concentration"])
    return g.agg(n=("sse", "size"), q=("q", "first"), n_individuals=("n", "first"),
                 individual_share=("n", lambda n: np.nan), within_share_individual=("within_individual_share", "median"),
                 within_share_concentration=("within_share", "median"), between_share_concentration=("between_share", "median"),
                 sse_share_concentration=("sse_share", "median")).reset_index().drop(columns="individual_share")


def main():
    folder = sys.argv[1]
    diff = read(folder, "weight_differences.csv")
    diff = diff[diff.fold_kind != "全 fold"].astype(dict(held_out=float))          # 4 fold 平均の行を除き、推定ごとの行だけにする
    pair = transitions(read(PREVIOUS, "fits.csv"), read(folder, "fits.csv"), diff)
    write(folder, "weight_totals", weight_totals(read(folder, "weights.csv")))
    write(folder, "solution_transitions", pair)
    write(folder, "transition_summary", transition_summary(pair))
    write(folder, "same_type_parameters", same_type_parameters(pair))
    write(folder, "local_fit_dependence", local_fit_dependence(diff, pair))
    write(folder, "fold_units", fold_units(diff))
    write(folder, "loss_shares", loss_shares(read(folder, "train_loss_split.csv")))


if __name__ == "__main__":
    main()
