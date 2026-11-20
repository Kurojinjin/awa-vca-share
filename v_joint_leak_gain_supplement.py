"""v_joint_leak_gain の集約（104105）への補足の集計。追加の学習はしない（2026-11-20、利用者の指示）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_joint_leak_gain_supplement.py results/2026-11-19/v_joint_leak_gain/100358

出すもの:
    j_ok_points.csv：両方と J の基準を満たした (点, seed, β) について、
        その seed の J の比、同じ β での 10 seed 平均の J の比、β*_h での 10 seed 平均の J の比、
        同じ β で両方を満たす seed の数。分母はどれも、同じ構造の current 代表候補の元の β* での J（比は seed ごと、平均は 10 seed の平均どうし）。
    beta_gap.csv：両方を満たす (点, seed, β) の、β*_h との格子の番号の差（系列 × 構造 × 点の種類ごとの最小・中央値・最大）。
    point_counts.csv：両方を満たす点の数の内訳（点の種類 × 系列）。
    same_beta_seeds.csv：Sobol の点ごとに、同じ β で両方を満たす seed の数の最大と、その β での J の比（critic の指摘 3）。
    base_rate_counts.csv：基礎率の分母と分子（critic の指摘 5）。
    rank_agreement.csv：段階 A の J と β*_h での今回の J の順位相関と、上位 10% の重なり（critic の指摘 2）。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import v_joint_leak_gain_collect as col
from awa_vca.check_folder import run_folder


def j_ok_rows(points: list, d: dict) -> pd.DataFrame:
    """両方と J の基準を満たす (点, seed, β) ごとに、同じ β と β*_h での 10 seed 平均の J の比を並べる。"""
    rows = []
    hit = d["both_base"] & d["j_ok"]
    for i, s, b in zip(*np.nonzero(hit)):
        p = points[i]
        base_mean = d["base_j"][i].mean()
        h = d["beta_h"][i]
        rows.append(dict(id=p["id"], series=p["series"], structure=p["structure"], trial=p["trial"], seed_index=int(s),
                         beta_index=int(b), beta_h=int(h),
                         j_ratio_seed=float(d["j_seed"][i, s, b] / d["base_j"][i, s]),
                         j_ratio_mean_same_beta=float(d["j_mean"][i, b] / base_mean),
                         j_ratio_mean_beta_h=float(d["j_mean"][i, h] / base_mean),
                         seeds_both_same_beta=int(d["both_base"][i, :, b].sum()),
                         seeds_held_ok_same_beta=int(d["held_ok"][i, :, b].sum()),
                         seeds_makes_same_beta=int(d["makes_base"][i, :, b].sum())))
    return pd.DataFrame(rows)


def beta_gap(points: list, d: dict) -> pd.DataFrame:
    """両方を満たす (点, seed, β) の β*_h − β（格子の番号）。"""
    i, s, b = np.nonzero(d["both_base"])
    frame = pd.DataFrame(dict(series=[points[k]["series"] for k in i], structure=[points[k]["structure"] for k in i],
                              source=[points[k]["source"] for k in i], gap=d["beta_h"][i] - b))
    return frame.groupby(["source", "series", "structure"]).gap.agg(["size", "min", "median", "max"]).reset_index()


def point_counts(points: list, d: dict) -> pd.DataFrame:
    """両方を満たす seed が 1 個以上ある点の数（点の種類 × 系列）。"""
    any_both = d["both_base"].any(axis=(1, 2))
    frame = pd.DataFrame(dict(source=[p["source"] for p in points], series=[p["series"] for p in points], both=any_both))
    return frame.groupby(["source", "series"]).both.agg(["size", "sum"]).rename(columns=dict(size="n_points", sum="points_both")).reset_index()


def same_beta_seeds(points: list, d: dict) -> pd.DataFrame:
    """Sobol の点ごとに、同じ β で両方を満たす seed の数の最大と、その β で J の基準も満たす seed の数。"""
    rows = []
    for i, p in enumerate(points):
        if p["source"] != "sobol" or not d["both_base"][i].any():
            continue
        per_beta = d["both_base"][i].sum(axis=0)                            # (B,)
        b = int(per_beta.argmax())
        both_b = d["both_base"][i, :, b]
        ratio = d["j_seed"][i, :, b] / d["base_j"][i]
        rows.append(dict(id=p["id"], series=p["series"], structure=p["structure"], trial=p["trial"], beta_index=b,
                         seeds_both=int(per_beta[b]), seeds_both_j_ok=int((both_b & d["j_ok"][i, :, b]).sum()),
                         j_ratio_min_both=float(ratio[both_b].min()), j_ratio_mean_same_beta=float(d["j_mean"][i, b] / d["base_j"][i].mean())))
    return pd.DataFrame(rows)


def base_rate_counts(points: list, d: dict) -> pd.DataFrame:
    """基礎率の分母と分子（系列 × 構造、Sobol の点）。"""
    rows = []
    for series in ["current", "wide"]:
        for structure in sorted({p["structure"] for p in points}):
            ids = [i for i, p in enumerate(points) if p["source"] == "sobol" and p["series"] == series and p["structure"] == structure]
            held_in, n0_ok = d["held_in"][ids], d["held_n0_ok"][ids]
            rows.append(dict(series=series, structure=structure, held_in_trials=int(held_in.sum()), held_in_n0_ok=int((held_in & n0_ok).sum()),
                             points_with_held_in=int(held_in.any(axis=(1, 2)).sum()),
                             not_in_trials=int((~held_in).sum()), not_in_n0_ok=int((~held_in & n0_ok).sum())))
    return pd.DataFrame(rows)


def rank_agreement(points: list, d: dict) -> pd.DataFrame:
    """段階 A の J（窓 200〜599）と、β*_h での今回の J の順位相関（Spearman、系列 × 構造）。上位 10% の重なりも。"""
    rows = []
    frame = pd.DataFrame(dict(series=[p["series"] for p in points], structure=[p["structure"] for p in points],
                              source=[p["source"] for p in points], j_stage_a=[p["j_stage_a"] for p in points],
                              j_h=d["j_mean"][np.arange(len(points)), d["beta_h"]]))
    for (series, structure), part in frame[frame.source == "sobol"].groupby(["series", "structure"]):
        top = int(np.ceil(0.1 * len(part)))
        top_a = set(part.j_stage_a.nsmallest(top).index)
        top_h = set(part.j_h.nsmallest(top).index)
        rows.append(dict(series=series, structure=structure, n=len(part), spearman=float(part.j_stage_a.rank().corr(part.j_h.rank())),
                         top10_overlap=len(top_a & top_h) / top))
    return pd.DataFrame(rows)


def main():
    run = sys.argv[1]
    config, points, a = col.load_run(run)
    ref = pd.read_csv(os.path.join(col.SOURCE_051654, "references.csv")).set_index("log10_c")
    band = (float(ref.loc[-6.0, "band_low"]), float(ref.loc[-6.0, "band_high"]))
    zero_n0 = float(ref.loc[-6.0, "zero_n0_R_end"])
    star = pd.read_csv(os.path.join(col.SOURCE_051654, "beta_star.csv"))
    star_orig = star[star.series == "current"].set_index("structure").beta_star_index.astype(int).to_dict()
    d = col.judge(points, a, band, zero_n0, star_orig)
    tables = dict(j_ok_points=j_ok_rows(points, d), beta_gap=beta_gap(points, d), point_counts=point_counts(points, d),
                  same_beta_seeds=same_beta_seeds(points, d), base_rate_counts=base_rate_counts(points, d),
                  rank_agreement=rank_agreement(points, d))
    with run_folder("v_joint_leak_gain_supplement", f"v_joint_leak_gain（{run}）の集約 104105 への補足の集計") as folder:
        for name, table in tables.items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
            print(name)
            print(table.to_string())
        json.dump(dict(run=run, collect="results/2026-11-19/v_joint_leak_gain_collect/104105", band=band, zero_n0=zero_n0,
                       star_orig=star_orig), open(os.path.join(folder, "config.json"), "w"), indent=1)
        print(folder)


if __name__ == "__main__":
    main()
