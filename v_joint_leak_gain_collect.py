"""v_joint_leak_gain の塊を集約し、判定・表・図・要約を作る（計画：docs/v_joint_leak_gain_plan.md 第 3 版）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_joint_leak_gain_collect.py results/YYYY-MM-DD/v_joint_leak_gain/HHMMSS

判定（seed ごと。β の格子の番号 b）:
    作れる（元の基盤）：in-sample の 10⁻⁶ の山が参照帯に入り、他の各濃度の in-sample の N0 ≤ 1.2 × 同じ構造の current 代表候補・同じ seed・元の β* の値。
    作れる（その点）：分母を、その点・同じ seed・共通の β*_h の値にしたもの（補助）。
    許容：10⁻⁶ を外した山が参照帯に入り、fold の N0 < 予測 0、数値異常なし。両方 = 作れる（元の基盤）かつ許容。
    J の基準：seed の J（4 fold の平均）≤ 1.2 × 代表候補の同じ seed の J（元の β*）。暫定。
β*_h：各点で、10 seed × 4 fold の平均 J を最小にする共通の β（同値は大きい β）。seed ごとに選び直さない。
配列：各点 (seeds 10, B 35)、濃度の軸は CONC の順。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import v_stage_a_waveforms as vsa
from awa_vca.check_folder import run_folder
from awa_vca.plot import _pyplot

SOURCE_051654 = "results/2026-11-19/v_beta_tradeoff/051654"
SEARCH = vsa.SEARCH
CONC = [-9.0, -8.0, -6.0, -5.0]
I6 = CONC.index(-6.0)
OTHERS = [k for k in range(4) if k != I6]
SACRIFICE = 1.2
J_FACTOR = 1.2
MAJORITY = 6                 # 10 seed の過半
EDGE = 0.05                  # Sobol の z が 0 か 1 からこの距離以内なら範囲の端


# ---------------------------------------------------------------- 読み込み
def load_run(folder: str) -> tuple:
    """config の点（id の順）と、塊を束ねた配列 {名前: (P, S, B[, 4])}（同じ順。以下、点は並びの位置で引く）。"""
    config = json.load(open(os.path.join(folder, "config.json")))
    points = sorted(config["points"], key=lambda p: p["id"])
    files = sorted(f for f in os.listdir(os.path.join(folder, "chunks")) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    parts = [np.load(os.path.join(folder, "chunks", f)) for f in files]
    ids = np.concatenate([p["ids"] for p in parts])
    if sorted(ids.tolist()) != [p["id"] for p in points]:
        raise ValueError("塊の点の id が欠けているか重複している")
    order = np.argsort(ids)
    arrays = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0].files if k != "ids"}
    return config, points, arrays


def sobol_z(points: list) -> list:
    """各点の Sobol の z（代表候補は None）。段階 A の記録から読む。"""
    cache = {}
    out = []
    for p in points:
        if p["source"] != "sobol":
            out.append(None)
            continue
        key = (p["series"], p["structure"])
        if key not in cache:
            path = os.path.join(SEARCH, "streams", f"{p['series']}_{p['structure']}_rep1_sobol", "evaluations.jsonl")
            cache[key] = {json.loads(line)["trial"]: json.loads(line)["z"] for line in open(path)}
        out.append(cache[key][p["trial"]])
    return out


# ---------------------------------------------------------------- 判定
def judge(points: list, a: dict, band: tuple, zero_n0: float, star_orig: dict) -> dict:
    """配列の判定。各 (P, S, B)。"""
    low, high = band
    j_seed = a["held_n0"].mean(axis=-1)                                    # (P, S, B)
    j_mean = j_seed.mean(axis=1)                                           # (P, B)
    nb = j_mean.shape[1]
    beta_h = np.array([int(np.flatnonzero(row == row.min()).max()) for row in j_mean])
    rep_id = {p["structure"]: i for i, p in enumerate(points) if p["source"] == "representative"}
    structures = [p["structure"] for p in points]
    base_ins = np.stack([a["ins_n0"][rep_id[s], :, star_orig[s], :] for s in structures])        # (P, S, 4)
    base_j = np.stack([j_seed[rep_id[s], :, star_orig[s]] for s in structures])                  # (P, S)
    own_ins = a["ins_n0"][np.arange(len(points)), :, beta_h, :]                                   # (P, S, 4)
    ratio_base = (a["ins_n0"][..., OTHERS] / base_ins[:, :, None, OTHERS]).max(axis=-1)
    ratio_own = (a["ins_n0"][..., OTHERS] / own_ins[:, :, None, OTHERS]).max(axis=-1)
    ins_in = (a["ins_peak6"] >= low) & (a["ins_peak6"] <= high)
    held_in = (a["held_peak6"] >= low) & (a["held_peak6"] <= high)
    held_n0_ok = a["held_n0"][..., I6] < zero_n0
    held_ok = held_in & held_n0_ok & ~a["held_nonfinite6"]
    makes_base = ins_in & (ratio_base <= SACRIFICE)
    makes_own = ins_in & (ratio_own <= SACRIFICE)
    jump = np.zeros(held_in.shape[:2], dtype=bool)
    under, over = a["held_peak6"] < low, a["held_peak6"] > high
    for b in range(nb - 1):
        jump |= (under[..., b] & over[..., b + 1]) | (over[..., b] & under[..., b + 1])
    return dict(j_seed=j_seed, j_mean=j_mean, beta_h=beta_h, base_j=base_j, ratio_base=ratio_base, ratio_own=ratio_own,
                ins_in=ins_in, held_in=held_in, held_n0_ok=held_n0_ok, held_ok=held_ok, makes_base=makes_base, makes_own=makes_own,
                both_base=makes_base & held_ok, both_own=makes_own & held_ok, j_ok=j_seed <= J_FACTOR * base_j[:, :, None], jump=jump)


def points_table(points: list, z: list, a: dict, d: dict) -> pd.DataFrame:
    """点ごとの表。共通の β*_h での seed の数と、β の経路の上での成立。"""
    rows = []
    idx = np.arange(len(points))
    at_h = lambda x: x[idx, :, d["beta_h"]]                              # (P, S)
    for i, p in enumerate(points):
        b = d["beta_h"][i]
        both = d["both_base"][i]
        both_j = both & d["j_ok"][i]
        row = dict(pos=i, id=p["id"], series=p["series"], structure=p["structure"], source=p["source"], trial=p["trial"],
                   **{f"param_{k}": v for k, v in p["params"].items()}, j_stage_a=p["j_stage_a"],
                   edge=bool(z[i] is not None and min(min(v, 1 - v) for v in z[i]) <= EDGE),
                   beta_h=int(b), j_mean_h=float(d["j_mean"][i, b]), j_base_mean=float(d["base_j"][i].mean()),
                   j_mean_h_ratio=float(d["j_mean"][i, b] / d["base_j"][i].mean()),
                   ins_peak_h_mean=float(a["ins_peak6"][i, :, b].mean()), ins_peak_h_max=float(a["ins_peak6"][i, :, b].max()),
                   held_peak_h_mean=float(a["held_peak6"][i, :, b].mean()),
                   h_seeds_ins_in=int(at_h(d["ins_in"])[i].sum()), h_seeds_makes_base=int(at_h(d["makes_base"])[i].sum()),
                   h_seeds_makes_own=int(at_h(d["makes_own"])[i].sum()), h_seeds_held_ok=int(at_h(d["held_ok"])[i].sum()),
                   h_seeds_both_base=int(at_h(d["both_base"])[i].sum()), h_seeds_both_own=int(at_h(d["both_own"])[i].sum()),
                   h_seeds_both_base_j_ok=int((at_h(d["both_base"]) & at_h(d["j_ok"]))[i].sum()),
                   path_seeds_makes_base=int(d["makes_base"][i].any(axis=1).sum()), path_seeds_held_ok=int(d["held_ok"][i].any(axis=1).sum()),
                   path_seeds_both_base=int(both.any(axis=1).sum()), path_seeds_both_own=int(d["both_own"][i].any(axis=1).sum()),
                   path_seeds_both_base_j_ok=int(both_j.any(axis=1).sum()), path_points_both_base=int(both.sum()),
                   path_both_j_ratio_min=float((d["j_seed"][i] / d["base_j"][i][:, None])[both].min()) if both.any() else np.nan,
                   path_both_df_min=float(a["ins_df"][i][both].min()) if both.any() else np.nan,
                   path_both_df_max=float(a["ins_df"][i][both].max()) if both.any() else np.nan,
                   path_both_held_n0_min=float(a["held_n0"][i][..., I6][both].min()) if both.any() else np.nan,
                   path_both_beta_index=" ".join(str(v) for v in sorted(set(np.nonzero(both)[1].tolist()))),
                   seeds_jump=int(d["jump"][i].sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def group_summary(table: pd.DataFrame, d: dict, points: list) -> pd.DataFrame:
    """系列 × 構造ごとの点の数（代表候補は除く）と基礎率。"""
    rows = []
    for (series, structure), part in table[table.source == "sobol"].groupby(["series", "structure"]):
        ids = part.pos.values
        held_in, n0_ok = d["held_in"][ids], d["held_n0_ok"][ids]
        rows.append(dict(series=series, structure=structure, n_points=len(part), trials=len(part) * 10 * d["j_mean"].shape[1],
                         ins_peak_h_mean_max=float(part.ins_peak_h_mean.max()), ins_peak_h_max=float(part.ins_peak_h_max.max()),
                         points_h_ins_in_any=int((part.h_seeds_ins_in > 0).sum()), points_h_ins_in_majority=int((part.h_seeds_ins_in >= MAJORITY).sum()),
                         points_h_both_base_any=int((part.h_seeds_both_base > 0).sum()), points_h_both_own_any=int((part.h_seeds_both_own > 0).sum()),
                         points_h_both_base_j_ok_any=int((part.h_seeds_both_base_j_ok > 0).sum()),
                         points_path_both_base_1seed=int((part.path_seeds_both_base == 1).sum()),
                         points_path_both_base_2plus=int((part.path_seeds_both_base >= 2).sum()),
                         points_path_both_own_any=int((part.path_seeds_both_own > 0).sum()),
                         points_path_both_base_j_ok_any=int((part.path_seeds_both_base_j_ok > 0).sum()),
                         points_j_mean_h_within=int((part.j_mean_h_ratio <= J_FACTOR).sum()),
                         base_rate_n0_ok_given_held_in=float(n0_ok[held_in].mean()) if held_in.any() else np.nan,
                         base_rate_n0_ok_given_not_in=float(n0_ok[~held_in].mean()),
                         held_in_trials=int(held_in.sum()),
                         both_edge_share=float(part[part.path_seeds_both_base > 0].edge.mean()) if (part.path_seeds_both_base > 0).any() else np.nan,
                         edge_share_all=float(part.edge.mean()), points_seeds_jump=int((part.seeds_jump > 0).sum())))
    return pd.DataFrame(rows)


def passing_rows(points: list, a: dict, d: dict) -> pd.DataFrame:
    """両方（元の基盤）を満たす (点, seed, β) のすべて。"""
    rows = []
    for i, s, b in zip(*np.nonzero(d["both_base"])):
        p = points[i]
        rows.append(dict(id=p["id"], series=p["series"], structure=p["structure"], trial=p["trial"], seed_index=int(s), beta_index=int(b),
                         beta_h=int(d["beta_h"][i]), ins_peak=float(a["ins_peak6"][i, s, b]), held_peak=float(a["held_peak6"][i, s, b]),
                         held_n0=float(a["held_n0"][i, s, b, I6]), ins_df=float(a["ins_df"][i, s, b]), worst_ratio_base=float(d["ratio_base"][i, s, b]),
                         j_seed=float(d["j_seed"][i, s, b]), j_base=float(d["base_j"][i, s]), j_ratio=float(d["j_seed"][i, s, b] / d["base_j"][i, s]),
                         j_ok=bool(d["j_ok"][i, s, b]), both_own=bool(d["both_own"][i, s, b])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def figure_scatter(plt, folder: str, table: pd.DataFrame, band: tuple) -> None:
    """系列 × 構造：共通の β*_h での J_mean / J(元の基盤) と、in-sample の 10⁻⁶ の山（seed 平均）。代表候補を印で。"""
    series_list = ["current", "wide"]
    structures = sorted(table.structure.unique())
    fig, axes = plt.subplots(len(series_list), len(structures), figsize=(4 * len(structures), 7), squeeze=False, sharey=True)
    for r, series in enumerate(series_list):
        for c, structure in enumerate(structures):
            ax = axes[r, c]
            part = table[(table.series == series) & (table.structure == structure) & (table.source == "sobol")]
            ax.scatter(part.j_mean_h_ratio.clip(upper=5), part.ins_peak_h_mean, s=4, alpha=0.4, c="tab:blue")
            rep = table[(table.structure == structure) & (table.source == "representative")]
            ax.scatter(rep.j_mean_h_ratio, rep.ins_peak_h_mean, s=40, c="k", marker="*")
            ax.axhspan(*band, color="0.85", zorder=0)
            ax.axvline(J_FACTOR, color="0.5", ls="--", lw=0.8)
            ax.set_title(f"{series} {structure}", fontsize=9)
            ax.set_xlabel("J(β*_h) / J(元の基盤)（5 で切る）")
        axes[r, 0].set_ylabel("β*_h での in-sample の 1e-6 の山")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "scatter_j_peak.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def main():
    run = sys.argv[1]
    config, points, a = load_run(run)
    ref = pd.read_csv(os.path.join(SOURCE_051654, "references.csv")).set_index("log10_c")
    band = (float(ref.loc[-6.0, "band_low"]), float(ref.loc[-6.0, "band_high"]))
    zero_n0 = float(ref.loc[-6.0, "zero_n0_R_end"])
    star = pd.read_csv(os.path.join(SOURCE_051654, "beta_star.csv"))
    star_orig = star[star.series == "current"].set_index("structure").beta_star_index.astype(int).to_dict()
    d = judge(points, a, band, zero_n0, star_orig)
    rep_rows = [i for i, p in enumerate(points) if p["source"] == "representative"]
    for i in rep_rows:
        if d["beta_h"][i] != star_orig[points[i]["structure"]]:
            raise ValueError(f"代表候補の β*_h が 051654 と違う: {points[i]['structure']}")
    z = sobol_z(points)
    table = points_table(points, z, a, d)
    summary = group_summary(table, d, points)
    passing = passing_rows(points, a, d)
    with run_folder("v_joint_leak_gain_collect", f"v_joint_leak_gain（{run}）の集約：in-sample と seed ごとの 10⁻⁶ のピーク診断") as folder:
        table.to_csv(os.path.join(folder, "points_table.csv"), index=False)
        summary.to_csv(os.path.join(folder, "group_summary.csv"), index=False)
        passing.to_csv(os.path.join(folder, "passing_points.csv"), index=False)
        figure_scatter(_pyplot(), folder, table, band)
        json.dump(dict(run=run, plan="docs/v_joint_leak_gain_plan.md 第 3 版", band=band, zero_n0=zero_n0, star_orig=star_orig,
                       sacrifice=SACRIFICE, j_factor=J_FACTOR, majority=MAJORITY, edge=EDGE,
                       n_nonfinite=int(a["held_nonfinite6"].sum())), open(os.path.join(folder, "config.json"), "w"), indent=1)
        pd.set_option("display.width", 250)
        print(summary.to_string())
        print(table[table.source == "representative"][["structure", "beta_h", "ins_peak_h_mean", "h_seeds_ins_in", "path_seeds_both_base", "j_mean_h_ratio"]].to_string())
        print(folder)


if __name__ == "__main__":
    main()
