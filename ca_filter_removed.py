"""観測フィルタ K（τ_K = 0.4 s）を外した Ca の波形（記述。当てはめ・判定・探索はしない。利用者の依頼 2026-12-08）。

結合モデル main（r = 3）の保存した係数（jobs.csv の coefficients）で順伝播をやり直し、次の 2 つを並べる：
    フィルタあり：Ĉa = b_C z̃（保存した予測。順伝播が保存値と 1e-10 以内で一致しなければ止める）
    フィルタなし：Ĉa = b_C z（同じ係数・同じ z。τ_K の平滑化だけを外す。当てはめ直さない）
範囲：判定の split_set 2〜5 の 16 fold × 5 seed。パネルは Fig1D（231132）と Fig5AB 案 B（153303）。
観測：folds.npz の eval_mean_ca（外側評価の濃度平均、褪色を除いた形）。
数値：t50（prediction_timing.read_t50、平滑化なし）の予測 − 観測（セル = fold × seed）の中央値、J_Ca（coupled_search.j_score、4 濃度）の中央値。
図：濃度ごとに、観測・フィルタあり・フィルタなしの seed 平均の、時刻ごとの fold 中央値。
配列：予測 (F, S, 5, 600)、観測 (F, 5, 600)。単位 %ΔF/F0、時刻 s。
使い方（リポジトリの直下で）：python ca_filter_removed.py
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import coupled_search as cs
from awa_vca import coupled_update as cu
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from beta_scale_check import ALL_C
from prediction_timing import read_t50

PANELS = {"Fig1D": "results/2026-12-03/coupled_evaluation/231132", "Fig5AB_case_b": "results/2026-12-04/fig5_coupled_evaluation/153303"}
SPLIT_SETS = (2, 3, 4, 5)
TOLERANCE = 1e-10
FS = 20.0


def panel_arrays(folder: str) -> dict:
    """保存した main_r3 → 観測 (F, 5, 600)、フィルタあり・なし (F, S, 5, 600)、fold の鍵、seed、d_ca (F, 4)。"""
    saved = json.load(open(f"{folder}/config.json"))
    config = saved["config"]
    cs.init_worker(dict(config=config))
    jobs = pd.read_csv(f"{folder}/jobs.csv")
    with np.load(f"{folder}/predictions.npz") as p:
        ca_saved = p["ca_hat"]
    with np.load(f"{folder}/folds.npz") as f:
        fold_index = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(f["split_set"], f["outer_fold"]))}
        eval_ca, d_ca = f["eval_mean_ca"], f["d_ca"]
    pick = jobs[(jobs.group == "main_r3") & jobs.split_set.isin(SPLIT_SETS)]
    keys = sorted({(int(r.split_set), int(r.outer_fold)) for r in pick.itertuples()})
    seeds = sorted(pick.seed.unique())
    filtered, unfiltered = np.full((len(keys), len(seeds), 5, 600), np.nan), np.full((len(keys), len(seeds), 5, 600), np.nan)
    xi_cache = {}
    for row in pick.itertuples():
        point = json.loads(row.point)
        cache_key = (row.seed, row.point)
        if cache_key not in xi_cache:
            xi_cache[cache_key] = cs.rms_components(cs.single_states(row.seed, point), point["r"])
        x = np.array(list(json.loads(row.coefficients).values()))
        out = cu.simulate(xi_cache[cache_key], x, row.e, config["tau_k"])
        diff = float(np.abs(out["ca"] - ca_saved[row.Index]).max())
        if not diff <= TOLERANCE:
            raise ValueError(f"保存した Ca を再現できない（job {row.job}、最大差 {diff:.3g}）")
        f, s = keys.index((row.split_set, row.outer_fold)), seeds.index(row.seed)
        filtered[f, s], unfiltered[f, s] = out["ca"], x[cu.N_DYNAMIC - 1] * out["z"]
    if np.isnan(filtered).any():
        raise ValueError("fold × seed の欠けがある")
    index = [fold_index[k] for k in keys]
    return dict(obs=eval_ca[index], d=d_ca[index], filtered=filtered, unfiltered=unfiltered, keys=keys, seeds=seeds)


def summary_rows(panel: str, a: dict) -> list:
    """濃度ごとの t50 の遅れ（予測 − 観測）の中央値と、J_Ca の中央値。"""
    rows = []
    for c, log10_c in enumerate(ALL_C):
        lags = {"filtered": [], "unfiltered": []}
        for f in range(len(a["keys"])):
            obs = read_t50(a["obs"][f, c], "none")["t50"]
            for s in range(len(a["seeds"])):
                for name in lags:
                    lags[name].append(read_t50(a[name][f, s, c], "none")["t50"] - obs)
        rows.append(dict(panel=panel, c=log10_c,
                         lag_ca_filtered=float(np.nanmedian(lags["filtered"])), lag_ca_unfiltered=float(np.nanmedian(lags["unfiltered"])),
                         n_cells=len(lags["filtered"]), n_defined_filtered=int(np.isfinite(lags["filtered"]).sum()),
                         n_defined_unfiltered=int(np.isfinite(lags["unfiltered"]).sum())))
    for name in ("filtered", "unfiltered"):
        j = [cs.j_score(a[name][f, s][cs.FOUR_INDEX], a["obs"][f][cs.FOUR_INDEX], a["d"][f]) for f in range(len(a["keys"])) for s in range(len(a["seeds"]))]
        rows.append(dict(panel=panel, c="J_Ca（4 濃度）", **{f"lag_ca_{name}": float(np.median(j))}))
    return rows


def draw(arrays: dict, path: str) -> None:
    t = np.arange(600) / FS
    fig, axes = plt.subplots(len(arrays), 5, figsize=(17, 3.2 * len(arrays)), squeeze=False)
    for i, (panel, a) in enumerate(arrays.items()):
        lines = {"観測（外側評価の平均）": (np.median(a["obs"], axis=0), "black"),
                 "フィルタあり（τ_K 0.4 s、保存予測）": (np.median(a["filtered"].mean(axis=1), axis=0), "tab:blue"),
                 "フィルタなし（b_C·z、同じ係数）": (np.median(a["unfiltered"].mean(axis=1), axis=0), "tab:orange")}
        for c, log10_c in enumerate(ALL_C):
            ax = axes[i, c]
            ax.axvspan(10, 20, color="0.93")
            for label, (y, color) in lines.items():
                ax.plot(t, y[c], color=color, lw=1.3, label=label)
            ax.set_xlim(8, 30)
            ax.set_title(f"{panel}  10^{log10_c}", fontsize=9)
            ax.set_xlabel("時刻 (s)")
        axes[i, 0].set_ylabel("Ca (%ΔF/F0)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("main（r = 3）の Ca：観測フィルタを外した波形（判定の 16 fold、seed 平均の時刻ごとの fold 中央値。灰色は刺激）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    with run_folder("ca_filter_removed", "main の Ca から観測フィルタ τ_K 0.4 s を外した波形（保存係数、当てはめなし、記述）") as out:
        arrays = {panel: panel_arrays(folder) for panel, folder in PANELS.items()}
        table = pd.DataFrame([row for panel, a in arrays.items() for row in summary_rows(panel, a)])
        table.to_csv(os.path.join(out, "summary.csv"), index=False)
        draw(arrays, os.path.join(out, "waveforms_ca.png"))
        np.savez_compressed(os.path.join(out, "waveforms.npz"),
                            **{f"{p}_{k}": a[k] for p, a in arrays.items() for k in ("obs", "filtered", "unfiltered")})
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(__doc__ + "\n## 結果\n\n![](waveforms_ca.png)\n\n"
                    "lag は t50 の予測 − 観測（s、セルの中央値）。最後の行は J_Ca の中央値（この行の数値は J）。\n\n"
                    + markdown_table(table) + "\n\n保存した係数はフィルタありで当てはめたもの。フィルタなしの波形は、当てはめ直したモデルの予測ではない。\n")
        print(table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
