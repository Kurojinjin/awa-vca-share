"""Sobol の点の集合（v_pool_peak）から選んだ点の、山をそろえた目標（A_end）での LOCO 予測波形の図（段階 A の図 1〜3 と同じ形。可視化だけ）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_pool_peak_waveforms.py

選ぶ点（構造ごと、A_end、各点の β*）：
  best_jn     集合の中で A_end の J_N が最小の点
  max_peak6   集合の中で、10⁻⁶ を外したときの予測の山が最大の点（問い 1 の「集合の最大（主）」の点）
予測は保存していないので作り直し、seed 平均の濃度ごとの N0 を points_table.csv と照合する（相対差 1e-10）。
描き方は v_aligned_target_waveforms と同じ（そろえた観測の平均と SD、そろえない観測の平均を参考に、評価窓 0〜17.45 s）。
"""
import json
import os

import numpy as np
import pandas as pd

import v_aligned_target as at
import v_aligned_target_waveforms as awt
import v_pool_peak as pp
from awa_vca.check_folder import run_folder
from awa_vca.plot import _pyplot

SOURCE = "results/2026-11-18/v_pool_peak_collect/051139"
POOL = "results/2026-11-18/v_pool_peak/033605"
CONC = pp.CONC
STRUCTURES = awt.STRUCTURES
SELECTIONS = dict(best_jn="J_N 最小の点", max_peak6="$10^{-6}$ の予測の山が最大の点")
RTOL = 1e-10
CAPTION = ("段階 A の current の Sobol の点（各構造 1,024 点、反復 1）から、山をそろえた目標（各記録の V の山を濃度ごとの中央値へ平行移動）で選んだ点の LOCO 予測。"
           "{selection}。β はその点で J_N が最小の値。点の選択に外した濃度の観測を使っているので、独立な性能評価ではない。"
           "黒線はそろえた観測の平均、灰色帯は記録間 SD、茶色の一点鎖線はそろえない観測の平均（参考）。色付きの帯は 10 seed 平均の予測 ± 行列 seed 間の SD（ddof = 1）。"
           "時間はフレーム 200 を 0 s とし、名目の刺激区間は 0〜10 s（薄い背景）、評価窓は 0〜17.45 s（上部のバー）。"
           "パネルの NRMSE は評価窓での RMSE（刺激中と刺激後を等しい重み）を、そろえた観測の応答の RMS で割った値（下限 0.103）の 10 seed 平均。")


def chosen_points(table: pd.DataFrame) -> dict:
    """{(選び方, 構造): 行}。"""
    a = table[(table.target == "A_end") & (table.source == "sobol")]
    out = {}
    for s in STRUCTURES:
        part = a[a.structure == s]
        out[("best_jn", s)] = part.loc[part.j_n.idxmin()]
        out[("max_peak6", s)] = part.loc[part["held-6_peak"].idxmax()]
    return out


def main():
    table = pd.read_csv(os.path.join(SOURCE, "points_table.csv"))
    points = json.load(open(os.path.join(POOL, "points.json")))["points"]
    data = pp.prepare()
    voltage, log10_c = pp.vs.load_train()
    records = {c: pp.vm.baseline_correct(voltage)[log10_c == c] for c in CONC}
    aligned = {c: at.shifted(records[c], at.median_shifts(records[c])) for c in CONC}
    counts = data["counts"]
    sums = {c: aligned[c].sum(0)[None] for c in CONC}
    targets = {c: sums[c][0] / counts[c] for c in CONC}
    obs = {c: (aligned[c].mean(0), aligned[c].std(0, ddof=1), counts[c], records[c].mean(0)) for c in CONC}
    t_end = data["t_end"]
    preds, n0s, ledger = {}, {}, []
    for key, row in chosen_points(table).items():
        point = points[int(row.id)]
        if point["structure"] != row.structure:
            raise ValueError(f"点の番号と構造が合わない: {row.id}")
        beta = data["betas"][int(row.beta_index)]
        cand = dict(structure=point["structure"], params=point["params"])
        pred = awt.predictions(cand, beta, data["seeds"], sums, counts, slice(200, t_end + 1))
        n0 = np.empty(pred.shape[:2])
        for f, c in enumerate(CONC):
            n0[:, f] = at.fold_scores(pred[:, f].T[None], np.repeat(targets[c][None], len(data["seeds"]), 0), t_end, data["a_floor"])["nrmse"][0]
        saved = np.array([row[f"held{c:+.0f}_nrmse"] for c in CONC])
        rel = np.abs(n0.mean(0) - saved) / saved
        if rel.max() > RTOL:
            raise ValueError(f"points_table の N0 を再現しない: {key} {rel.max()}")
        preds[key], n0s[key] = pred, n0
        ledger.append(dict(selection=key[0], structure=key[1], id=int(row.id), trial=int(row.trial), params=point["params"], beta=beta,
                           j_n=float(row.j_n), peak6=float(row["held-6_peak"]), max_rel_diff=float(rel.max())))
        print(f"照合 OK：{key}", flush=True)
    lim, rlim = awt.ylims(preds, obs)
    shared = (min(v[0] for v in lim.values()), max(v[1] for v in lim.values()))
    shared_r = (min(v[0] for v in rlim.values()), max(v[1] for v in rlim.values()))
    with run_folder("v_pool_peak_waveforms", "Sobol の点の集合から山をそろえた目標で選んだ点（J_N 最小・10⁻⁶ の山が最大）の LOCO 予測波形の図") as folder:
        plt = _pyplot()
        for suffix, wl, rl in [("", lim, rlim), ("_shared_y", {c: shared for c in CONC}, {c: shared_r for c in CONC})]:
            for series, label in SELECTIONS.items():
                caption = CAPTION.format(selection=f"この図は各構造の{label}")
                awt.figure1(plt, folder, series, preds, n0s, obs, wl, t_end, suffix, caption)
                awt.figure2(plt, folder, series, preds, obs, wl, t_end, suffix, caption)
                for s in STRUCTURES:
                    awt.figure3(plt, folder, series, s, preds[(series, s)], n0s[(series, s)], obs, wl, rl, t_end, suffix, caption)
        pd.DataFrame(ledger).to_csv(os.path.join(folder, "chosen_points.csv"), index=False)
        rows = [pd.DataFrame(dict(selection=k[0], structure=k[1], concentration=c, seed=seed, frame=np.arange(600), prediction=p[s, f]))
                for k, p in preds.items() for f, c in enumerate(CONC) for s, seed in enumerate(data["seeds"])]
        pd.concat(rows).to_csv(os.path.join(folder, "predictions.csv"), index=False)
        with open(os.path.join(folder, "README.md"), "w") as fh:
            fh.write("# Sobol の点の集合から選んだ点の、山をそろえた目標での LOCO 予測波形\n\n"
                     f"- スクリプト：`v_pool_peak_waveforms.py`。元の解析：`{SOURCE}`（REPORT.md）。\n"
                     "- 選んだ点（構造ごと、A_end、各点の β*）：`best_jn` は J_N が最小の点、`max_peak6` は 10⁻⁶ の予測の山が最大の点。一覧は `chosen_points.csv`。\n"
                     f"- 予測を作り直し、seed 平均の濃度ごとの N0 を `points_table.csv` と照合した（相対差 {RTOL} 以内、10 点すべて一致）。\n"
                     "- 図 1：列＝構造、行＝外した濃度。図 2：濃度別の構造間比較。図 3：点ごとの予測と残差。`_shared_y` は縦軸を全濃度で共通にした版。\n"
                     "- 段階 A の代表候補での同じ図は `results/2026-11-18/v_aligned_target_waveforms/010648/`。\n")
        print(folder)


if __name__ == "__main__":
    main()
