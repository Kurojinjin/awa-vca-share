"""Ca 段階 A：V 5 構造 × Ca 5 候補（25 の組み合わせ）の再現波形の格子（採点の後の探索的な記述。判定・分類には使わない）。

行＝腕 A〜D2、列＝濃度 10⁻⁹〜10⁻⁵。各パネルに、Ca の 5 候補の予測（20 fold の中央値）、学習平均（中央値）、観測（64 記録の濃度別平均 ± SE）を重ねる。
読み込み・照合・描画の部品は ca_stage_a_waveforms.py のものを使う（台帳を照合してから外側評価の Ca を読む。新しい当てはめ・採点なし）。
使い方：python ca_stage_a_waveforms_grid.py configs/ca_stage_a.json <凍結の結果フォルダ> <凍結の台帳の sha256>
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import ca_stage_a_score as score
import ca_stage_a_waveforms as wf
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

ARMS = ["A", "B", "C", "D1", "D2"]
CANDIDATES = {"direct": "tab:blue", "linear": "tab:green", "linear_relu": "tab:olive", "gated": "tab:red", "exp": "tab:purple"}


def main(argv: list) -> int:
    if len(argv) != 4:
        raise ValueError("使い方: python ca_stage_a_waveforms_grid.py <設定> <凍結の結果フォルダ> <凍結の台帳の sha256>")
    config_path, folder, manifest_sha = argv[1:]
    with open(config_path) as f:
        config = json.load(f)
    score.check_freeze(config, config_path, folder, manifest_sha)
    concentrations = config["log10_concentrations"]
    keys = [f"main:{a}:{c}" for a in ARMS for c in CANDIDATES] + ["reference:train_mean"]
    stack = wf.fold_predictions(os.path.join(folder, "frozen"), keys)          # (folds, keys, C, 600)
    median = {k: np.median(stack[:, i], axis=0) for i, k in enumerate(keys)}  # (C, 600)
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    observed = {fold: wf.fold_observed(pairs, splits, *fold, concentrations) for fold in inp.FOLDS}
    pooled = wf.pooled_observed(observed, concentrations)
    t = wf.time_axis()

    with run_folder("ca_stage_a_waveforms_grid", f"V 5 構造 × Ca 5 候補の再現波形の格子（採点の後の記述。凍結 {folder}。当てはめ・再採点なし）") as out:
        n = ", ".join(f"10^{c}: {k}" for c, k in zip(concentrations, pooled["n_by_concentration"]))
        obs_by_fold = np.array([observed[fold]["mean"] for fold in inp.FOLDS])                       # (folds, C, 600)
        resid = {(a, c): stack[:, keys.index(f"main:{a}:{c}")] - obs_by_fold for a in ARMS for c in CANDIDATES}
        resid[("ref", "train_mean")] = stack[:, keys.index("reference:train_mean")] - obs_by_fold
        draw_residual(t, concentrations, resid, os.path.join(out, "arm_candidate_residual_grid.png"))
        draw_heldout(t, concentrations, stack, keys, obs_by_fold, os.path.join(out, "arm_candidate_heldout_grid.png"))
        for sharey, name in [(False, "arm_candidate_grid.png"), ("col", "arm_candidate_grid_sharey_column.png"), (True, "arm_candidate_grid_sharey_all.png")]:
            draw(t, concentrations, median, pooled, n, sharey, os.path.join(out, name))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(f"# V 5 構造 × Ca 5 候補の再現波形の格子\n\n- 凍結 `{folder}`（台帳 `{manifest_sha}` を照合してから外側評価の Ca を読んだ）。主の行。\n"
                    "- 図：`arm_candidate_heldout_grid.png`（再現波形。観測は fold ごとの外側評価 16 記録の平均、予測はその fold の予測。どちらも 20 fold の中央値と 10〜90 %）。"
                    "`arm_candidate_residual_grid.png`（fold ごとの 予測 − その fold の外側評価 16 記録の平均 → 20 fold の中央値と 10〜90 %。取り置きの対応を保つ比較）。"
                    "`arm_candidate_grid.png`（縦軸はパネルごと）、`_sharey_column.png`（濃度ごとにそろえる）、`_sharey_all.png`（全パネルでそろえる）。"
                    "行＝腕、列＝濃度、線＝20 fold の中央値、観測＝64 記録の平均 ± SE。形の目安で、観測に各 fold の学習記録が含まれるため取り置きの比較ではない。"
                    "新しい当てはめ・採点・分類なし。\n"
                    f"- 予測の非有限 {int((~np.isfinite(stack)).sum())}。\n")
        print(out)
    return 0


def draw(t, concentrations, median, pooled, n, sharey, path):
    """格子を 1 枚描く。sharey：False（パネルごと）、"col"（濃度ごと）、True（全パネル）。"""
    fig, axes = plt.subplots(len(ARMS), len(concentrations), figsize=(22, 4.0 * len(ARMS)), sharex=True, sharey=sharey)
    for r, arm in enumerate(ARMS):
        for i, c in enumerate(concentrations):
            ax = axes[r, i]
            wf.setup_panel(ax, c, i == 0)
            ax.tick_params(labelleft=True)
            if r < len(ARMS) - 1:
                ax.set_xlabel("")
            ax.plot(t, median["reference:train_mean"][i], color="tab:gray", ls="--", lw=1.2, label="train mean (median)")
            for cand, color in CANDIDATES.items():
                ax.plot(t, median[f"main:{arm}:{cand}"][i], color=color, lw=1.6 if cand in ("direct", "gated") else 1.1, label=cand)
            wf.observed_line(ax, t, pooled["mean"][i], pooled["se"][i])
        axes[r, 0].set_ylabel(f"arm {arm}\nCa (%ΔF/F0)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axis = {False: "y-axis per panel", "col": "y-axis shared within each concentration", True: "y-axis shared across all panels"}[sharey]
    fig.suptitle(f"Arm × Ca candidate (25 combinations), row: main. Lines = median across 20 folds. {axis}.")
    fig.subplots_adjust(bottom=0.1, top=0.95, wspace=0.25, hspace=0.3)
    caption = ("Rows: V arms A-D2; columns: concentrations; row: main (tau_K = 0.4 s). Each panel: the 5 Ca candidates (direct reads the arm's own upstream "
               "state; linear, linear_relu, gated and exp take the arm's frozen V-hat), the train mean (dashed) and the observation. Candidate and train-mean lines "
               "are medians across the 20 outer folds; no fold bands are drawn. Observed: concentration means of the 64 held-out records pooled over the 4 folds "
               f"of one split set ({n}); band = SE across records. Scale: Ca in %ΔF/F0, before division by d_c. Shaded: stimulus (10-20 s). Frames 0-199 are "
               "outside the scoring window; model predictions are 0 there by construction, the train mean is not. "
               "Shape guide only: the observed line pools all 64 records, 48 of which were training records of each fold, so this is not a held-out comparison "
               "(see arm_candidate_residual_grid.png).")
    wf.finish(fig, caption, path)


def draw_heldout(t, concentrations, stack, keys, obs_by_fold, path):
    """再現波形の格子（取り置きの対応を保つ）：観測は fold ごとの外側評価 16 記録の濃度別平均、予測はその fold の予測。
    どちらも 20 fold からフレームごとに中央値（線）と 10〜90 %（帯）をとる。帯は観測・直接・ゲートつきだけ。縦軸は濃度ごとにそろえる。"""
    fig, axes = plt.subplots(len(ARMS), len(concentrations), figsize=(22, 4.0 * len(ARMS)), sharex=True, sharey="col")
    for r, arm in enumerate(ARMS):
        for i, c in enumerate(concentrations):
            ax = axes[r, i]
            wf.setup_panel(ax, c, False)
            ax.tick_params(labelleft=True)
            if r < len(ARMS) - 1:
                ax.set_xlabel("")
            wf.band(ax, t, obs_by_fold[:, i], "black", "held-out observation (median, 10-90%)", lw=2.0)
            ax.plot(t, np.median(stack[:, keys.index("reference:train_mean"), i], axis=0), color="tab:gray", ls="--", lw=1.2, label="train mean (median)")
            for cand, color in CANDIDATES.items():
                y = stack[:, keys.index(f"main:{arm}:{cand}"), i]
                if cand in ("direct", "gated"):
                    wf.band(ax, t, y, color, cand + " (median, 10-90%)", lw=1.6)
                else:
                    ax.plot(t, np.median(y, axis=0), color=color, lw=1.1, label=cand + " (median)")
        axes[r, 0].set_ylabel(f"arm {arm}\nCa (%ΔF/F0)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Arm × Ca candidate: reproduced waveforms vs held-out observation, both aggregated the same way over 20 folds (row: main). "
                 "y-axis shared within each concentration.")
    fig.subplots_adjust(bottom=0.1, top=0.95, wspace=0.25, hspace=0.3)
    caption = ("Observation: for each outer fold, the concentration mean of that fold's own 16 held-out records (never used for training in that fold). "
               "Predictions: that fold's frozen prediction. Both are aggregated identically over the 20 folds: line = median at each frame, band = 10-90th "
               "percentile (bands for observation, direct and gated only). Rows: V arms A-D2 (direct reads the arm's own upstream state; the other four take "
               "the arm's frozen V-hat); columns: concentrations; dashed: train mean. Frame-wise medians can combine different folds, so peak heights and times "
               "read from a line need not match any single fold. Scale: %ΔF/F0, before division by d_c. Shaded: stimulus (10-20 s). Frames 0-199 are "
               "outside the scoring window.")
    wf.finish(fig, caption, path)


def draw_residual(t, concentrations, resid, path):
    """残差の格子：fold ごとに（予測 − その fold の外側評価 16 記録の濃度別平均）を出し、フレームごとに 20 fold の中央値（線）と 10〜90 % の帯。
    resid：{(腕, 候補): (folds, C, 600)}、{("ref", "train_mean"): …}。帯は直接 Ca とゲートつきだけ。縦軸は濃度ごとにそろえる。"""
    fig, axes = plt.subplots(len(ARMS), len(concentrations), figsize=(22, 4.0 * len(ARMS)), sharex=True, sharey="col")
    for r, arm in enumerate(ARMS):
        for i, c in enumerate(concentrations):
            ax = axes[r, i]
            wf.setup_panel(ax, c, False)
            ax.tick_params(labelleft=True)
            if r < len(ARMS) - 1:
                ax.set_xlabel("")
            ax.axhline(0, color="black", lw=0.8)
            ax.plot(t, np.median(resid[("ref", "train_mean")][:, i], axis=0), color="tab:gray", ls="--", lw=1.2, label="train mean")
            for cand, color in CANDIDATES.items():
                stack = resid[(arm, cand)][:, i]
                if cand in ("direct", "gated"):
                    wf.band(ax, t, stack, color, cand + " (median, 10-90%)", lw=1.6)
                else:
                    ax.plot(t, np.median(stack, axis=0), color=color, lw=1.1, label=cand + " (median)")
        axes[r, 0].set_ylabel(f"arm {arm}\nprediction - observation (%ΔF/F0)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Arm × Ca candidate: prediction - held-out observation, per fold, then median across 20 folds (row: main). y-axis shared within each concentration.")
    fig.subplots_adjust(bottom=0.1, top=0.95, wspace=0.25, hspace=0.3)
    caption = ("For each of the 20 outer folds, the frozen prediction minus the concentration mean of that fold's own 16 held-out records (not used for "
               "training in that fold); lines = median across folds at each frame, bands (direct and gated only) = 10-90th percentile across folds. "
               "This keeps the pairing used by J_Ca. Rows: V arms A-D2 (direct reads the arm's own upstream state; the other four take the arm's frozen V-hat); "
               "columns: concentrations; dashed: train mean. Scale: %ΔF/F0, before division by d_c; J_Ca weights each concentration by 1/d_c^2, so small "
               "deviations at 10^-9 count heavily. Shaded: stimulus (10-20 s). Frames 0-199 are outside the scoring window.")
    wf.finish(fig, caption, path)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
