"""V の再現波形の格子（取り置きの対応を保つ。V の検証の凍結を読むだけで、新しい当てはめ・採点なし）。

観測：fold ごとに、その fold の外側評価 16 記録の V′（刺激前の平均を引いた %ΔF/F0）の濃度別平均。
予測：その fold の凍結 V̂（record_cv_outer_refit の frozen/predictions.npz。freeze_manifest の sha256 を照合）。腕 A・B・C・D1・D2・E と学習平均。
どちらも 20 fold からフレームごとに中央値（線）と 10〜90 %（帯）をとる。描画の部品は ca_stage_a_waveforms.py のもの。
使い方：python v_waveforms_heldout.py configs/ca_stage_a.json
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import ca_stage_a_waveforms as wf
from awa_vca import ca_data as cd
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

ARMS = {"A": "tab:blue", "B": "tab:cyan", "C": "tab:orange", "D1": "tab:olive", "D2": "tab:pink", "E": "tab:brown"}


def frozen_predictions(folder: str) -> dict:
    """{名前: (5, 600)}。sha256 を照合してから読む。"""
    with np.load(cd.checked_frozen(folder, "predictions.npz")) as z:
        return {k: z[k] for k in list(ARMS) + ["ref_train_mean"]}


def main(argv: list) -> int:
    if len(argv) != 2:
        raise ValueError("使い方: python v_waveforms_heldout.py configs/ca_stage_a.json")
    with open(argv[1]) as f:
        config = json.load(f)
    concentrations = config["log10_concentrations"]
    folders = cd.score_folders(config["frozen"]["fold_1_1_score_folder"], config["frozen"]["score_index"], inp.FOLDS)
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    pred, obs = {k: [] for k in list(ARMS) + ["ref_train_mean"]}, []
    for fold in inp.FOLDS:
        with open(os.path.join(folders[fold], "meta.json")) as f:
            p = frozen_predictions(json.load(f)["refit_folder"])
        for k in pred:
            pred[k].append(p[k])
        obs.append(inp.observed_voltage(pairs, rd.select_split(splits, *fold), concentrations)["evaluation_mean"])
    pred = {k: np.array(v) for k, v in pred.items()}                     # (folds, C, 600)
    obs = np.array(obs)
    if any(a.shape != (20, 5, 600) or not np.isfinite(a).all() for a in [obs, *pred.values()]):
        raise ValueError("予測か観測の形・値が想定と違う")
    t = wf.time_axis()
    rows = ["all"] + list(ARMS)
    with run_folder("v_waveforms_heldout", "V の再現波形の格子（取り置きの対応を保つ。V の凍結を読むだけ）") as out:
        fig, axes = plt.subplots(len(rows), len(concentrations), figsize=(22, 3.6 * len(rows)), sharex=True, sharey="col")
        for r, row in enumerate(rows):
            for i, c in enumerate(concentrations):
                ax = axes[r, i]
                wf.setup_panel(ax, c, False)
                ax.tick_params(labelleft=True)
                if r < len(rows) - 1:
                    ax.set_xlabel("")
                wf.band(ax, t, obs[:, i], "black", "held-out observation V′ (median, 10-90%)", lw=2.0)
                ax.plot(t, np.median(pred["ref_train_mean"][:, i], axis=0), color="tab:gray", ls="--", lw=1.2, label="train mean (median)")
                if row == "all":
                    for arm, color in ARMS.items():
                        ax.plot(t, np.median(pred[arm][:, i], axis=0), color=color, lw=1.4, label=f"arm {arm} (median)")
                else:
                    wf.band(ax, t, pred[row][:, i], ARMS[row], f"arm {row} V-hat (median, 10-90%)", lw=1.8)
            axes[r, 0].set_ylabel(("all arms" if row == "all" else f"arm {row}") + "\nV (%ΔF/F0)")
            axes[r, 0].legend(fontsize=7, loc="upper left")
        fig.suptitle("V: reproduced waveforms vs held-out observation, both aggregated the same way over 20 folds. y-axis shared within each concentration.")
        fig.subplots_adjust(bottom=0.08, top=0.96, wspace=0.25, hspace=0.3)
        caption = ("Observation: for each outer fold, the concentration mean of that fold's own 16 held-out V′ records (pre-stimulus mean subtracted; never "
                   "used for training in that fold). Predictions: that fold's frozen V-hat from the V record CV. Both aggregated identically over the 20 folds: "
                   "line = median at each frame, band = 10-90th percentile. Top row: medians of all arms; other rows: one arm with its band. Dashed: train mean. "
                   "Frame-wise medians can combine different folds. Scale: %ΔF/F0 (V). Shaded: stimulus (10-20 s). Frames 0-199 are outside the scoring window.")
        wf.finish(fig, caption, os.path.join(out, "v_heldout_grid.png"))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# V の再現波形の格子（取り置きの対応を保つ）\n\n"
                    "- 観測：fold ごとの外側評価 16 記録の V′ の濃度別平均。予測：その fold の凍結 V̂（sha256 照合）。どちらも 20 fold の中央値と 10〜90 %。\n"
                    "- 図：`v_heldout_grid.png`（上段：全腕の中央値、以下：腕 A・B・C・D1・D2・E ごと）。新しい当てはめ・採点なし。\n")
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
