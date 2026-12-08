"""学習側への当てはまり（記述。当てはめ・判定・探索はしない。利用者の依頼 2026-12-08）。

問い：main（r = 3）は、当てはめの目標（外側学習の 4 濃度の濃度平均）にある V・Ca の形、とくに立ち上がり直後の山を作れているか。
入力：本評価の保存結果（Fig1D 231132、Fig5AB 案 B 153303）の jobs.csv・predictions.npz・folds.npz・config.json。
目標：各 fold の学習側の濃度平均を保存した設定から作り直す（coupled_search.read_folds・fig5_data.read_folds、褪色を除いた Ca）。
    作り直した目標で計算した J が、保存した train_j_v・train_j_ca と 1e-10 以内で一致しなければ止める。
範囲：判定の split_set 2〜5 の 16 fold × 5 seed、4 濃度（10⁻⁸〜10⁻⁵）。
数値（セル = fold × seed の中央値）：
    J（学習側 = 保存した train_j、評価側 = 保存した j）。
    t50 の遅れ = 予測 − 目標（prediction_timing.read_t50、平滑化なし）。学習側の目標と、評価側の観測（folds.npz の eval_mean）の両方。
    早い山の比 = 刺激開始から 0〜3 s の最大 / 3〜6 s の平均（σ 0.25 s で平滑化した波形）。目標と予測。1 を大きく超えれば立ち上がり直後に山がある。
図：パネルごとに 行 = V・Ca、列 = 濃度。灰色 = 学習側の目標の 16 本、色 = 予測の fold ごとの seed 平均の 16 本。
配列：目標 (F, 4, 600)、予測 (F, S, 4, 600)。単位 %ΔF/F0、時刻 s。
使い方（リポジトリの直下で）：python train_side_fit.py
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
import data_properties as dp
import fig5_data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from prediction_timing import read_t50

PANELS = {"Fig1D": ("results/2026-12-03/coupled_evaluation/231132", cs.read_folds),
          "Fig5AB_case_b": ("results/2026-12-04/fig5_coupled_evaluation/153303", fig5_data.read_folds)}
SPLIT_SETS = (2, 3, 4, 5)
FOUR = (-8, -7, -6, -5)
TOLERANCE = 1e-10
T = np.arange(600) / 20.0
EARLY, LATER = slice(200, 260), slice(260, 320)        # 刺激開始から 0〜3 s、3〜6 s


def panel_arrays(folder: str, read_folds) -> dict:
    """保存した main_r3 → 学習側の目標・評価側の観測 (F, 4, 600)、予測 (F, S, 4, 600)（V・Ca）と、セルの J。"""
    config = json.load(open(f"{folder}/config.json"))["config"]
    jobs = pd.read_csv(f"{folder}/jobs.csv")
    pick = jobs[(jobs.group == "main_r3") & jobs.split_set.isin(SPLIT_SETS)]
    keys = sorted({(int(r.split_set), int(r.outer_fold)) for r in pick.itertuples()})
    seeds = sorted(pick.seed.unique())
    folds = read_folds(config, keys)
    with np.load(f"{folder}/predictions.npz") as p:
        saved = dict(v=p["v_hat"], ca=p["ca_hat"])
    out = {f"{kind}_{name}": np.full((len(keys), len(seeds), 4, 600) if kind == "pred" else (len(keys), 4, 600), np.nan)
           for kind in ("target", "eval", "pred") for name in ("v", "ca")}
    for f, key in enumerate(keys):
        for name in ("v", "ca"):
            out[f"target_{name}"][f] = folds[key]["scales"][name]["mean"]
            out[f"eval_{name}"][f] = folds[key]["eval_mean"][name][cs.FOUR_INDEX]
    for row in pick.itertuples():
        f, s = keys.index((row.split_set, row.outer_fold)), seeds.index(row.seed)
        fold = folds[(row.split_set, row.outer_fold)]
        for name in ("v", "ca"):
            prediction = saved[name][row.Index][cs.FOUR_INDEX]
            j = cs.j_score(prediction, fold["scales"][name]["mean"], fold["scales"][name]["d"])
            if not abs(j - getattr(row, f"train_j_{name}")) <= TOLERANCE:
                raise ValueError(f"学習側の J を再現できない（job {row.job}、{name}：{j} と {getattr(row, f'train_j_' + name)}）")
            out[f"pred_{name}"][f, s] = prediction
    if any(np.isnan(a).any() for a in out.values()):
        raise ValueError("fold × seed の欠けがある")
    return dict(out, keys=keys, seeds=seeds, jobs=pick)


def early_ratio(trace: np.ndarray) -> float:
    y = dp.smooth(trace, dp.PEAK_SIGMA)        # σ 0.25 s（5 フレーム）
    return float(y[EARLY].max() / y[LATER].mean())


def summary_rows(panel: str, a: dict) -> list:
    rows = []
    for name in ("v", "ca"):
        for c, log10_c in enumerate(FOUR):
            lag_train, lag_eval, ratio_pred = [], [], []
            for f in range(len(a["keys"])):
                t_target = read_t50(a[f"target_{name}"][f, c], "none")["t50"]
                t_eval = read_t50(a[f"eval_{name}"][f, c], "none")["t50"]
                for s in range(len(a["seeds"])):
                    t_pred = read_t50(a[f"pred_{name}"][f, s, c], "none")["t50"]
                    lag_train.append(t_pred - t_target)
                    lag_eval.append(t_pred - t_eval)
                    ratio_pred.append(early_ratio(a[f"pred_{name}"][f, s, c]))
            rows.append(dict(panel=panel, signal=name, c=log10_c,
                             lag_vs_train=float(np.nanmedian(lag_train)), lag_vs_eval=float(np.nanmedian(lag_eval)),
                             early_ratio_target=float(np.median([early_ratio(x) for x in a[f"target_{name}"][:, c]])),
                             early_ratio_eval=float(np.median([early_ratio(x) for x in a[f"eval_{name}"][:, c]])),
                             early_ratio_pred=float(np.median(ratio_pred))))
    return rows


def j_rows(panel: str, a: dict) -> list:
    jobs = a["jobs"]
    return [dict(panel=panel, signal=name, train_j=float(jobs[f"train_j_{name}"].median()), eval_j=float(jobs[f"j_{name}"].median()))
            for name in ("v", "ca")]


def draw(panel: str, a: dict, path: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for i, (name, color) in enumerate((("v", "tab:green"), ("ca", "tab:blue"))):
        for c, log10_c in enumerate(FOUR):
            ax = axes[i, c]
            ax.axvspan(10, 20, color="0.93", zorder=0)
            ax.plot(T, a[f"target_{name}"][:, c].T, color="0.55", lw=0.6)
            ax.plot(T, a[f"pred_{name}"][:, :, c].mean(axis=1).T, color=color, lw=0.8, alpha=0.8)
            ax.set_xlim(8, 30)
            ax.set_title(f"{'V' if name == 'v' else 'Ca'}  10^{log10_c}", fontsize=9)
        axes[i, 0].set_ylabel(f"{'V' if name == 'v' else 'Ca'} (%ΔF/F0)")
    for ax in axes[-1]:
        ax.set_xlabel("時刻 (s)")
    fig.suptitle(f"{panel}：学習側の目標（灰、16 fold）と main の予測（色、fold ごとの seed 平均）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    with run_folder("train_side_fit", "main の学習側の目標への当てはまり（保存予測、当てはめなし、記述）") as out:
        arrays = {panel: panel_arrays(folder, reader) for panel, (folder, reader) in PANELS.items()}
        summary = pd.DataFrame([r for p, a in arrays.items() for r in summary_rows(p, a)])
        j_table = pd.DataFrame([r for p, a in arrays.items() for r in j_rows(p, a)])
        summary.to_csv(os.path.join(out, "summary.csv"), index=False)
        j_table.to_csv(os.path.join(out, "j_summary.csv"), index=False)
        for panel, a in arrays.items():
            draw(panel, a, os.path.join(out, f"train_fit_{panel}.png"))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(__doc__ + "\n## 結果\n\n" + "".join(f"![](train_fit_{p}.png)\n\n" for p in PANELS)
                    + "J の中央値（16 fold × 5 seed）\n\n" + markdown_table(j_table)
                    + "\n\nt50 の遅れ（s）と早い山の比（中央値）\n\n" + markdown_table(summary) + "\n")
        print(j_table.to_string())
        print(summary.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
