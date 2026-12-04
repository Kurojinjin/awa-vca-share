"""結合モデルの本評価の再現波形の列挙（記述。判定には使わない）。

段 = モデル（主の比較 r = 3 と tandem・filter）、列 = 濃度 10⁻⁹〜10⁻⁵。図は V と Ca の 2 枚。
各パネルに重ねるもの（判定の 16 fold）：
    観測 = 外側評価の濃度平均の fold 中央値（黒）
    学習平均 = 外側学習の記録の濃度平均の fold 中央値（灰の破線。帰無）
    予測 = seed 平均の fold 中央値（色）と、fold の 10〜90 % の幅
新しい当てはめはしない。読み込みは coupled_judgment のもの（data/recordings.csv の記録だけ）。Ca は褪色を除いた目標の形。

使い方（リポジトリの直下で）：
    python coupled_waveforms.py configs/coupled_judgment.json results/<日付>/coupled_evaluation/<時刻> [--draft <scratchpad のフォルダ>]
    --draft を付けると results には書かず、指定のフォルダに図だけを書く（配置の調整用）。
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import coupled_judgment as cj
from awa_vca import data
from awa_vca.check_folder import run_folder
from beta_scale_check import ALL_C
from concentration_weight_check import T

RUN_NAME = "coupled_waveforms"
MODELS = {"main_r3": "tab:red", "oneway_r3": "tab:orange", "kq_zero_r3": "tab:olive", "g5_r3": "tab:green", "direct_r3": "tab:blue", "tandem": "tab:purple", "filter": "tab:brown"}
SIGNALS = {"v": "V", "ca": "Ca (bleach removed)"}


def train_means(records: list, name: str) -> np.ndarray:
    """fold ごとの外側学習の記録 (n, 600) → 5 濃度の濃度平均 (F, 5, 600)。"""
    return np.array([[rec[f"train_{name}"][rec["train_c"] == c].mean(axis=0) for c in ALL_C] for rec in records])


def fold_summary(stack: np.ndarray) -> tuple:
    """(F, 5, 600) → fold の中央値・10 % 点・90 % 点、それぞれ (5, 600)。"""
    low, median, high = np.percentile(stack, [10, 50, 90], axis=0)
    return median, low, high


def draw(name: str, observed: np.ndarray, null: np.ndarray, predicted: dict, path: str) -> None:
    """observed・null (F, 5, 600)、predicted {group: (F, 5, 600)} → 段 = モデル、列 = 濃度の図。"""
    obs, null_med = fold_summary(observed)[0], fold_summary(null)[0]
    fig, axes = plt.subplots(len(predicted), len(ALL_C), figsize=(3.0 * len(ALL_C), 1.9 * len(predicted)), sharex=True, sharey=True)
    for row, (group, stack) in enumerate(predicted.items()):
        median, low, high = fold_summary(stack)
        for c, log10_c in enumerate(ALL_C):
            ax = axes[row, c]
            ax.fill_between(T, low[c], high[c], color=MODELS[group], alpha=0.2, lw=0)
            ax.plot(T, null_med[c], color="tab:gray", ls="--", lw=1.0, label="train mean")
            ax.plot(T, obs[c], color="black", lw=1.0, label="observed (eval mean)")
            ax.plot(T, median[c], color=MODELS[group], lw=1.4, label=f"{group} (median, 10-90%)")
            if row == 0:
                ax.set_title(f"10^{log10_c}")
            if c == 0:
                ax.set_ylabel(group)
            if row == len(predicted) - 1:
                ax.set_xlabel("time (s)")
    handles = [plt.Line2D([], [], color="black", lw=1.0), plt.Line2D([], [], color="tab:gray", ls="--", lw=1.0)]
    fig.legend(handles, ["observed: eval mean (fold median)", "train mean (fold median)"], loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"{SIGNALS[name]}: prediction = seed mean, fold median and 10-90% band (16 judged folds)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_figures(run: dict, inputs: dict, judge: np.ndarray, out: str) -> list:
    """V と Ca の図を out に書く。返り値：書いたファイル名。"""
    paths = []
    for index, name in enumerate(("v", "ca")):
        observed = run[f"eval_mean_{name}"][judge]
        null = train_means(inputs["records"], name)[judge]
        predicted = {g: cj.group_predictions(run, g)[index][judge].mean(axis=1) for g in MODELS}
        path = os.path.join(out, f"waveforms_{name}.png")
        draw(name, observed, null, predicted, path)
        paths.append(os.path.basename(path))
    return paths


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("eval_folder")
    parser.add_argument("--draft", help="results に書かず、このフォルダに図だけを書く")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    run = cj.read_run(args.eval_folder)
    inputs = cj.read_inputs(run)
    judge = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
    if args.draft:
        print(make_figures(run, inputs, judge, args.draft))
        return 0
    with run_folder(RUN_NAME, f"結合モデルの本評価の再現波形の列挙（{args.eval_folder}、判定の 16 fold）") as out:
        files = make_figures(run, inputs, judge, out)
        sha256 = {path: data.file_sha256(path) for path in [args.config, "coupled_waveforms.py", "coupled_judgment.py"]}
        sha256["jobs.csv"] = data.file_sha256(os.path.join(args.eval_folder, "jobs.csv"))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(args=vars(args), sha256=sha256, models=list(MODELS)), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join([
                "# 結合モデルの本評価の再現波形の列挙（記述）",
                "",
                f"- 入力：{args.eval_folder}。判定の 16 fold（split_set 2〜5）。当てはめはしていない。判定には使わない。",
                "- 段 = モデル（r = 3 と tandem・filter）、列 = 濃度。黒 = 外側評価の濃度平均の fold 中央値、灰の破線 = 外側学習の濃度平均（帰無）の fold 中央値、"
                "色 = 予測（seed 平均）の fold 中央値と 10〜90 % の幅。Ca は褪色を除いた目標の形。",
                "- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。",
                "",
                *[f"![]({name})" for name in files],
                "",
            ]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
