"""結合モデルの本評価の再現波形の列挙（記述。判定には使わない）。

段 = モデル（主の比較 r = 3 と tandem・filter）、列 = 濃度 10⁻⁹〜10⁻⁵。図は V と Ca の 2 枚。
各パネルに重ねるもの（判定の 16 fold）：
    観測 = 外側評価の濃度平均の fold 中央値（黒）
    学習平均 = 外側学習の記録の濃度平均の fold 中央値（灰の破線。帰無）
    予測 = seed 平均の fold 中央値（色）と、fold の 10〜90 % の幅
新しい当てはめはしない。読み込みは coupled_judgment のもの（data/recordings.csv の記録だけ）。Ca は褪色を除いた目標の形。

使い方（リポジトリの直下で）：
    python -m analyses.coupled_fig1d.waveforms configs/coupled_judgment.json results/<日付>/coupled_evaluation/<時刻> [--draft <scratchpad のフォルダ>]
    --draft を付けると results には書かず、指定のフォルダに図だけを書く（配置の調整用）。
"""
import argparse
import json
import os
import sys

import numpy as np

from analyses.coupled_fig1d import judgment as cj
from awa_vca.base import data
from awa_vca.figures import waveforms as wfig
from awa_vca.check_folder import run_folder


def make_figures(run: dict, inputs: dict, judge: np.ndarray, out: str) -> list:
    """V と Ca の図を out に書く。返り値：書いたファイル名。"""
    paths = []
    for index, name in enumerate(("v", "ca")):
        observed = run[f"eval_mean_{name}"][judge]
        null = wfig.train_means(inputs["records"], name)[judge]
        predicted = {g: cj.group_predictions(run, g)[index][judge].mean(axis=1) for g in wfig.MODELS}
        path = os.path.join(out, f"waveforms_{name}.png")
        wfig.draw(name, observed, null, predicted, path)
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
    with run_folder(wfig.RUN_NAME, f"結合モデルの本評価の再現波形の列挙（{args.eval_folder}、判定の 16 fold）") as out:
        files = make_figures(run, inputs, judge, out)
        sha256 = {path: data.file_sha256(path) for path in [args.config, "analyses/coupled_fig1d/waveforms.py", "awa_vca/figures/waveforms.py", "analyses/coupled_fig1d/judgment.py"]}
        sha256["jobs.csv"] = data.file_sha256(os.path.join(args.eval_folder, "jobs.csv"))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(args=vars(args), sha256=sha256, models=list(wfig.MODELS)), f, indent=1, ensure_ascii=False)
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
