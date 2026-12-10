"""64 開始点の探索（search_coverage_check）の代表解の再現波形の列挙（記述。判定には使わない）。

4 開始点の図（Fig1D results/2026-12-04/coupled_waveforms/101657、Fig5AB results/2026-12-05/coupled_waveforms/045609）と同じ形。
段 = モデル（r = 3 の 5 つ）、列 = 濃度。代表解の選び方 best_loss（主）と best_met の 2 つ × データ 3 つ。新しい当てはめはしない。

使い方（リポジトリの直下で）：
    python -m analyses.search_checks.coverage_waveforms
"""
import json
import os
import sys

import numpy as np

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig5 import judgment as fj
from analyses.coupled_fig5 import data as fig5_data
from awa_vca.base import data
from awa_vca.figures import waveforms as wfig
from awa_vca.check_folder import run_folder

RUNS = {
    "fig1d": ("Fig1D", "results/2026-12-09/search_coverage_check/214527", "configs/coupled_judgment.json", cj.read_inputs),
    "fig5_a": ("Fig5AB 案 A", "results/2026-12-09/search_coverage_check/225619", "configs/fig5_coupled_judgment.json", fig5_data.read_inputs),
    "fig5_b": ("Fig5AB 案 B", "results/2026-12-10/search_coverage_check/001203", "configs/fig5_coupled_judgment.json", fig5_data.read_inputs),
}
RULES = ("best_loss", "best_met")
FOUR_START = {"fig1d": "results/2026-12-04/coupled_waveforms/101657", "fig5_a": "results/2026-12-05/coupled_waveforms/045609/case_a",
              "fig5_b": "results/2026-12-05/coupled_waveforms/045609/case_b"}


def main() -> int:
    with run_folder(wfig.RUN_NAME, "64 開始点の探索の代表解の再現波形の列挙（214527・225619・001203、best_loss・best_met、判定の 16 fold）") as out:
        lines = ["# 64 開始点の探索の代表解の再現波形の列挙（記述）", "",
                 "- 入力：64 開始点の探索（search_coverage_check）の best_loss/（主）と best_met/。判定の 16 fold（split_set 2〜5）。当てはめはしていない。判定には使わない。",
                 "- 4 開始点の図と同じ形。段 = モデル（r = 3）、列 = 濃度。黒 = 外側評価の濃度平均の fold 中央値、灰の破線 = 外側学習の濃度平均（帰無）の fold 中央値、"
                 "色 = 予測（seed 平均）の fold 中央値と 10〜90 % の幅。Ca は褪色を除いた目標の形。縦軸は図ごとに全パネルでそろえている。",
                 "- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。", ""]
        sha256 = {path: data.file_sha256(path) for path in ["analyses/search_checks/coverage_waveforms.py", "awa_vca/figures/waveforms.py", "analyses/coupled_fig5/judgment.py", "analyses/coupled_fig1d/judgment.py", "analyses/coupled_fig5/data.py"]}
        for name, (label, folder, config_path, read_inputs) in RUNS.items():
            with open(config_path) as f:
                config = json.load(f)
            sha256[config_path] = data.file_sha256(config_path)
            lines += [f"## {label}（{folder}。4 開始点の図：{FOUR_START[name]}）", ""]
            for rule in RULES:
                run = cj.read_run(os.path.join(folder, rule))
                inputs = read_inputs(run)
                judge = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
                groups = [g for g in wfig.MODELS if g in set(run["jobs"].group)]
                sub = os.path.join(name, rule)
                os.makedirs(os.path.join(out, sub))
                files = fj.make_figures(run, inputs, groups, judge, os.path.join(out, sub))
                sha256[f"{folder}/{rule}/jobs.csv"] = data.file_sha256(os.path.join(folder, rule, "jobs.csv"))
                lines += [f"### {rule}（fold {int(judge.sum())}）", "", *[f"![]({sub}/{file})" for file in files], ""]
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(runs={k: v[1] for k, v in RUNS.items()}, rules=RULES, sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join(lines))
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
