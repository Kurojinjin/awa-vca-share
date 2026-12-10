"""Fig5AB の N2 での当てはめ直しの再現波形の列挙（記述。判定には使わない）。Fig1D の analyses/coupled_fig1d/waveforms.py と同じ図を、同じ検証の名前（coupled_waveforms）で保存する。

段 = モデル（r = 3 の 5 つ）、列 = 濃度 10⁻⁹〜10⁻⁵。図は V と Ca の 2 枚を案ごとに。縦軸は図ごとに全パネルでそろえる（waveform_figures.draw）。
重ねるもの（判定の 16 fold）：観測 = 外側評価の濃度平均の fold 中央値（黒）、学習平均（灰の破線、帰無）、予測 = seed 平均の fold 中央値と 10〜90 % の幅（色）。
新しい当てはめはしない。読み込みは fig5_data.read_inputs（data/fig5_refit_recordings.csv の記録だけ）、図は fig5_coupled_judgment.make_figures。

使い方（リポジトリの直下で）：
    python -m analyses.coupled_fig5.waveforms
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

CONFIG = "configs/fig5_coupled_judgment.json"
CASES = {"case_a": "results/2026-12-04/fig5_coupled_evaluation/152645", "case_b": "results/2026-12-04/fig5_coupled_evaluation/153303"}
CASE_LABELS = {"case_a": "案 A（Fig1D の点の流用）", "case_b": "案 B（Fig5AB の split_set 1 で探索した点。主）"}


def main() -> int:
    with open(CONFIG) as f:
        config = json.load(f)
    with run_folder(wfig.RUN_NAME, "Fig5AB の N2 での当てはめ直しの再現波形の列挙（案 A 152645・案 B 153303、判定の 16 fold）") as out:
        lines = ["# Fig5AB の N2 での当てはめ直しの再現波形の列挙（記述）", "",
                 f"- 入力：案 A {CASES['case_a']}、案 B {CASES['case_b']}。判定の 16 fold（split_set 2〜5）。当てはめはしていない。判定には使わない。",
                 "- Fig1D の図（results/2026-12-04/coupled_waveforms/101657）と同じ形。段 = モデル（r = 3）、列 = 濃度。黒 = 外側評価の濃度平均の fold 中央値、"
                 "灰の破線 = 外側学習の濃度平均（帰無）の fold 中央値、色 = 予測（seed 平均）の fold 中央値と 10〜90 % の幅。Ca は褪色を除いた目標の形。",
                 "- 縦軸は図ごと（V・Ca）に全パネルでそろえている。Fig1D の図とは縦軸の範囲が違う（Fig5AB は振幅が V 0.3〜0.6 倍、Ca 0.5〜0.6 倍）。",
                 "- fold 中央値は時刻ごとに取るので、どの fold の波形とも一致しない形になりうる。", ""]
        sha256 = {path: data.file_sha256(path) for path in [CONFIG, "analyses/coupled_fig5/waveforms.py", "analyses/coupled_fig5/judgment.py", "awa_vca/figures/waveforms.py", "analyses/coupled_fig5/data.py"]}
        for case, folder in CASES.items():
            run = cj.read_run(folder)
            inputs = fig5_data.read_inputs(run)
            judge = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
            groups = [g for g in wfig.MODELS if g in set(run["jobs"].group)]
            os.makedirs(os.path.join(out, case))
            files = fj.make_figures(run, inputs, groups, judge, os.path.join(out, case))
            sha256[f"{folder}/jobs.csv"] = data.file_sha256(os.path.join(folder, "jobs.csv"))
            lines += [f"## {CASE_LABELS[case]}", "", *[f"![]({case}/{name})" for name in files], ""]
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=CONFIG, cases=CASES, sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join(lines))
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
