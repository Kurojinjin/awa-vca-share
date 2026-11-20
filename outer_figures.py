"""外側の評価の結果を図で見るための HTML（outer_figures_template.html に数値を埋め込む）。
外側の結果フォルダと完了後の確認のフォルダの CSV・JSON を読むだけで、再計算・新しい指標・解釈は足さない。
図 8（再現波形）は outer_waveforms.py の結果フォルダの waveform_data.json をそのまま埋め込む。
出力（新しい結果フォルダ）：figure_data.json（図に使った数値の全部）、outer_figures.html。
使い方：python outer_figures.py <外側の結果フォルダ> <完了後の確認のフォルダ> <再現波形のフォルダ>
"""
import json
import os
import sys

import pandas as pd

from awa_vca.data import file_sha256
from awa_vca.output import run_folder

TEMPLATE = "outer_figures_template.html"
PRIMARY = dict(search_method="tpe", budget=512)


def primary(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table.search_method == PRIMARY["search_method"]) & (table.budget == PRIMARY["budget"])]


def records(table: pd.DataFrame, columns: list) -> list:
    return table[columns].to_dict(orient="records")


def figure_data(outer: str, checks: str, waves: str) -> dict:
    read = lambda name: pd.read_csv(os.path.join(outer, name), float_precision="round_trip")
    fold_mse, rep_all, summary = read("fold_mse.csv"), read("rep_all.csv"), read("delta_summary.csv")
    fold_delta, intervals, agree = read("fold_delta.csv"), read("fold_delta_intervals.csv"), read("inner_outer_agreement.csv")
    main_summary = summary[summary.comparison == "main_vs_S128"]
    main_intervals = primary(intervals[(intervals.comparison == "main_vs_S128") & (intervals.interval != "all")])
    return dict(
        outer=outer, checks_folder=checks,
        fold_mse=records(primary(fold_mse), ["series", "structure", "fold", "mean", "rep_min", "rep_max", "seed_sd_mean"]),
        reps=records(primary(rep_all), ["series", "structure", "fold", "rep", "seed_mean", "seed_sd"]),
        delta=records(main_summary, ["series", "search_method", "budget", "structure_b", "delta_fold0", "delta_fold1", "delta_fold2", "delta_fold3",
                                     "n_negative", "n_positive", "phrase", "equal_weight_mean", "interpolation_mean", "extrapolation_mean"]),
        secondary=records(primary(summary[summary.comparison == "secondary"]), ["series", "structure_a", "structure_b", "delta_fold0", "delta_fold1",
                                                                                 "delta_fold2", "delta_fold3", "n_negative", "equal_weight_mean"]),
        relative=records(primary(fold_delta[fold_delta.comparison == "main_vs_S128"]), ["series", "structure_b", "fold", "relative"]),
        baselines=records(read("baselines.csv"), ["baseline", "fold", "mse_all", "mse_pre", "mse_stim", "mse_post"]),
        intervals=records(main_intervals, ["series", "structure_b", "fold", "interval", "delta", "mean_a", "mean_b"]),
        agreement=records(agree[agree.structure_a == "S128"], ["series", "search_method", "budget", "structure_b", "fold", "delta", "delta_inner", "agree"]),
        checks=json.load(open(os.path.join(checks, "checks.json"))),
        waves_folder=waves, waves=json.load(open(os.path.join(waves, "waveform_data.json"))),
    )


def main(outer: str, checks: str, waves: str) -> None:
    data = figure_data(outer, checks, waves)
    template = open(TEMPLATE).read()
    if template.count("__FIGURE_DATA__") != 1:
        raise ValueError("テンプレートの埋め込み位置が 1 か所でない")
    with run_folder("outer_figures", f"外側の評価の図（{outer}）") as folder:
        json.dump(data, open(os.path.join(folder, "figure_data.json"), "w"), indent=1, ensure_ascii=False)
        html = os.path.join(folder, "outer_figures.html")
        open(html, "w").write(template.replace("__FIGURE_DATA__", json.dumps(data, ensure_ascii=False)))
        print(folder, file_sha256(html))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
