"""外側の評価の結果を、報告の順（2026-11-12 の指示 4 節）の表に並べ直す。外側の結果フォルダの CSV を読むだけで、再計算・解釈はしない。
使い方：python outer_report_tables.py <外側の結果フォルダ> <完了後の確認のフォルダ>
"""
import os
import sys

import pandas as pd

from awa_vca.data import file_sha256
from awa_vca.output import run_folder

PRIMARY = dict(search_method="tpe", budget=512)
DELTA_COLUMNS = ["delta_fold0", "delta_fold1", "delta_fold2", "delta_fold3", "n_negative", "n_positive", "n_zero", "phrase"]


def primary(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table.search_method == PRIMARY["search_method"]) & (table.budget == PRIMARY["budget"])]


def block(title: str, table: pd.DataFrame, note: str = "") -> list:
    return [f"## {title}", ""] + ([note, ""] if note else []) + ["```", table.to_string(), "```", ""]


def main(outer: str, checks: str) -> None:
    read = lambda name: pd.read_csv(os.path.join(outer, name), float_precision="round_trip")
    fold_mse, summary, fold_delta = read("fold_mse.csv"), read("delta_summary.csv"), read("fold_delta.csv")
    baselines, compare, agree, intervals = read("baselines.csv"), read("baseline_compare.csv"), read("inner_outer_agreement.csv"), read("fold_delta_intervals.csv")
    p = primary(fold_mse).assign(rep_range=lambda t: t.rep_max - t.rep_min)
    main_summary = summary[summary.comparison == "main_vs_S128"]
    lines = ["# 外側の評価の表（報告の順）", "", f"- 外側の結果フォルダ：{outer}。完了後の確認：{checks}。表だけで、結論・採用の判断は含めない。",
             "- fold：0 = held 10⁻⁹、1 = 10⁻⁸、2 = 10⁻⁶、3 = 10⁻⁵。補間は fold 1・2、外挿は fold 0・3。主比較は Sobol+TPE（tpe）・512。", ""]
    lines += block("2a. 主比較：Ē（反復 3 × 評価用 seed 5 の 600 フレーム MSE の平均）", p.pivot_table(index="structure", columns=["series", "fold"], values="mean").round(4))
    lines += block("2b. 主比較：反復の間の範囲（反復ごとの seed 平均の最大 − 最小）", p.pivot_table(index="structure", columns=["series", "fold"], values="rep_range").round(4))
    lines += block("2c. 主比較：評価用 seed の SD（反復ごとの SD の平均）", p.pivot_table(index="structure", columns=["series", "fold"], values="seed_sd_mean").round(4))
    lines += block("2d. 主比較：S128 との差 Δ（fold ごと）と符号の数・文言", primary(main_summary).set_index(["series", "structure_b"])[DELTA_COLUMNS].round(4))
    lines += block("3. 主比較：4 fold の等重みの平均、補間・外挿の 2 fold の平均", primary(main_summary).set_index(["series", "structure_b"])[
        ["equal_weight_mean", "interpolation_mean", "extrapolation_mean"]].round(4))
    lines += block("4a. 基準の予測（fold ごとに 1 つ）", baselines.set_index(["baseline", "fold"]).round(4))
    pc = primary(compare)
    lines += block("4b. 主比較：Ē − 予測 0 の MSE", pc.pivot_table(index="structure", columns=["series", "fold"], values="minus_zero").round(4))
    lines += block("4c. 主比較：Ē − train3 の平均の MSE", pc.pivot_table(index="structure", columns=["series", "fold"], values="minus_train3_mean").round(4))
    secondary = summary[summary.comparison == "secondary"]
    lines += block("5. 副比較（S128 以外の対。b − a）：主比較の条件", primary(secondary).set_index(["series", "structure_a", "structure_b"])[DELTA_COLUMNS + ["equal_weight_mean"]].round(4))
    lines += block("6a. 感度分析：S128 との差の負の fold の数", main_summary.pivot_table(index="structure_b", columns=["series", "search_method", "budget"], values="n_negative"))
    lines += block("6b. 感度分析：S128 との差の 4 fold の等重みの平均", main_summary.pivot_table(index="structure_b", columns=["series", "search_method", "budget"], values="equal_weight_mean").round(4))
    lines += block("6c. 範囲・方法・予算の間の符号の一覧（等重みの平均の符号）", read("condition_overview.csv").set_index("structure_b"))
    lines += block("6d. 感度分析：S128 との差（fold ごと）", main_summary[~((main_summary.search_method == "tpe") & (main_summary.budget == 512))].set_index(
        ["series", "search_method", "budget", "structure_b"])[DELTA_COLUMNS[:5]].round(4))
    main_agree = agree[agree.structure_a == "S128"]
    lines += block("7a. 内側と外側の符号の一致（S128 との対、16 = 4 構造 × 4 fold）", main_agree.groupby(["series", "search_method", "budget"]).agree.agg(["sum", "size"]))
    lines += block("7b. 主比較：一致（1）・不一致（0）の内訳", primary(main_agree).pivot_table(index="structure_b", columns=["series", "fold"], values="agree", aggfunc="sum"))
    lines += block("7c. 一致の割合（全条件、S128 との対、fold ごと）", main_agree.groupby("fold").agree.mean().round(3).to_frame())
    lines += block("8a. 主比較：区間別の Δ（pre は全構造で予測 0 のため 0）", primary(intervals[intervals.comparison == "main_vs_S128"]).pivot_table(
        index=["structure_b", "interval"], columns=["series", "fold"], values="delta").round(4))
    lines += block("8b. 主比較：相対差 R = Δ ÷ Ē_S128（副、尺度の説明だけ）", primary(fold_delta[fold_delta.comparison == "main_vs_S128"]).pivot_table(
        index="structure_b", columns=["series", "fold"], values="relative").round(3))
    with run_folder("outer_report_tables", f"外側の評価の表を報告の順に並べ直したもの（{outer}）") as folder:
        open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(folder, file_sha256(os.path.join(folder, "REPORT.md")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
