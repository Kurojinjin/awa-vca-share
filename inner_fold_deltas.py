"""内側の fold 別の差の表（外側の評価の前に凍結する。docs/outer_evaluation_128_spec.md）。

J(h*)（snapshot の内側の得点）を、条件（系列・search_method・予算）× 構造 × 外側 fold ごとに探索の反復 3 で平均し、
外側の主と同じ対（S128 との対と、残りの全部の対）で Δ_inner = J̄_b − J̄_a を求める。内側の J には評価用 seed は無い。
snapshot は outer_evaluation_128.load_snapshots で読む（方法は stream のフォルダから）。外側 held の観測・性能は使わない（読まない）。
使い方：python inner_fold_deltas.py results/2026-11-11/153312_structure_search_128
"""
import json
import os
import sys

import pandas as pd

import outer_evaluation_128 as oe
from awa_vca.nested_selection import STRUCTURES
from awa_vca.output import run_folder


def inner_fold_table(snapshots: list) -> pd.DataFrame:
    """J̄_{m,k}：反復 3 の J(h*) の平均（列名は外側の fold_table に合わせて mean）。"""
    rows = pd.DataFrame([dict(series=s["series"], search_method=s["search_method"], budget=s["budget"], structure=s["structure"],
                              rep=s["rep"], fold=s["fold"], j=s["j"]) for s in snapshots])
    out = rows.groupby(oe.CONDITION + ["structure", "fold"]).agg(n_reps=("rep", "size"), mean=("j", "mean")).reset_index()
    if (out.n_reps != oe.N_REPS).any():
        raise ValueError("反復の数がそろわない")
    return out


def inner_deltas(snapshots: list) -> pd.DataFrame:
    """構造は snapshot にあるもの（STRUCTURES の順）。snapshot の過不足は load_snapshots が plan.json と照合済み。"""
    present = {s["structure"] for s in snapshots}
    deltas = oe.fold_deltas(inner_fold_table(snapshots), oe.structure_pairs([s for s in STRUCTURES if s in present]))
    return deltas.rename(columns={"delta": "delta_inner", "mean_a": "j_mean_a", "mean_b": "j_mean_b", "relative": "relative_inner"})


def main(search_folder: str) -> None:
    snapshots = oe.load_snapshots(search_folder)
    table = inner_deltas(snapshots)
    with run_folder("inner_fold_deltas", f"内側の fold 別の差の表（外側の前に凍結、探索 {search_folder}）") as folder:
        table.to_csv(os.path.join(folder, "inner_fold_delta.csv"), index=False)
        json.dump(dict(search_folder=search_folder, n_snapshots=len(snapshots), n_rows=len(table)), open(os.path.join(folder, "config.json"), "w"), indent=1)
        main_rows = table[table.comparison == "main_vs_S128"]
        lines = ["# 内側の fold 別の差（外側の評価の前に凍結）", "",
                 f"- 探索：{search_folder}。J̄ = 探索の反復 3 の J(h*) の平均。Δ_inner = J̄_構造 − J̄_S128（fold ごと）。全部の対は inner_fold_delta.csv。",
                 "- 外側の評価（outer_evaluation_128.inner_outer_agreement）が、この表の符号と外側の Δ の符号の一致を数える。外側 held の観測・性能は使っていない。",
                 "", "## S128 との差の負の fold の数（4 つ中）", "", "```",
                 main_rows.groupby(oe.CONDITION + ["structure_b"]).delta_inner.apply(lambda x: int((x < 0).sum())).unstack("structure_b").to_string(),
                 "```"]
        open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(folder)


if __name__ == "__main__":
    main(sys.argv[1])
