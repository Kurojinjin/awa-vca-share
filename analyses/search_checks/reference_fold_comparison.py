"""案 B main の参照（A3 + DE、16 fold × seed 20261221）と、本評価の 64 開始点の最良との fold ごとの比較（診断だけ。判定には入れない。2026-12-10）。

入力：analyses/search_checks/reference.py の結果フォルダ（--datasets fig5_b --models main --outer-folds 1 2 3 4）と、
     analyses/search_checks/coverage.py の案 B の結果フォルダ（endpoints.csv、64 開始点）。
指標（fold ごと、有効な終点だけ）：
    L_64 = 64 開始点の学習損失の最小、L_ref = 参照（A3・B）の最小、gain_ref = (L_64 − L_ref) / L_64（正 = 参照のほうが良い）。
    g_4 = (L_4 − L_64) / L_4（L_4 = 先頭 4 開始点の最小。sufficiency_summary の g と同じ）。improved = g_4 ≥ 1 %（11.9 の「改善した仕事」）。
保存：folds.csv、REPORT.md、config.json。
使い方：python -m analyses.search_checks.reference_fold_comparison --reference <参照の結果フォルダ> --coverage results/2026-12-10/search_coverage_check/001203
"""
import argparse
import json
import os
import sys

import pandas as pd

from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

SEED = 20261221
IMPROVED = 0.01
KEYS = ["split_set", "outer_fold"]


def best_losses(coverage: pd.DataFrame) -> pd.DataFrame:
    """64 開始点の endpoints（main、seed 20261221、有効）→ fold ごとの L_4・L_64・g_4。"""
    h = coverage[(coverage.model == "main") & (coverage.seed == SEED) & coverage.valid]
    rows = []
    for key, g in h.groupby(KEYS):
        l4, l64 = g[g.start < 4].loss.min(), g.loss.min()
        rows.append(dict(zip(KEYS, key), n_valid=len(g), loss_4=l4, loss_64=l64, g_4=(l4 - l64) / l4))
    return pd.DataFrame(rows)


def compare(reference: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    ref = reference[reference.valid].groupby(KEYS + ["method"]).loss.min().unstack("method").rename(columns=dict(A3="loss_a3", B="loss_b")).reset_index()
    table = best_losses(coverage).merge(ref, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if (table._merge != "both").any() or len(table) != 16:
        raise ValueError(f"fold がそろわない:\n{table[KEYS + ['_merge']]}")
    table = table.drop(columns="_merge")
    table["loss_ref"] = table[["loss_a3", "loss_b"]].min(axis=1)
    table["gain_ref"] = (table.loss_64 - table.loss_ref) / table.loss_64
    table["improved"] = table.g_4 >= IMPROVED
    return table


def summary(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in [("全 fold", table), ("g_4 ≥ 1 % の fold", table[table.improved]), ("g_4 < 1 % の fold", table[~table.improved])]:
        rows.append(dict(group=name, n_folds=len(g), n_ref_better_1pct=int((g.gain_ref >= IMPROVED).sum()), gain_ref_median=g.gain_ref.median(), gain_ref_max=g.gain_ref.max()))
    return pd.DataFrame(rows)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True, help="reference.py の結果フォルダ（案 B main、16 fold）")
    parser.add_argument("--coverage", required=True, help="coverage.py の案 B の結果フォルダ")
    args = parser.parse_args(argv[1:])
    reference = pd.read_csv(os.path.join(args.reference, "endpoints.csv"))
    coverage = pd.read_csv(os.path.join(args.coverage, "endpoints.csv"))
    if set(reference.dataset) != {"fig5_b"} or set(reference.model) != {"main"}:
        raise ValueError("参照は案 B main だけのフォルダを渡す")
    table = compare(reference, coverage)
    totals = summary(table)
    with run_folder("search_reference_fold_comparison", "案 B main：参照（A3 + DE、16 fold）と 64 開始点の最良の fold ごとの比較（診断）") as out:
        table.to_csv(os.path.join(out, "folds.csv"), index=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join([
                "# 案 B main：参照と 64 開始点の最良の fold ごとの比較（診断）", "",
                f"- 入力：参照 {args.reference}、64 開始点 {args.coverage}（main、seed {SEED}、有効な終点）。",
                "- gain_ref = (L_64 − L_ref) / L_64（正 = 参照のほうが学習損失が小さい）。g_4 = (L_4 − L_64) / L_4。improved = g_4 ≥ 1 %。",
                "- 診断だけ：参照の解は判定に入れない（docs/current/search_coverage_check_plan.md 11.9 の決定 2）。p 値・区間は出さない。", "",
                "## まとめ", "", markdown_table(totals, 4), "",
                "## fold ごと", "", markdown_table(table, 5), ""]))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(args=vars(args), seed=SEED, improved=IMPROVED,
                           sha256={p: data.file_sha256(p) for p in ["analyses/search_checks/reference_fold_comparison.py", os.path.join(args.reference, "endpoints.csv"),
                                                                     os.path.join(args.coverage, "endpoints.csv")]}), f, indent=1, ensure_ascii=False)
        print(out)
        print(markdown_table(totals, 4))
        print(markdown_table(table, 5))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
