"""上位候補の再採点（v_search_rescore.py）の後の、構造差と予測 0 との差の表（2026-11-12 の利用者の決定）。rescore.csv を読むだけ。

代表候補は選択時の rank_select = 1 に固定する（再採点の順位で選び直さない）。
表：
  structure_diffs.csv  同じ範囲の 各構造 − S128 と T128-both − T128。選択用・診断用の seed 集合それぞれの J_N 差と濃度別の N0 差、
                       負・正・同値の濃度の数
  zero_diffs.csv       各代表候補 − 予測 0（探索フォルダの references.csv の保存値）の濃度別の N0 差。負・正・同値の数
  top_summary.csv      範囲・構造ごとの上位候補群：重複処理後の候補数、診断用 J_N の最小・中央値・最大、代表候補の診断用 J_N と再採点順位
                       （候補群の記述にとどめる。新しい代表候補にしない。信頼区間や有意性の判定に使わない）
  REPORT.md（表だけ）
使い方：python rescore_structure_tables.py <再採点の結果フォルダ> <探索の結果フォルダ>
"""
import os
import sys

import pandas as pd

from awa_vca.output import run_folder

CONCENTRATIONS = ["-9", "-8", "-6", "-5"]
SEED_SETS = ["select", "rescore"]
COMPARISONS = [("S256", "S128"), ("T128-tied", "S128"), ("T128", "S128"), ("T128-both", "S128"), ("T128-both", "T128")]


def sign_counts(values: list) -> dict:
    return dict(n_negative=sum(v < 0 for v in values), n_positive=sum(v > 0 for v in values), n_equal=sum(v == 0 for v in values))


def representatives(rescore: pd.DataFrame) -> pd.DataFrame:
    rep = rescore[rescore.rank_select == 1]
    if rep.duplicated(["series", "structure"]).any() or not rep.representative.all():
        raise ValueError("rank_select = 1 の行が範囲・構造ごとに 1 つでない、または representative の印と合わない")
    return rep.set_index(["series", "structure"])


def structure_diffs(rep: pd.DataFrame) -> pd.DataFrame:
    """a − b（同じ範囲）。seed 集合ごとに J_N と濃度別の N0 の差。"""
    rows = []
    for series in rep.index.get_level_values("series").unique():
        for a, b in COMPARISONS:
            ra, rb = rep.loc[(series, a)], rep.loc[(series, b)]
            for s in SEED_SETS:
                d = {f"n0_c{c}_diff": ra[f"n0_{s}_c{c}"] - rb[f"n0_{s}_c{c}"] for c in CONCENTRATIONS}
                rows.append(dict(series=series, comparison=f"{a} − {b}", seed_set=s, j_diff=ra[f"j_{s}"] - rb[f"j_{s}"], **d,
                                 **sign_counts(list(d.values()))))
    return pd.DataFrame(rows)


def zero_diffs(rep: pd.DataFrame, zero: pd.Series) -> pd.DataFrame:
    """代表候補 − 予測 0 の濃度別の N0 差（予測 0 は seed に依存しない）。"""
    rows = []
    for (series, structure), r in rep.iterrows():
        for s in SEED_SETS:
            d = {f"n0_c{c}_diff": r[f"n0_{s}_c{c}"] - zero[f"n0_c{c}"] for c in CONCENTRATIONS}
            rows.append(dict(series=series, structure=structure, seed_set=s, **{f"n0_c{c}": r[f"n0_{s}_c{c}"] for c in CONCENTRATIONS},
                             **d, **sign_counts(list(d.values()))))
    return pd.DataFrame(rows)


def top_summary(rescore: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (series, structure), g in rescore.groupby(["series", "structure"], sort=False):
        rep = g[g.rank_select == 1].iloc[0]
        rows.append(dict(series=series, structure=structure, n_candidates=len(g),
                         j_rescore_min=g.j_rescore.min(), j_rescore_median=g.j_rescore.median(), j_rescore_max=g.j_rescore.max(),
                         representative_j_select=rep.j_select, representative_j_rescore=rep.j_rescore,
                         representative_rank_rescore=int(rep.rank_rescore)))
    return pd.DataFrame(rows)


def main(rescore_folder: str, search_folder: str) -> None:
    rescore = pd.read_csv(os.path.join(rescore_folder, "rescore.csv"))
    refs = pd.read_csv(os.path.join(search_folder, "references.csv"))
    zero = refs[refs.reference == "zero"]
    if len(zero) != 1:
        raise ValueError("references.csv に予測 0 の行が 1 つでない")
    rep = representatives(rescore)
    tables = dict(structure_diffs=structure_diffs(rep), zero_diffs=zero_diffs(rep, zero.iloc[0]), top_summary=top_summary(rescore))
    with run_folder("rescore_structure_tables", f"再採点の構造差・予測 0 との差・上位候補群の表（{rescore_folder}）") as out:
        for name, t in tables.items():
            t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        lines = ["# 再採点の構造差・予測 0 との差・上位候補群（表だけ）", "",
                 f"- 再採点：{rescore_folder}。探索：{search_folder}。rescore.csv と references.csv を読むだけ。",
                 "- 代表候補は選択時の rank_select = 1 に固定（再採点の順位で選び直さない）。select は選択用 seed、rescore は診断用 seed 20261124〜20261133。",
                 "- 予測 0 は references.csv の保存値（seed に依存しない）。",
                 "- top_summary の診断用 J_N の最小は候補群の記述で、新しい代表候補ではない。上位候補群の幅は信頼区間・有意性の判定に使わない。", ""]
        for name, t in tables.items():
            lines += [f"## {name}", "", "```", t.to_string(), "```", ""]
        open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
