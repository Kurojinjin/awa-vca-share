"""本探索（内側の得点だけ）の報告用の要約表。第 3 層の 2 つの結果フォルダを読むだけで、再計算はしない。

使い方（リポジトリの根から）:
    python search_inner_summary.py results/2026-11-11/184526_range_budget_diagnostics results/2026-11-11/184605_conditional_sections

出力（新しい結果フォルダ）：inner_j_by_rep.csv、wide_minus_current.csv、wide_minus_current_by_fold.csv、budget_improvement.csv、
boundary_top10.csv、wide_regions.csv、posthoc_box.csv、beta_edges.csv、pair_signs.csv、section_shapes.csv。
すべて記述の集計。外側 held の性能は含まない。
"""
import os
import sys

import pandas as pd

from awa_vca.output import run_folder

LAST_BETA = 34


def count_sign(x: pd.Series) -> pd.Series:
    """差の符号の数と、中央値・最小・最大。"""
    return pd.Series(dict(n_negative=(x < 0).sum(), n_positive=(x > 0).sum(), n_zero=(x == 0).sum(),
                          median=x.median(), min=x.min(), max=x.max()))


def section_shape(t: pd.DataFrame) -> pd.Series:
    """1 つの h* と軸の断面：J(点)/J(h*) − 1 で、h* より低い点の有無、最小の点の番号、1%・5% 以内の点の数、β* が格子の端の点の数。"""
    t = t.sort_values("point")
    r = t.j / t.hstar_j.iloc[0] - 1
    return pd.Series(dict(any_below=bool((r < 0).any()), max_drop=float(-r.min()) if (r < 0).any() else 0.0,
                          min_point=int(t.point.iloc[r.values.argmin()]), n_within_1pct=int((r <= 0.01).sum()),
                          n_within_5pct=int((r <= 0.05).sum()), max_rise=float(r.max()),
                          n_beta_edge=int(t.beta_index.isin([0, LAST_BETA]).sum())))


def main(diag: str, sections_folder: str) -> None:
    sel = pd.read_csv(os.path.join(diag, "selections.csv"))
    cw = pd.read_csv(os.path.join(diag, "current_vs_wide.csv"))
    bi = pd.read_csv(os.path.join(diag, "budget_improvement.csv"))
    bd = pd.read_csv(os.path.join(diag, "boundary.csv"))
    wr = pd.read_csv(os.path.join(diag, "wide_regions.csv"))
    ph = pd.read_csv(os.path.join(diag, "posthoc_subset.csv"))
    be = pd.read_csv(os.path.join(diag, "beta_edges.csv"))
    ps = pd.read_csv(os.path.join(diag, "structure_pair_signs.csv"))
    sec = pd.read_csv(os.path.join(sections_folder, "sections.csv"))
    tables = {}
    tables["inner_j_by_rep"] = sel.groupby(["series", "structure", "method", "budget", "rep"]).j.mean().unstack("rep").reset_index()
    tables["wide_minus_current"] = cw.groupby(["structure", "method", "budget"]).wide_minus_current.apply(count_sign).unstack().reset_index()
    tables["wide_minus_current_by_fold"] = cw.groupby(["budget", "fold"]).wide_minus_current.apply(count_sign).unstack().reset_index()
    bi["improvement_start_to_low"] = (bi.best_j_start - bi.best_j_low) / bi.best_j_start
    tables["budget_improvement"] = bi.groupby(["series", "structure", "method"]).agg(
        n=("relative_improvement", "size"), n_zero_low_to_high=("relative_improvement", lambda x: (x == 0).sum()),
        median_low_to_high=("relative_improvement", "median"), max_low_to_high=("relative_improvement", "max"),
        n_over_1pct_low_to_high=("relative_improvement", lambda x: (x > 0.01).sum()),
        median_start_to_low=("improvement_start_to_low", "median")).reset_index()
    tables["boundary_top10"] = bd.groupby(["budget", "series", "structure", "method", "variable"])[["n_upper", "n_lower", "n_top"]].sum().reset_index()
    region_cols = [c for c in wr.columns if c.startswith(("alpha_", "input_", "inter_"))] + ["n_points"]
    tables["wide_regions"] = wr.groupby(["budget", "group", "structure", "method"])[region_cols].sum().reset_index()
    wide_sel = sel[sel.series == "wide"][["structure", "rep", "method", "fold", "budget", "j"]]
    m = ph.merge(wide_sel, on=["structure", "rep", "method", "fold", "budget"], validate="one_to_one")
    m["box_minus_hstar"] = m.best_j_in_current_box - m.j
    tables["posthoc_box"] = m.groupby(["budget", "structure", "method"]).agg(
        median_n_in_box=("n_in_current_box", "median"), n_hstar_in_box=("box_minus_hstar", lambda x: (x == 0).sum()),
        median_gap=("box_minus_hstar", "median"), max_gap=("box_minus_hstar", "max")).reset_index()
    tables["beta_edges"] = be
    tables["pair_signs"] = ps
    shapes = sec.groupby(["structure", "rep", "fold", "axis"])[["point", "j", "hstar_j", "beta_index"]].apply(section_shape).reset_index()
    tables["section_shapes"] = shapes
    with run_folder("search_inner_summary", f"本探索の内側の結果の要約表（{diag} と {sections_folder} を読むだけ）") as folder:
        for name, table in tables.items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        print(folder)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
