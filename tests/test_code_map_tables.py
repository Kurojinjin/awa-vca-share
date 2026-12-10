import ast
import pathlib

from code_map_tables import group_label, imported_names


def test_imported_names_covers_both_forms():
    tree = ast.parse("import analyses.coupled_fig1d.judgment\nfrom awa_vca import data\nfrom analyses.coupled_fig1d import search as cs\n")
    assert {"analyses.coupled_fig1d.judgment", "awa_vca", "awa_vca.data", "analyses.coupled_fig1d", "analyses.coupled_fig1d.search"} <= imported_names(tree)


def test_group_label_collapses_long_runs():
    runs = [pathlib.Path("results/2026-11-25/record_cv_inner", t) for t in ["001649", "005514", "012747", "020942"]]
    assert group_label(runs) == "2026-11-25/record_cv_inner/（4 実行 001649〜020942）"
    assert group_label(runs[:2]) == "2026-11-25/record_cv_inner/001649・005514"
