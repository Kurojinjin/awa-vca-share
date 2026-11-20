"""範囲と予算の診断（range_budget_diagnostics.py）と条件付きの断面（conditional_sections.py）の検証（docs/structure_search_128_revision_plan.md 7 節）。

合成データ・小さなノード数の小さな探索（current・wide、S128・T128、反復 1、fold 0・1、n_init 8、予算 12・16）を tmp_path に作って確かめる。実データは読まない。
値は、探索の記録（structure_search_128.method_rows で読む）から、ここで別に手計算した値と比べる。
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import conditional_sections as cs
import range_budget_diagnostics as rbd
import structure_search_128 as ss
from awa_vca import nested_selection as ns
from awa_vca.nested_selection import STRUCTURES

N_INIT, BUDGETS = 8, [12, 16]
TEST_GRID = [10 ** (j / 2) for j in range(-6, 5)]
N_BETA = len(TEST_GRID)
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]
SMALL = {"S128": 16, "S256": 24, "T128-tied": 16, "T128": 16, "T128-both": 16}
USED = ["S128", "T128"]
FOLDS = [0, 1]
LEAK = ("alpha", "alpha_s", "alpha_v")


@pytest.fixture(autouse=True)
def small_structures(monkeypatch):
    """ノード数を小さくして速くする（構造の名前・種類・簡潔さの順はそのまま）。fork した子プロセスにも引き継がれる。"""
    for name, n in SMALL.items():
        monkeypatch.setitem(STRUCTURES, name, (STRUCTURES[name][0], n))


def synthetic(seed: int = 0, per: int = 4) -> tuple:
    """合成の V (recordings, 600) と log10_c。濃度ごとに振幅が違う山にノイズ。"""
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    bump = ((t >= 200) & (t < 400)) * (1 - np.exp(-(t - 200).clip(0) / 15)) * np.exp(-(t - 200).clip(0) / 120)
    log10_c = np.repeat(CONCENTRATIONS, per)
    return (log10_c + 10)[:, None] * 0.5 * bump[None] + 0.05 * rng.standard_normal((len(log10_c), 600)), log10_c


def write_plan(folder: str) -> None:
    """prepare 相当の plan.json（系列・構造・反復・予算・n_init・格子・範囲）と streams/。"""
    os.makedirs(os.path.join(folder, "streams"), exist_ok=True)
    spaces = {s: {t: ns.search_space(k, v["range"]) for t, (k, _) in STRUCTURES.items()} for s, v in ss.SERIES.items()}
    plan = dict(plan=ss.PLAN, n_init=N_INIT, series={s: dict(range=v["range"], budgets=BUDGETS) for s, v in ss.SERIES.items()},
                structures=list(STRUCTURES), reps=[1, 2, 3], spaces=spaces, betas=TEST_GRID, beta_grid_sha256=ns.grid_sha256(TEST_GRID))
    with open(os.path.join(folder, "plan.json"), "w") as f:
        json.dump(plan, f)


@pytest.fixture(scope="module")
def search_folder(tmp_path_factory):
    """小さな探索：current・wide × S128・T128 × 反復 1 × fold 0・1、Sobol と TPE、n_init 8、予算 12・16。"""
    original = dict(STRUCTURES)
    for name, n in SMALL.items():                                      # モジュールの fixture は、関数ごとの縮小より先に作られる
        STRUCTURES[name] = (STRUCTURES[name][0], n)
    try:
        voltage, log10_c = synthetic()
        folder = str(tmp_path_factory.mktemp("search"))
        write_plan(folder)
        for series in ss.SERIES:
            for structure in USED:
                ss.run_sobol_job(folder, series, structure, 1, FOLDS, BUDGETS, voltage, log10_c)
                for fold in FOLDS:
                    ss.run_tpe_job(folder, series, structure, 1, fold, N_INIT, BUDGETS, voltage, log10_c)
    finally:
        STRUCTURES.clear()
        STRUCTURES.update(original)
    return folder


def tree_hashes(folder: str) -> dict:
    """フォルダの下の全ファイルの {相対パス: sha256}。"""
    out = {}
    for directory, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(directory, name)
            out[os.path.relpath(path, folder)] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return out


def diagnose(folder: str, out: str) -> None:
    rbd.diagnose(folder, out, USED, [1], FOLDS, BUDGETS)


@pytest.fixture(scope="module")
def diagnosed(search_folder, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("diagnostics"))
    before = tree_hashes(search_folder)
    diagnose(search_folder, out)
    return dict(out=out, unchanged=before == tree_hashes(search_folder))


def table(diagnosed, name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(diagnosed["out"], f"{name}.csv"), float_precision="round_trip")


def series_rows(folder, series, structure, method, fold) -> list:
    """探索の記録を structure_search_128.method_rows で読む（診断のコードとは別の経路）。"""
    return ss.method_rows(folder, series, structure, 1, method, fold)


def cells():
    """(系列, 構造, 方法, fold, 予算) の全組。"""
    return [(s, t, m, f, b) for s in ss.SERIES for t in USED for m in ("sobol", "tpe") for f in FOLDS for b in BUDGETS]


def pick(df: pd.DataFrame, series, structure, method, fold, budget=None) -> pd.DataFrame:
    mask = (df.series == series) & (df.structure == structure) & (df.method == method) & (df.fold == fold)
    return df[mask] if budget is None else df[mask & (df.budget == budget)]


def top10(j: list) -> list:
    """J の小さい順の上位 10 点の位置（同値は先の点）。"""
    return sorted(range(len(j)), key=lambda i: (j[i], i))[:10]


# ---------------------------------------------------------------- 1. 完全性
def completeness_of(folder: str) -> dict:
    plan, betas, sha = rbd.load_plan(folder)
    keys = rbd.expected_keys(plan, USED, [1], FOLDS)
    streams = {k: rbd.load_stream(folder, k) for k in keys}
    return {k: rbd.completeness_row(k, streams, sha, len(betas), N_INIT, BUDGETS) for k in keys}


def test_complete_search_is_all_complete(search_folder, diagnosed):
    completeness = table(diagnosed, "completeness")
    assert len(completeness) == 2 * 2 * 1 * 2 * 2 and (completeness.state == "完全").all()
    assert (completeness[completeness.method == "sobol"].expected_records == 16).all()
    assert (completeness[completeness.method == "tpe"].expected_records == 8).all()
    assert (completeness.n_missing == 0).all() and (completeness.n_duplicate == 0).all() and completeness.sequence_ok.all()
    assert (completeness.n_snapshot_low == 1).all() and (completeness.n_snapshot_high == 1).all() and (completeness.n_snapshot_other == 0).all()
    assert (completeness.n_selection_mismatch == 0).all() and (completeness.n_hash_mismatch == 0).all()
    assert "完全でない" not in open(os.path.join(diagnosed["out"], "REPORT.md")).read()


def rewrite(path: str, change) -> None:
    """jsonl の行の list に change を適用して書き戻す（tmp のコピーだけに使う）。"""
    with open(path) as f:
        lines = f.read().splitlines()
    lines = change(lines)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def drop_line(lines: list) -> list:
    return lines[:2] + lines[3:]


def drop_last(lines: list) -> list:
    return lines[:-1]


def duplicate_last(lines: list) -> list:
    return lines + [lines[-1]]


def change_hash(lines: list) -> list:
    record = json.loads(lines[4])
    record["beta_grid_sha256"] = "0" * 64
    return lines[:4] + [json.dumps(record)] + lines[5:]


def drop_snapshot(lines: list) -> list:
    return lines[:1]


@pytest.mark.parametrize("method, name, change, state, column, value", [
    ("sobol", "evaluations.jsonl", drop_line, "不足", "n_missing", 1),
    ("tpe", "evaluations.jsonl", drop_line, "不足", "n_missing", 1),
    ("sobol", "evaluations.jsonl", duplicate_last, "余剰", "n_duplicate", 1),
    ("sobol", "evaluations.jsonl", change_hash, "不整合", "n_hash_mismatch", 1),
    ("tpe", "selections.jsonl", drop_snapshot, "不整合", "n_snapshot_high", 0),
])
def test_completeness_detects_damage(search_folder, tmp_path, method, name, change, state, column, value):
    folder = str(tmp_path / "copy")
    shutil.copytree(search_folder, folder)
    key = ("current", "S128", 1, method, 0)
    rewrite(os.path.join(ss.stream_dir(folder, *key), name), change)
    rows = completeness_of(folder)
    assert rows[key]["state"] == state and rows[key][column] == value
    unrelated = [r for k, r in rows.items() if k[:2] + k[4:] != key[:2] + key[4:]]            # TPE は同じ構造・fold の Sobol の最初の n_init 点を使うので、その 2 本は除く
    assert unrelated and all(r["state"] == "完全" for r in unrelated)


def test_selection_that_disagrees_with_records_is_inconsistent(search_folder, tmp_path):
    folder = str(tmp_path / "copy")
    shutil.copytree(search_folder, folder)
    key = ("wide", "T128", 1, "sobol", 1)
    path = os.path.join(ss.stream_dir(folder, *key), "selections.jsonl")

    def change(lines):
        record = json.loads(lines[0])
        record["j"] = record["j"] + 1e-6
        return [json.dumps(record)] + lines[1:]

    rewrite(path, change)
    row = completeness_of(folder)[key]
    assert row["state"] == "不整合" and row["n_selection_mismatch"] == 1


def test_wrong_j_beta_length_is_inconsistent(search_folder, tmp_path):
    folder = str(tmp_path / "copy")
    shutil.copytree(search_folder, folder)
    key = ("current", "T128", 1, "sobol", 0)

    def change(lines):
        record = json.loads(lines[0])
        record["j_beta"] = record["j_beta"][:-1]
        return [json.dumps(record)] + lines[1:]

    rewrite(os.path.join(ss.stream_dir(folder, *key), "evaluations.jsonl"), change)
    row = completeness_of(folder)[key]
    assert row["state"] == "不整合" and row["n_j_beta_wrong_length"] == 1


def test_diagnose_stops_after_writing_completeness_when_incomplete(search_folder, tmp_path):
    folder, out = str(tmp_path / "copy"), str(tmp_path / "out")
    shutil.copytree(search_folder, folder)
    os.makedirs(out)
    rewrite(os.path.join(ss.stream_dir(folder, "wide", "S128", 1, "sobol", 0), "evaluations.jsonl"), drop_last)
    with pytest.raises(ValueError, match="完全でない stream が 1 本"):
        diagnose(folder, out)
    assert sorted(os.listdir(out)) == ["REPORT.md", "completeness.csv", "events.csv"]
    states = pd.read_csv(os.path.join(out, "completeness.csv")).state
    assert states.value_counts().to_dict() == {"完全": 15, "不足": 1}
    assert "以降の表は作っていない" in open(os.path.join(out, "REPORT.md")).read()


def test_unreadable_record_stops(search_folder, tmp_path):
    folder, out = str(tmp_path / "copy"), str(tmp_path / "out")
    shutil.copytree(search_folder, folder)
    os.makedirs(out)
    rewrite(os.path.join(ss.stream_dir(folder, "current", "S128", 1, "sobol", 0), "evaluations.jsonl"), lambda lines: lines[:3] + ["{壊れた"] + lines[4:])
    with pytest.raises(json.JSONDecodeError):
        diagnose(folder, out)


def test_unexpected_stream_folders_are_listed(search_folder):
    plan, _, _ = rbd.load_plan(search_folder)
    keys = rbd.expected_keys(plan, ["S128"], [1], FOLDS)
    unexpected = rbd.unexpected_stream_folders(search_folder, keys)
    assert len(unexpected) == 8 and all("T128" in name for name in unexpected)


def test_arguments_are_checked(search_folder):
    plan, _, _ = rbd.load_plan(search_folder)
    rbd.check_arguments(plan, USED, [1], FOLDS, BUDGETS)
    for budgets in ([8, 16], [16, 12], [12, 16, 20]):
        with pytest.raises(ValueError, match="budgets"):
            rbd.check_arguments(plan, USED, [1], FOLDS, budgets)
    with pytest.raises(ValueError, match="plan.json の範囲"):
        rbd.check_arguments(plan, USED, [9], FOLDS, BUDGETS)


# ---------------------------------------------------------------- 2. イベント
def test_events_count_from_events_jsonl_and_trial_shift():
    rows = [dict(logical_evaluation=n, optuna_trial_number=n - 1 + shift) for n, shift in ((9, 0), (10, 1), (11, 1), (12, 3))]
    events = [dict(event="実行中のまま残った試行を片付けた", completed_from_record=[10], failed_without_record=[8, 9]),
              dict(event="残っていた journal のロックを消した", lock_target="/x/journal.log"),
              dict(event="実行中のまま残った試行を片付けた", completed_from_record=[], failed_without_record=[12])]
    row = rbd.event_row(("wide", "T128", 1, "tpe", 0), dict(rows=rows, events=events))
    assert (row["n_events"], row["failed_without_record"], row["completed_from_record"], row["journal_lock_removed"]) == (3, 3, 1, 1)
    assert row["max_trial_shift"] == 3 and row["n_shifted_records"] == 3
    sobol = rbd.event_row(("wide", "T128", 1, "sobol", 0), dict(rows=[], events=[]))
    assert sobol["n_events"] == 0 and sobol["max_trial_shift"] is None


def test_events_of_uninterrupted_search_are_zero(diagnosed):
    events = table(diagnosed, "events")
    assert len(events) == 16 and (events[["n_events", "failed_without_record", "completed_from_record", "journal_lock_removed"]] == 0).all().all()
    assert (events[events.method == "tpe"].max_trial_shift == 0).all() and events[events.method == "sobol"].max_trial_shift.isna().all()


# ---------------------------------------------------------------- 3〜10. 表の値（記録から別に手計算）
def test_selections_match_records(search_folder, diagnosed):
    selections = table(diagnosed, "selections")
    assert len(selections) == 32
    for series, structure, method, fold, budget in cells():
        rows = series_rows(search_folder, series, structure, method, fold)
        j = [r["j"] for r in rows[:budget]]
        best = rows[j.index(min(j))]
        row = pick(selections, series, structure, method, fold, budget).iloc[0]
        assert row.j == min(j) and row.logical_evaluation == best["trial"] and row.beta_index == best["beta_index"] and row.beta == best["beta"]
        assert json.loads(row.params) == best["params"] and json.loads(row.z) == best["z"]
        assert bool(row.beta_at_edge) == (best["beta_index"] in (0, N_BETA - 1)) and row.n_beta == N_BETA


def test_current_vs_wide_is_same_budget_difference(search_folder, diagnosed):
    table_ = table(diagnosed, "current_vs_wide")
    assert len(table_) == 2 * 2 * 2 * 2                                              # 構造 × 方法 × fold × 予算
    for structure in USED:
        for method in ("sobol", "tpe"):
            for fold in FOLDS:
                for budget in BUDGETS:
                    j = {s: min(r["j"] for r in series_rows(search_folder, s, structure, method, fold)[:budget]) for s in ss.SERIES}
                    row = table_[(table_.structure == structure) & (table_.method == method) & (table_.fold == fold) & (table_.budget == budget)].iloc[0]
                    assert (row.j_current, row.j_wide) == (j["current"], j["wide"]) and row.wide_minus_current == j["wide"] - j["current"]


def test_budget_improvement_is_best_so_far(search_folder, diagnosed):
    improvement = table(diagnosed, "budget_improvement")
    assert len(improvement) == 16
    for series, structure, method, fold, _ in cells():
        j = [r["j"] for r in series_rows(search_folder, series, structure, method, fold)]
        row = pick(improvement, series, structure, method, fold).iloc[0]
        assert (row.best_j_start, row.best_j_low, row.best_j_high) == (min(j[:8]), min(j[:12]), min(j[:16]))
        assert row.relative_improvement == (min(j[:12]) - min(j[:16])) / min(j[:12]) and (row.n_start, row.budget_low, row.budget_high) == (8, 12, 16)
        assert row.best_j_start >= row.best_j_low >= row.best_j_high


def test_boundary_counts_top_points(search_folder, diagnosed):
    boundary = table(diagnosed, "boundary")
    total = 0
    for series, structure, method, fold, budget in cells():
        rows = series_rows(search_folder, series, structure, method, fold)[:budget]
        top = top10([r["j"] for r in rows])
        names = list(rows[0]["params"])
        for i, name in enumerate(names):
            row = pick(boundary, series, structure, method, fold, budget)
            row = row[row.variable == name].iloc[0]
            assert row.n_upper == sum(rows[k]["z"][i] > 0.95 for k in top) and row.n_lower == sum(rows[k]["z"][i] < 0.05 for k in top) and row.n_top == 10
            total += 1
    assert len(boundary) == total == 2 * 2 * 2 * 2 * (2 + 4)                              # 系列 × 方法 × fold × 予算 × 構造ごとの変数（S128 は 2、T128 は 4）の和


def test_top_points_follow_boundary_count_rule():
    j = np.array([3.0, 1.0, 1.0, 2.0, 5.0, 0.5, 9.0, 8.0, 7.0, 6.0, 4.0, 1.0])
    z = np.linspace(0.0, 1.0, len(j))[:, None]
    top = rbd.top_points(j)
    assert list(top) == top10(list(j)) and list(top[:4]) == [5, 1, 2, 11]                # 同値は先の点
    counts = ns.boundary_count(z, j)
    assert counts["per_variable"][0] == (z[top] > 0.95).sum() and counts["per_variable_lower"][0] == (z[top] < 0.05).sum()


def test_region_flags_definitions():
    flags = rbd.region_flags(dict(alpha_s=0.005, alpha_v=0.5, input_scale=3.0, inter_scale=0.02))
    assert flags == dict(alpha_below_0p01=True, input_below_0p01=False, input_above_1=True, input_above_3=False,
                         inter_below_0p03=True, inter_above_1=False, inter_above_3=False)
    flags = rbd.region_flags(dict(alpha=0.5, input_scale=0.005))
    assert flags == dict(alpha_below_0p01=False, input_below_0p01=True, input_above_1=False, input_above_3=False)
    assert rbd.region_flags(dict(alpha=0.01, input_scale=1.0, inter_scale=3.0))["alpha_below_0p01"] is False         # 境界は含まない
    assert rbd.region_flags(dict(alpha=0.01, input_scale=3.0, inter_scale=3.0)) == dict(
        alpha_below_0p01=False, input_below_0p01=False, input_above_1=True, input_above_3=False, inter_below_0p03=False, inter_above_1=True, inter_above_3=False)


def test_wide_regions_count_top_points_and_hstar(search_folder, diagnosed):
    regions, selections = table(diagnosed, "wide_regions"), table(diagnosed, "selections")
    assert len(regions) == 2 * 2 * 2 * 2 * 2 and set(regions.series) == {"wide"}             # 構造 × 方法 × fold × 予算 × 2 群
    for series, structure, method, fold, budget in [c for c in cells() if c[0] == "wide"]:
        rows = series_rows(search_folder, series, structure, method, fold)[:budget]
        top = [rows[k]["params"] for k in top10([r["j"] for r in rows])]
        star = [json.loads(pick(selections, series, structure, method, fold, budget).iloc[0].params)]
        for group, points in (("top10", top), ("h_star", star)):
            row = pick(regions, series, structure, method, fold, budget)
            row = row[row.group == group].iloc[0]
            assert row.n_points == len(points)
            assert row.alpha_below_0p01 == sum(any(p[k] < 0.01 for k in LEAK if k in p) for p in points)
            assert (row.input_below_0p01, row.input_above_1, row.input_above_3) == tuple(
                sum(test(p["input_scale"]) for p in points) for test in (lambda v: v < 0.01, lambda v: v > 1, lambda v: v > 3))
            if structure == "S128":
                assert np.isnan(row.inter_above_1)                                  # inter_scale が無い構造は空欄
            else:
                assert (row.inter_below_0p03, row.inter_above_1, row.inter_above_3) == tuple(
                    sum(test(p["inter_scale"]) for p in points) for test in (lambda v: v < 0.03, lambda v: v > 1, lambda v: v > 3))
    assert regions[regions.group == "top10"].n_points.eq(10).all() and regions[regions.group == "h_star"].n_points.eq(1).all()


def test_posthoc_subset_counts_points_in_current_box(search_folder, diagnosed):
    posthoc = table(diagnosed, "posthoc_subset")
    assert set(posthoc.series) == {"wide"} and posthoc.note.str.contains("同じ予算の直接の比較ではない").all()
    box = dict(alpha=(0.01, 1.0), alpha_s=(0.01, 1.0), alpha_v=(0.01, 1.0), input_scale=(0.01, 1.0), inter_scale=(0.03, 1.0))
    seen_some = False
    for series, structure, method, fold, budget in [c for c in cells() if c[0] == "wide"]:
        rows = series_rows(search_folder, series, structure, method, fold)[:budget]
        inside = [r["j"] for r in rows if all(box[k][0] <= v <= box[k][1] for k, v in r["params"].items())]
        row = pick(posthoc, series, structure, method, fold, budget).iloc[0]
        assert row.n_in_current_box == len(inside) and row.n_points == budget
        if inside:
            assert row.best_j_in_current_box == min(inside)
            seen_some = True
        else:
            assert np.isnan(row.best_j_in_current_box)
    assert seen_some


def test_in_current_box_includes_edges():
    assert rbd.in_current_box(dict(alpha_s=0.01, alpha_v=1.0, input_scale=1.0, inter_scale=0.03))
    assert not rbd.in_current_box(dict(alpha_s=0.0099, alpha_v=1.0, input_scale=1.0, inter_scale=0.03))
    assert not rbd.in_current_box(dict(alpha=0.5, input_scale=0.5, inter_scale=0.029))
    assert not rbd.in_current_box(dict(alpha=0.5, input_scale=1.01))


def test_beta_edges_count_evaluations_and_selections(search_folder, diagnosed):
    edges = table(diagnosed, "beta_edges")
    for series in ss.SERIES:
        for structure in USED:
            for method in ("sobol", "tpe"):
                own = [r for f in FOLDS for r in ss.read_records(os.path.join(ss.stream_dir(search_folder, series, structure, 1, method, f), "evaluations.jsonl"))]
                row = edges[(edges.series == series) & (edges.structure == structure) & (edges.method == method) & (edges.target == "evaluations")].iloc[0]
                assert (row.n, row.n_first, row.n_last) == (len(own), sum(r["beta_index"] == 0 for r in own), sum(r["beta_index"] == N_BETA - 1 for r in own))
                assert len(own) == (32 if method == "sobol" else 16)                  # TPE は共有の最初の n_init 点を含まない
                for budget in BUDGETS:
                    chosen = [min(series_rows(search_folder, series, structure, method, f)[:budget], key=lambda r: r["j"]) for f in FOLDS]
                    row = edges[(edges.series == series) & (edges.structure == structure) & (edges.method == method) & (edges.budget == budget)].iloc[0]
                    assert (row.target, row.n, row.n_first, row.n_last) == ("selection", 2, sum(r["beta_index"] == 0 for r in chosen), sum(r["beta_index"] == N_BETA - 1 for r in chosen))


def test_beta_edges_with_known_indices():
    rows = lambda indices: dict(rows=[dict(beta_index=i) for i in indices])
    streams = {("wide", "S128", 1, "sobol", 0): rows([0, 0, 3, 10]), ("wide", "S128", 1, "sobol", 1): rows([10, 5])}
    selections = pd.DataFrame([dict(series="wide", structure="S128", rep=1, method="sobol", fold=f, budget=12, beta_index=i) for f, i in ((0, 0), (1, 4))])
    edges = rbd.beta_edge_table(streams, list(streams), selections, 11)
    assert edges.target.tolist() == ["evaluations", "selection"] and edges.budget.isna().tolist() == [True, False] and edges.budget[1] == 12
    assert (edges.n.tolist(), edges.n_first.tolist(), edges.n_last.tolist()) == ([6, 2], [2, 1], [2, 0])


def test_structure_pairs_are_all_ten_with_signs(search_folder, diagnosed):
    pairs = table(diagnosed, "structure_pairs")
    assert len(pairs) == 2 * 2 * 2 * 1 * 2 and set(pairs.structure_a) == {"S128"} and set(pairs.structure_b) == {"T128"}
    selections = table(diagnosed, "selections")
    for row in pairs.itertuples():
        j = {t: selections[(selections.series == row.series) & (selections.method == row.method) & (selections.budget == row.budget) & (selections.fold == row.fold)
                           & (selections.structure == t)].j.iloc[0] for t in USED}
        assert row.j_a == j["S128"] and row.j_b == j["T128"] and row.b_minus_a == j["T128"] - j["S128"] and row.sign == np.sign(j["T128"] - j["S128"])
    signs = table(diagnosed, "structure_pair_signs")
    assert len(signs) == 2 * 2 * 2 and (signs.n_cells == 2).all()
    assert (signs.n_positive + signs.n_negative + signs.n_zero == signs.n_cells).all() and (signs.n_sign_agree == signs[["n_positive", "n_negative"]].max(axis=1)).all()


def test_structure_pairs_cover_all_ten_pairs():
    structures = list(STRUCTURES)
    rows = [dict(series="wide", method="tpe", budget=512, rep=r, fold=f, structure=t, j=0.1 * i + 0.01 * ((r + f + i) % 3 - 1))
            for r in (1, 2, 3) for f in range(4) for i, t in enumerate(structures)]
    pairs = rbd.structure_pair_table(pd.DataFrame(rows), structures)
    assert len(pairs) == 10 * 12 and pairs.groupby(["structure_a", "structure_b"]).size().eq(12).all()
    assert pairs.sign.eq(1).all()                                                       # 構造の番号が大きいほど J が 0.1 ずつ大きい（雑音は ±0.01）
    signs = rbd.structure_pair_signs(pairs)
    assert len(signs) == 10 and (signs.n_cells == 12).all() and (signs.n_sign_agree == 12).all()
    reversed_order = rbd.structure_pair_table(pd.DataFrame(rows), structures[::-1])           # 引数の順に依らず、a は STRUCTURES で前の（簡潔な）構造
    assert len(reversed_order) == 120 and reversed_order.sign.eq(1).all() and reversed_order.structure_a.isin(structures[:4]).all()
    zero = pd.DataFrame(dict(series="wide", method="tpe", budget=512, structure_a="A", structure_b="B", sign=[1, 1, -1, 0]))
    result = rbd.structure_pair_signs(zero).iloc[0]
    assert (result.n_positive, result.n_negative, result.n_zero, result.n_sign_agree) == (2, 1, 1, 2)


def test_report_has_definitions_and_counts_only(diagnosed):
    text = open(os.path.join(diagnosed["out"], "REPORT.md")).read()
    assert "外側 held の性能は扱わない" in text and "同じ予算の直接の比較ではない" in text and "structure_pair_signs.csv" in text
    assert "完全" in text and "n_sign_agree" in text and "解釈は書かない" in text


def test_diagnose_does_not_write_to_search_folder(diagnosed):
    assert diagnosed["unchanged"]


def test_main_writes_new_result_folder(search_folder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["range_budget_diagnostics.py", search_folder, "--structures", *USED, "--reps", "1", "--folds", "0", "1", "--budgets", "12", "16"])
    rbd.main()
    day = os.path.join("results", os.listdir("results")[0])
    folder = os.path.join(day, [d for d in os.listdir(day) if d.endswith("_range_budget_diagnostics")][0])
    assert {"config.json", "completeness.csv", "events.csv", "selections.csv", "REPORT.md"} <= set(os.listdir(folder))
    assert "完了" in open(os.path.join(day, "README.md")).read()
    config = json.load(open(os.path.join(folder, "config.json")))
    assert config["budgets"] == [12, 16] and config["search_folder"] == search_folder


# ---------------------------------------------------------------- 条件付きの断面
@pytest.fixture(scope="module")
def sections(search_folder, tmp_path_factory):
    """断面（S128・T128 × fold 0・1 × 予算 16 の h*、4 個）。h* の確認と断面の表を返す。fork した子プロセスは、縮小したノード数を引き継ぐ。"""
    original = dict(STRUCTURES)
    for name, n in SMALL.items():
        STRUCTURES[name] = (STRUCTURES[name][0], n)
    try:
        voltage, log10_c = synthetic()
        out = str(tmp_path_factory.mktemp("sections"))
        before = tree_hashes(search_folder)
        check, table_ = cs.compute_sections(search_folder, USED, [1], FOLDS, 16, voltage, log10_c, 2, out)
    finally:
        STRUCTURES.clear()
        STRUCTURES.update(original)
    return dict(check=check, table=table_, out=out, unchanged=before == tree_hashes(search_folder))


def test_hstar_j_is_recomputed_exactly(search_folder, sections):
    check = sections["check"]
    assert len(check) == 4 and check.j_equal.all()
    for row in check.itertuples():
        recorded = cs.load_selection(search_folder, row.structure, row.rep, row.fold, 16)
        assert row.j_recomputed == row.j_recorded == recorded["j"] and row.beta_index_recomputed == row.beta_index_recorded
    assert pd.read_csv(os.path.join(sections["out"], "hstar_check.csv")).j_equal.all()


def test_section_values_are_thirteen_log_spaced_points_in_the_wide_range(sections):
    table_ = sections["table"]
    assert len(table_) == (2 + 4) * 13 * 2
    wide = {"S128": ns.search_space("single", "wide"), "T128": ns.search_space("two", "wide")}
    for (structure, fold, axis), group in table_.groupby(["structure", "fold", "axis"]):
        lo, hi = wide[structure][axis]
        values = group.sort_values("point").value.to_numpy()
        assert list(group.sort_values("point").point) == list(range(13)) and values[0] == lo and values[-1] == hi
        assert np.allclose(np.diff(np.log(values)), np.log(hi / lo) / 12) and ((values >= lo) & (values <= hi)).all()
        if axis in LEAK:
            assert 1.0 in values                                                      # α は 1 を含む
    assert set(table_[table_.structure == "S128"].axis) == {"alpha", "input_scale"} and set(table_[table_.structure == "T128"].axis) == set(ns.search_space("two", "wide"))


def test_section_point_matches_independent_search_computation(search_folder, sections):
    """T128・fold 1 の inter_scale の点 5 を、探索の関数を直接呼んで求めた J と ==。他の変数は h* に固定されている。"""
    voltage, log10_c = synthetic()
    selection = cs.load_selection(search_folder, "T128", 1, 1, 16)
    row = sections["table"].query("structure == 'T128' and fold == 1 and axis == 'inter_scale' and point == 5").iloc[0]
    params = dict(selection["params"], inter_scale=row.value)
    train3 = [c for c in CONCENTRATIONS if c != CONCENTRATIONS[1]]
    betas = TEST_GRID
    record = ss.fold_record(dict(series="wide", method="tpe", structure="T128", rep=1, fold=1), 1, params, ns.params_to_unit(params, ns.search_space("two", "wide")),
                            ss.point_states("T128", params, train3), voltage, log10_c, betas, ns.grid_sha256(betas), {})
    assert row.j == record["j"] and row.beta_index == record["beta_index"] and json.loads(row.j_beta) == record["j_beta"].tolist()
    assert row.hstar_value == selection["params"]["inter_scale"] and row.hstar_j == selection["j"]


def test_sections_do_not_write_to_search_folder(sections):
    assert sections["unchanged"]


def test_sections_stop_when_hstar_j_differs_from_record(search_folder, tmp_path):
    folder, out = str(tmp_path / "copy"), str(tmp_path / "out")
    shutil.copytree(search_folder, folder)
    os.makedirs(out)

    def change(lines):
        record = json.loads(lines[1])
        record["j"] = record["j"] * (1 + 1e-12)
        return lines[:1] + [json.dumps(record)]

    rewrite(os.path.join(ss.stream_dir(folder, "wide", "S128", 1, "tpe", 0), "selections.jsonl"), change)
    voltage, log10_c = synthetic()
    with pytest.raises(ValueError, match="h\\* の J が記録と一致しない: 1 / 4"):
        cs.compute_sections(folder, USED, [1], FOLDS, 16, voltage, log10_c, 2, out)
    assert os.listdir(out) == ["hstar_check.csv"]                                      # 断面は計算していない


def test_sections_require_exactly_one_selection_and_a_valid_grid(search_folder, tmp_path):
    with pytest.raises(ValueError, match="予算 999 の選択が 0 個"):
        cs.load_selection(search_folder, "S128", 1, 0, 999)
    folder, out = str(tmp_path / "copy"), str(tmp_path / "out")
    shutil.copytree(search_folder, folder)
    os.makedirs(out)
    plan = json.load(open(os.path.join(folder, "plan.json")))
    plan["betas"][3] *= 1.5
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"))
    voltage, log10_c = synthetic()
    with pytest.raises(ValueError, match="beta_grid_sha256"):
        cs.compute_sections(folder, USED, [1], FOLDS, 16, voltage, log10_c, 2, out)
    assert os.listdir(out) == []


def test_sections_main_writes_new_result_folder(search_folder, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cs, "load_train", synthetic)
    monkeypatch.setattr(sys, "argv", ["conditional_sections.py", search_folder, "--budget", "16", "--structures", "S128", "--reps", "1", "--folds", "0", "--workers", "2"])
    cs.main()
    day = os.path.join("results", os.listdir("results")[0])
    folder = os.path.join(day, [d for d in os.listdir(day) if d.endswith("_conditional_sections")][0])
    assert {"config.json", "hstar_check.csv", "sections.csv", "REPORT.md"} <= set(os.listdir(folder))
    assert len(pd.read_csv(os.path.join(folder, "sections.csv"))) == 2 * 13
    assert "完了" in open(os.path.join(day, "README.md")).read() and "== で一致：1 / 1" in open(os.path.join(folder, "REPORT.md")).read()
