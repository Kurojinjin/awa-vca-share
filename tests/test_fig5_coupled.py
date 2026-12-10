"""Fig5AB の当てはめ直し（analyses/coupled_fig5/data.py・fig5_coupled_*.py）の小さな確認。

確かめること：分割の選び方（数・重複・inner_fold）、記録の読み込みの形と hash の照合、fold のデータ、read_inputs の照合（保存値と違えば止まる）、
帰無の 10⁻⁹ の関門の比（20/20、最大 V 0.73・Ca 0.95。計画書 8 節の主の確認の値）、仕事の数（探索 1,200・本評価 500）、設定が Fig1D と違うのは決めた項目だけ。
実データ（data/fig5_refit_recordings.csv の 117 記録と data/fig5_record_cv/splits.csv）を読む。
"""
import json

import numpy as np
import pandas as pd
import pytest

from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import evaluation as fe
from analyses.coupled_fig5 import judgment as fj
from analyses.coupled_fig5 import search as fs
from analyses.coupled_fig5 import data as fig5_data
from awa_vca.record_cv.data import load_splits

KEYS = [(s, o) for s in range(1, 6) for o in range(1, 5)]


def read(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def evaluation_config():
    return read("configs/fig5_coupled_evaluation.json")


@pytest.fixture(scope="module")
def loaded(evaluation_config):
    return fig5_data.load(evaluation_config["recordings"])


@pytest.fixture(scope="module")
def splits(evaluation_config):
    return load_splits(evaluation_config["splits"])


# ---------------------------------------------------------------- 分割
def test_all_splits_cover_117_without_overlap(splits, loaded):
    for key in KEYS:
        rows = fig5_data.fold_split(splits, loaded, key)
        assert len(rows) == 117 and rows.pair_id.is_unique
        train, evaluation = rows[rows.role == "outer_train"], rows[rows.role == "outer_eval"]
        assert len(train) + len(evaluation) == 117 and not set(train.pair_id) & set(evaluation.pair_id)
        assert 85 <= len(train) <= 90 and 27 <= len(evaluation) <= 32 and evaluation.inner_fold.isna().all()


def test_select_split_stops_on_duplicate_and_bad_inner_fold(splits):
    rows = splits[(splits.split_set == 1) & (splits.outer_fold == 1)]
    with pytest.raises(ValueError):                                              # 重複
        fig5_data.select_split(pd.concat([splits, rows.iloc[:1]], ignore_index=True), 1, 1)
    with pytest.raises(ValueError):                                              # 外側評価に inner_fold がある
        bad = splits.copy()
        index = bad[(bad.split_set == 1) & (bad.outer_fold == 1) & (bad.role == "outer_eval")].index[0]
        bad.loc[index, "inner_fold"] = 1
        fig5_data.select_split(bad, 1, 1)
    with pytest.raises(ValueError):                                              # Fig1D の分割表（64 行）は通らない
        fig5_data.select_split(load_splits("data/record_cv/splits.csv"), 1, 1)


# ---------------------------------------------------------------- 記録
def test_load_shape_and_baseline(loaded):
    v, ca, log10_c, ids = loaded
    assert v.shape == ca.shape == (117, 600) and len(ids) == 117 and ids == sorted(ids)
    assert {int(c): int((log10_c == c).sum()) for c in np.unique(log10_c)} == {-9: 18, -8: 30, -7: 21, -6: 29, -5: 19}
    assert np.allclose(v[:, :200].mean(axis=1), 0, atol=1e-9) and np.allclose(ca[:, :200].mean(axis=1), 0, atol=1e-9)


def test_hash_check_stops_on_file_not_in_ledger():
    table = pd.DataFrame(dict(v_file=["data/fig5_record_cv/manifest.json"], ca_file=["data/fig5_record_cv/manifest.json"]))
    with pytest.raises(ValueError):
        fig5_data.check_source_hashes(table)


def test_fold_data_shapes(splits, loaded, evaluation_config):
    fold = cs.fold_data(fig5_data.fold_split(splits, loaded, (1, 1)), loaded, evaluation_config)
    n = len(fold["train_c"])
    assert set(fold["train_c"]) == {-8, -7, -6, -5} and fold["records"]["v"].shape == (n, 600) and fold["inner"].shape == (n,)
    assert fold["eval_mean"]["v"].shape == (5, 600) and np.isfinite(fold["eval_mean"]["ca"]).all() and fold["peak"] > 0


# ---------------------------------------------------------------- 判定の入力と関門
@pytest.fixture(scope="module")
def run_and_inputs(evaluation_config):
    """保存値の代わりに、同じデータから作った fold の値を run に入れる（照合が通ることの確認用）。"""
    folds = fig5_data.read_folds(evaluation_config, KEYS)
    run = dict(config=evaluation_config, keys=KEYS, rho=np.array([folds[k]["rho"] for k in KEYS]),
               eval_mean_v=np.array([folds[k]["eval_mean"]["v"] for k in KEYS]), eval_mean_ca=np.array([folds[k]["eval_mean"]["ca"] for k in KEYS]),
               d_v=np.array([folds[k]["scales"]["v"]["d"] for k in KEYS]), d_ca=np.array([folds[k]["scales"]["ca"]["d"] for k in KEYS]))
    return run, fig5_data.read_inputs(run)


def test_read_inputs_stops_when_saved_values_differ(run_and_inputs):
    run, _ = run_and_inputs
    with pytest.raises(ValueError):
        fig5_data.read_inputs(dict(run, rho=run["rho"] + 0.01))


def test_null_gate_matches_precheck(run_and_inputs):
    run, inputs = run_and_inputs
    gate = fj.null_gate(inputs, run["keys"], read("configs/fig5_coupled_judgment.json"))
    assert len(gate) == 20 and gate.passed.all()                                   # 20/20
    assert round(gate.ratio_v.max(), 2) == 0.73 and round(gate.ratio_ca.max(), 2) == 0.95
    assert set(gate.m9) == {4, 5}


# ---------------------------------------------------------------- 仕事の数と設定
def test_job_counts():
    search = read("configs/fig5_coupled_search.json")
    points = fs.search_points(search)
    assert len(points) == 100 and {p[1] for p in points} == {"main_r3", "oneway_r3", "kq_zero_r3", "g5_r3", "direct_r3"}
    assert len(cs.make_jobs(points, [(1, o) for o in range(1, 5)], search["seeds"])) == 1200
    evaluation = read("configs/fig5_coupled_evaluation.json")
    assert len(cs.make_jobs(points[:5], [(s, o) for s in evaluation["split_sets"] for o in evaluation["outer_folds"]], evaluation["seeds"])) == 500


def differing(fig5: dict, fig1d: dict) -> set:
    return {k for k in set(fig5) | set(fig1d) if fig5.get(k, "<無し>") != fig1d.get(k, "<無し>")}


def test_search_config_differs_only_in_decided_items():
    fig5, fig1d = read("configs/fig5_coupled_search.json"), read("configs/coupled_search.json")
    assert differing(fig5, fig1d) == {"design", "splits", "recordings", "models", "grid", "tandem_grid", "smoke"}
    assert fig5["grid"] == dict(fig1d["grid"], r=[3], note=fig5["grid"]["note"]) and "tandem_grid" not in fig5
    assert fig5["seeds"] == fig1d["seeds"] and fig5["beta"] == 1e-4 and fig5["e_factor"] == 2.0 and fig5["tau_k"] == 0.4
    assert fig5["splits"] == "data/fig5_record_cv/splits.csv" and fig5["recordings"] == "data/fig5_refit_recordings.csv"
    assert {k: v for k, v in fig5["smoke"].items()} == {k: v for k, v in fig1d["smoke"].items() if k != "tandem"}


def test_evaluation_config_differs_only_in_decided_items():
    fig5, fig1d = read("configs/fig5_coupled_evaluation.json"), read("configs/coupled_evaluation.json")
    assert differing(fig5, fig1d) == {"design", "splits", "recordings", "groups"}
    assert fig5["seeds"] == fig1d["seeds"] and len(fig5["seeds"]) == 5 and fig5["split_sets"] == [1, 2, 3, 4, 5]


def test_judgment_config_differs_only_in_decided_items():
    fig5, fig1d = read("configs/fig5_coupled_judgment.json"), read("configs/coupled_judgment.json")
    assert differing(fig5, fig1d) == {"design", "opponents", "r_sensitivity", "peak_ratio", "fig1d_reference"}
    assert fig5["opponents"] == {k: v for k, v in fig1d["opponents"].items() if k != "H6"}
    assert fig5["r_primary"] == 3 and fig5["r_sensitivity"] == []


def test_evaluation_case_check_stops_on_mismatch(evaluation_config):
    """案 A に Fig5AB の第 1 段が来る・案 B に Fig1D の第 1 段が来る取り違えは止まる。"""
    fig1d_search = "results/2026-12-03/coupled_search/121543"
    with pytest.raises(ValueError):
        fe.read_selection(fig1d_search, evaluation_config, "B")
    selection, _ = fe.read_selection(fig1d_search, evaluation_config, "A")
    assert sorted(selection.group) == sorted(evaluation_config["groups"])
