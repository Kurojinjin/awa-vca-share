"""analyses/splits/fig1d.py と awa_vca/record_cv/data.py のテスト。合成の対応表・波形だけ（実データは読まない）。

分割表：pair_id を単位とした V–Ca の対応、濃度ごとの層化、fold の重なりの無さ、seed での決定性、上書きの拒否、波形を読まないこと。
候補集合：Sobol の点（128 点、先頭を除かない、対数一様）、U_B が既存モデルの制約と両立すること。
外側評価の列を読まないこと：評価の列が数値でなくても外側学習の読み込みが通り、要求した列に評価の列が含まれない。
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from analyses.splits import fig1d as sp
from awa_vca.base import data
from awa_vca.record_cv import data as rd
from awa_vca.reservoir import reservoir
from awa_vca.reservoir import single_reservoir
from tests import record_cv_fixtures as fx

COUNTS = [8, 16, 16, 8, 16]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("world"))
    fx.make_world(folder)
    return folder


@pytest.fixture(scope="module")
def splits(world):
    return rd.load_splits(os.path.join(world, "record_cv", "splits.csv"))


# ---------------------------------------------------------------- ペアの表
def test_pair_table_checks_counts_and_columns(tmp_path):
    path = fx.write_recordings(str(tmp_path))
    assert rd.pair_table(path).log10_concentration.value_counts().sort_index().tolist() == COUNTS
    table = pd.read_csv(path)
    table.iloc[:-1].to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="ペア数"):
        rd.pair_table(str(tmp_path / "short.csv"))
    shared = table.copy()
    shared.loc[1, "ca_column"] = shared.loc[0, "ca_column"]
    shared.to_csv(tmp_path / "shared.csv", index=False)
    with pytest.raises(ValueError, match="CA の同じ列"):
        rd.pair_table(str(tmp_path / "shared.csv"))
    missing = table.copy()
    missing["v_column"] = missing["v_column"].astype(float)
    missing.loc[2, "v_column"] = np.nan
    missing.to_csv(tmp_path / "missing.csv", index=False)
    with pytest.raises(ValueError, match="V の列が欠けている"):
        rd.pair_table(str(tmp_path / "missing.csv"))


def test_each_pair_has_one_v_and_one_ca_column_and_one_row_per_fold(world, splits):
    pairs = rd.pair_table(os.path.join(world, "recordings.csv"))
    assert not pairs.duplicated(["v_file", "v_column"]).any() and not pairs.duplicated(["ca_file", "ca_column"]).any()
    assert (pairs.v_column == pairs.ca_column).all()
    counts = splits.groupby(["split_set", "outer_fold"]).pair_id.agg(["count", "nunique"])
    assert (counts["count"] == 64).all() and (counts["nunique"] == 64).all()       # 1 行 = 1 ペア（V と Ca は同じ行）
    assert len(splits) == 5 * 4 * 64
    assert set(splits.pair_id) == set(pairs.recording_id)


# ---------------------------------------------------------------- 分割表
def test_outer_blocks_are_stratified_and_cover_each_pair_once(splits):
    for s, group in splits.groupby("split_set"):
        evaluation = group[group.role == rd.OUTER_EVAL]
        assert evaluation.pair_id.is_unique and len(evaluation) == 64                  # 各ペアは、各セットの外側評価ブロックにちょうど 1 回
        for f, block in evaluation.groupby("outer_fold"):
            assert block.log10_concentration.value_counts().sort_index().tolist() == [2, 4, 4, 2, 4]
    assert splits.split_seed.groupby(splits.split_set).nunique().eq(1).all()
    assert (splits.split_seed == sp.SPLIT_SEED_BASE + splits.split_set).all()


def test_inner_blocks_are_stratified_and_disjoint(splits):
    for (s, f), group in splits.groupby(["split_set", "outer_fold"]):
        train, evaluation = group[group.role == rd.OUTER_TRAIN], group[group.role == rd.OUTER_EVAL]
        assert len(train) == 48 and len(evaluation) == 16 and evaluation.inner_fold.isna().all() and train.inner_fold.notna().all()
        assert not set(train.pair_id) & set(evaluation.pair_id)
        for k, block in train.groupby("inner_fold"):
            assert block.log10_concentration.value_counts().sort_index().tolist() == [2, 4, 4, 2, 4]
        assert train.pair_id.is_unique                                                 # 各ペアは内側ブロックのどれか 1 つ


def test_inner_assignment_train_and_validation_are_disjoint_and_sized(splits):
    inner = rd.inner_assignment(rd.select_split(splits, 2, 3))
    for k, fold in inner.items():
        assert len(fold["train"]) == 32 and len(fold["val"]) == 16 and not set(fold["train"]) & set(fold["val"])
    assert sorted(inner[1]["val"] + inner[2]["val"] + inner[3]["val"]) == sorted(set(inner[1]["train"]) | set(inner[1]["val"]))


def test_splits_are_deterministic_by_seed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        fx.write_recordings(str(folder))
        sp.create(str(folder / "rc"), str(folder / "recordings.csv"), 2, fx.SMALL_CANDIDATES)
    assert data.file_sha256(str(a / "rc" / "splits.csv")) == data.file_sha256(str(b / "rc" / "splits.csv"))
    table = rd.pair_table(str(a / "recordings.csv"))
    one, again, other = sp.split_set_table(table, 1), sp.split_set_table(table, 1), sp.split_set_table(table, 2)
    pd.testing.assert_frame_equal(one, again)
    assert not one.pair_id.equals(other.pair_id) or not one.inner_fold.equals(other.inner_fold)
    assert (one.split_seed == 2026112311).all() and (other.split_seed == 2026112312).all()


def test_assign_blocks_rejects_unequal_blocks():
    with pytest.raises(ValueError, match="等分できない"):
        sp.assign_blocks(["a", "b", "c"], np.random.default_rng(0), 2)


def test_create_refuses_to_overwrite_and_does_not_read_waveforms(tmp_path, monkeypatch):
    """波形（V・Ca の CSV）は作っていない。create は対応表だけを読み、既にあれば何も書かずに止まる。"""
    fx.write_recordings(str(tmp_path))
    read = []
    original = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda path, *a, **k: (read.append(str(path)), original(path, *a, **k))[1])
    manifest = sp.create(str(tmp_path / "rc"), str(tmp_path / "recordings.csv"), 2, fx.SMALL_CANDIDATES)
    assert set(read) == {str(tmp_path / "recordings.csv")}
    assert not any("v_-" in p or "ca_-" in p for p in read)
    before = {f: data.file_sha256(str(tmp_path / "rc" / f)) for f in sp.FILES}
    with pytest.raises(FileExistsError, match="上書きしない"):
        sp.create(str(tmp_path / "rc"), str(tmp_path / "recordings.csv"), 2, fx.SMALL_CANDIDATES)
    assert before == {f: data.file_sha256(str(tmp_path / "rc" / f)) for f in sp.FILES}
    assert manifest["files"] == {f: before[f] for f in sp.FILES[:3]}


def test_manifest_records_parameters_and_hashes(world):
    manifest = json.load(open(os.path.join(world, "record_cv", "manifest.json")))
    assert manifest["script_sha256"] == data.file_sha256("analyses/splits/fig1d.py")
    assert manifest["recordings_sha256"] == data.file_sha256(os.path.join(world, "recordings.csv"))
    assert {f: data.file_sha256(os.path.join(world, "record_cv", f)) for f in manifest["files"]} == manifest["files"]
    p = manifest["parameters"]
    assert p["split"]["seeds"] == {str(s): 2026112310 + s for s in range(1, 6)}
    assert p["sobol"]["upstream"]["seed"] == 2026112301 and p["sobol"]["two_stage"]["seed"] == 2026112302
    assert p["candidates"] == json.loads(json.dumps(fx.SMALL_CANDIDATES)) and "created_jst" in manifest


def test_candidate_parameters_are_the_confirmed_values():
    c = rd.candidate_parameters()
    assert c["beta_main"] == np.geomspace(1e-12, 1e5, 35).tolist() and len(c["beta_main"]) == 35
    assert c["beta_d"] == [1e-8, 1e-6, 1e-4, 1e-2, 1.0]
    assert c["g_v"] == np.geomspace(0.01, 10, 9).tolist() and len(c["g_v"]) == 9
    assert c["two_stage"]["n_total"] == 256 and c["two_stage"]["n_features"] == 128 and c["delay"] == dict(max_lag=399, n_features=400)
    from awa_vca.voltage import delay_models
    assert delay_models.MAX_LAG == 399 and delay_models.delay_features(np.zeros(600)).shape == (600, 400)
    with open("configs/record_cv_inner.json") as f:
        assert json.load(f)["candidates"] == json.loads(json.dumps(c))       # config の具体値は同じ関数の値


# ---------------------------------------------------------------- 候補集合（Sobol）
def test_sobol_points_follow_the_specification():
    u, values = rd.upstream_points(2, 2026112301, 7)
    assert u.shape == (128, 2) and np.array_equal(u, qmc.Sobol(d=2, scramble=True, seed=2026112301).random_base2(m=7))
    np.testing.assert_allclose(values, 10.0 ** (-2 + 2 * u), rtol=1e-15)
    assert values.min() >= 0.01 and values.max() < 1.0
    u_b, values_b = rd.upstream_points(4, 2026112302, 7)
    assert values_b.shape == (128, 4) and np.array_equal(u_b, qmc.Sobol(d=4, scramble=True, seed=2026112302).random_base2(m=7))


def test_two_stage_points_are_compatible_with_model_constraints():
    """U_B の全点（inter_scale ≥ 0.01 を含む）が、検査と実際の行列の作成（小さい大きさ）を通る。値は変えない。"""
    _, values = rd.upstream_points(4, 2026112302, 7)
    rd.check_point_values(values, ["alpha_s", "alpha_v", "input_scale", "inter_scale"])
    assert values[:, 3].min() >= 0.01
    for alpha_s, alpha_v, input_scale, inter_scale in values[[0, 1, int(np.argmin(values[:, 3])), int(np.argmax(values[:, 0]))]]:
        matrices = reservoir.make_matrices(20261201, 8, 8, 0.5, 0.9, input_scale, inter_scale)
        xs, xv = reservoir.run(matrices, data.stimulus(-5), alpha_s, alpha_v)
        assert np.isfinite(xv).all()
    _, u = rd.upstream_points(2, 2026112301, 7)
    for alpha, input_scale in u[:3]:
        assert np.isfinite(single_reservoir.run(single_reservoir.make_matrices(20261201, 8, 0.5, 0.9, input_scale), data.stimulus(-5), alpha)).all()
    with pytest.raises(ValueError, match="α が 1 を超える"):
        rd.check_point_values(np.array([[1.5, 0.5]]), ["alpha", "input_scale"])
    with pytest.raises(ValueError, match="有限でない値か 0 以下"):
        rd.check_point_values(np.array([[0.5, 0.0]]), ["alpha", "input_scale"])


def test_points_csv_round_trips_exactly(world):
    folder = os.path.join(world, "record_cv")
    u = rd.load_points(os.path.join(folder, "upstream_points.csv"), ["alpha", "input_scale"])
    assert np.array_equal(u, rd.upstream_points(2, 2026112301, 2)[1])
    ub = rd.load_points(os.path.join(folder, "upstream_points_two_stage.csv"), ["alpha_s", "alpha_v", "input_scale", "inter_scale"])
    assert np.array_equal(ub, rd.upstream_points(4, 2026112302, 2)[1])
    assert list(pd.read_csv(os.path.join(folder, "upstream_points.csv")).columns) == ["index", "alpha", "input_scale", "u_alpha", "u_input_scale"]


# ---------------------------------------------------------------- 外側評価の列は読まない
def test_read_outer_train_never_requests_evaluation_columns(world, splits, monkeypatch):
    """評価の列は数値でない文字列にしてあるので、読めば止まる。要求した usecols にも評価の列は無い。"""
    pairs = rd.pair_table(os.path.join(world, "recordings.csv"))
    split = rd.select_split(splits, 1, 1)
    requested = []
    original = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda path, *a, **k: (requested.append((str(path), tuple(k["usecols"]))), original(path, *a, **k))[1])
    out = rd.read_outer_train(pairs, split)
    evaluation = pairs.set_index("recording_id").loc[split[split.role == rd.OUTER_EVAL].pair_id]
    banned = {(row.v_file, int(row.v_column)) for row in evaluation.itertuples()}
    assert requested and not any((path, c) in banned for path, cols in requested for c in cols)
    assert out["records"].shape == (48, 600) and np.isfinite(out["records"]).all() and len(out["ids"]) == 48
    assert sum(len(c) for c in out["columns"].values()) == 48
    with pytest.raises(Exception):
        original(pairs.v_file[0], header=None).astype(float)                         # 全ての列を読むと、評価の garbage で止まる（読んでいないことの対照）


def test_read_voltage_refuses_ids_outside_outer_train_before_reading(world, splits, monkeypatch):
    pairs = rd.pair_table(os.path.join(world, "recordings.csv"))
    split = rd.select_split(splits, 1, 1)
    train, evaluation = sorted(split[split.role == rd.OUTER_TRAIN].pair_id), sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    calls = []
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: calls.append(a) or None)
    with pytest.raises(ValueError, match="外側学習でないペア"):
        rd.read_voltage(pairs, train[:3] + evaluation[:1], train, evaluation)
    with pytest.raises(ValueError, match="外側評価のペアの V の列"):
        rd.read_voltage(pairs, train[:3], train, train[:1])                          # 禁止の列と重なれば止まる
    assert calls == []                                                               # どちらも読む前に止まった


def test_read_voltage_matches_baseline_corrected_percent(world, splits):
    pairs = rd.pair_table(os.path.join(world, "recordings.csv"))
    split = rd.select_split(splits, 1, 1)
    ids = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)[:2]
    records, log10_c, _ = rd.read_voltage(pairs, ids, ids, [])
    row = pairs.set_index("recording_id").loc[ids[0]]
    raw = pd.read_csv(row.v_file, header=None, usecols=[int(row.v_column)]).iloc[:, 0].to_numpy(float)
    expected = (raw - 1.0) * 100.0
    np.testing.assert_allclose(records[0], expected - expected[:200].mean(), atol=1e-12)
    assert log10_c[0] == row.log10_concentration
