"""v_nested_compare.py・awa_vca/parallel_reservoir.py・awa_vca/delay_models.py のテスト。合成データだけを使う（実データ・10⁻⁷ を開かない）。"""
import json
import os

import numpy as np
import pytest

import v_nested_compare as nc
import v_search as vs
from awa_vca import data, delay_models, parallel_reservoir, single_reservoir
from awa_vca.nested_selection import DENSITY, SPECTRAL_RADIUS, grid_sha256

COUNTS = {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}


def synthetic(counts=None, seed=0):
    """(voltage (records, 600), log10_c)。刺激の後に、振幅 a_c の滑らかな応答と雑音。刺激前にも小さなずれ。"""
    counts = counts or {-9.0: 3, -8.0: 3, -6.0: 3, -5.0: 3}
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    template = np.where(t >= 200, np.exp(-(t - 200) / 80.0) - np.exp(-(t - 200) / 10.0), 0.0)
    voltage, log10_c = [], []
    for c, n in counts.items():
        a = c + 10
        for _ in range(n):
            voltage.append(0.3 * a ** 1.3 * template + rng.normal(0, 0.05, 600) + rng.normal(0, 0.05))
            log10_c.append(c)
    return np.array(voltage), np.array(log10_c)


def small_plan(budgets=(4, 8), n_init=4):
    betas = [0.01, 0.1, 1.0, 10.0]
    return nc.build_plan("reduced", betas, grid_sha256(betas), 0.1, [11, 12], n_init=n_init, budgets=list(budgets), series=["wide"])


# ---------------------------------------------------------------- モデル
def test_parallel_groups_are_independent():
    params = dict(alpha_1=0.1, alpha_2=0.5, input_scale_1=0.3, input_scale_2=0.05)
    states = parallel_reservoir.readout_states(params, 7, [-6.0], DENSITY, SPECTRAL_RADIUS)[-6.0]
    assert states.shape == (600, 256)
    seed_1, seed_2 = parallel_reservoir.group_seeds(7)
    assert seed_1 != seed_2
    x1 = single_reservoir.run(single_reservoir.make_matrices(seed_1, 128, DENSITY, SPECTRAL_RADIUS, 0.3), data.stimulus(-6.0), 0.1)
    np.testing.assert_array_equal(states[:, :128], x1)
    other = parallel_reservoir.readout_states(dict(params, alpha_2=0.9, input_scale_2=1.0), 7, [-6.0], DENSITY, SPECTRAL_RADIUS)[-6.0]
    np.testing.assert_array_equal(other[:, :128], states[:, :128])      # 第 2 群を変えても第 1 群は変わらない（結合が無い）
    assert not np.array_equal(other[:, 128:], states[:, 128:])


def test_p128_space_matches_existing_ranges():
    for series in nc.SERIES:
        space = nc.model_space("P128", series)
        existing = nc.model_space("T128", series)
        assert list(space) == ["alpha_1", "alpha_2", "input_scale_1", "input_scale_2"]
        assert space["alpha_1"] == space["alpha_2"] == existing["alpha_s"]
        assert space["input_scale_1"] == space["input_scale_2"] == existing["input_scale"]


def test_delay_features_scale_with_amplitude():
    dl = delay_models.readout_states("DL", [-9.0, -5.0])
    nl = delay_models.readout_states("NL", [-9.0, -5.0])
    assert dl[-9.0].shape == (600, 400) and nl[-9.0].shape == (600, 800)
    np.testing.assert_allclose(dl[-5.0], 5.0 * dl[-9.0])                 # DL の予測は a_c · h(t)
    np.testing.assert_array_equal(nl[-5.0][:, 400:], nl[-5.0][:, :400] ** 2)
    assert dl[-9.0][:200].sum() == 0 and dl[-9.0][599, 399] == 1.0       # 刺激前は 0、遅延 399 で刺激の開始が窓の終わりに届く
    with pytest.raises(ValueError):
        delay_models.readout_states("X", [-9.0])


# ---------------------------------------------------------------- 外側の濃度が選択・学習に入らない
def test_inner_scores_ignore_outer_concentration():
    voltage, log10_c = synthetic()
    states = [delay_models.readout_states("DL", nc.TRAIN_C)]
    for fold in nc.FOLDS:
        a = nc.inner_scores(states, voltage, log10_c, fold, 0.1, [0.1, 1.0])
        changed = voltage.copy()
        changed[log10_c == nc.TRAIN_C[fold]] += 100.0
        b = nc.inner_scores(states, changed, log10_c, fold, 0.1, [0.1, 1.0])
        np.testing.assert_array_equal(a["nrmse"], b["nrmse"])
        assert a["nrmse"].shape == (1, 3, 2)


def test_outer_predictions_ignore_outer_records():
    voltage, log10_c = synthetic()
    states = [delay_models.readout_states("NL", nc.TRAIN_C)]
    for fold in nc.FOLDS:
        a = nc.outer_predictions(states, voltage, log10_c, fold, [1.0, 1.5])
        changed = voltage.copy()
        changed[log10_c == nc.TRAIN_C[fold]] *= -3.0
        np.testing.assert_array_equal(a, nc.outer_predictions(states, changed, log10_c, fold, [1.0, 1.5]))
        assert a.shape == (2, 1, 600)


def test_outer_score_floor_factors():
    target = np.zeros(600)
    target[200:] = 0.01                                                  # RMS 0.01 < a_floor なので床が効く
    s = nc.outer_score(np.zeros(600), target, 0.1)
    assert s["n0"] == pytest.approx(0.1) and s["n0_floor_half"] == pytest.approx(0.2) and s["n0_floor_double"] == pytest.approx(0.05)
    assert s["m0"] == pytest.approx(1e-4)


# ---------------------------------------------------------------- seed・継承・規則
def test_seed_sets_disjoint_and_halves():
    nc.check_seed_sets()
    assert nc.OUTER_SEEDS == list(range(20261134, 20261144))
    assert nc.SEED_HALVES["half_a"] + nc.SEED_HALVES["half_b"] == nc.OUTER_SEEDS


def test_inherited_settings():
    betas, sha = nc.load_beta_grid(nc.BETA_GRID)
    assert sha.startswith("3ac9abbb") and len(betas) == 35 and betas[0] == 1e-12 and betas[-1] == 1e5
    spec = json.load(open(vs.PRIMARY_METRIC))
    assert spec["a_floor"] == 0.1025553013399771
    assert (DENSITY, SPECTRAL_RADIUS) == (0.2, 0.9)
    assert vs.SELECTION_SEEDS == [20261109, 20261110, 20261111, 20261112, 20261113, 20261119, 20261120, 20261121, 20261122, 20261123]
    assert nc.N_INIT == 128 and nc.SCALES["main"]["budgets"][-1] == 1024 and nc.REPS == [1, 2, 3]


def test_sensitivity_factor_is_three_halves():
    """内側の学習の記録数の平均 = 外側で解き直す記録数 × 2/3（どの外側 fold でも）。"""
    for fold in nc.FOLDS:
        selection = nc.selection_concentrations(fold)
        refit = sum(COUNTS[c] for c in selection)
        inner = np.mean([sum(COUNTS[c] for c in selection if c != held) for held in selection])
        assert refit / inner == pytest.approx(nc.ARMS["sensitivity"])


def test_representative_and_q2_rules():
    rows = [dict(j=0.5, rep=2, method="tpe", trial=200), dict(j=0.5, rep=2, method="sobol", trial=300), dict(j=0.5, rep=1, method="tpe", trial=900)]
    assert nc.pick_representative(rows)["rep"] == 1
    assert nc.pick_representative(rows[:2])["method"] == "sobol"
    reps = {m: dict(j=0.6) for m in nc.MODELS}
    reps["P128"] = dict(j=0.4)
    reps["T128"] = dict(j=0.4)
    assert nc.q2_choice(reps) == "T128"                                  # 同値は MODELS の順で前
    reps["P128"] = dict(j=0.39)
    assert nc.q2_choice(reps) == "P128"


def test_base_seeds_unique_and_separate():
    seeds = [nc.base_seed(s, m, r, f) for s in nc.SERIES for m in nc.MODELS for r in nc.REPS for f in nc.FOLDS]
    assert len(set(seeds)) == len(seeds)
    gaps = np.diff(sorted(seeds))
    assert gaps.min() > nc.MAX_TRIAL
    assert min(seeds) >= 300_000_000 and max(seeds) + nc.MAX_TRIAL < 400_000_000


# ---------------------------------------------------------------- ジョブ（合成データ、小さい予算）
def test_sobol_and_tpe_jobs_write_selections_and_resume(tmp_path):
    voltage, log10_c = synthetic()
    plan = small_plan()
    folder = str(tmp_path)
    nc.run_sobol(folder, "wide", "P128", 1, voltage, log10_c, plan)
    for fold in nc.FOLDS:
        rows = nc.ss.read_records(os.path.join(nc.ss.stream_dir(folder, "wide", "P128", 1, "sobol", fold), "evaluations.jsonl"))
        assert [r["trial"] for r in rows] == list(range(1, 9)) and all(r["held_out"] == nc.TRAIN_C[fold] for r in rows)
        assert rows[0]["state_shared_folds"] == 4
        sel = nc.ss.read_records(os.path.join(nc.ss.stream_dir(folder, "wide", "P128", 1, "sobol", fold), "selections.jsonl"))
        assert [s["budget"] for s in sel] == [4, 8]
    nc.run_sobol(folder, "wide", "P128", 1, voltage, log10_c, plan)       # 再開：何も足さない
    assert len(nc.ss.read_records(os.path.join(nc.ss.stream_dir(folder, "wide", "P128", 1, "sobol", 0), "evaluations.jsonl"))) == 8
    nc.run_tpe(folder, "wide", "P128", 1, 2, voltage, log10_c, plan)
    tpe = nc.ss.read_records(os.path.join(nc.ss.stream_dir(folder, "wide", "P128", 1, "tpe", 2), "evaluations.jsonl"))
    assert [r["trial"] for r in tpe] == [5, 6, 7, 8] and [r["tpe_seed"] for r in tpe] == [nc.base_seed("wide", "P128", 1, 2) + n for n in (5, 6, 7, 8)]
    sel = nc.ss.read_records(os.path.join(nc.ss.stream_dir(folder, "wide", "P128", 1, "tpe", 2), "selections.jsonl"))
    assert [s["budget"] for s in sel] == [4, 8]


def test_delay_selection_is_deterministic():
    voltage, log10_c = synthetic()
    plan = small_plan()
    a = nc.delay_selection("NL", voltage, log10_c, 1, plan)
    b = nc.delay_selection("NL", voltage, log10_c, 1, plan)
    assert a["beta"] == b["beta"] and a["j"] == b["j"] and a["beta"] in plan["betas"]


# ---------------------------------------------------------------- 件数・完全性・凍結の照合
def test_expected_counts_main():
    e = nc.expected_counts(["current", "wide"], [128, 256, 512, 1024])
    assert (e["sobol_points_shared_state"], e["sobol_records_by_fold"], e["tpe_added_evaluations"], e["search_records"]) == (36864, 147456, 129024, 276480)
    assert e["selections"] == 1152 and e["outer_candidates"] == 336 and e["comparison_rows"] == 152 and e["q2_rows"] == 8


def test_check_search_complete_and_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(nc, "MODELS", ["S128"])
    monkeypatch.setattr(nc, "REPS", [1])
    voltage, log10_c = synthetic()
    plan = small_plan()
    folder = str(tmp_path)
    nc.run_sobol(folder, "wide", "S128", 1, voltage, log10_c, plan)
    with pytest.raises(ValueError):                                       # TPE がまだ無い
        nc.check_search(folder, plan)
    for fold in nc.FOLDS:
        nc.run_tpe(folder, "wide", "S128", 1, fold, voltage, log10_c, plan)
    found = nc.check_search(folder, plan)
    assert found["search_records"] == plan["expected_counts"]["search_records"] == 4 * 8 + 4 * 4


def test_check_manifest_detects_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    open("a.txt", "w").write("a")
    import pandas as pd
    pd.DataFrame([dict(file="a.txt", kind="frozen", sha256=nc.file_sha256("a.txt"))]).to_csv("manifest.csv", index=False)
    sha = nc.file_sha256("manifest.csv")
    nc.check_manifest("manifest.csv", sha)
    with pytest.raises(ValueError, match="指定と違う"):
        nc.check_manifest("manifest.csv", "0" * 64)
    open("a.txt", "w").write("b")
    with pytest.raises(ValueError, match="変わった"):
        nc.check_manifest("manifest.csv", sha)
