"""awa_vca/ca_data.py・awa_vca/ca_prior_sensitivity.py・ca_prior_sensitivity.py（段階 0.5）のテスト。合成の小さい例だけ（実データは読まない）。

確かめること：外側評価側の Ca の拒否（読む前に ValueError）、フレーム 180〜199 の検査、凍結の sha256 不一致での停止、configs/ca_bounds が既にあれば停止、
座標の往復、雑音なしの合成での予測の回復、識別の判定・数え方、境界の規則（絞れない係数・回復点なし）、8.1 節の分類の境界値、10.1 節の条件、
小さい設定での fold の処理（表の行数・時間の上限での停止）。
"""
import copy
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import pytest

import ca_prior_sensitivity as script
from awa_vca import ca_data as cd
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import data
from awa_vca import record_cv_data as rd
from tests import record_cv_fixtures as fx

TAU_K = 0.4
CONCENTRATIONS = [-9, -8, -7, -6, -5]


# ---------------------------------------------------------------- 合成の入力
def synthetic_voltage() -> np.ndarray:
    """V̂ (5, 600) %ΔF/F0：刺激（200〜399）で立ち上がり、後で減衰する。振幅は濃度とともに大きい。"""
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, np.where(t < 400, 1 - np.exp(-(t - 200) / 40.0), np.exp(-(t - 400) / 60.0) * (1 - np.exp(-5.0))))
    return np.array([(0.5 + 0.5 * i) * shape for i in range(5)])


def write_calcium(folder: str, recordings_path: str, baseline_error: dict = None) -> None:
    """Ca の波形 CSV（濃度ごと、行 = フレーム、列 = 個体）。フレーム 180〜199 は 1。baseline_error {recording_id: 足す量} はその列の 180〜199 に足す。"""
    baseline_error = baseline_error or {}
    table = pd.read_csv(recordings_path)
    t = np.arange(600)
    for c, group in table.groupby("log10_concentration"):
        columns = {}
        for row in group.itertuples():
            y = 1.0 + 0.01 * (int(c) + 10) * np.where(t < 200, 0.0, 1 - np.exp(-(t - 200) / 50.0)) + 0.001 * (row.ca_column + 1) * (t >= 200)
            y[180:200] += baseline_error.get(row.recording_id, 0.0)
            columns[row.ca_column] = y
        pd.DataFrame(columns).to_csv(os.path.join(folder, f"ca_{int(c)}.csv"), header=False, index=False)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("world"))
    fx.make_world(folder)
    write_calcium(folder, os.path.join(folder, "recordings.csv"))
    return folder


@pytest.fixture(scope="module")
def tables(world):
    pairs = rd.pair_table(os.path.join(world, "recordings.csv"))
    splits = rd.load_splits(os.path.join(world, "record_cv", "splits.csv"))
    return pairs, splits, rd.select_split(splits, 1, 1)


# ---------------------------------------------------------------- Ca の読み込み
def test_outer_train_calcium_is_read_and_converted(tables):
    pairs, _, split = tables
    train = cd.read_outer_train_calcium(pairs, split)
    assert train["records"].shape == (48, 600) and train["ids"] == sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    assert np.abs(train["records"][:, 180:200]).max() < 1e-9                      # (1 − 1)·100 = 0
    first = pairs.set_index("recording_id").loc[train["ids"][0]]
    raw = pd.read_csv(first.ca_file, header=None)[int(first.ca_column)].to_numpy()
    np.testing.assert_allclose(train["records"][0], (raw - 1.0) * 100.0, rtol=0, atol=1e-12)


def test_outer_evaluation_ids_are_rejected_before_reading(tables, tmp_path):
    pairs, _, split = tables
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    with pytest.raises(ValueError, match="外側学習でない"):
        cd.read_calcium(pairs, train[:2] + evaluation[:1], train, evaluation)
    missing = pairs.copy()
    missing["ca_file"] = str(tmp_path / "absent.csv")                              # 読もうとすれば FileNotFoundError になる
    with pytest.raises(ValueError, match="外側学習でない"):
        cd.read_calcium(missing, evaluation, train, evaluation)


def test_forbidden_column_is_rejected(tables):
    pairs, _, split = tables
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    with pytest.raises(ValueError, match="外側評価のペアの Ca の列"):
        cd.read_calcium(pairs, train[:2], train, train[:1])                        # forbidden に読む列を含める


def test_evaluation_columns_are_not_read(tables, tmp_path):
    pairs, _, split = tables
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    broken = pairs.copy().set_index("recording_id")
    for rid in evaluation:                                                         # 評価ペアの Ca の列を、読めば止まる列番号に差し替える
        broken.loc[rid, "ca_column"] = 999
    train = cd.read_outer_train_calcium(broken.reset_index(), split)
    assert train["records"].shape == (48, 600) and all(999 not in cols for cols in train["columns"].values())


def test_baseline_mean_must_be_one(tmp_path):
    folder = str(tmp_path)
    fx.make_world(folder)
    recordings = os.path.join(folder, "recordings.csv")
    pairs = rd.pair_table(recordings)
    split = rd.select_split(rd.load_splits(os.path.join(folder, "record_cv", "splits.csv")), 1, 1)
    train_ids = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    write_calcium(folder, recordings, baseline_error={train_ids[3]: 2e-3})           # 1 つの列だけ 180〜199 の平均が 1 から 2e-3 ずれる
    with pytest.raises(ValueError, match="180〜199"):
        cd.read_outer_train_calcium(pairs, split)


def test_baseline_within_tolerance_passes():
    raw = np.ones((2, 600))
    raw[0, 175:205] += 5e-4                                                          # 3 つの窓で同じずれ（同じなら通す）
    deviations = cd.check_baseline(raw, ["a", "b"])
    assert set(deviations) == {"180_199", "178_197", "179_198", "181_200", "182_201"} and np.isclose(deviations["180_199"][0], 5e-4)
    raw[1, 175:205] -= 2e-3
    with pytest.raises(ValueError, match="180〜199"):
        cd.check_baseline(raw, ["a", "b"])


def test_shifted_window_comparison_is_recorded_without_stopping():
    raw = np.ones((1, 600))
    raw[0, 180:200] += 5e-4                                                          # 180〜199 だけずれる → ずらした窓の方が 1 に近い
    deviations = cd.check_baseline(raw, ["a"])                                       # 止めない
    status = cd.baseline_status(deviations)
    assert status["within_tolerance"] and not status["closest_window"] and status["max_179_198"] < status["max_180_199"]


def rising_record(onset: int, normalize: slice) -> np.ndarray:
    """刺激で 5 % 上がる F/F0 の記録（onset から）を、窓 normalize の平均で割って正規化したもの (1, 600)。"""
    y = np.ones(600)
    y[onset:] = 1.05
    return (y / y[normalize].mean())[None, :]


def test_two_frame_shift_of_the_normalization_window_stops():
    raw = rising_record(200, slice(182, 202))                                       # 182〜201 で正規化（2 フレームずれ）
    with pytest.raises(ValueError, match="180〜199"):
        cd.check_baseline(raw, ["a"])


def test_one_frame_shift_is_not_always_stopped():
    raw = rising_record(205, slice(181, 201))                                       # 1 フレームずれでも、窓の中に応答が入らなければ区別できない
    status = cd.baseline_status(cd.check_baseline(raw, ["a"]))
    assert status["within_tolerance"] and status["max_180_199"] == 0.0


def test_evaluation_counts_come_from_the_split_only(tables):
    pairs, _, split = tables
    counts = cd.evaluation_counts(pairs, split, CONCENTRATIONS)
    assert counts.sum() == 16 and (counts > 0).all()


# ---------------------------------------------------------------- 凍結 V̂ の照合
def make_frozen(folder: str, v_hat: np.ndarray, sha_of_other: bool = False) -> str:
    """採点フォルダ・config・refit フォルダ（frozen/predictions.npz、freeze_manifest.json）を作る。返り値：採点フォルダ。"""
    refit, score = os.path.join(folder, "refit"), os.path.join(folder, "score")
    os.makedirs(os.path.join(refit, "frozen"))
    os.makedirs(score)
    path = os.path.join(refit, "frozen", "predictions.npz")
    np.savez(path, A=v_hat)
    sha = "0" * 64 if sha_of_other else data.file_sha256(path)
    with open(os.path.join(refit, "freeze_manifest.json"), "w") as f:
        json.dump({"files": {"frozen/predictions.npz": sha}}, f)
    config_path = os.path.join(folder, "outer.json")
    with open(config_path, "w") as f:
        json.dump({"split": {"split_set": 1, "outer_fold": 1}, "log10_concentrations": CONCENTRATIONS}, f)
    with open(os.path.join(score, "meta.json"), "w") as f:
        json.dump({"config_path": config_path, "refit_folder": refit}, f)
    return score


def test_frozen_voltage_is_checked_against_manifest(tmp_path):
    v_hat = synthetic_voltage()
    good = make_frozen(str(tmp_path / "good"), v_hat)
    frozen = cd.frozen_voltage(good, 1, 1, "A", CONCENTRATIONS)
    np.testing.assert_array_equal(frozen["v_hat"], v_hat)
    bad = make_frozen(str(tmp_path / "bad"), v_hat, sha_of_other=True)
    with pytest.raises(ValueError, match="manifest と違う"):
        cd.frozen_voltage(bad, 1, 1, "A", CONCENTRATIONS)
    with pytest.raises(ValueError, match="分割が"):
        cd.frozen_voltage(good, 1, 2, "A", CONCENTRATIONS)


def test_score_folders_requires_all_folds(tmp_path):
    index = {"folds": {"1-2": {"returncode": 0, "score_folder": "a"}, "1-3": {"returncode": 1, "score_folder": "b"}}}
    path = str(tmp_path / "index.json")
    with open(path, "w") as f:
        json.dump(index, f)
    with pytest.raises(ValueError, match="正常に終わっていない"):
        cd.score_folders("x", path, [(1, 1), (1, 2), (1, 3)])
    index["folds"]["1-3"]["returncode"] = 0
    with open(path, "w") as f:
        json.dump(index, f)
    with pytest.raises(ValueError, match="fold の一覧が違う"):
        cd.score_folders("x", path, [(1, 1), (1, 2)])
    assert cd.score_folders("x", path, [(1, 1), (1, 2), (1, 3)]) == {(1, 1): "x", (1, 2): "a", (1, 3): "b"}


# ---------------------------------------------------------------- 座標
def real_ranges() -> dict:
    return script.load_config("configs/ca_prior_sensitivity.json")["regions"]


@pytest.mark.parametrize("candidate", cps.CANDIDATES)
def test_coordinate_round_trip(candidate):
    region = cps.make_region(candidate, real_ranges()[candidate])
    u = cps.sobol_unit(len(region.names), 1, 8)
    for row in u:
        np.testing.assert_allclose(cps.x_to_unit(region, cps.unit_to_x(region, row)), row, rtol=0, atol=1e-12)
    low, high = cps.region_limits(region)
    np.testing.assert_allclose(cps.unit_to_x(region, np.zeros(len(low))), low, rtol=1e-12)
    np.testing.assert_allclose(cps.unit_to_x(region, np.ones(len(low))), high, rtol=1e-12)
    # 線形の係数は線形に、log の係数は対数に写る：中央は算術平均・幾何平均
    middle = cps.unit_to_x(region, np.full(len(low), 0.5))
    expected = np.where(region.is_log, np.sqrt(low * high) if (low > 0).all() else np.nan, (low + high) / 2)
    np.testing.assert_allclose(middle[~region.is_log], expected[~region.is_log])
    np.testing.assert_allclose(middle[region.is_log], np.sqrt(low[region.is_log] * high[region.is_log]))


def test_expand_region_keeps_center_and_doubles_width():
    region = cps.make_region("gated", real_ranges()["gated"])
    wide = cps.expand_region(region, 2.0)
    np.testing.assert_allclose((wide.z_low + wide.z_high) / 2, (region.z_low + region.z_high) / 2)
    np.testing.assert_allclose(wide.z_high - wide.z_low, 2 * (region.z_high - region.z_low))


def test_region_rejects_bad_ranges():
    with pytest.raises(ValueError, match="想定領域"):
        cps.make_region("linear", {"a": [0.0, 1.0], "tau_c": [0.1, 30.0]})
    with pytest.raises(ValueError, match="2 のべき"):
        cps.sobol_unit(2, 1, 12)


# ---------------------------------------------------------------- 予測
def test_prediction_is_zero_before_the_stimulus_and_matches_the_candidate_modules():
    v_hat = synthetic_voltage()
    for candidate, x in dict(linear=[2.0, 3.0], gated=[1.0, 0.5, 4.0, 3.0], exp=[-8.0, 1.0, 3.0]).items():
        prediction = cps.predict(candidate, np.array(x), v_hat, TAU_K)
        assert prediction.shape == (5, 600) and np.abs(prediction[:, :200]).max() < 1e-12         # V̂ = 0 の定常値を引く
    from awa_vca import linear_drive
    np.testing.assert_allclose(cps.predict("linear", np.array([2.0, 3.0]), v_hat, TAU_K)[2], linear_drive.predict_calcium(v_hat[2], 2.0, 3.0, TAU_K)["calcium"])


def test_non_finite_prediction_stops():
    with pytest.raises(ValueError, match="有限でない"):
        cps.predict("exp", np.array([700.0, 0.05, 3.0]), 100.0 * synthetic_voltage(), TAU_K)


# ---------------------------------------------------------------- 損失と推定
def scale_of(prediction: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(prediction[:, 200:] ** 2, axis=1))


def test_residual_vector_squares_to_the_loss():
    rng = np.random.default_rng(0)
    prediction, target, d = rng.normal(size=(5, 600)), rng.normal(size=(5, 600)), np.array([1.0, 2.0, 3.0, 0.5, 1.5])
    f = cps.residual_vector(prediction, target, d)
    assert f.shape == (2000,) and np.sum(f ** 2) == pytest.approx(cps.window_loss(prediction, target, d), rel=1e-12)
    by_hand = np.mean([np.mean((prediction[c, 200:] - target[c, 200:]) ** 2) / d[c] ** 2 for c in range(5)])
    assert cps.window_loss(prediction, target, d) == pytest.approx(by_hand, rel=1e-12)


SETTINGS = dict(ftol=1e-8, xtol=1e-8, gtol=1e-6, tol_opt=1e-6, max_nfev=200, jac="3-point", x_scale="jac",
                continuation=dict(ftol=None, xtol=None, gtol=1e-6, max_nfev=200))


@pytest.mark.parametrize("candidate", cps.CANDIDATES)
def test_noise_free_synthetic_is_recovered(candidate):
    v_hat = synthetic_voltage()
    region = cps.make_region(candidate, real_ranges()[candidate])
    u_true = np.array([0.55, 0.45, 0.6, 0.5][:len(region.names)])
    truth = cps.predict(candidate, cps.unit_to_x(region, u_true), v_hat, TAU_K)
    d = scale_of(truth)
    free = np.arange(len(region.names))
    starts = cps.sobol_unit(len(free), 7, 8)
    endpoints = cps.fit_candidate(candidate, region, v_hat, truth, d, free, starts, SETTINGS, TAU_K)
    best = endpoints[cps.representative(endpoints)]
    fitted = cps.predict(candidate, cps.unit_to_x(region, best["u"]), v_hat, TAU_K)
    r = cps.overall_recovery(cps.relative_rms_error(fitted, truth, d))
    assert r < 1e-3 and best["loss"] < 1e-6


def test_endpoints_record_status_and_fixed_coefficients_stay_at_the_center():
    v_hat = synthetic_voltage()
    region = cps.make_region("gated", real_ranges()["gated"])
    truth = cps.predict("gated", cps.unit_to_x(region, np.array([0.5, 0.5, 0.5, 0.5])), v_hat, TAU_K)
    free = np.array([0, 3])
    endpoints = cps.fit_candidate("gated", region, v_hat, truth, scale_of(truth), free, cps.sobol_unit(2, 3, 4), dict(SETTINGS, max_nfev=3), TAU_K)
    assert {"status", "nfev", "q_opt", "loss", "u", "met", "valid", "start", "stage"} <= set(endpoints[0])
    assert all(np.all(e["u"][[1, 2]] == cps.FIXED_UNIT) for e in endpoints)
    assert any(e["stage"] == "continued" for e in endpoints) or all(e["met"] for e in endpoints)   # max_nfev = 3 では届かず、継続が起こる


def test_representative_prefers_met_endpoints():
    ends = [dict(valid=True, met=True, loss=3.0), dict(valid=False, met=False, loss=0.1), dict(valid=True, met=False, loss=1.0),
            dict(valid=True, met=True, loss=2.0), dict(valid=True, met=True, loss=2.0)]
    assert cps.representative(ends) == 3                       # met の中で最小（未達の 1.0 は選ばない）


def test_representative_unmet_only_falls_back_and_is_marked():
    ends = [dict(valid=True, met=False, loss=3.0), dict(valid=True, met=False, loss=2.0)]
    best = cps.representative(ends)
    assert best == 1 and not ends[best]["met"]
    with pytest.raises(ValueError, match="有効な終点が無い"):
        cps.representative([dict(valid=False, met=False, loss=1.0)])


def test_recovery_needs_all_realizations():
    assert cps.is_recovered(np.array([0.1, 0.05, 0.0, 0.099, 0.1]), 0.1)
    assert not cps.is_recovered(np.array([0.1, 0.05, 0.0, 0.1000001, 0.1]), 0.1)


# ---------------------------------------------------------------- 雑音
def test_bootstrap_noise_shape_determinism_and_counts():
    rng = np.random.default_rng(1)
    records = rng.normal(size=(48, 600))
    log10_c = np.repeat(CONCENTRATIONS, [6, 12, 12, 6, 12]).astype(float)
    residuals = cps.residual_waveforms(records, log10_c, CONCENTRATIONS)
    assert [len(r) for r in residuals] == [6, 12, 12, 6, 12]
    for r, c in zip(residuals, CONCENTRATIONS):
        np.testing.assert_allclose(r.mean(axis=0), 0.0, atol=1e-12)
    n = np.array([6, 12, 12, 6, 12])
    a = cps.bootstrap_noise(np.random.default_rng(5), residuals, n)
    b = cps.bootstrap_noise(np.random.default_rng(5), residuals, n)
    assert a.shape == (5, 600)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(cps.noise_standard_error(np.array([2.0, 4.0]), np.array([4, 16])), [1.0, 1.0])


# ---------------------------------------------------------------- 識別
def test_direction_labels_threshold_and_weak():
    n_rows = 2000
    s = np.sqrt(n_rows) * np.array([100.0, 3.0, 1.99, 0.05])
    labels = cps.direction_labels(s, n_rows, 2.0, 1e-3)
    assert labels.tolist() == [cps.IDENTIFIED, cps.IDENTIFIED, cps.UNIDENTIFIED, cps.UNIDENTIFIED]
    s = np.sqrt(n_rows) * np.array([1e5, 3.0])                                     # 比 3e-5 < 1e-3、ただし識別される側 → 弱識別
    assert cps.direction_labels(s, n_rows, 2.0, 1e-3).tolist() == [cps.IDENTIFIED, cps.WEAK]
    exactly = np.sqrt(n_rows) * np.array([10.0, 2.0])                              # s/√N = k ちょうどは「識別されない」ではない
    assert cps.direction_labels(exactly, n_rows, 2.0, 1e-3)[1] == cps.IDENTIFIED


def test_unidentified_coefficients_are_counted_per_direction_and_point():
    vt = np.array([[0.1, 0.9, 0.1], [0.9, 0.1, 0.1], [0.1, 0.1, 0.9]])
    labels = np.array([cps.IDENTIFIED, cps.UNIDENTIFIED, cps.UNIDENTIFIED])
    assert cps.counted_coefficients(labels, vt, 3).tolist() == [True, False, True]
    counted = np.array([[True, False, True]] * 16 + [[False, False, False]] * 16)
    assert cps.unidentified_coefficients(counted, 16).tolist() == [True, False, True]
    assert cps.unidentified_coefficients(counted[1:], 16).tolist() == [False, False, False]      # 15 点では足りない


def test_weighted_jacobian_rows_and_singular_values():
    derivative = np.ones((5, 400, 2))
    derivative[:, :, 1] = 0.0
    weights = np.array([1.0, 2.0, 4.0, 1.0, 1.0])
    jacobian = cps.weighted_jacobian(derivative, weights)
    assert jacobian.shape == (2000, 2) and jacobian[400, 0] == 0.5
    s, vt = cps.singular_system(jacobian)
    assert s[1] == pytest.approx(0.0, abs=1e-12) and abs(vt[0][0]) == pytest.approx(1.0)


def test_derivative_matches_finite_difference_and_linearity_for_a_linear_model():
    v_hat = synthetic_voltage()
    region = cps.make_region("linear", real_ranges()["linear"])
    z = cps.unit_to_z(region, np.array([0.5, 0.5]))
    derivative = cps.window_derivative("linear", region, z, v_hat, TAU_K, 1e-4)
    assert derivative.shape == (5, 400, 2)
    width = region.z_high - region.z_low
    a = cps.z_to_x(region, z)[0]
    base = cps.predict("linear", cps.z_to_x(region, z), v_hat, TAU_K)[:, 200:]
    bumped = cps.predict("linear", cps.z_to_x(region, z + np.array([1e-6, 0.0])), v_hat, TAU_K)[:, 200:]
    np.testing.assert_allclose(derivative[:, :, 0], (bumped - base) / (1e-6 / width[0]), rtol=1e-4, atol=1e-6)
    assert a > 0
    narrow = cps.make_region("linear", dict(a=[1.0, 1.001], tau_c=[3.0, 3.003]))            # 領域が狭ければ線形近似は合う
    z_narrow = cps.unit_to_z(narrow, np.array([0.5, 0.5]))
    weights = np.ones(5)
    s, vt = cps.singular_system(cps.weighted_jacobian(cps.window_derivative("linear", narrow, z_narrow, v_hat, TAU_K, 1e-4), weights))
    actual, linear = cps.linearity_ratios("linear", narrow, z_narrow, v_hat, TAU_K, weights, s, vt)
    np.testing.assert_allclose(actual / linear, 1.0, atol=1e-2)
    s, vt = cps.singular_system(cps.weighted_jacobian(derivative, weights))                 # 想定領域の全幅（a は 6 桁）では非線形で、比は 1 から大きく外れる
    actual, linear = cps.linearity_ratios("linear", region, z, v_hat, TAU_K, weights, s, vt)
    assert np.isfinite(actual / linear).all() and (np.abs(np.log10(actual / linear)) > 0.1).any()


# ---------------------------------------------------------------- 境界
def bounds_by_name(rows: list) -> dict:
    return {r["name"]: r for r in rows}


def test_bounds_narrow_with_margins_and_report_unresolvable_coefficients():
    region = cps.make_region("gated", dict(theta_g=[-2.0, 6.0], s_g=[0.05, 5.0], g_g=[0.001, 1000.0], tau_c=[0.1, 30.0]))
    u = cps.sobol_unit(4, 1, 32)
    true_x = np.array([cps.unit_to_x(region, row) for row in u])
    recovered = np.zeros(32, bool)
    recovered[[3, 9, 17]] = True
    # 回復した点の範囲が全 32 点の範囲と両端で一致する係数を作る：その係数について、32 点の最小・最大の点を回復した点に含める
    low_row, high_row = int(np.argmin(true_x[:, 3])), int(np.argmax(true_x[:, 3]))
    recovered[[low_row, high_row]] = True
    rows = bounds_by_name(cps.decide_bounds(region, true_x, recovered))
    tau = rows["tau_c"]
    assert tau["status"] == cps.NOT_NARROWABLE and (tau["low"], tau["high"]) == (0.1, 30.0) and tau["recovered_low"] == true_x[:, 3].min()
    theta = rows["theta_g"]
    found = true_x[recovered, 0]
    width = found.max() - found.min()
    assert theta["status"] == cps.NARROWED                                           # θ_g は区間の幅を各端に足す
    assert theta["low"] == pytest.approx(found.min() - width) and theta["high"] == pytest.approx(found.max() + width)
    scale = rows["g_g"]
    assert scale["status"] == cps.NARROWED                                           # log の係数は各端 10 倍
    assert scale["low"] == pytest.approx(true_x[recovered, 2].min() / 10) and scale["high"] == pytest.approx(true_x[recovered, 2].max() * 10)
    for row in rows.values():                                                        # 広げた感度は主の境界にもう 1 回、同じ余白を足す
        is_log = row["name"] != "theta_g"
        expected = cps.margin(row["low"], row["high"], is_log)
        assert (row["widened_low"], row["widened_high"]) == pytest.approx(expected)


def test_bounds_without_recovered_points_are_the_initial_values():
    region = cps.make_region("linear", real_ranges()["linear"])
    true_x = np.array([cps.unit_to_x(region, row) for row in cps.sobol_unit(2, 1, 32)])
    rows = cps.decide_bounds(region, true_x, np.zeros(32, bool))
    assert {r["status"] for r in rows} == {cps.NOT_RECOVERED}
    assert [(r["low"], r["high"]) for r in rows] == [(0.001, 1000.0), (0.1, 30.0)]
    assert all(not r["beyond_initial"] for r in rows)


def test_bounds_with_all_points_recovered_are_all_unresolvable_and_margin_can_leave_the_initial_region():
    region = cps.make_region("linear", real_ranges()["linear"])
    true_x = np.array([cps.unit_to_x(region, row) for row in cps.sobol_unit(2, 1, 32)])
    assert {r["status"] for r in cps.decide_bounds(region, true_x, np.ones(32, bool))} == {cps.NOT_NARROWABLE}
    few = np.zeros(32, bool)
    few[int(np.argmin(true_x[:, 0]))] = True                                         # 1 点だけ回復：a の最小の点 → 余白で初期の下限の外に出る
    rows = bounds_by_name(cps.decide_bounds(region, true_x, few))
    assert rows["a"]["status"] == cps.NARROWED and rows["a"]["beyond_initial"] and rows["a"]["low"] < 0.001


# ---------------------------------------------------------------- 8.1 節の分類
def delta_for(n_front: int, n_back: int, front_value: float = -1.0, back_value: float = 1.0) -> tuple:
    """20 fold（4 fold × 5 セット）の ΔJ：先頭から n_front 個が前者が低い、続く n_back 個が後者が低い、残りは引き分け。"""
    delta = np.zeros(20)
    delta[:n_front] = front_value
    delta[n_front:n_front + n_back] = back_value
    return delta, np.repeat(np.arange(1, 6), 4)


def test_classification_fold_count_boundary():
    for n, expected in [(15, cps.FRONT_LOWER), (14, cps.NO_DIRECTION)]:
        delta, sets = np.zeros(20), np.repeat(np.arange(1, 6), 4)
        order = np.arange(20).reshape(5, 4).T.ravel()                                # fold を各セットに均等にばらまく
        delta[order[:n]] = -1.0
        assert cps.classify_direction(delta, sets)["label"] == expected
        mirrored = cps.classify_direction(-delta, sets)
        assert mirrored["label"] == (cps.BACK_LOWER if n == 15 else cps.NO_DIRECTION)


def test_classification_needs_negative_mean_and_four_sets():
    sets = np.repeat(np.arange(1, 6), 4)
    delta = np.full(20, -1.0)
    delta[:5] = [-0.01] * 5
    delta[15:] = [30.0] * 5                                                          # 15 fold は前者が低いが、平均が正になる大きな逆向き
    result = cps.classify_direction(delta, sets)
    assert result["n_front"] == 15 and result["mean_delta"] > 0 and result["label"] == cps.NO_DIRECTION
    spread = np.full(20, -1.0)
    spread[16:] = 0.0                                                                # セット 5 が全部引き分け → 前者が低いセットは 4（境界で成立）
    assert cps.classify_direction(spread, sets)["sets_front"] == 4 and cps.classify_direction(spread, sets)["label"] == cps.FRONT_LOWER
    three = np.full(20, -1.0)
    three[12:] = [0.5, 0.5, 0.5, 0.5, 5, 5, 5, 5]                                   # 前者が低いセットは 3 まで
    three[:12] = -1.0
    out = cps.classify_direction(three, sets)
    assert out["sets_front"] == 3 and out["label"] == cps.NO_DIRECTION


def test_ties_are_counted_for_neither_side():
    delta, sets = delta_for(10, 5)
    result = cps.classify_direction(delta, sets)
    assert (result["n_front"], result["n_back"]) == (10, 5) and result["label"] == cps.NO_DIRECTION


# ---------------------------------------------------------------- 10.1 節の条件
def test_opening_conditions():
    assert cps.no_recovery_condition(11, 11)
    assert not cps.no_recovery_condition(10, 11)
    quiet = [cps.NO_DIRECTION] * 5
    assert not cps.false_positive_condition(dict(linear=quiet, gated=[cps.FRONT_LOWER] + quiet[1:]), 2)
    assert cps.false_positive_condition(dict(linear=quiet, gated=[cps.FRONT_LOWER, cps.BACK_LOWER] + quiet[2:]), 2)


# ---------------------------------------------------------------- configs/ca_bounds の事前確認
def test_existing_bounds_folder_stops_the_run(tmp_path):
    folder = tmp_path / "ca_bounds"
    script.check_bounds_absent(str(folder))
    folder.mkdir()
    with pytest.raises(ValueError, match="実行の前に存在する"):
        script.check_bounds_absent(str(folder))
    config = script.load_config("configs/ca_prior_sensitivity.json")
    config["bounds"]["folder"] = str(folder)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    for argv in (["x", str(config_path), "full"], ["x", str(config_path), "timing", "1-1", "10"]):
        with pytest.raises(ValueError, match="実行の前に存在する"):
            script.main(argv)


def test_bounds_are_written_once_with_a_manifest_and_verified(tmp_path):
    config = script.load_config("configs/ca_prior_sensitivity.json")
    config["bounds"]["folder"] = str(tmp_path / "ca_bounds")
    rows = []
    for s, f in script.FOLDS:
        for candidate in cps.CANDIDATES:
            region = cps.make_region(candidate, config["regions"][candidate])
            true_x = np.array([cps.unit_to_x(region, row) for row in cps.sobol_unit(len(region.names), 1, 32)])
            for row in cps.decide_bounds(region, true_x, np.zeros(32, bool)):
                row = script.include_voltage_range(row, -3.0, 7.0)                    # θ_g の初期 [−2, 6] より広い V̂ の範囲を含める
                rows.append(dict(split_set=s, outer_fold=f, candidate=candidate, n_recovered_points=0, **row))
    table = pd.DataFrame(rows)
    unidentified = {(s, f, c): [] for s, f in script.FOLDS for c in cps.CANDIDATES}
    voltage_range = pd.DataFrame([dict(split_set=s, outer_fold=f, v_window_min=-1.5, v_window_max=4.0, v_arms_min=-1.5, v_arms_max=4.0) for s, f in script.FOLDS])
    shas = script.write_bounds(config, table, unidentified, voltage_range, "results/test")
    assert len(shas) == 20 and script.bounds_intact(config["bounds"]["folder"]) == (True, [])
    with open(os.path.join(config["bounds"]["folder"], "1-1.json")) as f:
        content = json.load(f)
    assert content["candidates"]["linear"]["status"] == cps.NOT_RECOVERED and content["rules"]["identification"]["k"] == 2.0
    assert content["candidates"]["gated"]["coefficients"]["theta_g"]["v_window_range"] == [-1.5, 4.0]
    assert "v_window_range" not in content["candidates"]["gated"]["coefficients"]["s_g"]
    assert not os.path.exists(config["bounds"]["folder"] + script.TEMPORARY_SUFFIX)     # 一時フォルダは名前を変えて無くなる
    with pytest.raises(ValueError, match="存在する"):
        script.write_bounds(config, table, unidentified, voltage_range, "results/test")
    with open(os.path.join(config["bounds"]["folder"], "3-2.json"), "a") as f:
        f.write(" ")
    ok, problems = script.bounds_intact(config["bounds"]["folder"])
    assert not ok and problems == ["3-2.json: sha256 が一覧と違う"]


# ---------------------------------------------------------------- fold の処理（小さい設定）
def small_config() -> dict:
    config = script.load_config("configs/ca_prior_sensitivity.json")
    config = copy.deepcopy(config)
    config["synthetic"].update(n_true_points=2, n_realizations=2)
    config["starts"]["n_starts"] = 2
    config["fit"].update(max_nfev=15)
    config["fit"]["continuation"]["max_nfev"] = 15
    config["identification"].update(min_points=1, linearity_points=1)
    return config


def synthetic_fold() -> dict:
    rng = np.random.default_rng(3)
    t = np.arange(600)
    log10_c = np.repeat(CONCENTRATIONS, [6, 12, 12, 6, 12]).astype(float)
    shape = np.where(t < 200, 0.0, 1 - np.exp(-(t - 200) / 50.0))
    records = np.array([0.5 * (c + 10) * shape + rng.normal(0, 0.3, 600).cumsum() * 0.01 for c in log10_c])
    ids = [f"r{i}" for i in range(len(log10_c))]
    baseline = {name: np.zeros(len(log10_c)) for name in cd.BASELINE_WINDOWS}
    arms = {"A": synthetic_voltage(), "B": 1.2 * synthetic_voltage()}
    return dict(split_set=1, outer_fold=1, records=records, log10_c=log10_c, v_hat=synthetic_voltage(), n_eval=np.array([2, 4, 4, 2, 4]),
                ids=ids, baseline=baseline, v_arms=arms)


def test_fold_steps_produce_the_planned_tables():
    config = small_config()
    ctx = script.fold_context(synthetic_fold(), config)
    result = script.collect(script.fold_steps(ctx), None)
    tables = {name: pd.DataFrame(rows) for name, rows in result["tables"].items()}
    assert not result["limit_reached"]
    assert len(tables["voltage_range"]) == 1 and tables["voltage_range"].v_window_max[0] == synthetic_fold()["v_hat"][:, 200:].max()
    recovery = tables["recovery"]
    free = recovery[recovery.stage == "free"]
    assert len(free) == 3 * 2 * 2 and set(free.candidate) == set(cps.CANDIDATES)             # 候補 × 点 × 実現
    assert {"r", "r_c-9", "r_c-5", "nfev", "representative_met", "du_tau_c"} <= set(recovery.columns)
    endpoints = tables["endpoints"]
    assert {"status", "nfev", "q_opt", "loss", "x_tau_c", "representative"} <= set(endpoints.columns)
    assert endpoints.groupby(["candidate", "stage", "point", "realization"]).representative.sum().eq(1).all()
    ident = tables["identification"]
    assert set(ident.weighting) == {"train_se", "eval_se", "inverse_d"} and set(ident.region) == {"initial", "double"}
    assert set(tables["identification_summary"].coefficient) == {"a", "tau_c", "theta_g", "s_g", "g_g", "log_a", "s_e"}
    assert len(tables["linearity"]) > 0 and len(tables["fixing"]) == 3
    assert len(tables["power"]) == 2 * 6 and len(tables["false_positive"]) == 2 * 3
    # 評価の J：学習と同じ式。偽陽性の対は同じ評価目標で採点している
    assert (tables["false_positive"][["j_first", "j_second"]] >= 0).all().all()


def test_fixed_coefficients_are_refit_at_the_center_and_recorded():
    ctx = script.fold_context(synthetic_fold(), small_config())
    identification = script.identification_tables(ctx, "gated")
    identification["unidentified"] = np.array([False, True, True, False])                    # s_g・G_g を固定
    free = np.flatnonzero(~identification["unidentified"])
    row = script.fixing_row(ctx, "gated", identification, free, True)
    assert row["fixed"] == "s_g,g_g" and row["refit"] and row["unidentified_directions_after"] <= row["unidentified_directions_before"]
    out = script.recovery_point(ctx, "gated", "fixed", free, 0)
    recovery = pd.DataFrame(out["recovery"])
    assert set(recovery.stage) == {"fixed"} and len(recovery) == 2 and {"solver_warnings", "representative"} <= set(pd.DataFrame(out["endpoints"]).columns)
    u_true = ctx["true"]["gated"]["u"][0]
    np.testing.assert_allclose(recovery.du_s_g, 0.5 - u_true[1], atol=1e-12)                 # 固定した係数は中央（差 = 0.5 − 真の座標）
    assert script.fixing_row(ctx, "gated", dict(identification, unidentified=np.ones(4, bool)), np.array([], int), False)["unidentified_directions_after"] == 0.0


def test_collect_stops_when_the_deadline_has_passed_and_reports_progress():
    ctx = script.fold_context(synthetic_fold(), small_config())
    result = script.collect(script.fold_steps(ctx), 0.0)                                   # 期限が過去 → 最初の処理の後で止まる
    assert result["limit_reached"] and result["units"] == ["voltage_range"]
    assert len(result["tables"]["voltage_range"]) == 1 and len(result["tables"]["recovery"]) == 0


def test_noise_realizations_are_deterministic_per_fold_and_differ_between_folds():
    config = small_config()
    a = script.fold_context(synthetic_fold(), config)
    b = script.fold_context(synthetic_fold(), config)
    other = synthetic_fold()
    other["outer_fold"] = 2
    c = script.fold_context(other, config)
    np.testing.assert_array_equal(a["recovery_noise"][0], b["recovery_noise"][0])
    assert not np.array_equal(a["recovery_noise"][0], c["recovery_noise"][0])
    assert not np.array_equal(a["recovery_noise"][0], a["power_noise"][0]["first"])


def test_recovered_points_requires_the_planned_number_of_realizations():
    rows = [dict(split_set=1, outer_fold=1, candidate="linear", stage="free", point=0, realization=r, r=v, representative_met=True)
            for r, v in enumerate([0.01, 0.2])]
    table = script.recovered_points(pd.DataFrame(rows), 0.1, 2)
    assert table.recovered.tolist() == [False] and table.r_max.tolist() == [0.2]
    with pytest.raises(ValueError, match="実現の数"):
        script.recovered_points(pd.DataFrame(rows), 0.1, 3)


def test_unmet_representative_is_not_recovered():
    rows = [dict(split_set=1, outer_fold=1, candidate="linear", stage="free", point=0, realization=r, r=0.01, representative_met=m)
            for r, m in enumerate([True, False])]
    assert script.recovered_points(pd.DataFrame(rows), 0.1, 2).recovered.tolist() == [False]


def test_pair_classification_uses_fold_order():
    rows = []
    for s, f in script.FOLDS:
        rows.append(dict(split_set=s, outer_fold=f, realization=0, candidate="linear", j_first=1.0, j_second=2.0))
    result = script.classify_by_realization(pd.DataFrame(rows[::-1]), ["candidate"], "j_first", "j_second")
    assert result.label.tolist() == [cps.FRONT_LOWER] and result.n_front.tolist() == [20]


def test_timing_save_writes_progress_and_never_creates_bounds(world, tmp_path):
    import itertools
    config = small_config()
    config.update(recordings=os.path.join(world, "recordings.csv"), record_cv=dict(config["record_cv"], folder=os.path.join(world, "record_cv")))
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"folds": {}}))
    config["frozen"]["score_index"] = str(index)
    config["bounds"]["folder"] = str(tmp_path / "ca_bounds")
    ctx = script.fold_context(synthetic_fold(), config)
    result = script.collect(itertools.islice(script.fold_steps(ctx), 4), None)               # voltage_range・identification・recovery 2 点
    frames = {name: pd.DataFrame(rows) for name, rows in result["tables"].items()}
    out = tmp_path / "out"
    out.mkdir()
    script.save_timing(str(out), config, "configs/ca_prior_sensitivity.json", frames, result, dict(fold="1-1", limit_seconds=5.0, seconds_load=0.1, seconds_run=1.0))
    timing = json.loads((out / "timing.json").read_text())
    assert timing["units_done"] == ["voltage_range", "identification:linear", "recovery:linear:0", "recovery:linear:1"]
    assert timing["by_candidate"]["linear"]["endpoints"] > 0 and (out / "REPORT.md").exists() and (out / "inputs.json").exists()
    assert not os.path.exists(config["bounds"]["folder"])


def test_region_change_and_fixing_tables():
    rows = []
    for region, flag in (("initial", True), ("double", False)):
        rows.append(dict(split_set=1, outer_fold=1, candidate="gated", weighting="train_se", coefficient="s_g", region=region, unidentified=flag))
    changed = script.region_change_table(pd.DataFrame(rows))
    assert changed.train_se.tolist() == [1]
    fixing = pd.DataFrame([dict(split_set=1, outer_fold=1, candidate="gated", fixed="s_g", refit=True, unidentified_directions_before=2.0, unidentified_directions_after=0.0),
                           dict(split_set=1, outer_fold=2, candidate="gated", fixed="", refit=False, unidentified_directions_before=0.0, unidentified_directions_after=0.0)])
    summary = pd.DataFrame([dict(split_set=1, outer_fold=1, candidate="gated", stage="free", rate=0.25), dict(split_set=1, outer_fold=1, candidate="gated", stage="fixed", rate=0.5),
                            dict(split_set=1, outer_fold=2, candidate="gated", stage="free", rate=0.75)])
    table = script.fixing_rates(fixing, summary).iloc[0]
    assert table.folds_refit == 1 and table.rate_before == pytest.approx(0.5) and table.rate_after == pytest.approx(0.625)


def test_theta_bounds_include_the_model_arm_voltage_range():
    row = dict(name="theta_g", low=0.0, high=2.0, widened_low=-2.0, widened_high=4.0, initial_low=-2.0, initial_high=6.0, beyond_initial=False)
    out = script.include_voltage_range(row, -0.5, 3.0)
    assert (out["low"], out["high"], out["widened_low"], out["widened_high"]) == (-0.5, 3.0, -2.0, 4.0) and out["extended_by_v_range"]
    other = script.include_voltage_range(dict(row, name="s_g"), -0.5, 3.0)
    assert (other["low"], other["high"]) == (0.0, 2.0) and not other["extended_by_v_range"]


# ---------------------------------------------------------------- 第 3.3 版の実行前の修正（事前検査・作業領域と再開・境界の一時フォルダ・実行の条件）
def test_precheck_status_reports_without_stopping(tmp_path):
    folder = str(tmp_path)
    fx.make_world(folder)
    recordings = os.path.join(folder, "recordings.csv")
    pairs = rd.pair_table(recordings)
    split = rd.select_split(rd.load_splits(os.path.join(folder, "record_cv", "splits.csv")), 1, 1)
    assert not os.path.exists(os.path.join(folder, "ca_-9.csv"))
    write_calcium(folder, recordings)
    good = cd.outer_train_baseline_status(pairs, split)
    assert good["within_tolerance"] and good["max_180_199"] == 0.0
    train_ids = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    write_calcium(folder, recordings, baseline_error={train_ids[3]: 2e-3})
    bad = cd.outer_train_baseline_status(pairs, split)                               # 止めずに結果を返す
    assert not bad["within_tolerance"] and not bad["closest_window"] and np.isclose(bad["max_180_199"], 2e-3)


def test_bounds_are_not_written_when_a_temporary_folder_is_left(tmp_path):
    folder = str(tmp_path / "ca_bounds")
    os.makedirs(folder + script.TEMPORARY_SUFFIX)
    with pytest.raises(ValueError, match="書きかけ"):
        script.check_bounds_absent(folder)
    assert not os.path.exists(folder)


def fake_worker(task):
    """作業領域と再開のテスト用（決定論的で速い）。task = (config, split_set, outer_fold, score_folder)。"""
    _, s, f, _ = task
    rng = np.random.default_rng([7, s, f])
    if task[0].get("sleep"):
        time.sleep(task[0]["sleep"])
    return dict(info=dict(split_set=s, outer_fold=f), value=rng.normal(size=3), pid=os.getpid())


def fake_tasks(config=None):
    return [(config or {}, s, f, "unused") for s, f in script.FOLDS]


def test_resume_computes_only_missing_folds_and_gives_the_same_results(tmp_path):
    fresh, resumed = str(tmp_path / "fresh"), str(tmp_path / "resumed")
    os.makedirs(fresh)
    os.makedirs(resumed)
    guard = dict(after_folds=4, max_hours=6)
    script.run_folds(fake_tasks(), fresh, fake_worker, 2, guard)
    for s, f in script.FOLDS[:7]:                                                    # 前の実行で 7 fold が終わっていた
        script.write_atomic_pickle(script.work_path(resumed, s, f), dict(fake_worker(({}, s, f, "unused")), pid=-1))
    script.run_folds(fake_tasks(), resumed, fake_worker, 2, guard)
    a, b = script.load_results(fresh), script.load_results(resumed)
    assert [r["info"] for r in a] == [r["info"] for r in b] == [dict(split_set=s, outer_fold=f) for s, f in script.FOLDS]
    assert all(np.array_equal(x["value"], y["value"]) for x, y in zip(a, b))
    assert [r["pid"] == -1 for r in b] == [True] * 7 + [False] * 13                   # 終わっていた fold は計算し直さない


def test_load_results_stops_when_folds_are_missing(tmp_path):
    work = str(tmp_path)
    script.write_atomic_pickle(script.work_path(work, 1, 1), fake_worker(({}, 1, 1, "unused")))
    with pytest.raises(ValueError, match="未完の fold"):
        script.load_results(work)


def test_time_guard_stops_and_keeps_finished_folds(tmp_path):
    work = str(tmp_path)
    with pytest.raises(ValueError, match="見込み"):
        script.run_folds(fake_tasks(dict(sleep=0.05)), work, fake_worker, 2, dict(after_folds=2, max_hours=1e-9))
    done = script.done_folds(work)
    assert 2 <= len(done) < 20 and not [name for name in os.listdir(work) if name.endswith(".tmp")]


def test_fold_processing_is_deterministic():
    config = small_config()
    first = script.collect(script.fold_steps(script.fold_context(synthetic_fold(), config)), None)["tables"]
    second = script.collect(script.fold_steps(script.fold_context(synthetic_fold(), config)), None)["tables"]
    for name in first:
        a, b = pd.DataFrame(first[name]), pd.DataFrame(second[name])
        drop = [c for c in a.columns if c == "seconds"]                              # 経過時間だけは実行ごとに違う
        pd.testing.assert_frame_equal(a.drop(columns=drop), b.drop(columns=drop))


def test_run_info_records_plan_and_code_state():
    info = script.run_info("configs/ca_prior_sensitivity.json")
    assert info["plan"]["path"] == "docs/ca_record_cv_plan.md" and len(info["plan"]["sha256"]) == 64 and info["plan"]["status"].startswith("**状態**")
    assert set(script.CODE_FILES) <= set(info["sha256"]) and len(info["git"]["head"]) == 40 and isinstance(info["git"]["status"], list)


def test_interrupted_bounds_writing_leaves_no_final_folder(tmp_path, monkeypatch):
    config = script.load_config("configs/ca_prior_sensitivity.json")
    config["bounds"]["folder"] = str(tmp_path / "ca_bounds")
    calls = []

    def failing_json(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("書き込みの途中で止まった（模擬）")
        return dict(dummy=len(calls))

    monkeypatch.setattr(script, "bounds_json", failing_json)
    with pytest.raises(RuntimeError, match="途中"):
        script.write_bounds(config, pd.DataFrame(), {}, pd.DataFrame(), "results/test")
    assert not os.path.exists(config["bounds"]["folder"]) and os.path.exists(config["bounds"]["folder"] + script.TEMPORARY_SUFFIX)
    with pytest.raises(ValueError, match="書きかけ"):
        script.check_bounds_absent(config["bounds"]["folder"])
