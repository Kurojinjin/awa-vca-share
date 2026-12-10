"""awa_vca/calcium/data.py・awa_vca/calcium/prior_sensitivity.py（段階 0.5）のテスト。合成の小さい例だけ（実データは読まない）。

確かめること：外側評価側の Ca の拒否（読む前に ValueError）、フレーム 180〜199 の検査、凍結の sha256 不一致での停止、configs/ca_bounds が既にあれば停止、
座標の往復、雑音なしの合成での予測の回復、識別の判定・数え方、境界の規則（絞れない係数・回復点なし）、8.1 節の分類の境界値、10.1 節の条件、
小さい設定での fold の処理（表の行数・時間の上限での停止）。
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest

from awa_vca.calcium import data as cd
from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.base import data
from awa_vca.record_cv import data as rd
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
    from awa_vca.calcium import linear_drive
    np.testing.assert_allclose(cps.predict("linear", np.array([2.0, 3.0]), v_hat, TAU_K)[2], linear_drive.predict_calcium(v_hat[2], 2.0, 3.0, TAU_K)["calcium"])


def test_non_finite_prediction_stops():
    with pytest.raises(ValueError, match="有限でない"):
        cps.predict("exp", np.array([700.0, 0.05, 3.0]), 100.0 * synthetic_voltage(), TAU_K)




def test_residual_vector_squares_to_the_loss():
    rng = np.random.default_rng(0)
    prediction, target, d = rng.normal(size=(5, 600)), rng.normal(size=(5, 600)), np.array([1.0, 2.0, 3.0, 0.5, 1.5])
    f = cps.residual_vector(prediction, target, d)
    assert f.shape == (2000,) and np.sum(f ** 2) == pytest.approx(cps.window_loss(prediction, target, d), rel=1e-12)
    by_hand = np.mean([np.mean((prediction[c, 200:] - target[c, 200:]) ** 2) / d[c] ** 2 for c in range(5)])
    assert cps.window_loss(prediction, target, d) == pytest.approx(by_hand, rel=1e-12)


SETTINGS = dict(ftol=1e-8, xtol=1e-8, gtol=1e-6, tol_opt=1e-6, max_nfev=200, jac="3-point", x_scale="jac",
                continuation=dict(ftol=None, xtol=None, gtol=1e-6, max_nfev=200))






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


















