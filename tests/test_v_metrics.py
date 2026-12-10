"""V の評価指標（v_metrics.py）と確認（analyses/v_metric/checks.py）のテスト。docs/v_metric_plan.md 第 3 版の 2 節・7.1 節。"""
import json

import numpy as np
import pytest

from analyses.v_metric import checks as mc
from awa_vca.base import ridge_readout
from awa_vca.voltage import metrics as vm

CFG = json.load(open("configs/v_metric_checks.json"))


def wave(rng, n=1):
    return rng.normal(size=(n, 600)).cumsum(axis=1) * 0.05


def test_baseline_individual_then_mean_equals_mean_then_subtract():
    rng = np.random.default_rng(0)
    v = wave(rng, 8) + 3.0
    a = vm.baseline_correct(v).mean(0)
    b = vm.baseline_correct(v.mean(0))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_design_matrix_target_with_individual_baselines():
    """design_matrix は個体の和を使う：個体ごとに引いた y は、元の y から √n·（基準の平均）を引いたものに等しい。"""
    rng = np.random.default_rng(1)
    v = wave(rng, 6)
    log10_c = np.array([-9, -9, -8, -8, -8, -6], dtype=float)
    states = {c: rng.normal(size=(600, 5)) for c in [-9.0, -8.0, -6.0]}
    _, y_raw = ridge_readout.design_matrix(states, v, log10_c, [-9.0, -8.0, -6.0])
    _, y_corr = ridge_readout.design_matrix(states, vm.baseline_correct(v), log10_c, [-9.0, -8.0, -6.0])
    expected = []
    for c in [-9.0, -8.0, -6.0]:
        n = (log10_c == c).sum()
        expected.append(np.full(600, np.sqrt(n) * v[log10_c == c, :200].mean()))
    np.testing.assert_allclose(y_raw - y_corr, np.concatenate(expected), atol=1e-12)


def test_smooth_zero_is_identity_and_preserves_constant():
    x = np.linspace(-1, 1, 600)
    np.testing.assert_array_equal(vm.smooth(x, 0.0), x)
    for sigma in [0.05, 0.1, 0.25]:
        np.testing.assert_allclose(vm.smooth(np.full(600, 2.5), sigma), 2.5, atol=1e-12)
    with pytest.raises(ValueError):
        vm.smooth(x, -0.1)


def test_kernel_radius_matches_scipy():
    for sigma, radius in [(0.05, 4), (0.1, 8), (0.25, 20)]:
        impulse = np.zeros(101)
        impulse[50] = 1
        k = vm.smooth(impulse, sigma)
        assert vm.kernel_radius(sigma) == radius
        assert np.count_nonzero(k) == 2 * radius + 1


def test_mse_scales_with_square():
    rng = np.random.default_rng(2)
    y, p = wave(rng)[0], wave(rng)[0]
    for sigma in [0.0, 0.1]:
        base = vm.squared_error(p, y, sigma)
        np.testing.assert_allclose(vm.squared_error(3 * p, 3 * y, sigma), 9 * base, rtol=1e-12)


def test_nrmse_invariant_when_floor_not_applied():
    y = mc.base_template(CFG["templates"]["medium"], CFG)
    p = 0.8 * y
    floor = 1e-3
    assert vm.response_rms(y) > floor
    for sigma in [0.0, 0.25]:
        np.testing.assert_allclose(vm.nrmse(2 * p, 2 * y, sigma, floor), vm.nrmse(p, y, sigma, floor), rtol=1e-12)


def test_nrmse_formula_when_floor_applied_and_boundary_continuity():
    y = mc.base_template(CFG["templates"]["small"], CFG)
    p = np.zeros(600)
    a = float(vm.response_rms(y))
    floor = 2 * a
    np.testing.assert_allclose(vm.nrmse(p, y, 0.0, floor), np.sqrt(np.mean(y[200:] ** 2)) / floor, rtol=1e-12)
    values = [float(vm.nrmse(p, y, 0.0, f)) for f in a * np.array([0.999999, 1.0, 1.000001])]
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, values[1], rtol=1e-5)
    with pytest.raises(ValueError):
        vm.nrmse(p, y, 0.0, 0.0)
    assert np.isfinite(vm.nrmse(p, np.zeros(600), 0.0, 0.1))


def test_aggregations():
    values = np.array([[1.0, 3.0], [2.0, 2.0]])
    assert vm.aggregate_a(values) == 2.0
    assert vm.aggregate_b(values) == pytest.approx(np.sqrt(np.mean(values ** 2)))
    assert vm.aggregate_b(values) >= vm.aggregate_a(values)
    assert vm.aggregate_m(values) == 2.0


def test_bootstrap_fluctuation_not_degenerate_and_resamples_with_replacement():
    rng = np.random.default_rng(3)
    v = wave(rng, 8)
    log10_c = np.full(8, -9.0)
    e = mc.residuals(v, log10_c, -9.0)
    np.testing.assert_allclose(e.mean(0), 0, atol=1e-12)          # 全個体の平均は 0（非復元で全部選ぶと退化する理由）
    f = mc.draw_fluctuations(e, 200, np.random.default_rng(4))
    assert f.shape == (200, 600)
    assert np.sqrt(np.mean(f[:, 200:] ** 2, axis=1)).min() > 0
    np.testing.assert_allclose(f[:, :200].mean(1), 0, atol=1e-12)   # 基準補正済みの残差なので刺激前の平均は 0


def test_templates():
    t = mc.time_axis()
    for params in CFG["templates"].values():
        w = mc.base_template(params, CFG)
        assert np.all(w[:200] == 0)
        assert 11.0 <= t[np.argmax(w)] <= 12.0
        assert w[400:].min() < 0
        no_peak = mc.template(params, CFG, 10.0, 20.0, with_peak=False)
        assert no_peak.max() < w.max()
    params = CFG["templates"]["large"]
    late = mc.template(params, CFG, 10.25, 20.0)
    assert np.all(late[:205] == 0) and late[205] < 1e-3 * params["peak"] and late[206] > late[205]   # 立ち上がりの時刻は山の裾（約 3e−4 倍）だけ
    longer = mc.template(params, CFG, 10.0, 20.5)
    np.testing.assert_allclose(longer[:400], mc.base_template(params, CFG)[:400])


def test_detection_and_minimum_detectable():
    ref = np.arange(100.0)
    assert mc.detection(ref, ref + 1000, 95, 0.95)[1]
    assert not mc.detection(ref, ref, 95, 0.95)[1]
    grid = np.array([0.1, 0.2, 0.3, 0.4])
    assert mc.minimum_detectable(grid, np.array([True, False, True, True])) == 0.3
    assert mc.minimum_detectable(grid, np.array([True, True, True, False])) == float("inf")


def test_load_train_excludes_test_concentration():
    from awa_vca.base.record_load import load_train
    _, log10_c = load_train()
    assert -7.0 not in set(log10_c.tolist())
    assert len(log10_c) == 48


# ---------------------------------------------------------------- 合成試験の固定分母（analyses/v_metric/checks_fixed_n.py）
from analyses.v_metric import checks_fixed_n as mf


def test_case_denominator_fixed_over_draws_predictions_and_sigma():
    y_true = mc.base_template(CFG["templates"]["medium"], CFG)
    floor = 0.1
    d = mf.case_denominator(y_true, floor)
    assert np.ndim(d) == 0 and d == max(float(vm.response_rms(y_true)), floor)
    assert mf.case_denominator(np.zeros(600), floor) == floor
    rng = np.random.default_rng(5)
    obs = y_true[None] + 0.1 * rng.normal(size=(50, 600))
    err = mf.make_error("N", d)
    for sigma in [0.0, 0.1]:
        for pred in [y_true, np.zeros(600), 1.2 * y_true]:
            np.testing.assert_allclose(err(pred, obs, sigma), np.sqrt(vm.squared_error(pred, obs, sigma)) / d, rtol=1e-12)
    with pytest.raises(ValueError):
        vm.nrmse_given(y_true, obs, 0.0, np.full(50, d))


def test_m_and_fixed_n_exceedance_correspond():
    """固定分母では N = sqrt(E)/d は E の単調変換。描画ごとの超過の判定は、閾値を同じ変換で写せば一致する。
    np.percentile の線形補間は平方根と交換しないので、閾値の付近だけ違い得る（その件数を確かめる）。"""
    rng = np.random.default_rng(6)
    ref = rng.gamma(2.0, 0.01, size=1000)
    defect = ref + rng.gamma(2.0, 0.01, size=1000)
    d = 0.3
    exceed_m = defect > np.percentile(ref, 95)
    exceed_n = np.sqrt(defect) / d > np.percentile(np.sqrt(ref) / d, 95)
    exceed_n_mapped = np.sqrt(defect) / d > np.sqrt(np.percentile(ref, 95)) / d
    np.testing.assert_array_equal(exceed_m, exceed_n_mapped)
    low, high = sorted([np.percentile(ref, 95), (np.percentile(np.sqrt(ref), 95)) ** 2])
    differ = exceed_m != exceed_n
    assert np.all((defect[differ] > low) & (defect[differ] <= high))


def test_nrmse_given_scale_invariance_when_floor_not_applied():
    y = mc.base_template(CFG["templates"]["large"], CFG)
    p = 0.7 * y
    floor = 1e-3
    for k in [0.5, 2.0]:
        d1, dk = mf.case_denominator(y, floor), mf.case_denominator(k * y, floor)
        np.testing.assert_allclose(vm.nrmse_given(k * p, k * y, 0.0, dk), vm.nrmse_given(p, y, 0.0, d1), rtol=1e-12)


def test_nrmse_given_floor_boundary_continuity():
    y = mc.base_template(CFG["templates"]["small"], CFG)
    a = float(vm.response_rms(y))
    values = []
    for scale in [0.999999, 1.0, 1.000001]:
        d = mf.case_denominator(y, a * scale)
        values.append(float(vm.nrmse_given(np.zeros(600), y, 0.0, d)))
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, values[1], rtol=1e-5)
