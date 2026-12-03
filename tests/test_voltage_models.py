"""V 生成モデル D1・D2・C の実装（awa_vca/voltage_*.py、passive_voltage.py、record_cv_objective.py）と、数値照合 voltage_numeric_checks.py のテスト。

式との対応は n = 8 の小さい上流で、各照合の関数は小さい大きさ（2 濃度、n = 8、少ない点）で呼んで合格することを確かめる。合成入力だけ。
結果フォルダは作らない（voltage_numeric_checks.main は呼ばない）。
"""
import copy
import json
import math

import numpy as np
import pytest

import v_metrics as vm
import voltage_numeric_checks as vnc
from awa_vca import passive_voltage as pv
from awa_vca import record_cv_objective as ro
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf
from awa_vca import voltage_stability as vs

DT = 0.05


def load_config():
    with open("configs/voltage_numeric_checks.json") as f:
        return json.load(f)


def small_config():
    """2 濃度・n = 8・少ない点（数秒）。判定基準は config のまま。"""
    cfg = load_config()
    cfg["upstream"].update(n=8, log10_concentrations=[-9, -5])
    cfg["records_per_concentration"] = [4, 8]
    # 正式の照合（config）は h = 1e-6。このテストだけ h = 1e-4 にしている：1e-6 ではノルムの小さい列で差分の丸め誤差が基準を超えうる
    # （設計草案 第 3 版の変更履歴）。h = 1e-6 での結果は、照合の N1 と N1-刻み の行で別に見る。
    cfg["n1"].update(n_random_points=1, edge_positions=[0.999], rel_step=1e-4)
    cfg["n3"]["max_nfev"] = 5
    cfg["n4c"].update(n_points=12, n_steps=3000, exclusion=0.05)
    cfg["n6"]["n_points"] = 3
    cfg["n8"].update(n_steps=5000, n_fine_grid=20001)
    cfg["n9"]["n_pairs"] = 3
    return cfg


@pytest.fixture(scope="module")
def cfg():
    return small_config()


@pytest.fixture(scope="module")
def syn(cfg):
    return vnc.build_synthetic(cfg)


# ---------------------------------------------------------------- C
def test_passive_filter_matches_recursion():
    rng = np.random.default_rng(0)
    current = rng.normal(size=50)
    a = math.exp(-DT / 0.3)
    v, expected = 0.0, []
    for i_k in current:
        v = a * v + (1 - a) * i_k
        expected.append(v)
    np.testing.assert_allclose(pv.passive_voltage(current, 0.3), expected, rtol=0, atol=1e-14)


def test_filtered_states_times_w_equals_filtered_current():
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(40, 6)), rng.normal(size=6)
    np.testing.assert_allclose(pv.filtered_states(x, 0.2) @ w, pv.passive_voltage(x @ w, 0.2), rtol=0, atol=1e-13)
    assert pv.filtered_states(x, 0.2).shape == x.shape


def test_decay_rejects_nonpositive_tau():
    with pytest.raises(ValueError):
        pv.decay(0.0)


# ---------------------------------------------------------------- D1・D2 の順伝播（式との対応）
def reference_forward(x, w, tau_v, tau_m, s, m_rest, kappa, g_r=None, tau_r=None):
    """設計草案 3 節の更新を、math だけで書いた参照。g_r が None なら D1。"""
    a_v, a_m = math.exp(-DT / tau_v), math.exp(-DT / tau_m)
    theta = -s * math.log(m_rest / (1 - m_rest))
    g = kappa * s / (m_rest * (1 - m_rest))
    v, m, r = 0.0, m_rest, 0.0
    out = []
    for x_k in x:
        current = float(x_k @ w)
        m_new = a_m * m + (1 - a_m) / (1 + math.exp(-(v - theta) / s))
        recovery = 0.0
        if g_r is not None:
            a_r = math.exp(-DT / tau_r)
            r = a_r * r + (1 - a_r) * v
            recovery = g_r * r
        v = a_v * v + (1 - a_v) * (current + g * (m_new - m_rest) - recovery)
        m = m_new
        out.append((v, m, r))
    return np.array(out)


def test_d1_forward_matches_reference():
    rng = np.random.default_rng(2)
    x, w = rng.normal(size=(60, 8)), rng.normal(size=8)
    p = va.d1_pack(w, 0.2, 0.5, 0.4, 0.25, 0.5)
    v, m = va.d1_forward(p, x)
    expected = reference_forward(x, w, 0.2, 0.5, 0.4, 0.25, 0.5)
    np.testing.assert_allclose(np.column_stack([v, m]), expected[:, :2], rtol=0, atol=1e-13)
    assert v.shape == m.shape == (60,)


def test_d2_forward_matches_reference():
    rng = np.random.default_rng(3)
    x, w = rng.normal(size=(60, 8)), rng.normal(size=8)
    p = va.d2_pack(w, 0.2, 0.5, 0.4, 0.25, 0.5, 0.7, 2.0)
    v, m, r = va.d2_forward(p, x)
    expected = reference_forward(x, w, 0.2, 0.5, 0.4, 0.25, 0.5, g_r=0.7, tau_r=2.0)
    np.testing.assert_allclose(np.column_stack([v, m, r]), expected, rtol=0, atol=1e-13)


def test_pack_unpack_roundtrip():
    w = np.arange(8.0)
    p = va.d2_pack(w, 0.2, 0.5, 0.4, 0.25, 0.5, 0.7, 2.0)
    assert len(p) == 8 + 7
    out = va.d2_unpack(p)
    np.testing.assert_allclose(out[1:], [0.2, 0.5, 0.4, 0.25, 0.5, 0.7, 2.0])
    assert len(va.d1_pack(w, 0.2, 0.5, 0.4, 0.25, 0.5)) == 8 + 5


def test_derived_quantities():
    theta, g = va.derived(0.25, 0.4, 0.5)
    assert theta == pytest.approx(-0.4 * math.log(1 / 3))
    assert g == pytest.approx(0.5 * 0.4 / 0.1875)
    assert 1 / (1 + math.exp(-(0 - theta) / 0.4)) == pytest.approx(0.25)          # m∞(0) = m_rest


def central_difference(forward, p, x, rel_step=1e-6):
    cols = []
    for j in range(len(p)):
        h = rel_step * max(1.0, abs(p[j]))
        up, down = p.copy(), p.copy()
        up[j] += h
        down[j] -= h
        cols.append((forward(up, x)[0] - forward(down, x)[0]) / (2 * h))
    return np.column_stack(cols)


@pytest.mark.parametrize("model", ["D1", "D2"])
def test_jacobian_matches_central_difference(model):
    rng = np.random.default_rng(4)
    x = np.tanh(rng.normal(size=(80, 8))) * 1.5
    w = rng.normal(size=8)
    if model == "D1":
        forward, jacobian = va.d1_forward, va.d1_jacobian
        p = va.d1_pack(w, 0.2, 0.5, 0.4, 0.25, 0.5)
    else:
        forward, jacobian = va.d2_forward, va.d2_jacobian
        p = va.d2_pack(w, 0.2, 0.5, 0.4, 0.25, 0.5, 0.7, 2.0)
    v, dv = jacobian(p, x)
    np.testing.assert_allclose(v, forward(p, x)[0], rtol=0, atol=1e-13)
    assert dv.shape == (80, len(p))
    fd = central_difference(forward, p, x)
    err = np.linalg.norm(dv - fd, axis=0)
    ref = np.linalg.norm(fd, axis=0)
    assert (err <= 1e-6 * ref).all()


def test_jacobian_kappa_columns_vanish_at_kappa_zero():
    rng = np.random.default_rng(5)
    x, w = rng.normal(size=(50, 8)), rng.normal(size=8)
    p = va.d1_pack(w, 0.2, 0.5, 0.4, 0.25, 0.0)
    _, dv = va.d1_jacobian(p, x)
    assert np.abs(dv[:, 8 + 1:8 + 4]).max() == 0.0                    # τ_m・s・m_rest の列は κ = 0 で 0
    assert np.abs(dv[:, 8 + 4]).max() > 0                               # κ の列は 0 でない


# ---------------------------------------------------------------- 安定性
def test_d1_base_matrix_formula():
    tau_v, tau_m, m_rest, s, kappa = 0.2, 0.5, 0.25, 0.3, 0.5
    a_v, a_m = math.exp(-DT / tau_v), math.exp(-DT / tau_m)
    matrix = vs.d1_base_matrix(tau_v, tau_m, m_rest, s, kappa)
    assert np.linalg.det(matrix) == pytest.approx(a_v * a_m)
    one_minus = 1 - np.trace(matrix) + np.linalg.det(matrix)
    assert one_minus == pytest.approx((1 - a_v) * (1 - a_m) * (1 - kappa))


def test_d1_spectral_radius_crosses_one_at_kappa_one():
    below = vs.spectral_radius(vs.d1_base_matrix(0.2, 0.5, 0.25, 0.3, 0.99))
    above = vs.spectral_radius(vs.d1_base_matrix(0.2, 0.5, 0.25, 0.3, 1.01))
    assert below < 1 < above


def test_d2_matrix_reduces_to_d1_and_linear_part():
    d1 = vs.d1_base_matrix(0.2, 0.5, 0.25, 0.3, 0.5)
    d2 = vs.d2_base_matrix(0.2, 0.5, 2.0, 0.25, 0.3, 0.5, 0.0)
    np.testing.assert_allclose(d2[:2, :2], d1, atol=1e-15)
    linear = vs.d2_base_matrix(0.2, 0.5, 2.0, 0.25, 0.3, 0.0, 0.6)
    np.testing.assert_allclose(linear[np.ix_([0, 2], [0, 2])], vs.d2_linear_matrix(0.2, 2.0, 0.6), atol=1e-15)


def test_recovery_gain_limit_value_and_boundary():
    assert vs.recovery_gain_limit(0.01, 0.05) == pytest.approx(2.193, abs=1e-3)
    limit = vs.recovery_gain_limit(0.2, 2.0)
    assert vs.spectral_radius(vs.d2_linear_matrix(0.2, 2.0, 0.99 * limit)) < 1 < vs.spectral_radius(vs.d2_linear_matrix(0.2, 2.0, 1.01 * limit))


def test_monostability_index():
    assert vs.monostability_index(0.25, 0.75) == pytest.approx(1.0)


def test_fixed_points_monostable_and_trifurcation():
    assert len(vs.d1_fixed_points(0.0, 0.25, 0.3, 0.5, 2001)) == 1
    assert vs.d1_fixed_points(0.0, 0.25, 0.3, 0.5, 2001)[0] == pytest.approx(0.0, abs=1e-12)    # I = 0 の固定点は基礎状態
    roots = vs.d1_fixed_points(-0.5, 0.25, 0.3, 3.0, 2001)
    assert len(roots) == 3
    radii = vs.d1_fixed_point_radii(roots, 0.2, 0.5, 0.25, 0.3, 3.0)
    assert (radii < 1).tolist() == [True, False, True]
    f = vs.fixed_point_function(roots, -0.5, 0.25, 0.3, 3.0, 0.0)
    assert np.abs(f).max() < 1e-12


def test_fixed_points_empty_interval_raises():
    with pytest.raises(ValueError):
        vs.fixed_points(0.0, 0.25, 0.3, 0.0, 0.0, 101)


def test_d2_fixed_points_match_d1_when_g_r_is_zero():
    np.testing.assert_allclose(vs.d2_fixed_points(-0.5, 0.25, 0.3, 3.0, 0.0, 2001), vs.d1_fixed_points(-0.5, 0.25, 0.3, 3.0, 2001))


# ---------------------------------------------------------------- 分母・残差・リッジ
def test_denominators_formulas_and_floor(syn, cfg):
    scales = syn["d1"]["scales"]
    records, log10_c = syn["d1"]["records"], syn["d1"]["log10_c"]
    mean = np.array([records[log10_c == c].mean(0) for c in [-9, -5]])
    a = np.sqrt(np.mean(mean[:, 200:] ** 2, axis=1))
    a_floor = np.median(np.sqrt(np.mean(mean[:, :200] ** 2, axis=1)))
    np.testing.assert_allclose(scales["a"], a)
    assert scales["a_floor"] == pytest.approx(a_floor)
    d = np.maximum(a, a_floor)
    np.testing.assert_allclose(scales["omega"], 1 / (2 * 400 * d ** 2))
    assert scales["omega_tilde"].sum() == pytest.approx(1.0)
    assert 1.0 <= scales["h"] <= 2.0
    assert set(scales["warnings"]) == {"W1", "W2", "W3"}


def test_denominators_stop_conditions():
    rng = np.random.default_rng(6)
    records = rng.normal(size=(6, 600))
    log10_c = np.array([-9, -9, -8, -8, -8, -8], dtype=float)
    with pytest.raises(ValueError):
        ro.denominators(records, log10_c, [-9, -8, -7], 0.5, 100.0)          # n_c = 0
    bad = records.copy()
    bad[0, 300] = np.nan
    with pytest.raises(ValueError):
        ro.denominators(bad, log10_c, [-9, -8], 0.5, 100.0)                  # 非有限
    with pytest.raises(ValueError):
        ro.denominators(np.zeros((6, 600)), log10_c, [-9, -8], 0.5, 100.0)  # d ≤ 0


def test_denominators_w2_not_computable_when_record_pre_median_is_zero():
    """各記録の刺激前 RMS の中央値が 0：止めずに W2 を算出不能（None）とし理由を残す。d・ω は通常どおり。"""
    rng = np.random.default_rng(8)
    records = rng.normal(size=(6, 600))
    records[:4, :200] = 0.0                                                   # 6 記録中 4 記録の刺激前が 0 → 中央値 0
    log10_c = np.array([-9, -9, -8, -8, -8, -8], dtype=float)
    scales = ro.denominators(records, log10_c, [-9, -8], 0.5, 100.0)
    assert float(np.median(ro.pre_rms(records))) == 0.0
    assert scales["warnings"]["W2"] is None and scales["w2_ratio"] is None
    assert "算出不能" in scales["w2_note"]
    assert scales["a_floor"] > 0                                              # 刺激前が 0 でない記録が平均に残る
    mean = np.array([records[log10_c == c].mean(0) for c in [-9, -8]])
    d = np.maximum(np.sqrt(np.mean(mean[:, 200:] ** 2, axis=1)), scales["a_floor"])
    np.testing.assert_allclose(scales["d"], d)
    np.testing.assert_allclose(scales["omega"], 1 / (2 * 400 * d ** 2))
    assert isinstance(scales["warnings"]["W1"], bool) and isinstance(scales["warnings"]["W3"], bool)


def test_denominators_w2_computed_otherwise(syn):
    scales = syn["d1"]["scales"]
    assert scales["w2_note"] is None and isinstance(scales["warnings"]["W2"], bool)
    assert scales["w2_ratio"] == pytest.approx(scales["a_floor"] / np.median(ro.pre_rms(syn["d1"]["records"])))


def test_denominators_floor_warning_value():
    """a_c の小さい濃度があれば、下限が効き W1 が立つ。警告は計算を変えない（d は max のまま）。"""
    rng = np.random.default_rng(7)
    records = rng.normal(size=(6, 600)) * 0.1
    records[:2, 200:] *= 0.1
    records[2:, 200:400] += 5.0
    log10_c = np.array([-9, -9, -5, -5, -5, -5], dtype=float)
    scales = ro.denominators(records, log10_c, [-9, -5], 0.5, 100.0)
    assert scales["floor_active"].tolist() == [True, False]
    assert scales["d"][0] == scales["a_floor"]
    assert scales["warnings"]["W1"]


def test_equivalent_rule():
    assert ro.equivalent(1.0, 1.0 + 1e-10, 1e-12, 1e-9)
    assert not ro.equivalent(1.0, 1.0 + 1e-6, 1e-12, 1e-9)
    assert ro.equivalent(0.0, 5e-13, 1e-12, 1e-9)
    assert ro.first_equivalent_to_min(np.array([3.0, 1.0 + 1e-11, 1.0]), 1e-12, 1e-9) == 1


def test_residual_shapes_and_penalty_rows(syn):
    scales, n = syn["d1"]["scales"], syn["x"].shape[2]
    w = np.arange(1.0, n + 1)
    f = ro.residual_vector(np.zeros((2, 600)), scales, w, 4.0)
    assert f.shape == (2 * 400 + n,)
    np.testing.assert_allclose(f[-n:], 2.0 * w)
    dv = np.ones((2, 600, n + 5))
    j = ro.residual_jacobian(dv, scales, n, 4.0)
    assert j.shape == (2 * 400 + n, n + 5)
    np.testing.assert_allclose(j[-n:, :n], 2.0 * np.eye(n))
    assert np.abs(j[-n:, n:]).max() == 0.0


def test_loss_identity_f_plus_kt_equals_direct(syn):
    dataset = syn["d1"]
    scales, records, log10_c = dataset["scales"], dataset["records"], dataset["log10_c"]
    rng = np.random.default_rng(8)
    v_hat, w = rng.normal(size=(2, 600)), rng.normal(size=8)
    via_f = np.sum(ro.residual_vector(v_hat, scales, w, 0.3) ** 2) + ro.record_variance_term(records, log10_c, scales)
    assert via_f == pytest.approx(ro.loss_direct(v_hat, records, log10_c, scales, w, 0.3), rel=1e-12)


def test_ridge_solves_normal_equations(syn):
    scales, x = syn["d1"]["scales"], syn["x"]
    z, y = ro.ridge_design(x, scales)
    assert z.shape == (2 * 400, 8) and y.shape == (2 * 400,)
    w = ro.ridge_weights(x, scales, [0.1])[0]
    expected = np.linalg.solve(z.T @ z + 0.1 * np.eye(8), z.T @ y)
    np.testing.assert_allclose(w, expected, rtol=1e-8)
    omega = scales["omega"]
    gram = sum(o * xc[200:].T @ xc[200:] for o, xc in zip(omega, x))
    np.testing.assert_allclose(z.T @ z, gram, rtol=1e-10)


def test_passive_initial_picks_grid_value(syn, cfg):
    grid = vnc.tau_grid(cfg)
    init = ro.passive_initial(syn["x"], syn["d1"]["scales"], grid, 1e-2, 1e-12, 1e-9)
    assert init["tau_v"] in grid
    assert init["f_squared"].shape == grid.shape
    assert init["f_squared"][init["index"]] == pytest.approx(init["f_squared"].min(), rel=1e-9)
    with pytest.raises(ValueError):
        ro.passive_initial(syn["x"], syn["d1"]["scales"], grid[::-1], 1e-2, 1e-12, 1e-9)


# ---------------------------------------------------------------- 当てはめの部品
def test_bounds_and_starts_inside_range(syn):
    dataset, n = syn["d1"], 8
    a_t = dataset["a_t"]
    lower, upper = vf.d1_bounds(n, a_t)
    w_c = np.zeros(n)
    for name, p in vf.d1_start_points(w_c, 0.2, a_t).items():
        position = vf.range_position(p, lower, upper, n)
        assert ((position >= 0) & (position <= 1)).all(), name
    d1_rep = dict(p=vf.d1_start_points(w_c, 0.2, a_t)["D1-a"], standard=())
    lower2, upper2 = vf.d2_bounds(n, a_t)
    assert len(lower2) == n + 7
    for name, p in vf.d2_start_points(d1_rep, w_c, 0.2, a_t).items():
        position = vf.range_position(p, lower2, upper2, n)
        assert ((position >= 0) & (position <= 1)).all(), name


def test_start_point_table_values():
    w_c, tau_init, a_t = np.zeros(4), 0.2, 2.0
    starts = vf.d1_start_points(w_c, tau_init, a_t)
    _, tau_v, tau_m, s, m_rest, kappa = va.d1_unpack(starts["D1-c"])
    assert (tau_v, tau_m, s, m_rest, kappa) == pytest.approx((0.2, 0.8, 0.4, 0.15, 0.3))
    assert va.d1_unpack(starts["D1-a"])[5] == pytest.approx(0.05)
    d2c = va.d2_unpack(vf.d2_start_points(None, w_c, tau_init, a_t)["D2-c"])
    assert d2c[1:] == pytest.approx((0.2, 0.2, 0.4, 0.25, 0.3, 0.5, 2.0))


def test_special_solutions_standard_values_and_marks():
    w_c, tau_init, a_t = np.ones(4), 0.01, 2.0
    special = vf.d1_special(w_c, tau_init, a_t)["S_C"]
    _, tau_v, tau_m, s, m_rest, kappa = va.d1_unpack(special["p"])
    assert (tau_v, tau_m, s, m_rest, kappa) == pytest.approx((0.01, 0.05, 0.4, 0.25, 0.0))       # τ_m = clip(0.01, 0.05, 10)
    assert special["standard"] == ("tau_m", "s", "m_rest")
    specials = vf.d2_specials(special, w_c, tau_init, a_t)
    d2 = va.d2_unpack(specials["S_C"]["p"])
    assert (d2[5], d2[6], d2[7]) == pytest.approx((0.0, 0.0, 0.05))                           # κ = 0、g_r = 0、τ_r = clip(0.04, 0.05, 30)
    assert specials["S_D1"]["standard"] == ("tau_m", "s", "m_rest", "tau_r")


def test_special_predictions_equal_c_prediction(syn):
    """S_C の予測（D1・D2）は、C の初期解の予測と一致する。"""
    x, w_c, tau_init, a_t = syn["x"], np.random.default_rng(9).normal(size=8), 0.2, syn["d1"]["a_t"]
    p1 = vf.d1_special(w_c, tau_init, a_t)["S_C"]["p"]
    p2 = vf.d2_specials(None, w_c, tau_init, a_t)["S_C"]["p"]
    for x_c in x:
        expected = pv.passive_voltage(x_c @ w_c, tau_init)
        np.testing.assert_allclose(va.d1_forward(p1, x_c)[0], expected, atol=1e-12)
        np.testing.assert_allclose(va.d2_forward(p2, x_c)[0], expected, atol=1e-12)


def test_nonfinite_error_carries_location(syn):
    x = syn["x"].copy()
    x[1, 123, 0] = np.nan                                                    # 2 つ目の濃度のフレーム 123
    scales, n = syn["d1"]["scales"], 8
    p = vf.d1_start_points(np.ones(n), 0.2, syn["d1"]["a_t"])["D1-a"]
    residual = vf.make_residual(va.d1_forward, x, scales, 1e-2, "D1-a", dict(evaluation=-1))
    with pytest.raises(vf.NonFiniteError) as caught:
        residual(p)
    error = caught.value
    assert isinstance(error, ValueError)
    assert (error.start, error.evaluation, error.concentration, error.frame, error.quantity) == ("D1-a", 0, -5, 123, "v")
    np.testing.assert_array_equal(error.params, p)


def test_nonfinite_error_in_jacobian(syn):
    n, x = 8, syn["x"]
    p = vf.d1_start_points(np.ones(n), 0.2, syn["d1"]["a_t"])["D1-a"]
    counter = dict(evaluation=3)
    jac = vf.make_jacobian(lambda q, x_c: (None, np.full((600, len(q)), np.nan)), x, syn["d1"]["scales"], 1e-2, "D1-b", counter)
    with pytest.raises(vf.NonFiniteError) as caught:
        jac(p)
    assert (caught.value.start, caught.value.evaluation, caught.value.frame, caught.value.quantity) == ("D1-b", 3, 0, "dv/dp[0]")


def test_fit_runs_and_records(syn, cfg):
    x, dataset, n = syn["x"], syn["d1"], 8
    init = ro.passive_initial(x, dataset["scales"], vnc.tau_grid(cfg), 1e-2, 1e-12, 1e-9)
    p0 = vf.d1_start_points(init["w"], 0.2, dataset["a_t"])["D1-b"]            # τ_v^init が格子の端（境界上）にならないよう 0.2 にする
    lower, upper = vf.d1_bounds(n, dataset["a_t"])
    settings = dict(cfg["fit"], max_nfev=4)
    record = vf.fit_from_start(va.d1_forward, va.d1_jacobian, p0, lower, upper, x, dataset["scales"], 1e-2, "D1-b", settings)
    assert record["cost"] <= record["initial_cost"]
    assert record["nfev"] >= 1 and record["njev"] >= 1
    assert set(record) >= {"status", "message", "nfev", "njev", "optimality", "cost", "q_opt", "met_first_order", "solver_success", "old_rule_converged",
                           "seconds", "params", "at_bound", "start_on_bound", "start_params", "scipy_version", "solver_warnings", "solver_warning_count", "settings"}
    assert record["q_opt"] == pytest.approx(record["optimality"] / max(1.0, record["cost"]))
    assert record["start_on_bound"] == []
    np.testing.assert_array_equal(record["start_params"], p0)
    import scipy
    assert record["scipy_version"] == scipy.__version__


def test_fit_records_start_on_bound(syn, cfg):
    x, dataset, n = syn["x"], syn["d1"], 8
    p0 = vf.d1_special(np.ones(n) * 0.1, 0.2, dataset["a_t"])["S_C"]["p"]            # κ = 0 は下限
    lower, upper = vf.d1_bounds(n, dataset["a_t"])
    record = vf.fit_from_start(va.d1_forward, va.d1_jacobian, p0, lower, upper, x, dataset["scales"], 1e-2, "S_C", dict(cfg["fit"], max_nfev=2))
    assert record["start_on_bound"] == ["kappa"]
    assert record["start_params"][n + 4] == 0.0                                           # 指定した初期値のまま（trf がずらした後の値ではない）


def test_validity_flags(syn):
    dataset, n = syn["d1"], 8
    x, scales, a_t = syn["x"], dataset["scales"], dataset["a_t"]
    good = vf.d1_special(np.zeros(n), 0.2, a_t)["S_C"]["p"]
    assert vf.d1_validity(good, x, scales, a_t, "S_C")["valid"]
    big = va.d1_pack(np.ones(n) * 100.0, 0.2, 0.5, 0.4, 0.25, 0.0)                   # |v| が 10 A_T を超える
    assert not vf.d1_validity(big, x, scales, a_t, "big")["valid"]
    unstable = va.d1_pack(np.zeros(n), 0.2, 0.5, 0.4, 0.25, 1.5)                       # 基礎状態が不安定
    result = vf.d1_validity(unstable, x, scales, a_t, "unstable")
    assert result["radius"] > 1 and not result["valid"]


# ---------------------------------------------------------------- 照合（小さい大きさで合格）
def assert_no_failures(rows):
    failed = [(r["id"], r["項目"], r["実測値"]) for r in rows if r["合否"] == "不合格"]
    assert rows and not failed, failed


def test_check_n1_jacobian(cfg, syn):
    rows, tables = vnc.n1_jacobian(cfg, syn)
    assert_no_failures(rows)
    assert [r["id"] for r in rows].count("N1") == 2 * len(cfg["n1"]["betas"])          # 正式の行は D1・D2 × β
    assert all(r["合否"] == "記録のみ" for r in rows if r["id"] == "N1-刻み")
    table = tables["n1_step_scan"]
    assert sorted(table["rel_step"].unique()) == sorted(set(cfg["n1"]["step_scan"] + [cfg["n1"]["rel_step"]]))
    assert table["plus_in_box"].all() and table["minus_in_box"].all() and table["in_domain"].all()
    np.testing.assert_allclose(table["h_actual"], table["h_nominal"], rtol=1e-8)
    assert set(table["coordinate"]) >= {"log tau_v", "log tau_m", "log s", "m_rest", "kappa", "g_r", "log tau_r", "w0"}


def test_check_n1_formal_row_uses_formal_step(cfg, syn):
    """正式の N1 の行は rel_step の刻みの結果で、step_scan の行とは別に数える。"""
    rows, tables = vnc.n1_jacobian(cfg, syn)
    table = tables["n1_step_scan"]
    formal = table[(table["rel_step"] == cfg["n1"]["rel_step"]) & (table["model"] == "D1") & (table["beta"] == cfg["n1"]["betas"][0])]
    assert f"不合格 {int((~formal['passed']).sum())}" in rows[0]["実測値"]


def test_perturbation_checks_flag_outside_box_and_domain():
    """n = 1（w0）＋ 5 座標。log τ_m の下側が箱の外、m_rest（n + 3）と κ の上側が箱の外、m_rest = 1.2 は定義域の外。"""
    n = 1
    lower = np.array([-np.inf, -np.inf, 0.0, -np.inf, 0.1, 0.0])
    upper = np.array([np.inf, np.inf, 1.0, np.inf, 0.5, 0.9])
    difference = dict(plus=np.array([0.0, 0.0, 0.5, 0.3, 1.2, 0.95]), minus=np.array([0.0, 0.0, -0.1, 0.2, 0.3, 0.1]))
    checks = vnc.perturbation_checks(difference, lower, upper, n)
    assert checks["minus_in_box"].tolist() == [True, True, False, True, True, True]
    assert checks["plus_in_box"].tolist() == [True, True, True, True, False, False]
    assert checks["in_domain"].tolist() == [True, True, True, True, False, True]


def test_check_n2_kappa_limit(cfg, syn):
    rows = vnc.n2_kappa_limit(cfg, syn)
    assert_no_failures(rows)
    assert sum(r["項目"].startswith("D2") for r in rows) == 4                       # D2：3 列 ＋ 条件数


def test_check_n3_x_scale(cfg, syn):
    rows = vnc.n3_x_scale(cfg, syn)
    assert_no_failures(rows)


def test_check_n4_stability(cfg, syn):
    rows = vnc.n4_stability(cfg, syn)
    assert [r["id"] for r in rows] == ["N4a", "N4a", "N4b", "N4b", "N4c", "N4c"]
    assert_no_failures(rows)


def test_check_n5_n6(cfg, syn):
    assert_no_failures(vnc.n5_nesting(cfg, syn))
    assert_no_failures(vnc.n6_base_state(cfg, syn))


def test_check_n7(cfg, syn):
    rows = vnc.n7a_ridge_vs_least_squares(cfg, syn) + vnc.n7b_residual_definition(cfg, syn)
    assert_no_failures(rows)
    assert sum(r["合否"] == "記録のみ" for r in rows) == 1                   # β = 1e-8 は記録だけ


def test_check_n8_fixed_points(cfg, syn):
    rows, tables = vnc.n8_fixed_points(cfg, syn)
    assert len(rows) == 12
    assert_no_failures(rows)
    points = tables["n8_points"]
    assert len(points) == 20 and points["rule"].notna().all()
    three = points[points["group"] == "trifurcation"]
    assert ((three["current"] > three["i_low"]) & (three["current"] < three["i_high"])).all()
    assert (points[points["group"] == "monostable"]["b"] < 1).all()


def test_trifurcation_interval_bounds_three_roots():
    """区間の内側では根が 3 つ、外側では 1 つ。区間が無い（b が小さい）なら None。"""
    for g_r in (0.0, 0.5):
        low, high = vnc.trifurcation_interval(0.25, 0.3, 3.0, g_r)
        width = high - low
        assert len(vs.fixed_points(0.5 * (low + high), 0.25, 0.3, 3.0, g_r, 20001)) == 3
        assert len(vs.fixed_points(low - 0.01 * width, 0.25, 0.3, 3.0, g_r, 20001)) == 1
        assert len(vs.fixed_points(high + 0.01 * width, 0.25, 0.3, 3.0, g_r, 20001)) == 1
    assert vnc.trifurcation_interval(0.25, 0.3, 0.5, 0.0) == (None, None)


def test_check_n9_equivalence(cfg, syn):
    assert_no_failures(vnc.n9_equivalence(cfg, syn))


def test_check_n10_rules(cfg, syn):
    rows = vnc.n10_selection(cfg, syn)
    assert len(rows) == 11 + 1 + 1
    assert_no_failures(rows)


def test_check_detects_a_wrong_expectation(cfg):
    """照合が合否を区別する：期待を間違えた事例は不合格になる。"""
    row = vnc.selection_case("wrong", [vf.special_candidate("S_C", 1.0, True)], dict(label="optimized"), cfg["objective"])
    assert row["合否"] == "不合格"


# ---------------------------------------------------------------- 代表解の規則
def test_select_representative_and_equivalence_order():
    eps = dict(eps_abs=1e-12, eps_rel=1e-9)
    candidates = [vf.special_candidate("S_C", 10.0, True), vnc.end("D1-a", 4.0, False), vnc.end("D1-b", 3.0, False)]
    result = vf.select_representative(candidates, **eps)
    assert (result["label"], result["name"]) == ("special", "S_C") and "extra_target" not in result     # 旧規則の追加の計算は廃止
    assert vf.sensitivity_representative(candidates, **eps)["name"] == "D1-b"                       # 感度の確認：有効・未達を加える
    only_ends = [vnc.end("D1-a", 5.0, True), vnc.end("D1-b", 5.0, True)]
    assert vf.select_representative(only_ends, **eps)["name"] == "D1-a"                           # 同値なら開始点の番号
    empty = vf.select_representative([vf.special_candidate("S_C", 1.0, False)], **eps)
    assert empty["label"] == "invalid" and empty["index"] is None


def test_not_reaching_is_not_applicable_without_both_sides():
    """比べる相手が無いときは False ではなく判定対象外（comparable = False、not_reaching = None）。"""
    eps = dict(eps_abs=1e-12, eps_rel=1e-9)
    for candidates in ([vnc.end("D1-a", 1.0, True)],                                                       # 特殊解が無い
                       [vf.special_candidate("S_C", 1.0, True), vnc.end("D1-a", 0.5, False)],             # 採用候補の終点が無い
                       [vf.special_candidate("S_C", 1.0, False), vnc.end("D1-a", 0.5, True)]):            # 特殊解が無効
        result = vf.select_representative(candidates, **eps)
        assert result["not_reaching_comparable"] is False and result["not_reaching"] is None
    both = vf.select_representative([vf.special_candidate("S_C", 1.0, True), vnc.end("D1-a", 2.0, True)], **eps)
    assert both["not_reaching_comparable"] is True and both["not_reaching"] is True


# ---------------------------------------------------------------- 保存（結果フォルダは tmp_path）
def test_main_saves_all_files_and_returns_zero(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path))
    config = tmp_path / "small.json"
    config.write_text(json.dumps(small_config()))
    assert vnc.main(str(config)) == 0
    folders = [p for p in tmp_path.glob("*/voltage_numeric_checks/*") if p.is_dir()]
    assert len(folders) == 1
    names = sorted(p.name for p in folders[0].iterdir())
    assert names == ["REPORT.md", "checks.csv", "code_sha256.csv", "environment.json", "n1_step_scan.csv", "n1_step_trend.csv", "n8_points.csv"]
    header = (folders[0] / "checks.csv").read_text().splitlines()[0]
    assert header == "id,項目,入力,期待,基準,実測値,合否"
    assert len((folders[0] / "code_sha256.csv").read_text().splitlines()) == 1 + 6 + 1       # ヘッダ、モジュール 5 ＋ スクリプト、config


def test_main_writes_nonfinite_and_reraises(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path))
    config = tmp_path / "small.json"
    config.write_text(json.dumps(small_config()))

    def fail(cfg):
        raise vf.NonFiniteError("D1-a", 7, np.array([1.0, 2.0]), -9.0, 123, "v")
    monkeypatch.setattr(vnc, "run_checks", fail)
    with pytest.raises(vf.NonFiniteError):
        vnc.main(str(config))
    folder = next(p for p in tmp_path.glob("*/voltage_numeric_checks/*") if p.is_dir())
    info = json.loads((folder / "nonfinite.json").read_text())
    assert (info["start"], info["evaluation"], info["concentration"], info["frame"], info["quantity"]) == ("D1-a", 7, -9.0, 123, "v")
    assert "失敗" in (folder.parent / "README.md").read_text()


def test_main_returns_one_when_a_check_fails(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path))
    config = tmp_path / "small.json"
    config.write_text(json.dumps(small_config()))
    bad = vnc.row("N0", "不合格の例", "", "", "", "", False)
    monkeypatch.setattr(vnc, "run_checks", lambda cfg: ([bad], {}, vnc.build_synthetic(small_config()), {}))
    assert vnc.main(str(config)) == 1
