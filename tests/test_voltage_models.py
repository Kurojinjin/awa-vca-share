"""V 生成モデル D1・D2・C の実装（awa_vca/voltage_*.py、passive_voltage.py、record_cv_objective.py）のテスト。

式との対応は n = 8 の小さい上流で確かめる。合成入力だけ。結果フォルダは作らない。
"""
import copy
import json
import math

import numpy as np
import pytest

from awa_vca.voltage import metrics as vm
from awa_vca.voltage import passive_voltage as pv
from awa_vca.record_cv import objective as ro
from awa_vca.voltage import amplification as va
from awa_vca.record_cv import voltage_fit as vf
from awa_vca.voltage import stability as vs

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


















































