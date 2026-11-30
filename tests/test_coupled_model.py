"""awa_vca/coupled_model.py のテスト（合成の小さい例だけ。実データは読まない）。

確かめること：基礎状態（I = 0）で全状態が固定点のまま動かない、更新式が計画書 2 節と一致する（独立に書いたスカラーの実装と比べる）、
h の中だけ max(z, 0) が効き z 自体はクリップされない、帰還なし（g_z = c_zm = 0）で z が v と m に効かない（帰還ありでは効く）、b_C が ŷ_C だけに効く、
残差の二乗ノルム = J_V + λ J_Ca、座標の往復・帰還なしの固定、境界の判定、識別の診断の形、帰無の並び、基準の数え方、開始点が非有限のときの記録、小さな当てはめ。
"""
import math

import numpy as np
import pytest

from awa_vca import ca_prior_sensitivity as cps
from awa_vca import coupled_model as cm
from awa_vca.passive_voltage import DT

TAU_K = 0.4
FIT_SETTINGS = dict(ftol=1e-8, xtol=1e-8, gtol=1e-6, tol_opt=1e-6, max_nfev=30, jac="3-point", x_scale="jac",
                    continuation=dict(ftol=None, xtol=None, gtol=1e-6, max_nfev=30))


def physical(**changes) -> np.ndarray:
    """既定の係数（座標の順）。changes で名前ごとに上書きする。"""
    values = dict(tau_v=0.5, tau_m=0.8, s=0.4, m_rest=0.3, E=3.0, kappa_q=0.5, tau_z=2.0, gamma_z=0.0, chi_zm=0.0, b_c=5.0)
    values.update(changes)
    return np.array([values[name] for name in cm.COEFFICIENTS])


def drive(amplitude: float = 1.0) -> np.ndarray:
    """I (5, 600)：フレーム 200〜399 で立ち上がる（振幅は濃度とともに大きい）。"""
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, np.where(t < 400, 1.0 - np.exp(-(t - 200) / 20.0), np.exp(-(t - 400) / 40.0)))
    return amplitude * np.array([(0.2 + 0.2 * i) * shape for i in range(5)])


def reference_step(state: tuple, current: float, p: dict) -> tuple:
    """計画書 2 節の式を、スカラーでそのまま書いた 1 フレーム。state = (v, m, z)。返り値：(v, m, q, z)。"""
    v, m, z = state
    a_v, a_m, a_z = (math.exp(-DT / p[k]) for k in ("tau_v", "tau_m", "tau_z"))
    theta = -p["s"] * math.log(p["m_rest"] / (1.0 - p["m_rest"]))
    h = 1.0 / (1.0 + p["c_zm"] * max(z, 0.0))
    m_new = a_m * m + (1.0 - a_m) / (1.0 + math.exp(-(v - theta) / p["s"])) * h
    q = m_new * (p["E"] - v) - p["m_rest"] * p["E"]
    z_new = a_z * z + p["tau_z"] * (1.0 - a_z) * q
    v_new = a_v * v + (1.0 - a_v) * (current + p["k_q"] * q - p["g_z"] * z_new)
    return v_new, m_new, q, z_new


# ---------------------------------------------------------------- 基礎状態
def test_base_state_is_fixed_point():
    trace = cm.simulate(np.zeros((5, 600)), physical(gamma_z=3.0, chi_zm=2.0), TAU_K)
    assert np.abs(trace["v"]).max() < 1e-12
    assert np.abs(trace["q"]).max() < 1e-12 and np.abs(trace["z"]).max() < 1e-12 and np.abs(trace["ca"]).max() < 1e-10
    assert np.abs(trace["m"] - 0.3).max() < 1e-12


# ---------------------------------------------------------------- 更新式
def test_update_matches_plan_equations():
    x = physical(gamma_z=2.0, chi_zm=4.0)
    p = cm.model_values(x)
    current = drive()[2]
    trace = cm.simulate(drive()[2:3], x, TAU_K)
    state = (0.0, p["m_rest"], 0.0)
    for t in range(600):
        v, m, q, z = reference_step(state, current[t], p)
        state = (v, m, z)
        for name, value in (("v", v), ("m", m), ("q", q), ("z", z)):
            assert trace[name][0, t] == pytest.approx(value, rel=1e-9, abs=1e-12)


def test_coefficients_dimensionless_products():
    p = cm.model_values(physical(E=4.0, kappa_q=2.0, tau_z=5.0, gamma_z=3.0, chi_zm=1.0))
    assert p["k_q"] == pytest.approx(0.5) and p["g_z"] == pytest.approx(3.0 / 20.0) and p["c_zm"] == pytest.approx(1.0 / 20.0)


# ---------------------------------------------------------------- z のクリップ
def negative_z_case() -> tuple:
    """E が小さく、刺激中に v > E になり q < 0（z < 0）になる係数と駆動。"""
    return physical(E=0.5, kappa_q=0.1, chi_zm=10.0, tau_z=1.0), drive(amplitude=6.0)


def test_max_only_inside_h_and_z_not_clipped():
    x, current = negative_z_case()
    trace = cm.simulate(current, x, TAU_K)
    assert trace["z"].min() < -1e-3                                      # z 自体は負の値を取る（クリップされない）
    assert cm.clipped_fraction(trace["z"], 1e-9, slice(0, 600)).max() > 0.0
    without_feedback = cm.simulate(current, physical(E=0.5, kappa_q=0.1, chi_zm=0.0, tau_z=1.0), TAU_K)
    # z が一度も正にならない間は h = 1（max(z, 0) = 0）なので、χ_zm の有無で m が変わらない
    positive = trace["z"] > 1e-12
    stop = np.where(positive.any(axis=1), np.argmax(positive, axis=1), 600)
    assert (stop > 250).any()                                            # 刺激が始まったあとも z が負のままの濃度がある（検査が空でない）
    for c in range(5):
        assert np.allclose(trace["m"][c, :stop[c]], without_feedback["m"][c, :stop[c]], atol=1e-9)


def test_clipped_fraction_counts_frames_before_update():
    z = np.zeros((1, 6))
    z[0, 2:5] = -1.0
    assert cm.clipped_fraction(z, 1e-9, slice(0, 6))[0] == pytest.approx(3 / 6)                # z_{t−1} < 0 のフレームは t = 3, 4, 5
    assert cm.clipped_fraction(z, 1e-9, slice(3, 4))[0] == 1.0


# ---------------------------------------------------------------- 帰還なし・b_C
def test_no_feedback_z_does_not_reach_v_and_m():
    a = cm.simulate(drive(), physical(tau_z=0.5), TAU_K)
    b = cm.simulate(drive(), physical(tau_z=20.0), TAU_K)
    assert np.array_equal(a["v"], b["v"]) and np.array_equal(a["m"], b["m"]) and np.array_equal(a["q"], b["q"])
    assert not np.allclose(a["z"], b["z"])


def test_feedback_changes_v_and_m():
    base = cm.simulate(drive(), physical(), TAU_K)
    with_gz = cm.simulate(drive(), physical(gamma_z=5.0), TAU_K)
    with_czm = cm.simulate(drive(), physical(chi_zm=10.0), TAU_K)
    assert not np.allclose(base["v"], with_gz["v"])
    assert not np.allclose(base["m"], with_czm["m"]) and np.array_equal(base["v"][:, :200], with_czm["v"][:, :200])


def test_b_c_only_scales_calcium_prediction():
    a = cm.simulate(drive(), physical(gamma_z=2.0, b_c=1.0), TAU_K)
    b = cm.simulate(drive(), physical(gamma_z=2.0, b_c=7.0), TAU_K)
    for name in ("v", "m", "q", "z"):
        assert np.array_equal(a[name], b[name])
    assert np.allclose(b["ca"], 7.0 * a["ca"])


def test_calcium_observation_filter_is_low_pass_of_z():
    trace = cm.simulate(drive(), physical(b_c=1.0), TAU_K)
    a_k = math.exp(-DT / TAU_K)
    y = np.zeros(5)
    for t in range(600):
        y = a_k * y + (1.0 - a_k) * trace["z"][:, t]
        assert np.allclose(trace["ca"][:, t], y, atol=1e-12)


# ---------------------------------------------------------------- 範囲・座標
def test_region_and_coordinates():
    region = cm.make_region(a_t=2.0, v_max=1.5)
    assert region.names == cm.COEFFICIENTS
    assert region.low[2] == pytest.approx(0.1) and region.high[2] == pytest.approx(4.0)          # s = [0.05, 2]·A_T
    assert region.low[4] == pytest.approx(1.65) and region.high[4] == pytest.approx(40.0)        # E = [1.1 V_max, 20 A_T]
    u = np.linspace(0.05, 0.95, 10)
    assert np.allclose(cps.x_to_unit(region, cps.unit_to_x(region, u)), u)
    assert np.array_equal(cm.free_indices(False), [0, 1, 2, 3, 4, 5, 6, 9]) and len(cm.free_indices(True)) == 10
    full = cm.full_unit(np.full(8, 0.5), cm.free_indices(False))
    x = cps.unit_to_x(region, full)
    assert x[cm.COEFFICIENTS.index("gamma_z")] == 0.0 and x[cm.COEFFICIENTS.index("chi_zm")] == 0.0


def test_region_rejects_bad_scale():
    with pytest.raises(ValueError):
        cm.make_region(a_t=0.0, v_max=0.0)


def test_at_bound():
    free = cm.free_indices(False)
    u = np.full(10, 0.5)
    u[0], u[9], u[7] = 0.005, 0.995, 0.0                                   # u[7] = γ_z は固定（自由でない）
    assert cm.at_bound(u, free, 0.01) == ["tau_v:low", "b_c:high"]


# ---------------------------------------------------------------- 損失
def small_problem(lam: float = 1.0) -> dict:
    truth = cm.simulate(drive(), physical(), TAU_K)
    return dict(drive=drive(), tau_k=TAU_K, lam=lam, mean_v=truth["v"], d_v=np.full(5, 0.3), mean_ca=truth["ca"], d_ca=np.full(5, 2.0))


def test_residual_norm_is_joint_loss():
    problem = small_problem(lam=2.0)
    prediction = cm.simulate(drive(), physical(tau_v=0.6, b_c=4.0), TAU_K)
    f = cm.residual_vector(prediction, problem)
    expected = (cps.window_loss(prediction["v"], problem["mean_v"], problem["d_v"])
                + 2.0 * cps.window_loss(prediction["ca"], problem["mean_ca"], problem["d_ca"]))
    assert f @ f == pytest.approx(expected, rel=1e-12)


def test_tally_counts_evaluations_and_nonfinite():
    region = cm.make_region(1.0, 1.0)
    free = cm.free_indices(False)
    problem = small_problem()
    tally = dict(evaluations=0, nonfinite=0)
    residual = cm.make_residual(problem, region, free, tally)
    residual(np.full(8, 0.5))
    assert tally == dict(evaluations=1, nonfinite=0)
    problem["drive"] = np.full((5, 600), np.inf)                            # 発散させる
    with np.errstate(all="ignore"):
        f = cm.make_residual(problem, region, free, tally)(np.full(8, 0.5))
    assert not np.isfinite(f).all() and tally["nonfinite"] == 1 and tally["evaluations"] == 2


# ---------------------------------------------------------------- 当てはめ
def test_nonfinite_start_is_recorded_not_raised():
    region = cm.make_region(1.0, 1.0)
    free = cm.free_indices(False)
    problem = dict(small_problem(), drive=np.full((5, 600), np.inf))
    residual = cm.make_residual(problem, region, free, dict(evaluations=0, nonfinite=0))
    with np.errstate(all="ignore"):
        endpoints = cm.fit_starts(residual, np.full((1, 8), 0.5), free, FIT_SETTINGS)
    assert len(endpoints) == 1 and not endpoints[0]["valid"] and endpoints[0]["status"] == cm.STATUS_NONFINITE_START
    assert endpoints[0]["u"].shape == (10,) and endpoints[0]["start"] == 0


def test_fit_reduces_loss_from_nearby_start():
    region = cm.make_region(a_t=1.0, v_max=1.0)
    free = cm.free_indices(False)
    truth = physical(E=6.0, s=0.5)
    u_true = cps.x_to_unit(region, truth)
    problem = dict(small_problem(), mean_v=cm.simulate(drive(), truth, TAU_K)["v"], mean_ca=cm.simulate(drive(), truth, TAU_K)["ca"])
    residual = cm.make_residual(problem, region, free, dict(evaluations=0, nonfinite=0))
    start = np.clip(u_true[free] + 0.03, 0.0, 1.0)
    endpoints = cm.fit_starts(residual, start[None, :], free, FIT_SETTINGS)
    f0 = residual(start)
    assert endpoints[0]["valid"] and endpoints[0]["loss"] < 0.1 * float(f0 @ f0)


# ---------------------------------------------------------------- 識別の診断
def test_cross_sections_and_curvature_shapes():
    region = cm.make_region(1.0, 1.0)
    free = cm.free_indices(False)
    problem = small_problem()
    residual = cm.make_residual(problem, region, free, dict(evaluations=0, nonfinite=0))
    u = cps.x_to_unit(region, physical(E=6.0, s=0.5))[free]
    names = [cm.COEFFICIENTS[j] for j in free]
    rows = cm.cross_sections(residual, u, names, 0.05)
    assert sorted({r["coefficient"] for r in rows}) == ["b_c", "kappa_q", "tau_z"]           # γ_z は帰還なしで自由でない
    assert len(rows) == 6 and all(r["du"] != 0.0 for r in rows)
    j = cm.jacobian(residual, u, 1e-4)
    values, vectors = cm.curvature_eigen(j)
    assert j.shape == (4000, 8) and (np.diff(values) <= 0).all() and vectors.shape == (8, 8)
    assert np.allclose(vectors @ np.diag(values) @ vectors.T, j.T @ j, rtol=1e-6, atol=1e-9 * values[0])


def test_cross_section_clips_at_box_edge():
    region = cm.make_region(1.0, 1.0)
    free = cm.free_indices(False)
    residual = cm.make_residual(small_problem(), region, free, dict(evaluations=0, nonfinite=0))
    u = np.full(8, 0.5)
    u[7] = 0.98                                                             # b_c が上端の近く
    rows = [r for r in cm.cross_sections(residual, u, [cm.COEFFICIENTS[j] for j in free], 0.05) if r["coefficient"] == "b_c" and r["direction"] == 1]
    assert rows[0]["du"] == pytest.approx(0.02)


# ---------------------------------------------------------------- 記述
def test_phenotypes():
    v = np.zeros((5, 600))
    v[:, 450] = [-1.0, -2.0, -3.0, -4.0, -5.0]
    v[2, 300], v[4, 300] = 2.0, 6.0
    assert np.array_equal(cm.after_minimum(v), [-1.0, -2.0, -3.0, -4.0, -5.0])
    assert cm.peak_ratio(v, [-9, -8, -7, -6, -5]) == pytest.approx(3.0)


def test_shifted_mean_direction():
    mean = np.arange(5)[:, None] * np.ones((5, 3))
    shifted = cm.shifted_mean(mean)
    assert shifted[0, 0] == 1 and shifted[3, 0] == 4 and shifted[4, 0] == 0          # 10⁻⁹←10⁻⁸ … 10⁻⁵←10⁻⁹


def test_count_not_above_includes_ties():
    assert cm.count_not_above([1.0, 2.0, 3.0, 4.0], [1.0, 1.5, 3.5, 4.0]) == 3
