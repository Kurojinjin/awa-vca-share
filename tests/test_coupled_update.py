"""awa_vca/coupled/update.py のテスト（合成の小さい例だけ。実データは読まない）。

確かめること：静止状態（u = 0、ξ = 0）が固定点、c_zm = g_z = 0 なら z が v・m に効かない（A.4 の 5）、
手で書いたスカラーの更新（A.3、ブレーキは z_{k−1}）と simulate が一致する、‖f‖² = J_V + J_Ca + β‖w‖²。
"""
import math

import numpy as np
import pytest

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import update as cu
from awa_vca.voltage.passive_voltage import DT

TAU_K = 0.4
E = 6.0
R = 3


def coefficient_vector(**changes) -> np.ndarray:
    """既定の係数 x (9 + r,)（DYNAMIC の順 → w）。changes で名前ごとに上書きする。w は changes の w（長さ r）。"""
    values = dict(tau_v=0.5, tau_m=0.8, s=0.4, m_rest=0.3, kappa_q=0.5, tau_z=2.0, gamma_z=0.0, chi_zm=0.0, b_c=5.0, w=np.array([0.8, -0.3, 0.5]))
    values.update(changes)
    return np.concatenate([[values[name] for name in cu.DYNAMIC], values["w"]])


def features(n_c: int = 4) -> np.ndarray:
    """ξ (C, 600, r)：フレーム 200〜399 で立ち上がる（振幅は濃度とともに大きい）。"""
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, np.where(t < 400, 1.0 - np.exp(-(t - 200) / 20.0), np.exp(-(t - 400) / 40.0)))
    return np.array([(0.5 + i) * shape[:, None] * np.array([1.0, 0.5, -0.7]) for i in range(n_c)])


def reference_frames(current: np.ndarray, x: np.ndarray, n_frames: int) -> list:
    """A.3 の式を、スカラーでそのまま書いた n_frames フレームまでの (v, m, q, z, ca)。current[k] = I_k。"""
    tau_v, tau_m, s, m_rest, kappa, tau_z, gamma, chi, b_c = x[:cu.N_DYNAMIC]
    a_v, a_m, a_z, a_k = (math.exp(-DT / tau) for tau in (tau_v, tau_m, tau_z, TAU_K))
    theta = s * math.log((1.0 - m_rest) / m_rest)
    k_q, g_z, c_zm = kappa / E, gamma / (E * tau_z), chi / (E * tau_z)
    v, m, z, zt = 0.0, m_rest, 0.0, 0.0
    rows = [(v, m, 0.0, z, b_c * zt)]
    for k in range(1, n_frames):
        m_new = a_m * m + (1 - a_m) / (1 + math.exp(-(v - theta) / s)) / (1 + c_zm * max(z, 0.0))
        q = (E - v) * (m_new - m_rest)
        v_new = a_v * v + (1 - a_v) * (current[k] + k_q * q - g_z * z)
        z = a_z * z + (1 - a_z) * tau_z * q
        zt = a_k * zt + (1 - a_k) * z
        v, m = v_new, m_new
        rows.append((v, m, q, z, b_c * zt))
    return rows


def test_rest_state_is_fixed_point():
    x = coefficient_vector(gamma_z=3.0, chi_zm=2.0)
    trace = cu.simulate(np.zeros((4, 600, R)), x, E, TAU_K)
    assert np.abs(trace["v"]).max() < 1e-12 and np.abs(trace["z"]).max() < 1e-12 and np.abs(trace["q"]).max() < 1e-12 and np.abs(trace["ca"]).max() < 1e-10
    assert np.abs(trace["m"] - 0.3).max() < 1e-12


def test_no_feedback_z_does_not_reach_v_and_m():
    a = cu.simulate(features(), coefficient_vector(tau_z=0.5), E, TAU_K)
    b = cu.simulate(features(), coefficient_vector(tau_z=20.0), E, TAU_K)
    assert np.array_equal(a["v"], b["v"]) and np.array_equal(a["m"], b["m"]) and np.array_equal(a["q"], b["q"])
    assert not np.allclose(a["z"], b["z"])


def test_update_matches_hand_calculation():
    x = coefficient_vector(gamma_z=2.0, chi_zm=4.0)            # ブレーキが z_{k−1} で効くのは 2 フレーム目から
    xi = features()
    trace = cu.simulate(xi[2:3], x, E, TAU_K)
    current = xi[2] @ x[cu.N_DYNAMIC:]
    rows = reference_frames(current, x, 600)
    for k in (1, 2, 3, 300, 599):
        for name, value in zip(("v", "m", "q", "z", "ca"), rows[k]):
            assert trace[name][0, k] == pytest.approx(value, rel=1e-9, abs=1e-12)
    xi_one = np.zeros((1, 600, R))                              # 1 フレームだけ手で：v_0 = 0、m_0 = m_rest なので m_1 = m_rest、q_1 = 0、v_1 = (1−a_v) I_1
    xi_one[0, 1] = [1.0, 1.0, 1.0]
    first = cu.simulate(xi_one, x, E, TAU_K)
    current_1 = float(x[cu.N_DYNAMIC:].sum())
    assert first["m"][0, 1] == pytest.approx(0.3, abs=1e-12) and first["q"][0, 1] == pytest.approx(0.0, abs=1e-12)
    assert first["v"][0, 1] == pytest.approx((1 - math.exp(-DT / 0.5)) * current_1, rel=1e-12)


def test_residual_norm_is_loss_plus_penalty():
    rng = np.random.default_rng(0)
    xi = features()
    problem = dict(xi=xi, e=E, tau_k=TAU_K, beta=1e-2, mean_v=rng.normal(size=(4, 600)), d_v=rng.uniform(0.5, 2.0, 4),
                   mean_ca=rng.normal(size=(4, 600)), d_ca=rng.uniform(0.5, 2.0, 4))
    region = cu.make_region(2.0, R, 10.0)
    free = cu.free_indices(R, True)
    tally = dict(evaluations=0, nonfinite=0)
    u = rng.uniform(0.2, 0.8, len(free))
    f = cu.make_residual(problem, region, free, tally)(u)
    x = cps.unit_to_x(region, u)
    trace = cu.simulate(xi, x, E, TAU_K)
    expected = (cps.window_loss(trace["v"], problem["mean_v"], problem["d_v"]) + cps.window_loss(trace["ca"], problem["mean_ca"], problem["d_ca"])
                + problem["beta"] * np.sum(x[cu.N_DYNAMIC:] ** 2))
    assert f @ f == pytest.approx(expected, rel=1e-10)
    assert tally == dict(evaluations=1, nonfinite=0)


def test_numba_matches_numpy_reference():
    """numba の simulate と numpy の simulate_reference が全フレームで 1e-12 以内（ブレーキありの係数で）。"""
    rng = np.random.default_rng(0)
    region = cu.make_region(2.0, R, 100.0)
    xi = rng.normal(size=(4, 600, R))
    for _ in range(5):
        x = cps.unit_to_x(region, rng.uniform(0.05, 0.95, len(region.names)))
        fast, slow = cu.simulate(xi, x, 5.0, 0.4), cu.simulate_reference(xi, x, 5.0, 0.4)
        for key in ("v", "m", "q", "z", "ca"):
            np.testing.assert_allclose(fast[key], slow[key], rtol=1e-12, atol=1e-12)


SERIES_SETTINGS = dict(ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=50, tol_opt=1e-6, jac="2-point", x_scale=1.0,
                       continuation=dict(gtol=1e-10, max_nfev=50))


def test_nonfinite_during_fit_is_recorded_not_raised():
    """開始点では有限で、動かすと NaN になる残差：止めずに有効でない終点 1 つ（STATUS_NONFINITE_DURING）。"""
    u0 = np.array([0.5, 0.5])
    residual = lambda u: np.array([1.0, 2.0]) if np.array_equal(u, u0) else np.full(2, np.nan)
    series = cu.fit_series_or_nonfinite(residual, u0, SERIES_SETTINGS)
    assert len(series) == 1 and series[0]["status"] == cu.STATUS_NONFINITE_DURING and not series[0]["valid"]


def test_other_value_errors_still_raise():
    def residual(u):
        raise ValueError("別の誤り")
    with pytest.raises(ValueError, match="別の誤り"):
        cu.fit_series_or_nonfinite(residual, np.array([0.5]), SERIES_SETTINGS)
