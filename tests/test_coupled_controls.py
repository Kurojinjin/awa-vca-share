"""比べる相手のモデルのテスト（合成の小さい例だけ。実データは読まない）。

確かめること：G5・直接の経路は静止状態が固定点、numba 版と numpy 版が 1e-12 以内で一致、直接の経路は w_z = 0 で主のモデルと完全に一致、
G5 は z が v に効かない、係数の固定（一方向）は χ_zm を動かしても v が変わらない、二段のリザバーの 1 段目は single_reservoir と同じ、
線形フィルタは手で計算した 1 次のフィルタと一致する。
"""
import math

import numpy as np
import pytest

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import direct as cd
from awa_vca.coupled import update as cu
from awa_vca.coupled import voltage_brake as cb
from awa_vca.voltage import filter_readout as fr
from awa_vca.reservoir import single_reservoir
from awa_vca.voltage import tandem_readout
from awa_vca.voltage.passive_voltage import DT
from tests.test_coupled_update import E, R, TAU_K, coefficient_vector, features

ONE_WAY = dict(kappa_q=0.0, gamma_z=0.0)


def brake_vector(**changes) -> np.ndarray:
    """G5 の係数 x (10 + r,)（BRAKE の順 → w）。changes で名前ごとに上書きする。"""
    values = dict(tau_v=0.5, tau_m=0.8, s=0.4, m_rest=0.3, kappa_q=0.5, tau_z=2.0, b_c=5.0, tau_n=3.0, gamma_n=0.4, chi_n=8.0, w=np.array([0.8, -0.3, 0.5]))
    values.update(changes)
    return np.concatenate([[values[name] for name in cb.BRAKE], values["w"]])


def direct_vector(w_z: np.ndarray, **changes) -> np.ndarray:
    """直接の経路の係数 x (9 + 2r,)。主のモデルの係数に w_z を後ろから足す。"""
    return np.concatenate([coefficient_vector(**changes), w_z])


def test_rest_state_is_fixed_point():
    zero = np.zeros((4, 600, R))
    g5 = cb.simulate(zero, brake_vector(), E, TAU_K)
    direct = cd.simulate(zero, direct_vector(np.array([0.2, 0.1, -0.4]), gamma_z=3.0, chi_zm=2.0), E, TAU_K)
    for trace in (g5, direct):
        assert max(np.abs(trace[k]).max() for k in ("v", "q", "z", "ca")) < 1e-10
        assert np.abs(trace["m"] - 0.3).max() < 1e-12
    assert np.abs(g5["v_bar"]).max() < 1e-12


def test_numba_matches_numpy_reference():
    rng = np.random.default_rng(0)
    xi = rng.normal(size=(4, 600, R))
    g5_region, direct_region = cb.make_region(2.0, R), cd.make_region(2.0, R, 100.0)
    for _ in range(5):
        for module, region in ((cb, g5_region), (cd, direct_region)):
            x = cps.unit_to_x(region, rng.uniform(0.05, 0.95, len(region.names)))
            fast, slow = module.simulate(xi, x, 5.0, 0.4), module.simulate_reference(xi, x, 5.0, 0.4)
            for key in fast:
                np.testing.assert_allclose(fast[key], slow[key], rtol=1e-12, atol=1e-12)


def test_direct_with_zero_wz_equals_main():
    x = coefficient_vector(gamma_z=2.0, chi_zm=4.0)
    main = cu.simulate(features(), x, E, TAU_K)
    direct = cd.simulate(features(), np.concatenate([x, np.zeros(R)]), E, TAU_K)
    for key in main:
        assert np.array_equal(main[key], direct[key])
    changed = cd.simulate(features(), np.concatenate([x, [0.5, 0.0, 0.0]]), E, TAU_K)
    assert not np.allclose(main["z"], changed["z"])


def test_g5_brake_acts_on_v_and_z_does_not():
    a = cb.simulate(features(), brake_vector(tau_z=0.5), E, TAU_K)
    b = cb.simulate(features(), brake_vector(tau_z=20.0), E, TAU_K)
    assert np.array_equal(a["v"], b["v"]) and np.array_equal(a["m"], b["m"]) and not np.allclose(a["z"], b["z"])
    off = cb.simulate(features(), brake_vector(gamma_n=0.0, chi_n=0.0), E, TAU_K)
    assert not np.allclose(a["v"], off["v"]) and not np.allclose(a["m"], off["m"])


def test_one_way_fixed_keeps_ca_out_of_v():
    region = cu.make_region(2.0, R, 100.0)
    free = cu.free_indices(R, True, ONE_WAY)
    assert len(free) == 7 + R and not {cu.DYNAMIC.index("kappa_q"), cu.DYNAMIC.index("gamma_z")} & set(free)
    assert len(cu.free_indices(R, False, ONE_WAY)) == 6 + R
    base = np.full(len(region.names), 0.5)
    base[cu.N_DYNAMIC:] = 0.55                                          # w ≠ 0（駆動がある）
    outputs = []
    for chi_u, tau_u in ((0.1, 0.3), (0.9, 0.7)):                       # χ_zm と τ_z の座標を動かす
        u = base.copy()
        u[cu.DYNAMIC.index("chi_zm")], u[cu.DYNAMIC.index("tau_z")] = chi_u, tau_u
        x = cu.physical(region, u, ONE_WAY)
        assert x[cu.DYNAMIC.index("kappa_q")] == 0.0 and x[cu.DYNAMIC.index("gamma_z")] == 0.0
        outputs.append(cu.simulate(features(), x, E, TAU_K))
    assert np.array_equal(outputs[0]["v"], outputs[1]["v"]) and not np.allclose(outputs[0]["z"], outputs[1]["z"]) and not np.allclose(outputs[0]["m"], outputs[1]["m"])
    high, low = base.copy(), base.copy()                                # κ_q を固定しなければ、χ_zm が v を変える（対照）
    high[cu.DYNAMIC.index("chi_zm")], low[cu.DYNAMIC.index("chi_zm")] = 0.9, 0.1
    assert not np.allclose(cu.simulate(features(), cu.physical(region, high), E, TAU_K)["v"], cu.simulate(features(), cu.physical(region, low), E, TAU_K)["v"])


def test_tandem_first_stage_is_shared_and_second_follows_equation():
    matrices = tandem_readout.make_matrices(7, 16, 0.2, 0.9, 0.3, 0.5)
    shared = single_reservoir.make_matrices(7, 16, 0.2, 0.9, 0.3)
    assert np.array_equal(matrices["W"], shared["W"]) and np.array_equal(matrices["Win"], shared["Win"])
    assert not np.array_equal(matrices["WV"], matrices["W"]) and np.abs(matrices["WVS"]).max() <= 0.5
    u = np.zeros(600)
    u[200:400] = 4.0
    xs, xv = tandem_readout.run(matrices, u, 0.2, 0.3)
    assert np.array_equal(xs, single_reservoir.run(shared, u, 0.2))
    expected = 0.3 * np.tanh(matrices["WVS"] @ xs[200])             # フレーム 200：xV[199] = 0
    np.testing.assert_allclose(xv[200], expected, rtol=1e-12)
    assert np.abs(xv[:200]).max() == 0.0
    assert np.abs(xv[250:]).max() > 0.0


def test_filter_bank_matches_hand_first_order_filter():
    taus = fr.time_constants(16, 0.05, 50.0)
    assert taus[0] == pytest.approx(0.05) and taus[-1] == pytest.approx(50.0) and np.allclose(np.diff(np.log(taus)), np.log(1000) / 15)
    u = np.zeros(600)
    u[200:400] = 3.0
    bank = fr.filter_bank(u, taus)
    assert bank.shape == (600, 16) and np.abs(bank[:200]).max() == 0.0
    j = 5
    a, y = math.exp(-DT / taus[j]), 0.0
    for k in range(600):
        y = a * y + (1 - a) * u[k]
        assert bank[k, j] == pytest.approx(y, rel=1e-12, abs=1e-14)
