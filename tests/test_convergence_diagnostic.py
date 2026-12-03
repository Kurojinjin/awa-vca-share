"""convergence_diagnostic.py・convergence_diagnostic_worker.py のテスト。合成入力だけ（実データは読まない）。"""
import numpy as np
import pytest
from scipy.optimize import least_squares

import convergence_diagnostic as cd
import convergence_diagnostic_worker as cw
import voltage_numeric_checks as vnc
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf
from tests.test_voltage_models import small_config


def test_scaled_gradient_reproduces_scipy_optimality():
    """箱の制約つきの小さい問題で、‖g·v‖∞ が least_squares の optimality と一致する（上限・下限に張り付く座標を含む）。"""
    a = np.array([[1.0, 2.0, 0.5], [0.3, -1.0, 2.0], [2.0, 0.1, -0.4], [0.5, 0.5, 0.5]])
    b = np.array([3.0, -2.0, 4.0, 1.0])
    lower, upper = np.array([-np.inf, 0.0, -1.0]), np.array([0.5, np.inf, 0.2])
    result = least_squares(lambda p: a @ p - b, np.zeros(3), jac=lambda p: a, bounds=(lower, upper), method="trf", max_nfev=3)
    g = a.T @ (a @ result.x - b)
    assert np.max(np.abs(cw.scaled_gradient(g, result.x, lower, upper))) == pytest.approx(result.optimality, rel=1e-10)


def test_plan_order_is_d1_then_d2():
    ids = [t["id"] for t in cd.build_plan()]
    assert ids == ["load_data", "upstream:h0", "c_init:h0", "d1_special:h0", "reproduce:D1-a", "continue:D1-a", "reproduce:D2-a", "continue:D2-a"]


def test_point_state_on_synthetic_input():
    base = small_config()
    syn = vnc.build_synthetic(base)
    dataset, n = syn["d1"], syn["x"].shape[2]
    lower, upper = vf.d1_bounds(n, dataset["a_t"])
    p = vnc.jacobian_points(base, syn, "D1")[1][0]
    state = cw.point_state("t", p, syn["x"], dataset["scales"], 1e-2, lower, upper, va.d1_forward, va.d1_jacobian)
    assert state["cost"] > 0 and len(state["top_scaled_gradient"]) == 6
    assert set(state["column_norm_scalar"]) == set(va.SCALAR_NAMES[:5]) and 0 < state["position"]["kappa"] < 1
    change = cw.prediction_change(va.d1_forward, p, p, syn["x"], dataset["a_t"])
    assert change["max_abs_over_a_t"] == 0.0


def test_trajectory_reads_eval_and_jacobian_events():
    events = [dict(event="eval", task="continue:D1-a", evaluation=0, cost=1.0, since_t0=1.0),
              dict(event="jac", task="continue:D1-a", evaluation=0, column_norm_min=1e-3, column_norm_max=2.0, scalars=dict(kappa=0.5), since_t0=1.1),
              dict(event="start", task="x", since_t0=0.0)]
    path = cd.trajectory(events)
    assert path["kind"].tolist() == ["residual", "jacobian"] and path.loc[1, "scalar_kappa"] == 0.5
