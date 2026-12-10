"""採用判定の規則（設計草案 第 5 版 6.5・7.1 節、awa_vca/record_cv/voltage_fit.py）の回帰テスト。合成入力だけ。

last 状態の gtol 停止と一次条件の関係を、least_squares の呼び出しを模擬して確かめる。
"""
import numpy as np
import pytest
from scipy.optimize import least_squares

from awa_vca.record_cv import voltage_fit as vf

TOL = 1e-6
SETTINGS = dict(ftol=1e-8, xtol=1e-8, gtol=1e-6, max_nfev=200, tol_opt=TOL, continuation=dict(ftol=None, xtol=None, gtol=1e-6, max_nfev=200))


























def test_special_record_marks_first_order_as_not_applicable():
    special = dict(p=np.zeros(3), standard=("tau_m", "s", "m_rest"))
    record = vf.special_record("S_C", special, 0.3, dict(valid=True, max_abs_v=1.0, radius=0.5), dict(origin="C の初期解", tau_v_init=0.2))
    assert record["met_first_order"] is None and record["solver_success"] is None and record["first_order_judgement"].startswith("判定対象外")
    assert record["source"]["origin"] == "C の初期解" and record["standard"] == ("tau_m", "s", "m_rest")
    assert vf.special_candidate("S_C", 0.6, True)["met"] is None




# ---------------------------------------------------------------- gtol と採用の基準の対応（実際の least_squares）
@pytest.mark.parametrize("scale", [0.1, 30.0])
def test_gtol_stop_implies_first_order_criterion(scale):
    """ftol = xtol = None、gtol = 1e-6 で止まれば q_opt < 1e-6（cost < 1 と cost > 1 の両方）。"""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(40, 6))
    b = scale * rng.normal(size=40)
    result = least_squares(lambda p: a @ p + 0.1 * p ** 3 @ np.ones((6, 40)) - b, np.zeros(6), jac=lambda p: a + 0.3 * (p ** 2)[None, :] * np.ones((40, 6)),
                           method="trf", x_scale="jac", ftol=None, xtol=None, gtol=1e-6, max_nfev=500)
    assert result.status == 1
    assert (result.cost > 1) == (scale > 1)
    assert vf.first_order_ratio(result.optimality, result.cost) < 1e-6 and vf.meets_first_order(result.optimality, result.cost, 1e-6)


def test_first_order_and_gtol_are_not_equivalent_when_cost_exceeds_one():
    assert vf.meets_first_order(optimality=5e-5, cost=100.0, tol_opt=1e-6)                     # optimality ≥ 1e-6 でも採用の基準を満たす
    assert not vf.meets_first_order(optimality=5e-6, cost=0.5, tol_opt=1e-6)




