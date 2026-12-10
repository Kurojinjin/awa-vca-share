"""analyses/search_checks/optimization_budget.py の判定の部品のテスト（合成の配列だけ。実データは読まない）。計画 第 2 版 7 節。"""
import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative

from analyses.search_checks import optimization_budget as ob
from awa_vca.calcium import prior_sensitivity as cps

WIDTH_RATIO, WIDTH_T50 = 0.227, 0.436        # Fig1D 10⁻⁷
TARGET = 1.38


def improved(current_ratio, new_ratio, current_lag, new_lag) -> bool:
    ratio_gain, t50_gain = ob.cell_gains(TARGET, current_ratio, new_ratio, current_lag, new_lag)
    return bool(ob.cell_improved(ratio_gain, t50_gain, WIDTH_RATIO, WIDTH_T50))


def test_improvement_is_measured_in_absolute_error():
    assert improved(0.90, 1.30, 1.0, 1.0)                  # 比が目標に 0.40 近づいた（0.48 → 0.08）
    assert improved(0.90, 0.90, 1.0, 0.4)                  # t50 が 0.6 s 近づいた
    assert not improved(0.90, 0.90, 1.0, 1.0)              # 変わらない
    assert not improved(0.90, 0.80, 1.0, 1.3)              # 悪化
    assert not improved(0.90, 1.86, 1.0, 1.0)              # 目標を通り越した（誤差 0.48 → 0.48）
    assert not improved(0.90, 2.50, 1.0, 1.0)              # 大きく通り越した（誤差が増えた）
    assert not improved(0.90, 0.90, 1.0, -1.0)             # 遅れが負になった（|遅れ| は同じ）
    assert not improved(0.90, 0.90, 1.0, -2.0)             # 遅れが負で大きい（悪化）
    assert not improved(0.90, 0.90, 1.0, np.nan)           # 未算出は改善に数えない
    assert not improved(np.nan, np.nan, np.nan, np.nan)


def test_unreachable_cells_are_marked():
    assert ob.unreachable(0.10, 0.20, WIDTH_RATIO, WIDTH_T50)         # 誤差が 0 になっても必要な幅に届かない
    assert not ob.unreachable(0.30, 0.20, WIDTH_RATIO, WIDTH_T50)     # 比でなら届く
    assert not ob.unreachable(0.10, -0.60, WIDTH_RATIO, WIDTH_T50)    # t50 でなら届く（遅れの符号によらない）
    # 届かないセルは、誤差を 0 にしても改善に数えない
    ratio_gain, t50_gain = ob.cell_gains(TARGET, TARGET - 0.10, TARGET, 0.2, 0.0)
    assert not ob.cell_improved(ratio_gain, t50_gain, WIDTH_RATIO, WIDTH_T50)


def test_problem_needs_two_of_three_concentrations_and_panel_six_of_eight():
    cells = np.array([[True, True, False], [True, False, False], [False, True, True]])
    assert ob.problem_improved(cells).tolist() == [True, False, True]
    assert ob.passes(np.array([True] * 6 + [False] * 2)) and not ob.passes(np.array([True] * 5 + [False] * 3))


def test_fold_check_needs_both_seeds_in_three_of_four_folds():
    flags = np.array([[True, True], [True, True], [True, True], [True, False]])
    assert ob.folds_both_seeds(flags) == (3, True)
    flags[2, 1] = False
    assert ob.folds_both_seeds(flags) == (2, False)


def test_loss_gain_is_one_percent_relative():
    gains = ob.loss_gains(np.array([1.0, 1.0, 1.0]), np.array([0.99, 0.995, 1.2]))
    assert (gains >= ob.LOSS_GAIN).tolist() == [True, False, False]     # 変わらない・悪化は通らない


def test_mismatch_label():
    assert ob.verdict(True, True) == "満たした" and ob.verdict(True, False) == "満たした"
    assert ob.verdict(False, True) == "未収束の解による可能性あり"
    assert ob.verdict(False, False) == "満たさない"


def test_best_loss_ignores_met_and_picks_smallest_valid():
    ends = [dict(loss=0.5, valid=True, met=True), dict(loss=0.3, valid=True, met=False), dict(loss=np.nan, valid=False, met=False)]
    assert ob.best_loss_index(ends) == 1 and cps.representative(ends) == 0     # 食い違う（best_met は met の中から選ぶ）


def test_sobol_prefix_of_four_matches_four_start_run():
    assert np.array_equal(cps.sobol_unit(7, 20261211, 64)[:4], cps.sobol_unit(7, 20261211, 4))


def test_q_opt_matches_least_squares_optimality():
    """差分のヤコビアンから計算した q_opt が、least_squares（trf、[0, 1] の箱、3-point）の optimality / max(1, cost) と一致する。"""
    a = np.linspace(0.5, 3.0, 12)

    def residual(u):
        return np.concatenate([np.exp(-a * u[0]) - 0.3 * u[1], [(u[1] - 0.9) ** 2 + u[0] * u[1]], [u[0] - 1.2]])

    result = least_squares(residual, np.array([0.5, 0.5]), bounds=(0.0, 1.0), method="trf", jac="3-point", x_scale="jac", max_nfev=7)
    f, jacs = ob.jacobian_pair(residual, result.x)
    now = jacs["current"]
    assert np.allclose(now, approx_derivative(residual, result.x, method="3-point", f0=f, bounds=(0.0, 1.0)))
    assert np.isclose(ob.q_opt_at(f, now, result.x), cps.first_order_ratio(result.optimality, result.cost), rtol=1e-8)
