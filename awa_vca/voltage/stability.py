"""D1・D2 の安定性と、一定の I での固定点（docs/voltage/v_record_cv_design.md 6.1・6.4 節）。

離散写像（フレーム更新）の解析ヤコビ行列。状態 D1 = (v, m)、D2 = (v, m, r)。m の行・r の行は v_{k−1} から、v の行は m_k・r_k を代入して作る。
m∞′(v) = σ′((v − θ)/s)/s。基礎状態（u = 0、I = 0、v = 0、m = m_rest、r = 0）では m′ = m∞′(0) = m_rest (1 − m_rest)/s、κ = g m′。
    D1：[[a_v + (1−a_v)(1−a_m) g m′,  (1−a_v) g a_m],
         [(1−a_m) m′,                 a_m]]
    D2：行 v = [a_v + (1−a_v)(g (1−a_m) m′ − g_r (1−a_r)),  (1−a_v) g a_m,  −(1−a_v) g_r a_r]
        行 m = [(1−a_m) m′, a_m, 0]，行 r = [1−a_r, 0, a_r]
一般の固定点 v* では m′ を m∞′(v*) にする。D2 の線形部分（κ = 0、活性化からの帰還を切った (v, r)）：
    [[a_v − (1−a_v) g_r (1−a_r),  −(1−a_v) g_r a_r], [1−a_r, a_r]]  が安定 ⇔ g_r < (1+a_v)(1+a_r)/((1−a_v)(1−a_r))
単安定の指標 b = g max_v m∞′(v) = κ/(4 m_rest (1 − m_rest))：b < 1 ならどの一定の I でも固定点は 1 つ（D2 では b < 1 + g_r）。

一定の I での固定点：F(v) = −(1 + g_r) v + I + g (σ((v − θ)/s) − m_rest) = 0（D1 は g_r = 0）の根。|σ − m_rest| < 1 なので
根は |v| ≤ (|I| + g)/(1 + g_r) にある。その区間の格子の符号変化と brentq で求める。
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from awa_vca.voltage.passive_voltage import decay
from awa_vca.voltage.amplification import derived


# ---------------------------------------------------------------- 離散ヤコビ行列
def d1_matrix(tau_v: float, tau_m: float, g: float, slope: float) -> np.ndarray:
    """D1 の 2 × 2（状態 (v, m)）。slope = m∞′(v*)。"""
    a_v, a_m = decay(tau_v), decay(tau_m)
    return np.array([[a_v + (1 - a_v) * (1 - a_m) * g * slope, (1 - a_v) * g * a_m],
                     [(1 - a_m) * slope, a_m]])


def d2_matrix(tau_v: float, tau_m: float, tau_r: float, g: float, g_r: float, slope: float) -> np.ndarray:
    """D2 の 3 × 3（状態 (v, m, r)）。slope = m∞′(v*)。"""
    a_v, a_m, a_r = decay(tau_v), decay(tau_m), decay(tau_r)
    return np.array([[a_v + (1 - a_v) * (g * (1 - a_m) * slope - g_r * (1 - a_r)), (1 - a_v) * g * a_m, -(1 - a_v) * g_r * a_r],
                     [(1 - a_m) * slope, a_m, 0.0],
                     [1 - a_r, 0.0, a_r]])


def d2_linear_matrix(tau_v: float, tau_r: float, g_r: float) -> np.ndarray:
    """D2 の線形部分（κ = 0 で帰還を切った (v, r)）の 2 × 2。"""
    a_v, a_r = decay(tau_v), decay(tau_r)
    return np.array([[a_v - (1 - a_v) * g_r * (1 - a_r), -(1 - a_v) * g_r * a_r],
                     [1 - a_r, a_r]])


def base_slope(m_rest: float, s: float) -> float:
    """基礎状態の m′ = m_rest (1 − m_rest)/s。"""
    return m_rest * (1.0 - m_rest) / s


def d1_base_matrix(tau_v: float, tau_m: float, m_rest: float, s: float, kappa: float) -> np.ndarray:
    """基礎状態での D1 の 2 × 2。"""
    _, g = derived(m_rest, s, kappa)
    return d1_matrix(tau_v, tau_m, g, base_slope(m_rest, s))


def d2_base_matrix(tau_v: float, tau_m: float, tau_r: float, m_rest: float, s: float, kappa: float, g_r: float) -> np.ndarray:
    """基礎状態での D2 の 3 × 3。"""
    _, g = derived(m_rest, s, kappa)
    return d2_matrix(tau_v, tau_m, tau_r, g, g_r, base_slope(m_rest, s))


def spectral_radius(matrix: np.ndarray) -> float:
    """固有値の絶対値の最大。"""
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def recovery_gain_limit(tau_v: float, tau_r: float) -> float:
    """D2 の線形部分が安定な g_r の上限 (1+a_v)(1+a_r)/((1−a_v)(1−a_r))。"""
    a_v, a_r = decay(tau_v), decay(tau_r)
    return (1 + a_v) * (1 + a_r) / ((1 - a_v) * (1 - a_r))


def monostability_index(m_rest: float, kappa: float) -> float:
    """b = κ/(4 m_rest (1 − m_rest))。"""
    return kappa / (4.0 * m_rest * (1.0 - m_rest))


# ---------------------------------------------------------------- 一定の I での固定点
def fixed_point_function(v: np.ndarray, current: float, m_rest: float, s: float, kappa: float, g_r: float) -> np.ndarray:
    """F(v) = −(1 + g_r) v + I + g (σ((v − θ)/s) − m_rest)。"""
    theta, g = derived(m_rest, s, kappa)
    return -(1.0 + g_r) * v + current + g * (expit((v - theta) / s) - m_rest)


def root_half_width(current: float, g: float, g_r: float) -> float:
    """根の区間の半幅 (|I| + g)/(1 + g_r)。"""
    return (abs(current) + g) / (1.0 + g_r)


def fixed_points(current: float, m_rest: float, s: float, kappa: float, g_r: float, n_grid: int) -> np.ndarray:
    """F の根を昇順に (k,)。区間 |v| ≤ (|I| + g)/(1 + g_r) の n_grid 点の格子で、F = 0 の点と符号変化の区間（brentq）を数える。"""
    _, g = derived(m_rest, s, kappa)
    half = root_half_width(current, g, g_r)
    if not half > 0:
        raise ValueError(f"根の区間が空: I = {current}, g = {g}")
    grid = np.linspace(-half, half, n_grid)
    f = fixed_point_function(grid, current, m_rest, s, kappa, g_r)
    exact = grid[f == 0.0]
    crossing = np.flatnonzero(f[:-1] * f[1:] < 0.0)
    bracketed = [brentq(fixed_point_function, grid[i], grid[i + 1], args=(current, m_rest, s, kappa, g_r), xtol=1e-14) for i in crossing]
    return np.sort(np.concatenate([exact, bracketed]))


def d1_fixed_points(current: float, m_rest: float, s: float, kappa: float, n_grid: int) -> np.ndarray:
    """D1（g_r = 0）の固定点の v* (k,)。"""
    return fixed_points(current, m_rest, s, kappa, 0.0, n_grid)


def d2_fixed_points(current: float, m_rest: float, s: float, kappa: float, g_r: float, n_grid: int) -> np.ndarray:
    """D2 の固定点の v* (k,)。"""
    return fixed_points(current, m_rest, s, kappa, g_r, n_grid)


def activation_slope(v_star: float, m_rest: float, s: float) -> float:
    """m∞′(v*) = σ(z)(1 − σ(z))/s、z = (v* − θ)/s。"""
    sigma = expit((v_star + s * logit(m_rest)) / s)
    return sigma * (1.0 - sigma) / s


def d1_fixed_point_radii(roots: np.ndarray, tau_v: float, tau_m: float, m_rest: float, s: float, kappa: float) -> np.ndarray:
    """D1 の各固定点でのヤコビ行列のスペクトル半径 (k,)。"""
    _, g = derived(m_rest, s, kappa)
    return np.array([spectral_radius(d1_matrix(tau_v, tau_m, g, activation_slope(v, m_rest, s))) for v in roots])


def d2_fixed_point_radii(roots: np.ndarray, tau_v: float, tau_m: float, tau_r: float, m_rest: float, s: float, kappa: float, g_r: float) -> np.ndarray:
    """D2 の各固定点でのヤコビ行列のスペクトル半径 (k,)。"""
    _, g = derived(m_rest, s, kappa)
    return np.array([spectral_radius(d2_matrix(tau_v, tau_m, tau_r, g, g_r, activation_slope(v, m_rest, s))) for v in roots])
