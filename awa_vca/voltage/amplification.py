"""D1・D2 の順伝播と解析ヤコビ行列（docs/voltage/v_record_cv_design.md 3 節・6 節）。

最適化の座標 p（w は制約なし、時定数と s は log、他は値）：
    D1 = [w (n), log τ_v, log τ_m, log s, m_rest, κ]                  （n + 5）
    D2 = D1 の後に [g_r, log τ_r]                                     （n + 7）
導出量：θ = −s·logit(m_rest)，g = κ·s / (m_rest (1 − m_rest))，m∞(v) = σ((v − θ)/s)，σ = scipy.special.expit。

フレーム k の更新（初期状態 時刻 −1：v = 0、m = m_rest、r = 0）：
    I_k = wᵀx_k
    m_k = a_m m_{k−1} + (1 − a_m) m∞(v_{k−1})
    r_k = a_r r_{k−1} + (1 − a_r) v_{k−1}                              （D2 だけ）
    v_k = a_v v_{k−1} + (1 − a_v) (I_k + g (m_k − m_rest) − g_r r_k)   （D1 は g_r r_k の項なし）

形：x (T, n)、v・m・r (T,)、ヤコビ行列 dv (T, p)。時間は 0.05 s のフレーム、電位は入力 I と同じ単位。
ヤコビ行列は、状態の座標への感度 ∂v_k/∂p、∂m_k/∂p、∂r_k/∂p を前向きに漸化式で出す（a_τ の微分は d a_τ / d log τ = a_τ Δt/τ）。
"""
import numpy as np
from scipy.special import expit, logit

from awa_vca.voltage.passive_voltage import DT, decay

SCALAR_NAMES = ("tau_v", "tau_m", "s", "m_rest", "kappa", "g_r", "tau_r")   # w の後の座標の順（D1 は先頭の 5 つ）
N_D1_SCALARS = 5
N_D2_SCALARS = 7


# ---------------------------------------------------------------- 座標と導出量
def d1_pack(w: np.ndarray, tau_v: float, tau_m: float, s: float, m_rest: float, kappa: float) -> np.ndarray:
    """自然な値 → D1 の座標 p (n + 5,)。"""
    return np.concatenate([w, [np.log(tau_v), np.log(tau_m), np.log(s), m_rest, kappa]])


def d1_unpack(p: np.ndarray) -> tuple:
    """D1 の座標 → (w, τ_v, τ_m, s, m_rest, κ)。"""
    n = len(p) - N_D1_SCALARS
    return p[:n], np.exp(p[n]), np.exp(p[n + 1]), np.exp(p[n + 2]), p[n + 3], p[n + 4]


def d2_pack(w: np.ndarray, tau_v: float, tau_m: float, s: float, m_rest: float, kappa: float, g_r: float, tau_r: float) -> np.ndarray:
    """自然な値 → D2 の座標 p (n + 7,)。"""
    return np.concatenate([d1_pack(w, tau_v, tau_m, s, m_rest, kappa), [g_r, np.log(tau_r)]])


def d2_unpack(p: np.ndarray) -> tuple:
    """D2 の座標 → (w, τ_v, τ_m, s, m_rest, κ, g_r, τ_r)。"""
    n = len(p) - N_D2_SCALARS
    return (*d1_unpack(p[:n + N_D1_SCALARS]), p[n + 5], np.exp(p[n + 6]))


def derived(m_rest: float, s: float, kappa: float) -> tuple:
    """θ = −s·logit(m_rest)，g = κ s / (m_rest (1 − m_rest))。"""
    return -s * logit(m_rest), kappa * s / (m_rest * (1.0 - m_rest))


# ---------------------------------------------------------------- 1 フレームの更新（スカラーでも配列でもよい）
def d1_update(v, m, current, a_v, a_m, theta, s, g, m_rest) -> tuple:
    """(v_{k−1}, m_{k−1}, I_k) → (v_k, m_k)。"""
    m_new = a_m * m + (1.0 - a_m) * expit((v - theta) / s)
    v_new = a_v * v + (1.0 - a_v) * (current + g * (m_new - m_rest))
    return v_new, m_new


def d2_update(v, m, r, current, a_v, a_m, a_r, theta, s, g, m_rest, g_r) -> tuple:
    """(v_{k−1}, m_{k−1}, r_{k−1}, I_k) → (v_k, m_k, r_k)。r_k は v_{k−1} から作る。"""
    m_new = a_m * m + (1.0 - a_m) * expit((v - theta) / s)
    r_new = a_r * r + (1.0 - a_r) * v
    v_new = a_v * v + (1.0 - a_v) * (current + g * (m_new - m_rest) - g_r * r_new)
    return v_new, m_new, r_new


def d1_step(state: np.ndarray, current: float, tau_v: float, tau_m: float, m_rest: float, s: float, kappa: float) -> np.ndarray:
    """D1 の 1 ステップ写像（状態 (v, m) → 次の (v, m)、I は一定）。安定性の照合に使う。"""
    theta, g = derived(m_rest, s, kappa)
    return np.array(d1_update(state[0], state[1], current, decay(tau_v), decay(tau_m), theta, s, g, m_rest))


def d2_step(state: np.ndarray, current: float, tau_v: float, tau_m: float, tau_r: float,
            m_rest: float, s: float, kappa: float, g_r: float) -> np.ndarray:
    """D2 の 1 ステップ写像（状態 (v, m, r) → 次の (v, m, r)、I は一定）。"""
    theta, g = derived(m_rest, s, kappa)
    return np.array(d2_update(state[0], state[1], state[2], current, decay(tau_v), decay(tau_m), decay(tau_r), theta, s, g, m_rest, g_r))


# ---------------------------------------------------------------- 順伝播
def d1_forward(p: np.ndarray, x: np.ndarray) -> tuple:
    """p (n + 5,)、x (T, n) → (v (T,), m (T,))。"""
    w, tau_v, tau_m, s, m_rest, kappa = d1_unpack(p)
    theta, g = derived(m_rest, s, kappa)
    a_v, a_m = decay(tau_v), decay(tau_m)
    current = x @ w
    v, m = np.empty(len(x)), np.empty(len(x))
    v_k, m_k = 0.0, m_rest
    for k in range(len(x)):
        v_k, m_k = d1_update(v_k, m_k, current[k], a_v, a_m, theta, s, g, m_rest)
        v[k], m[k] = v_k, m_k
    return v, m


def d2_forward(p: np.ndarray, x: np.ndarray) -> tuple:
    """p (n + 7,)、x (T, n) → (v (T,), m (T,), r (T,))。"""
    w, tau_v, tau_m, s, m_rest, kappa, g_r, tau_r = d2_unpack(p)
    theta, g = derived(m_rest, s, kappa)
    a_v, a_m, a_r = decay(tau_v), decay(tau_m), decay(tau_r)
    current = x @ w
    v, m, r = np.empty(len(x)), np.empty(len(x)), np.empty(len(x))
    v_k, m_k, r_k = 0.0, m_rest, 0.0
    for k in range(len(x)):
        v_k, m_k, r_k = d2_update(v_k, m_k, r_k, current[k], a_v, a_m, a_r, theta, s, g, m_rest, g_r)
        v[k], m[k], r[k] = v_k, m_k, r_k
    return v, m, r


# ---------------------------------------------------------------- 解析ヤコビ行列
def unit(size: int, index: int) -> np.ndarray:
    """size 次元の index 番目の単位ベクトル。"""
    e = np.zeros(size)
    e[index] = 1.0
    return e


def derived_slopes(n: int, size: int, s: float, m_rest: float, kappa: float) -> tuple:
    """座標ごとの ds, dθ, dg（それぞれ (size,)）。s は log s の座標（ds/d log s = s）、m_rest と κ は値の座標。
    ∂θ/∂s = −logit(m_rest)、∂θ/∂m = −s/(m (1−m))、∂g/∂s = g/s、∂g/∂m = −κ s (1−2m)/(m (1−m))²、∂g/∂κ = s/(m (1−m))。"""
    d_s = s * unit(size, n + 2)
    d_m = unit(size, n + 3)
    d_kappa = unit(size, n + 4)
    inv = 1.0 / (m_rest * (1.0 - m_rest))
    g = kappa * s * inv
    d_theta = -logit(m_rest) * d_s - s * inv * d_m
    d_g = (g / s) * d_s - kappa * s * (1.0 - 2.0 * m_rest) * inv ** 2 * d_m + s * inv * d_kappa
    return d_s, d_theta, d_g


def d1_jacobian(p: np.ndarray, x: np.ndarray) -> tuple:
    """p (n + 5,)、x (T, n) → (v (T,), dv (T, n + 5))。dv[k, j] = ∂v_k/∂p_j（m_{−1} = m_rest の座標依存も含む）。"""
    w, tau_v, tau_m, s, m_rest, kappa = d1_unpack(p)
    n, size = len(w), len(p)
    theta, g = derived(m_rest, s, kappa)
    a_v, a_m = decay(tau_v), decay(tau_m)
    d_a_v = a_v * DT / tau_v * unit(size, n)
    d_a_m = a_m * DT / tau_m * unit(size, n + 1)
    d_s, d_theta, d_g = derived_slopes(n, size, s, m_rest, kappa)
    d_m_rest = unit(size, n + 3)
    current = x @ w
    v, dv = np.empty(len(x)), np.empty((len(x), size))
    v_k, m_k = 0.0, m_rest
    dv_k, dm_k = np.zeros(size), d_m_rest.copy()
    for k in range(len(x)):
        z = (v_k - theta) / s
        sigma = expit(z)
        dz = (dv_k - d_theta) / s - z * d_s / s
        m_new = a_m * m_k + (1.0 - a_m) * sigma
        dm_new = a_m * dm_k + (1.0 - a_m) * sigma * (1.0 - sigma) * dz + d_a_m * (m_k - sigma)
        b = current[k] + g * (m_new - m_rest)
        db = d_g * (m_new - m_rest) + g * (dm_new - d_m_rest)
        db[:n] += x[k]
        dv_new = a_v * dv_k + (1.0 - a_v) * db + d_a_v * (v_k - b)
        v_k, m_k, dv_k, dm_k = a_v * v_k + (1.0 - a_v) * b, m_new, dv_new, dm_new
        v[k], dv[k] = v_k, dv_k
    return v, dv


def d2_jacobian(p: np.ndarray, x: np.ndarray) -> tuple:
    """p (n + 7,)、x (T, n) → (v (T,), dv (T, n + 7))。D1 に r の感度と g_r・log τ_r の座標が加わる。"""
    w, tau_v, tau_m, s, m_rest, kappa, g_r, tau_r = d2_unpack(p)
    n, size = len(w), len(p)
    theta, g = derived(m_rest, s, kappa)
    a_v, a_m, a_r = decay(tau_v), decay(tau_m), decay(tau_r)
    d_a_v = a_v * DT / tau_v * unit(size, n)
    d_a_m = a_m * DT / tau_m * unit(size, n + 1)
    d_a_r = a_r * DT / tau_r * unit(size, n + 6)
    d_s, d_theta, d_g = derived_slopes(n, size, s, m_rest, kappa)
    d_m_rest = unit(size, n + 3)
    d_g_r = unit(size, n + 5)
    current = x @ w
    v, dv = np.empty(len(x)), np.empty((len(x), size))
    v_k, m_k, r_k = 0.0, m_rest, 0.0
    dv_k, dm_k, dr_k = np.zeros(size), d_m_rest.copy(), np.zeros(size)
    for k in range(len(x)):
        z = (v_k - theta) / s
        sigma = expit(z)
        dz = (dv_k - d_theta) / s - z * d_s / s
        m_new = a_m * m_k + (1.0 - a_m) * sigma
        dm_new = a_m * dm_k + (1.0 - a_m) * sigma * (1.0 - sigma) * dz + d_a_m * (m_k - sigma)
        r_new = a_r * r_k + (1.0 - a_r) * v_k
        dr_new = a_r * dr_k + (1.0 - a_r) * dv_k + d_a_r * (r_k - v_k)
        b = current[k] + g * (m_new - m_rest) - g_r * r_new
        db = d_g * (m_new - m_rest) + g * (dm_new - d_m_rest) - d_g_r * r_new - g_r * dr_new
        db[:n] += x[k]
        dv_new = a_v * dv_k + (1.0 - a_v) * db + d_a_v * (v_k - b)
        v_k, m_k, r_k = a_v * v_k + (1.0 - a_v) * b, m_new, r_new
        dv_k, dm_k, dr_k = dv_new, dm_new, dr_new
        v[k], dv[k] = v_k, dv_k
    return v, dv
