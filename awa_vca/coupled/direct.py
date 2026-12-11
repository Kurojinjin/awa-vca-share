"""直接の経路の対照モデル（docs/coupled/coupled_evaluation_plan.md 1 節・6 節）。主のモデル（awa_vca/coupled/update.py）に、主成分から z への線形の直接項を足したもの。純粋関数。
上流（主成分）だけで Ca を作れるかを見る相手。ファイルは読まない・書かない。

記号・配列は coupled_update と同じ（ξ (C, T, r)、v・m・q・z・ca (C, T)）。主のモデルの z の式だけが違う：
    z_k = a_z z_{k−1} + (1−a_z)(τ_z q_k + w_zᵀξ_k)
実装は z_k = a_z z_{k−1} + (1−a_z) τ_z q_k + (1−a_z) w_zᵀξ_k の順に足す。w_z = 0 なら主のモデルと同じ演算になり、値が完全に一致する。
学習する係数 x (9 + 2r,)：DYNAMIC の 9 個、w (r)、w_z (r)。w_z は ±10 A_T の線形の座標、初期値 0（座標 0.5）。罰則は β‖w‖² + β‖w_z‖²。
当てはめ：第 1 段は γ_z = χ_zm = 0（w_z は両方の段で自由）、第 2 段は第 1 段の各開始点の最後の終点から全係数。
"""
import numpy as np
from numba import njit
from scipy.special import expit

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import update as cu

N_DYNAMIC = cu.N_DYNAMIC


# ---------------------------------------------------------------- 範囲と座標
def make_region(a_t: float, n_readout: int, chi_zm_high: float) -> cps.Region:
    """主のモデルの範囲（cu.make_region）に、w_z (r) の ±10 A_T（線形）を後ろに足す。座標の順は DYNAMIC → w_1 … w_r → wz_1 … wz_r。"""
    main = cu.make_region(a_t, n_readout, chi_zm_high)
    extra = np.full(n_readout, 10.0 * a_t)
    return cps.Region(main.names + tuple(f"wz{i + 1}" for i in range(n_readout)), np.concatenate([main.z_low, -extra]), np.concatenate([main.z_high, extra]),
                      np.concatenate([main.is_log, np.zeros(n_readout, bool)]), np.concatenate([main.low, -extra]), np.concatenate([main.high, extra]))


def free_indices(n_readout: int, feedback: bool) -> np.ndarray:
    """当てはめる係数の添字。主のモデルの添字（第 1 段 7 + r、第 2 段 9 + r）に、w_z の r 個を足す。"""
    return np.concatenate([cu.free_indices(n_readout, feedback), np.arange(N_DYNAMIC + n_readout, N_DYNAMIC + 2 * n_readout)])


# ---------------------------------------------------------------- 順伝播
def step(state: tuple, current: np.ndarray, direct: np.ndarray, p: dict) -> tuple:
    """1 フレーム。state = (v, m, z, z̃)（各 (C,)、k−1 の値）、current = I_k (C,)、direct = w_zᵀξ_k (C,)。返り値：(新しい state, q_k (C,))。"""
    v, m, z, z_tilde = state
    h = 1.0 / (1.0 + p["c_zm"] * np.maximum(z, 0.0))
    m_new = p["a_m"] * m + (1.0 - p["a_m"]) * expit((v - p["theta"]) / p["s"]) * h
    q = (p["e"] - v) * (m_new - p["m_rest"])
    v_new = p["a_v"] * v + (1.0 - p["a_v"]) * (current + p["k_q"] * q - p["g_z"] * z)
    z_new = p["a_z"] * z + (1.0 - p["a_z"]) * p["tau_z"] * q + (1.0 - p["a_z"]) * direct
    z_tilde_new = p["a_k"] * z_tilde + (1.0 - p["a_k"]) * z_new
    return (v_new, m_new, z_new, z_tilde_new), q


@njit(cache=True)
def run_frames(current, direct, a_v, a_m, a_z, a_k, s, m_rest, theta, e, k_q, g_z, c_zm, tau_z):
    """step と同じ更新を、numba でコンパイルしたループで回す。current = I (C, T)、direct = w_zᵀξ (C, T) → v・m・q・z・z̃ (C, T)。フレーム 0 は初期値。"""
    n_c, n_t = current.shape
    v_t, m_t, q_t = np.zeros((n_c, n_t)), np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    z_t, zt_t = np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    for c in range(n_c):
        v, m, z, z_tilde = 0.0, m_rest, 0.0, 0.0
        m_t[c, 0] = m_rest
        for k in range(1, n_t):
            h = 1.0 / (1.0 + c_zm * max(z, 0.0))
            m_new = a_m * m + (1.0 - a_m) * h / (1.0 + np.exp(-(v - theta) / s))
            q = (e - v) * (m_new - m_rest)
            v_new = a_v * v + (1.0 - a_v) * (current[c, k] + k_q * q - g_z * z)
            z_new = a_z * z + (1.0 - a_z) * tau_z * q + (1.0 - a_z) * direct[c, k]
            z_tilde = a_k * z_tilde + (1.0 - a_k) * z_new
            v, m, z = v_new, m_new, z_new
            v_t[c, k], m_t[c, k], q_t[c, k], z_t[c, k], zt_t[c, k] = v, m, q, z, z_tilde
    return v_t, m_t, q_t, z_t, zt_t


def split_coefficients(x: np.ndarray) -> tuple:
    """x (9 + 2r,) → 主のモデルの係数 (9 + r,)、w_z (r,)。長さが奇数でなければ止める。"""
    if (len(x) - N_DYNAMIC) % 2 != 0 or len(x) <= N_DYNAMIC:
        raise ValueError(f"係数の数 {len(x)} が 9 + 2r でない")
    r = (len(x) - N_DYNAMIC) // 2
    return x[:N_DYNAMIC + r], x[N_DYNAMIC + r:]


def simulate(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """ξ (C, T, r)、x (9 + 2r,)（物理の値）、E、τ_K [s] → dict(v, m, q, z, ca)（それぞれ (C, T)）。計算は run_frames（numba）。
    simulate_reference（numpy）と 1e-12 以内で一致することをテストで確かめる。発散すれば非有限値が入る（置き換えない）。"""
    x_main, w_z = split_coefficients(x)
    if xi.ndim != 3 or xi.shape[2] != len(w_z):
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")
    p = cu.coefficients(x_main, e, tau_k)
    current = np.ascontiguousarray(xi @ p["w"], dtype=np.float64)
    direct = np.ascontiguousarray(xi @ w_z, dtype=np.float64)
    v, m, q, z, z_tilde = run_frames(current, direct, p["a_v"], p["a_m"], p["a_z"], p["a_k"], p["s"], p["m_rest"], p["theta"], p["e"],
                                     p["k_q"], p["g_z"], p["c_zm"], p["tau_z"])
    return dict(v=v, m=m, q=q, z=z, ca=p["b_c"] * z_tilde)


def simulate_reference(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """照合用の numpy 版（step を 1 フレームずつ呼ぶ）。simulate と同じ入出力。"""
    x_main, w_z = split_coefficients(x)
    if xi.ndim != 3 or xi.shape[2] != len(w_z):
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")
    p = cu.coefficients(x_main, e, tau_k)
    current, direct = xi @ p["w"], xi @ w_z
    n_c, n_t = current.shape
    state = (np.zeros(n_c), np.full(n_c, p["m_rest"]), np.zeros(n_c), np.zeros(n_c))
    v_t, m_t, q_t, z_t, zt_t = (np.zeros((n_t, n_c)) for _ in range(5))
    m_t[0] = p["m_rest"]
    for k in range(1, n_t):
        state, q_t[k] = step(state, current[:, k], direct[:, k], p)
        v_t[k], m_t[k], z_t[k], zt_t[k] = state
    return dict(v=v_t.T.copy(), m=m_t.T.copy(), q=q_t.T.copy(), z=z_t.T.copy(), ca=p["b_c"] * zt_t.T)


# ---------------------------------------------------------------- 損失と当てはめ
def make_residual(problem: dict, region: cps.Region, free: np.ndarray, tally: dict):
    """u_free → f = [f_V ⊕ f_Ca ⊕ √β w ⊕ √β w_z]。‖f‖² = J_V + J_Ca + β‖w‖² + β‖w_z‖²。呼ぶたびに tally の evaluations・nonfinite を数える。"""
    def residual(u_free):
        x = cps.unit_to_x(region, cu.full_unit(u_free, free, len(region.names)))
        f = cu.residual_vector(simulate(problem["xi"], x, problem["e"], problem["tau_k"]), problem, x[N_DYNAMIC:])
        tally["evaluations"] += 1
        tally["nonfinite"] += int(not np.isfinite(f).all())
        return f
    return residual


def fit_model(problem: dict, a_t: float, n_readout: int, seed: int, n_starts: int, settings: dict, chi_zm_high: float) -> dict:
    """直接の経路のモデルを 2 段で当てはめる（problem に scales_v も要る）。w の初期値はリッジ解、w_z の初期値は 0。
    返り値：fitted、region、best、x（物理の値 (9 + 2r,)）。"""
    region = make_region(a_t, n_readout, chi_zm_high)
    free1, free2 = free_indices(n_readout, False), free_indices(n_readout, True)
    sobol = cps.sobol_unit(len(free1) - 2 * n_readout, seed, n_starts)
    w_unit = cu.ridge_unit(problem["xi"], problem["scales_v"], problem["beta"], region.z_low[N_DYNAMIC:N_DYNAMIC + n_readout],
                           region.z_high[N_DYNAMIC:N_DYNAMIC + n_readout])
    wz_unit = np.full(n_readout, 0.5)                                    # 座標 0.5 = w_z = 0（範囲は 0 を中心に対称）
    starts1 = np.hstack([sobol, np.tile(np.concatenate([w_unit, wz_unit]), (n_starts, 1))])
    fitted = cu.fit_stages(lambda free, tally: make_residual(problem, region, free, tally), free1, free2, len(region.names), starts1, settings)
    best = cu.representative_endpoint(fitted)
    return dict(fitted=fitted, region=region, best=best, x=cps.unit_to_x(region, best["u"]))
