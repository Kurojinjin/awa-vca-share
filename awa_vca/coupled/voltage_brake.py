"""G5：Ca を介さない、電位による不活性化の対照モデル（docs/coupled/coupled_update_spec.md A.6 ④ の (a)、docs/coupled/coupled_evaluation_plan.md 1 節・6.1 節）。純粋関数。ファイルは読まない・書かない。

主のモデル（awa_vca/coupled/update.py）との違いは、ブレーキを駆動するのが z でなく電位の遅い成分 v̄ だけ。z は τ_z で流入を溜め、観測 b_C z̃ のためだけに残る（z のブレーキは無い）。
記号・配列は coupled_update と同じ（ξ (C, T, r)、v・m・q・z・ca・v̄ (C, T)）。1 フレーム（k−1 → k。初期値は v = 0、m = m_rest、q = 0、z = 0、z̃ = 0、v̄ = 0）：
    I_k = ξ_k·w
    h_k = 1/(1 + c_n max(v̄_{k−1}, 0))
    m_k = a_m m_{k−1} + (1−a_m) σ((v_{k−1} − θ)/s) h_k
    q_k = (E − v_{k−1})(m_k − m_rest)
    v_k = a_v v_{k−1} + (1−a_v)(I_k + k_q q_k − g_n v̄_{k−1})
    z_k = a_z z_{k−1} + (1−a_z) τ_z q_k，  z̃_k = a_K z̃_{k−1} + (1−a_K) z_k，  Ĉa = b_C z̃
    v̄_k = a_n v̄_{k−1} + (1−a_n) v_k
学習する係数 x (10 + r,)：τ_v・τ_m・s・m_rest・κ_q・τ_z・b_C・τ_n・γ_n・χ_n と w (r)。
    κ_q = k_q E ∈ [1e-3, 10]（log）、τ_n ∈ [0.1, 30]（log）、γ_n = g_n ∈ [0, 10]（線形）、χ_n = c_n E ∈ [0, 100]（線形）。他の範囲は主のモデルと同じ。
当てはめ：第 1 段は γ_n = χ_n = 0（τ_n は第 1 段では出力に効かないので、Sobol の開始値のまま第 2 段へ進む）、第 2 段は第 1 段の各開始点の最後の終点から全係数。
損失は主のモデルと同じ（coupled_update.residual_vector）。
"""
import numpy as np
from numba import njit
from scipy.special import expit, logit

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import update as cu
from awa_vca.voltage.passive_voltage import decay

BRAKE = ("tau_v", "tau_m", "s", "m_rest", "kappa_q", "tau_z", "b_c", "tau_n", "gamma_n", "chi_n")
N_BRAKE = len(BRAKE)
BRAKE_COEFFICIENTS = ("gamma_n", "chi_n")                      # 第 1 段で 0 に固定する係数


# ---------------------------------------------------------------- 範囲と座標
def make_region(a_t: float, n_readout: int) -> cps.Region:
    """a_t = 学習側の V の濃度平均の窓での最大振幅 A_T（%ΔF/F0）、n_readout = r。座標の順は BRAKE → w_1 … w_r。"""
    low = np.concatenate([[0.01, 0.05, 0.05 * a_t, 1e-3, 1e-3, 0.1, 1e-3, 0.1, 0.0, 0.0], np.full(n_readout, -10.0 * a_t)])
    high = np.concatenate([[10.0, 10.0, 2.0 * a_t, 0.5, 10.0, 30.0, 1e3, 30.0, 10.0, 100.0], np.full(n_readout, 10.0 * a_t)])
    is_log = np.concatenate([[True, True, True, True, True, True, True, True, False, False], np.zeros(n_readout, bool)])
    if (low >= high).any() or (low[is_log] <= 0).any():
        raise ValueError(f"範囲が不正: A_T = {a_t}")
    z_low, z_high = low.copy(), high.copy()
    z_low[is_log], z_high[is_log] = np.log(low[is_log]), np.log(high[is_log])
    return cps.Region(BRAKE + tuple(f"w{i + 1}" for i in range(n_readout)), z_low, z_high, is_log, low, high)


def free_indices(n_readout: int, brake: bool) -> np.ndarray:
    """当てはめる係数の添字。第 1 段（brake なし）は γ_n・χ_n を除く 8 + r 個、第 2 段は 10 + r 個。"""
    dynamic = [j for j, name in enumerate(BRAKE) if brake or name not in BRAKE_COEFFICIENTS]
    return np.array(dynamic + list(range(N_BRAKE, N_BRAKE + n_readout)))


# ---------------------------------------------------------------- 順伝播
def coefficients(x: np.ndarray, e: float, tau_k: float) -> dict:
    """x (10 + r,)（物理の値、BRAKE の順 → w）、E、τ_K → 更新に使う値。k_q = κ_q/E、g_n = γ_n、c_n = χ_n/E。"""
    tau_v, tau_m, s, m_rest, kappa, tau_z, b_c, tau_n, gamma, chi = x[:N_BRAKE]
    return dict(a_v=decay(tau_v), a_m=decay(tau_m), a_z=decay(tau_z), a_k=decay(tau_k), a_n=decay(tau_n), s=s, m_rest=m_rest,
                theta=-s * logit(m_rest), e=e, k_q=kappa / e, g_n=gamma, c_n=chi / e, tau_z=tau_z, b_c=b_c, w=x[N_BRAKE:])


def step(state: tuple, current: np.ndarray, p: dict) -> tuple:
    """1 フレーム。state = (v, m, z, z̃, v̄)（各 (C,)、k−1 の値）、current = I_k (C,)。返り値：(新しい state, q_k (C,))。"""
    v, m, z, z_tilde, v_bar = state
    h = 1.0 / (1.0 + p["c_n"] * np.maximum(v_bar, 0.0))
    m_new = p["a_m"] * m + (1.0 - p["a_m"]) * expit((v - p["theta"]) / p["s"]) * h
    q = (p["e"] - v) * (m_new - p["m_rest"])
    v_new = p["a_v"] * v + (1.0 - p["a_v"]) * (current + p["k_q"] * q - p["g_n"] * v_bar)
    z_new = p["a_z"] * z + (1.0 - p["a_z"]) * p["tau_z"] * q
    z_tilde_new = p["a_k"] * z_tilde + (1.0 - p["a_k"]) * z_new
    v_bar_new = p["a_n"] * v_bar + (1.0 - p["a_n"]) * v_new
    return (v_new, m_new, z_new, z_tilde_new, v_bar_new), q


@njit(cache=True)
def run_frames(current, a_v, a_m, a_z, a_k, a_n, s, m_rest, theta, e, k_q, g_n, c_n, tau_z):
    """step と同じ更新を、numba でコンパイルしたループで回す。current = I (C, T) → v・m・q・z・z̃・v̄ (C, T)。フレーム 0 は初期値。"""
    n_c, n_t = current.shape
    v_t, m_t, q_t = np.zeros((n_c, n_t)), np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    z_t, zt_t, vb_t = np.zeros((n_c, n_t)), np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    for c in range(n_c):
        v, m, z, z_tilde, v_bar = 0.0, m_rest, 0.0, 0.0, 0.0
        m_t[c, 0] = m_rest
        for k in range(1, n_t):
            h = 1.0 / (1.0 + c_n * max(v_bar, 0.0))
            m_new = a_m * m + (1.0 - a_m) * h / (1.0 + np.exp(-(v - theta) / s))
            q = (e - v) * (m_new - m_rest)
            v_new = a_v * v + (1.0 - a_v) * (current[c, k] + k_q * q - g_n * v_bar)
            z_new = a_z * z + (1.0 - a_z) * tau_z * q
            z_tilde = a_k * z_tilde + (1.0 - a_k) * z_new
            v_bar = a_n * v_bar + (1.0 - a_n) * v_new
            v, m, z = v_new, m_new, z_new
            v_t[c, k], m_t[c, k], q_t[c, k], z_t[c, k], zt_t[c, k], vb_t[c, k] = v, m, q, z, z_tilde, v_bar
    return v_t, m_t, q_t, z_t, zt_t, vb_t


def simulate(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """ξ (C, T, r)、x (10 + r,)（物理の値）、E、τ_K [s] → dict(v, m, q, z, ca, v_bar)（それぞれ (C, T)）。計算は run_frames（numba）。
    simulate_reference（numpy）と 1e-12 以内で一致することをテストで確かめる。発散すれば非有限値が入る（置き換えない）。"""
    if xi.ndim != 3 or xi.shape[2] != len(x) - N_BRAKE:
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")
    p = coefficients(x, e, tau_k)
    current = np.ascontiguousarray(xi @ p["w"], dtype=np.float64)
    v, m, q, z, z_tilde, v_bar = run_frames(current, p["a_v"], p["a_m"], p["a_z"], p["a_k"], p["a_n"], p["s"], p["m_rest"], p["theta"], p["e"],
                                            p["k_q"], p["g_n"], p["c_n"], p["tau_z"])
    return dict(v=v, m=m, q=q, z=z, ca=p["b_c"] * z_tilde, v_bar=v_bar)


def simulate_reference(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """照合用の numpy 版（step を 1 フレームずつ呼ぶ）。simulate と同じ入出力。"""
    if xi.ndim != 3 or xi.shape[2] != len(x) - N_BRAKE:
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")
    p = coefficients(x, e, tau_k)
    current = xi @ p["w"]
    n_c, n_t = current.shape
    state = (np.zeros(n_c), np.full(n_c, p["m_rest"]), np.zeros(n_c), np.zeros(n_c), np.zeros(n_c))
    v_t, m_t, q_t, z_t, zt_t, vb_t = (np.zeros((n_t, n_c)) for _ in range(6))
    m_t[0] = p["m_rest"]
    for k in range(1, n_t):
        state, q_t[k] = step(state, current[:, k], p)
        v_t[k], m_t[k], z_t[k], zt_t[k], vb_t[k] = state
    return dict(v=v_t.T.copy(), m=m_t.T.copy(), q=q_t.T.copy(), z=z_t.T.copy(), ca=p["b_c"] * zt_t.T, v_bar=vb_t.T.copy())


# ---------------------------------------------------------------- 損失と当てはめ
def make_residual(problem: dict, region: cps.Region, free: np.ndarray, tally: dict):
    """u_free → f（coupled_update.residual_vector と同じ。‖f‖² = J_V + J_Ca + β‖w‖²）。呼ぶたびに tally の evaluations・nonfinite を数える。"""
    def residual(u_free):
        x = cps.unit_to_x(region, cu.full_unit(u_free, free, len(region.names)))
        f = cu.residual_vector(simulate(problem["xi"], x, problem["e"], problem["tau_k"]), problem, x[N_BRAKE:])
        tally["evaluations"] += 1
        tally["nonfinite"] += int(not np.isfinite(f).all())
        return f
    return residual


def fit_model(problem: dict, a_t: float, n_readout: int, seed: int, n_starts: int, settings: dict) -> dict:
    """G5 を 2 段で当てはめる（coupled_update.fit_model と同じ形。problem に scales_v も要る）。返り値：fitted、region、best、x（物理の値 (10 + r,)）。"""
    region = make_region(a_t, n_readout)
    free1, free2 = free_indices(n_readout, False), free_indices(n_readout, True)
    sobol = cps.sobol_unit(len(free1) - n_readout, seed, n_starts)
    w_unit = cu.ridge_unit(problem["xi"], problem["scales_v"], problem["beta"], region.z_low[N_BRAKE:], region.z_high[N_BRAKE:])
    starts1 = np.hstack([sobol, np.tile(w_unit, (n_starts, 1))])
    fitted = cu.fit_stages(lambda free, tally: make_residual(problem, region, free, tally), free1, free2, len(region.names), starts1, settings)
    best = cu.representative_endpoint(fitted)
    return dict(fitted=fitted, region=region, best=best, x=cps.unit_to_x(region, best["u"]))
