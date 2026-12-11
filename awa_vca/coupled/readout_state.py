"""段階 3 のモデル A（docs/coupled/ca_readout_state_plan.md 3 節）：Ca の読み出し元の状態 c を、ブレーキ・不活性化の状態 z から分ける。ファイルは読まない・書かない。

main（awa_vca/coupled/update.py）との違いは次の 2 行だけ。m・q・v・z の更新は main と同じ（z はブレーキと不活性化だけに使う）：
    c_k = a_c c_{k−1} + (1−a_c) τ_c q_k，  a_c = exp(−Δt/τ_c)       （z と同じフレームの q_k を受ける。初期値 c = 0）
    c̃_k = a_K c̃_{k−1} + (1−a_K) c_k，  Ĉa = b_C c̃                   （初期値 c̃ = 0、τ_K は main と同じ固定の値）
τ_c = τ_z のとき c = z、c̃ = z̃ になり、main と同じ予測になる（入れ子）。
係数 x (10 + r,)：DYNAMIC の 10 個（main の 9 個 + tau_c）と w (r)。τ_c ∈ [0.1, 30] s（τ_z と同じ範囲、対数の座標）。
開始点：Sobol は main と同じ次元・同じ seed で作り、τ_c の座標は各開始点の τ_z の座標と同じにする（第 1 段の開始点は main の開始点と同じ予測から始まる）。
τ_c は第 1 段・第 2 段の両方で自由。第 1 段は main と同じく γ_z = χ_zm = 0。
配列：ξ (C, T, r)、v・m・q・z・c・ca (C, T)。
"""
import numpy as np
from numba import njit
from scipy.special import expit, logit

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import update as cu
from awa_vca.voltage.passive_voltage import decay

DYNAMIC = cu.DYNAMIC + ("tau_c",)
N_DYNAMIC = len(DYNAMIC)
TAU_Z, TAU_C = DYNAMIC.index("tau_z"), DYNAMIC.index("tau_c")


# ---------------------------------------------------------------- 範囲と座標
def make_region(a_t: float, n_readout: int, chi_zm_high: float) -> cps.Region:
    """main の範囲（cu.make_region）の DYNAMIC の後ろに τ_c（τ_z と同じ範囲・対数）を挟む。座標の順は DYNAMIC → w_1 … w_r。"""
    main = cu.make_region(a_t, n_readout, chi_zm_high)
    k = cu.N_DYNAMIC

    def insert(array, value):
        return np.concatenate([array[:k], [value], array[k:]])
    return cps.Region(DYNAMIC + main.names[k:], insert(main.z_low, main.z_low[TAU_Z]), insert(main.z_high, main.z_high[TAU_Z]),
                      insert(main.is_log, True), insert(main.low, main.low[TAU_Z]), insert(main.high, main.high[TAU_Z]))


def free_indices(n_readout: int, feedback: bool) -> np.ndarray:
    """第 1 段（feedback なし）は γ_z・χ_zm を除く 8 + r 個、第 2 段は 10 + r 個。τ_c はどちらの段でも自由。"""
    dynamic = [j for j, name in enumerate(DYNAMIC) if feedback or name not in cu.FEEDBACK]
    return np.array(dynamic + list(range(N_DYNAMIC, N_DYNAMIC + n_readout)))


def first_starts(sobol: np.ndarray, w_unit: np.ndarray) -> np.ndarray:
    """main の Sobol (n_starts, 7)（第 1 段の main の動的な自由係数：τ_v, τ_m, s, m_rest, κ_q, τ_z, b_C）→ 第 1 段の開始座標 (n_starts, 8 + r)。
    τ_c の列は τ_z の列と同じ（範囲が同じなので τ_c = τ_z）、w は全開始点で同じ。"""
    main_free = [name for name in cu.DYNAMIC if name not in cu.FEEDBACK]
    if sobol.shape[1] != len(main_free):
        raise ValueError(f"Sobol の次元 {sobol.shape[1]} が main の第 1 段の動的な係数の数 {len(main_free)} と違う")
    tau_z_column = sobol[:, [main_free.index("tau_z")]]
    return np.hstack([sobol, tau_z_column, np.tile(w_unit, (len(sobol), 1))])


# ---------------------------------------------------------------- 順伝播
def coefficients(x: np.ndarray, e: float, tau_k: float) -> dict:
    """x (10 + r,) → 更新に使う値。main の値（cu.coefficients）に a_c・tau_c を足す。"""
    main_x = np.concatenate([x[:cu.N_DYNAMIC], x[N_DYNAMIC:]])
    tau_c = x[TAU_C]
    return dict(cu.coefficients(main_x, e, tau_k), a_c=decay(tau_c), tau_c=tau_c)


def step(state: tuple, current: np.ndarray, p: dict) -> tuple:
    """1 フレーム。state = (v, m, z, c, c̃)（各 (C,)、k−1 の値）、current = I_k (C,)。返り値：(新しい state, q_k (C,))。"""
    v, m, z, c, c_tilde = state
    h = 1.0 / (1.0 + p["c_zm"] * np.maximum(z, 0.0))
    m_new = p["a_m"] * m + (1.0 - p["a_m"]) * expit((v - p["theta"]) / p["s"]) * h
    q = (p["e"] - v) * (m_new - p["m_rest"])
    v_new = p["a_v"] * v + (1.0 - p["a_v"]) * (current + p["k_q"] * q - p["g_z"] * z)
    z_new = p["a_z"] * z + (1.0 - p["a_z"]) * p["tau_z"] * q
    c_new = p["a_c"] * c + (1.0 - p["a_c"]) * p["tau_c"] * q
    c_tilde_new = p["a_k"] * c_tilde + (1.0 - p["a_k"]) * c_new
    return (v_new, m_new, z_new, c_new, c_tilde_new), q


@njit(cache=True)
def run_frames(current, a_v, a_m, a_z, a_c, a_k, s, m_rest, theta, e, k_q, g_z, c_zm, tau_z, tau_c):
    """step と同じ更新を numba で回す。current = I (C, T) → v・m・q・z・c・c̃ (C, T)。フレーム 0 は初期値。"""
    n_c, n_t = current.shape
    v_t, m_t, q_t = np.zeros((n_c, n_t)), np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    z_t, c_t, ct_t = np.zeros((n_c, n_t)), np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    for i in range(n_c):
        v, m, z, c, c_tilde = 0.0, m_rest, 0.0, 0.0, 0.0
        m_t[i, 0] = m_rest
        for k in range(1, n_t):
            h = 1.0 / (1.0 + c_zm * max(z, 0.0))
            m_new = a_m * m + (1.0 - a_m) * h / (1.0 + np.exp(-(v - theta) / s))
            q = (e - v) * (m_new - m_rest)
            v_new = a_v * v + (1.0 - a_v) * (current[i, k] + k_q * q - g_z * z)
            z_new = a_z * z + (1.0 - a_z) * tau_z * q
            c = a_c * c + (1.0 - a_c) * tau_c * q
            c_tilde = a_k * c_tilde + (1.0 - a_k) * c
            v, m, z = v_new, m_new, z_new
            v_t[i, k], m_t[i, k], q_t[i, k], z_t[i, k], c_t[i, k], ct_t[i, k] = v, m, q, z, c, c_tilde
    return v_t, m_t, q_t, z_t, c_t, ct_t


def check_shapes(xi: np.ndarray, x: np.ndarray) -> None:
    if xi.ndim != 3 or xi.shape[2] != len(x) - N_DYNAMIC:
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")


def simulate(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """ξ (C, T, r)、x (10 + r,)、E、τ_K [s] → dict(v, m, q, z, c, ca)（(C, T)）。発散すれば非有限値が入る（置き換えない）。"""
    check_shapes(xi, x)
    p = coefficients(x, e, tau_k)
    current = np.ascontiguousarray(xi @ p["w"], dtype=np.float64)
    v, m, q, z, c, c_tilde = run_frames(current, p["a_v"], p["a_m"], p["a_z"], p["a_c"], p["a_k"], p["s"], p["m_rest"], p["theta"], p["e"],
                                        p["k_q"], p["g_z"], p["c_zm"], p["tau_z"], p["tau_c"])
    return dict(v=v, m=m, q=q, z=z, c=c, ca=p["b_c"] * c_tilde)


def simulate_reference(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """照合用の numpy 版（step を 1 フレームずつ呼ぶ）。simulate と同じ入出力。"""
    check_shapes(xi, x)
    p = coefficients(x, e, tau_k)
    current = xi @ p["w"]
    n_c, n_t = current.shape
    state = (np.zeros(n_c), np.full(n_c, p["m_rest"]), np.zeros(n_c), np.zeros(n_c), np.zeros(n_c))
    traces = {name: np.zeros((n_t, n_c)) for name in ("v", "m", "q", "z", "c", "c_tilde")}
    traces["m"][0] = p["m_rest"]
    for k in range(1, n_t):
        state, traces["q"][k] = step(state, current[:, k], p)
        traces["v"][k], traces["m"][k], traces["z"][k], traces["c"][k], traces["c_tilde"][k] = state
    out = {name: trace.T.copy() for name, trace in traces.items()}
    return dict(v=out["v"], m=out["m"], q=out["q"], z=out["z"], c=out["c"], ca=p["b_c"] * out["c_tilde"])


# ---------------------------------------------------------------- 損失と当てはめ
def make_residual(problem: dict, region: cps.Region, free: np.ndarray, tally: dict):
    """u_free → f = [f_V ⊕ f_Ca ⊕ √β w]（cu.residual_vector と同じ形）。tally の evaluations・nonfinite を数える。"""
    def residual(u_free):
        x = cps.unit_to_x(region, cu.full_unit(u_free, free, len(region.names)))
        f = cu.residual_vector(simulate(problem["xi"], x, problem["e"], problem["tau_k"]), problem, x[N_DYNAMIC:])
        tally["evaluations"] += 1
        tally["nonfinite"] += int(not np.isfinite(f).all())
        return f
    return residual


def fit_model(problem: dict, a_t: float, n_readout: int, seed: int, n_starts: int, settings: dict, chi_zm_high: float) -> dict:
    """2 段で当てはめる（予算・代表解の選び方は main と同じ。cu.fit_stages・cu.representative_endpoint）。
    返り値：fitted、region、best、x（代表解の物理の値 (10 + r,)）。"""
    region = make_region(a_t, n_readout, chi_zm_high)
    main_region = cu.make_region(a_t, n_readout, chi_zm_high)
    sobol = cps.sobol_unit(len(cu.free_indices(n_readout, False)) - n_readout, seed, n_starts)
    w_unit = cu.ridge_start(problem["xi"], problem["scales_v"], problem["beta"], main_region)
    starts1 = first_starts(sobol, w_unit)
    free1, free2 = free_indices(n_readout, False), free_indices(n_readout, True)
    fitted = cu.fit_stages(lambda free, tally: make_residual(problem, region, free, tally), free1, free2, len(region.names), starts1, settings)
    best = cu.representative_endpoint(fitted)
    return dict(fitted=fitted, region=region, best=best, x=cps.unit_to_x(region, best["u"]))
