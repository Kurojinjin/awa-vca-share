"""結合モデル（確定案 A.3、docs/coupled/coupled_update_spec.md）の純粋関数。ファイルは読まない・書かない。

記号：C = 濃度の数（学習では 4）、T = 600、r = 主成分の数、W = フレーム 200〜599、Δt = 0.05 s、a_τ = exp(−Δt/τ)、σ = ロジスティック関数。
配列：ξ (C, T, r) = 刺激だけの RMS でそろえた主成分（無次元）、v・m・q・z・ca (C, T)。v・q・ca は %ΔF/F0、z は %ΔF/F0·s。
1 フレーム（k−1 → k。初期値 k = 0：v = 0、m = m_rest、q = 0、z = 0、z̃ = 0）。ブレーキの 2 本は、どちらも z_{k−1} を使う：
    I_k = ξ_k·w
    m_k = a_m m_{k−1} + (1−a_m) σ((v_{k−1} − θ)/s) h(z_{k−1})，  h(z) = 1/(1 + c_zm max(z, 0))，  θ = s ln((1−m_rest)/m_rest)
    q_k = (E − v_{k−1})(m_k − m_rest)                                   （g_q = 1）
    v_k = a_v v_{k−1} + (1−a_v)(I_k + k_q q_k − g_z z_{k−1})
    z_k = a_z z_{k−1} + (1−a_z) τ_z q_k
    z̃_k = a_K z̃_{k−1} + (1−a_K) z_k，  V̂ = v，  Ĉa = b_C z̃
E は固定（引数）、τ_K も固定（引数）。学習する係数 x (9 + r,)：DYNAMIC の 9 個と w (r)。k_q・g_z・c_zm は旧版と同じ積の座標で置く：
    κ_q = k_q E ∈ [1e-3, 10]（log），γ_z = g_z E τ_z ∈ [0, 10]，χ_zm = c_zm E τ_z ∈ [0, chi_zm_high]（第 0 段で 10 の上限に 4/4 が張り付いたので、2026-12-02 に引数にした）
座標：u ∈ [0, 1]^(9+r)（cps.Region）。m_rest ∈ [1e-3, 0.5]（log）、w ∈ [−10 A_T, 10 A_T]（線形）。
損失：f = [f_V ⊕ f_Ca ⊕ √β w]、‖f‖² = J_V + J_Ca + β‖w‖²（λ = 1）。J は cps.residual_vector と同じ形（窓 W、1/d_c²、濃度で平均）。
    Ca の予測は b_C z̃ で、目標は褪色を除いた Ca′ − ρ(t − t̄_pre)。観測の式 ŷ = b_C z̃ + ρ(t − t̄_pre) と Ca′ を比べて、両辺から ρ(t − t̄_pre) を除いたのと同じ。
w の初期値：Sobol では振らない。各開始点で同じ、ξ から学習側の V の濃度平均へのリッジ解（β はこの損失の β、重みは ro.ridge_weights と同じ）。
    動的な係数だけを Sobol で振る。w は V の読み出しとして一意に近く、振ると開始点の違いが w の違いに埋もれるため（この選択は計画書にない解釈）。
当てはめ：第 1 段は γ_z = χ_zm = 0 に固定、第 2 段は第 1 段の各開始点の最後の終点から全係数。
係数の固定（fixed {係数名: 物理の値}、2026-12-03 に追加）：unit_to_x のあとで値を上書きし、その係数を自由な座標から外す。
    一方向（H1）：fixed = {kappa_q: 0, gamma_z: 0}（χ_zm は第 2 段で学習）、k_q = 0（H2）：fixed = {kappa_q: 0}。fixed を渡さなければ従来どおり。
"""
import time

import numpy as np
from numba import njit
from scipy.special import expit, logit

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.record_cv import objective as ro
from awa_vca.voltage.passive_voltage import decay

DYNAMIC = ("tau_v", "tau_m", "s", "m_rest", "kappa_q", "tau_z", "gamma_z", "chi_zm", "b_c")
N_DYNAMIC = len(DYNAMIC)
FEEDBACK = ("gamma_z", "chi_zm")
IS_LOG = np.array([True, True, True, True, True, True, False, False, True])
STATUS_NONFINITE_START = -2                                          # 開始点で残差が有限でなかったので、当てはめを始めなかった
STATUS_NONFINITE_DURING = -3                                         # 当てはめの途中で残差かヤコビアンが有限でなくなり、least_squares が止まった


# ---------------------------------------------------------------- 範囲と座標
def make_region(a_t: float, n_readout: int, chi_zm_high: float) -> cps.Region:
    """a_t = 学習側の V の濃度平均の窓での最大振幅 A_T（%ΔF/F0）、n_readout = r、chi_zm_high = χ_zm の上限（旧版は 10）。座標の順は DYNAMIC → w_1 … w_r。"""
    low = np.concatenate([[0.01, 0.05, 0.05 * a_t, 1e-3, 1e-3, 0.1, 0.0, 0.0, 1e-3], np.full(n_readout, -10.0 * a_t)])
    high = np.concatenate([[10.0, 10.0, 2.0 * a_t, 0.5, 10.0, 30.0, 10.0, chi_zm_high, 1e3], np.full(n_readout, 10.0 * a_t)])
    is_log = np.concatenate([IS_LOG, np.zeros(n_readout, bool)])
    if (low >= high).any() or (low[is_log] <= 0).any():
        raise ValueError(f"範囲が不正: A_T = {a_t}")
    z_low, z_high = low.copy(), high.copy()
    z_low[is_log], z_high[is_log] = np.log(low[is_log]), np.log(high[is_log])
    names = DYNAMIC + tuple(f"w{i + 1}" for i in range(n_readout))
    return cps.Region(names, z_low, z_high, is_log, low, high)


def free_indices(n_readout: int, feedback: bool, fixed: dict = None) -> np.ndarray:
    """当てはめる係数の添字。第 1 段（feedback なし）は γ_z・χ_zm を除く 7 + r 個、第 2 段は 9 + r 個。
    fixed {係数名: 物理の値}（DYNAMIC の名前）の係数は、どちらの段でも自由な座標から外す。"""
    fixed = fixed or {}
    dynamic = [j for j, name in enumerate(DYNAMIC) if (feedback or name not in FEEDBACK) and name not in fixed]
    return np.array(dynamic + list(range(N_DYNAMIC, N_DYNAMIC + n_readout)))


def physical(region: cps.Region, u: np.ndarray, fixed: dict = None) -> np.ndarray:
    """座標 u (9 + r,) → 物理の値 x。fixed {係数名: 物理の値} の係数は、座標の値によらず上書きする（κ_q は対数の座標なので、座標では 0 にできない）。
    DYNAMIC にない名前は止める。"""
    x = cps.unit_to_x(region, u)
    for name, value in (fixed or {}).items():
        x[DYNAMIC.index(name)] = value
    return x


def full_unit(u_free: np.ndarray, free: np.ndarray, n: int) -> np.ndarray:
    """自由な係数の座標 → 全 n 座標。固定した係数は座標 0（γ_z = χ_zm = 0）。"""
    u = np.zeros(n)
    u[free] = u_free
    return u


def ridge_unit(xi: np.ndarray, scales_v: dict, beta: float, w_low: np.ndarray, w_high: np.ndarray) -> np.ndarray:
    """w の初期座標 (r,)：ξ (C, T, r) から V の濃度平均へのリッジ解の、範囲 [w_low, w_high]（線形）での座標。範囲の外なら止める（置き換えない）。"""
    w = ro.ridge_weights(xi, scales_v, [beta])[0]
    unit = (w - w_low) / (w_high - w_low)
    if (unit < 0).any() or (unit > 1).any():
        raise ValueError(f"リッジの w が範囲の外: 座標 {unit.min():.3g}〜{unit.max():.3g}")
    return unit


def ridge_start(xi: np.ndarray, scales_v: dict, beta: float, region: cps.Region) -> np.ndarray:
    """主のモデルの w の初期座標 (r,)（region の DYNAMIC の後ろが w）。"""
    return ridge_unit(xi, scales_v, beta, region.z_low[N_DYNAMIC:], region.z_high[N_DYNAMIC:])


# ---------------------------------------------------------------- 順伝播
def coefficients(x: np.ndarray, e: float, tau_k: float) -> dict:
    """x (9 + r,)（物理の値、DYNAMIC の順 → w）、E、τ_K → 更新に使う値。k_q = κ_q/E、g_z = γ_z/(E τ_z)、c_zm = χ_zm/(E τ_z)。"""
    tau_v, tau_m, s, m_rest, kappa, tau_z, gamma, chi, b_c = x[:N_DYNAMIC]
    return dict(a_v=decay(tau_v), a_m=decay(tau_m), a_z=decay(tau_z), a_k=decay(tau_k), s=s, m_rest=m_rest, theta=-s * logit(m_rest), e=e,
                k_q=kappa / e, g_z=gamma / (e * tau_z), c_zm=chi / (e * tau_z), tau_z=tau_z, b_c=b_c, w=x[N_DYNAMIC:])


def step(state: tuple, current: np.ndarray, p: dict) -> tuple:
    """1 フレーム。state = (v, m, z, z̃)（各 (C,)、k−1 の値）、current = I_k (C,)。返り値：(新しい state, q_k (C,))。"""
    v, m, z, z_tilde = state
    h = 1.0 / (1.0 + p["c_zm"] * np.maximum(z, 0.0))
    m_new = p["a_m"] * m + (1.0 - p["a_m"]) * expit((v - p["theta"]) / p["s"]) * h
    q = (p["e"] - v) * (m_new - p["m_rest"])
    v_new = p["a_v"] * v + (1.0 - p["a_v"]) * (current + p["k_q"] * q - p["g_z"] * z)
    z_new = p["a_z"] * z + (1.0 - p["a_z"]) * p["tau_z"] * q
    z_tilde_new = p["a_k"] * z_tilde + (1.0 - p["a_k"]) * z_new
    return (v_new, m_new, z_new, z_tilde_new), q


@njit(cache=True)
def run_frames(current, a_v, a_m, a_z, a_k, s, m_rest, theta, e, k_q, g_z, c_zm, tau_z):
    """step と同じ更新を、numba でコンパイルしたループで回す。current = I (C, T) → v・m・q・z・z̃ (C, T)。フレーム 0 は初期値。"""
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
            z_new = a_z * z + (1.0 - a_z) * tau_z * q
            z_tilde = a_k * z_tilde + (1.0 - a_k) * z_new
            v, m, z = v_new, m_new, z_new
            v_t[c, k], m_t[c, k], q_t[c, k], z_t[c, k], zt_t[c, k] = v, m, q, z, z_tilde
    return v_t, m_t, q_t, z_t, zt_t


def simulate(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """ξ (C, T, r)、x (9 + r,)（物理の値）、E、τ_K [s] → dict(v, m, q, z, ca)（それぞれ (C, T)）。フレーム 0 は初期値、1〜T−1 を更新する。
    計算は run_frames（numba）。simulate_reference（numpy）と 1e-12 以内で一致することをテストで確かめる。
    発散すれば非有限値が入る（置き換えない）。"""
    if xi.ndim != 3 or xi.shape[2] != len(x) - N_DYNAMIC:
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")
    p = coefficients(x, e, tau_k)
    current = np.ascontiguousarray(xi @ p["w"], dtype=np.float64)
    v, m, q, z, z_tilde = run_frames(current, p["a_v"], p["a_m"], p["a_z"], p["a_k"], p["s"], p["m_rest"], p["theta"], p["e"],
                                     p["k_q"], p["g_z"], p["c_zm"], p["tau_z"])
    return dict(v=v, m=m, q=q, z=z, ca=p["b_c"] * z_tilde)


def simulate_reference(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> dict:
    """照合用の numpy 版（step を 1 フレームずつ呼ぶ）。simulate と同じ入出力。
    発散すれば非有限値が入る（置き換えない。警告は numpy が出す）。"""
    if xi.ndim != 3 or xi.shape[2] != len(x) - N_DYNAMIC:
        raise ValueError(f"ξ の形 {xi.shape} と係数の数 {len(x)} が合わない")
    p = coefficients(x, e, tau_k)
    current = xi @ p["w"]
    n_c, n_t = current.shape
    state = (np.zeros(n_c), np.full(n_c, p["m_rest"]), np.zeros(n_c), np.zeros(n_c))
    v_t, m_t, q_t, z_t, zt_t = (np.zeros((n_t, n_c)) for _ in range(5))
    m_t[0] = p["m_rest"]
    for k in range(1, n_t):
        state, q_t[k] = step(state, current[:, k], p)
        v_t[k], m_t[k], z_t[k], zt_t[k] = state
    return dict(v=v_t.T.copy(), m=m_t.T.copy(), q=q_t.T.copy(), z=z_t.T.copy(), ca=p["b_c"] * zt_t.T)


# ---------------------------------------------------------------- 損失
def residual_vector(prediction: dict, problem: dict, w: np.ndarray) -> np.ndarray:
    """f = [f_V ⊕ f_Ca ⊕ √β w]。‖f‖² = J_V + J_Ca + β‖w‖²。problem：mean_v・d_v・mean_ca・d_ca（目標と分母、(C, T)・(C,)）・beta。"""
    f_v = cps.residual_vector(prediction["v"], problem["mean_v"], problem["d_v"])
    f_ca = cps.residual_vector(prediction["ca"], problem["mean_ca"], problem["d_ca"])
    return np.concatenate([f_v, f_ca, np.sqrt(problem["beta"]) * w])


def make_residual(problem: dict, region: cps.Region, free: np.ndarray, tally: dict, fixed: dict = None):
    """u_free → f。呼ぶたびに tally の evaluations と、f が非有限だった回数 nonfinite を数える（値は変えない）。problem に xi・e・tau_k も要る。
    fixed {係数名: 物理の値} は physical で上書きする。"""
    def residual(u_free):
        x = physical(region, full_unit(u_free, free, len(region.names)), fixed)
        f = residual_vector(simulate(problem["xi"], x, problem["e"], problem["tau_k"]), problem, x[N_DYNAMIC:])
        tally["evaluations"] += 1
        tally["nonfinite"] += int(not np.isfinite(f).all())
        return f
    return residual


# ---------------------------------------------------------------- 当てはめ
def nonfinite_endpoint(u_free: np.ndarray, status: int = STATUS_NONFINITE_START) -> dict:
    """残差が有限でなかったときの終点の記録（有効でない終点として残す）。開始点なら当てはめを始めない（STATUS_NONFINITE_START）。"""
    nan = float("nan")
    return dict(u_free=u_free, status=status, nfev=0, seconds=0.0, optimality=nan, cost=nan, loss=nan, q_opt=nan, valid=False, met=False,
                solver_warnings=0, stage="first")


def fit_series_or_nonfinite(residual, u0: np.ndarray, settings: dict) -> list:
    """cps.fit_series。途中で残差かヤコビアンが有限でなくなり least_squares が止まったら、開始点 u0 の有効でない終点 1 つ（STATUS_NONFINITE_DURING）を返す。
    その開始点の系列（継続を含む）は全部捨てる。ほかの ValueError はそのまま上げる（2026-12-04 利用者が承認した扱い）。"""
    try:
        return cps.fit_series(residual, u0, settings)
    except ValueError as error:
        if "infs or NaNs" not in str(error):
            raise
        return [nonfinite_endpoint(u0, STATUS_NONFINITE_DURING)]


def fit_stage(residual, starts: np.ndarray, free: np.ndarray, n: int, settings: dict, fit_stage_number: int) -> list:
    """starts (n_starts, len(free)) の各開始点から cps.fit_series で当てはめる。終点の記録のリスト（start、fit_stage、u（全 n 座標）を足す）。"""
    endpoints = []
    for k, u0 in enumerate(starts):
        series = fit_series_or_nonfinite(residual, u0, settings) if np.isfinite(residual(u0)).all() else [nonfinite_endpoint(u0)]
        endpoints += [dict(end, start=k, fit_stage=fit_stage_number, u=full_unit(end["u_free"], free, n)) for end in series]
    return endpoints


def last_endpoints(endpoints: list) -> list:
    """開始点ごとの最後の終点（継続があれば継続）、開始点の順。"""
    last = {e["start"]: e for e in endpoints}
    return [last[k] for k in sorted(last)]


def fit_stages(residual_for, free1: np.ndarray, free2: np.ndarray, n: int, starts1: np.ndarray, settings: dict) -> dict:
    """2 段の当てはめ。residual_for(free, tally) → 残差の関数。starts1 (n_starts, len(free1))：第 1 段の開始座標。
    第 2 段は第 1 段の各開始点の最後の終点から（新しく自由になる座標は 0 から）。

    返り値：first・second（終点の記録のリスト）、tally_first・tally_second（evaluations・nonfinite）、wall_first・wall_second（秒）、free_first・free_second。
    """
    tally1, tally2 = dict(evaluations=0, nonfinite=0), dict(evaluations=0, nonfinite=0)
    started = time.perf_counter()
    first = fit_stage(residual_for(free1, tally1), starts1, free1, n, settings, 1)
    middle = time.perf_counter()
    starts2 = np.array([e["u"][free2] for e in last_endpoints(first)])
    second = fit_stage(residual_for(free2, tally2), starts2, free2, n, settings, 2)
    return dict(first=first, second=second, tally_first=tally1, tally_second=tally2, wall_first=middle - started, wall_second=time.perf_counter() - middle,
                free_first=free1, free_second=free2)


def fit_two_stage(problem: dict, region: cps.Region, sobol: np.ndarray, w_unit: np.ndarray, settings: dict, fixed: dict = None) -> dict:
    """sobol (n_starts, 動的な自由係数の数)：第 1 段の動的な係数（γ_z・χ_zm と fixed を除く）の開始座標、w_unit (r,)：w の開始座標（全開始点で同じ）。
    fixed {係数名: 物理の値}：固定する係数（一方向は κ_q・γ_z、k_q = 0 は κ_q）。返り値は fit_stages と同じ。
    """
    n, n_readout = len(region.names), len(w_unit)
    free1, free2 = free_indices(n_readout, False, fixed), free_indices(n_readout, True, fixed)
    if sobol.shape[1] != len(free1) - n_readout:
        raise ValueError(f"Sobol の次元 {sobol.shape[1]} が第 1 段の動的な係数の数 {len(free1) - n_readout} と違う")
    starts1 = np.hstack([sobol, np.tile(w_unit, (len(sobol), 1))])
    return fit_stages(lambda free, tally: make_residual(problem, region, free, tally, fixed), free1, free2, n, starts1, settings)


def representative_endpoint(fitted: dict) -> dict:
    """第 2 段の開始点ごとの最後の終点から代表解（cps.representative：一次最適性を満たすもののうち損失最小。無ければ有効なもののうち損失最小）。
    返り値の終点の記録に met（満たしたか）と、n_met・n_valid（開始点の数のうち）を足す。有効な終点が無ければ止まる。"""
    ends = last_endpoints(fitted["second"])
    best = ends[cps.representative(ends)]
    return dict(best, n_met=sum(e["met"] for e in ends), n_valid=sum(e["valid"] for e in ends), n_starts=len(ends))


def fit_model(problem: dict, a_t: float, n_readout: int, seed: int, n_starts: int, settings: dict, chi_zm_high: float, fixed: dict = None) -> dict:
    """主のモデル（fixed があれば一方向・k_q = 0）を 2 段で当てはめる。problem に scales_v（w の初期値のリッジ用）も要る。
    Sobol の開始点は seed、n_starts 個。返り値：fitted（fit_stages の返り値）、region、best（代表解の終点）、x（その物理の値 (9 + r,)、fixed を上書きしたもの）。"""
    region = make_region(a_t, n_readout, chi_zm_high)
    free1 = free_indices(n_readout, False, fixed)
    sobol = cps.sobol_unit(len(free1) - n_readout, seed, n_starts)
    w_unit = ridge_start(problem["xi"], problem["scales_v"], problem["beta"], region)
    fitted = fit_two_stage(problem, region, sobol, w_unit, settings, fixed)
    best = representative_endpoint(fitted)
    return dict(fitted=fitted, region=region, best=best, x=physical(region, best["u"], fixed))


def at_bound(u: np.ndarray, free: np.ndarray, names: tuple, tolerance: float) -> list:
    """自由な係数のうち、座標が範囲の幅の相対 tolerance 以内にあるもの ["名前:low" か "名前:high"]。"""
    flags = []
    for j in free:
        if u[j] <= tolerance:
            flags.append(f"{names[j]}:low")
        elif u[j] >= 1.0 - tolerance:
            flags.append(f"{names[j]}:high")
    return flags
