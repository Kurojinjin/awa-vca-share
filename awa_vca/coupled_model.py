"""結合モデル（V と Ca が同じ m・q を通る）の簡略な確認の純粋関数（docs/coupled_quick_check_plan.md 2・3・5・6 節）。ファイルは読まない・書かない。

記号：C = 濃度の数（5）、T = 600、W = フレーム 200〜599（400 フレーム）、I (C, T) = 駆動（凍結 V̂_A、%ΔF/F0）、Δt = 0.05 s、a_τ = exp(−Δt/τ)。
1 フレームの更新（時刻 −1：v = 0、m = m_rest、z = 0。θ = −s·logit(m_rest) で基礎状態は固定点）：
    h(z)  = 1/(1 + c_zm max(z, 0))                      （max は h の中だけ。z 自体はクリップしない）
    m_t   = a_m m_{t−1} + (1−a_m) σ((v_{t−1} − θ)/s) h(z_{t−1})
    q_t   = m_t (E − v_{t−1}) − m_rest E                  （g_q = 1 に固定）
    z_t   = a_z z_{t−1} + τ_z (1−a_z) q_t
    v_t   = a_v v_{t−1} + (1−a_v) [I_t + k_q q_t − g_z z_t]
    ŷ_V = v，ŷ_C = b_C K[z]                               （K = 1 次ローパス、τ_K、DC 利得 1）
学習損失：L = J_V + λ J_Ca，J = (1/C) Σ_c mean_W (ŷ_c − ȳ_c)²/d_c²（cps.window_loss と同じ）。残差 f は ‖f‖² = L。
座標：u ∈ [0, 1]^10。k_q・g_z・c_zm は、E・τ_z との積を無次元の係数にして箱の範囲を固定する（計画書 3 節の「／E」「／(E·τ_z)」の読み）：
    κ_q = k_q E ∈ [1e-3, 10]（log），γ_z = g_z E τ_z ∈ [0, 10]，χ_zm = c_zm E τ_z ∈ [0, 10]
帰還なしは γ_z = χ_zm = 0（座標 0）に固定する。
"""
import numpy as np
from scipy.special import expit, logit

from awa_vca import ca_prior_sensitivity as cps
from awa_vca import calcium
from awa_vca.passive_voltage import DT, decay

COEFFICIENTS = ("tau_v", "tau_m", "s", "m_rest", "E", "kappa_q", "tau_z", "gamma_z", "chi_zm", "b_c")
FEEDBACK = ("gamma_z", "chi_zm")
SECTION_COEFFICIENTS = ("b_c", "gamma_z", "kappa_q", "tau_z")        # 1 次元の断面を見る係数（計画書の追記：b_C・g_z・k_q・τ_z）
IS_LOG = np.array([True, True, True, False, True, True, True, False, False, True])
AFTER = slice(400, 600)
STATUS_NONFINITE_START = -2                                          # 開始点で残差が有限でなかったので、当てはめを始めなかった
PASS_FOLDS = 3                                                       # 4 fold 中 3 以上（計画書 6 節）


# ---------------------------------------------------------------- 範囲と座標
def make_region(a_t: float, v_max: float) -> cps.Region:
    """計画書 3 節の範囲。a_t = 学習側の V の濃度平均の最大振幅 A_T、v_max = その最大値 V_max（どちらも %ΔF/F0、窓 W）。"""
    low = np.array([0.01, 0.05, 0.05 * a_t, 0.1, 1.1 * v_max, 1e-3, 0.1, 0.0, 0.0, 1e-3])
    high = np.array([10.0, 10.0, 2.0 * a_t, 0.5, 20.0 * a_t, 10.0, 30.0, 10.0, 10.0, 1e3])
    if (low >= high).any() or (low[IS_LOG] <= 0).any():
        raise ValueError(f"範囲が不正: A_T = {a_t}, V_max = {v_max}")
    z_low, z_high = low.copy(), high.copy()
    z_low[IS_LOG], z_high[IS_LOG] = np.log(low[IS_LOG]), np.log(high[IS_LOG])
    return cps.Region(COEFFICIENTS, z_low, z_high, IS_LOG, low, high)


def free_indices(feedback: bool) -> np.ndarray:
    """当てはめる係数の添字。帰還なしは γ_z・χ_zm を除く 8 個、帰還ありは 10 個。"""
    return np.array([j for j, name in enumerate(COEFFICIENTS) if feedback or name not in FEEDBACK])


def full_unit(u_free: np.ndarray, free: np.ndarray) -> np.ndarray:
    """自由な係数の座標 → 全 10 座標。固定した係数は座標 0（γ_z = χ_zm = 0）。"""
    u = np.zeros(len(COEFFICIENTS))
    u[free] = u_free
    return u


def model_values(x: np.ndarray) -> dict:
    """物理の値 x (10,)（座標の順）→ モデルの係数。k_q = κ_q/E，g_z = γ_z/(E τ_z)，c_zm = χ_zm/(E τ_z)。"""
    tau_v, tau_m, s, m_rest, e, kappa, tau_z, gamma, chi, b_c = x
    return dict(tau_v=tau_v, tau_m=tau_m, s=s, m_rest=m_rest, E=e, k_q=kappa / e, tau_z=tau_z, g_z=gamma / (e * tau_z), c_zm=chi / (e * tau_z), b_c=b_c)


# ---------------------------------------------------------------- 順伝播
def simulate(drive: np.ndarray, x: np.ndarray, tau_k: float) -> dict:
    """drive (C, T)、x (10,)（物理の値）、τ_K [s] → dict(v, m, q, z, ca)（それぞれ (C, T)）。ca = b_C K[z]（K[z] は y_{−1} = 0 から）。
    発散すれば非有限値が入る（置き換えない。警告は numpy が出す）。"""
    p = model_values(x)
    a_v, a_m, a_z = decay(p["tau_v"]), decay(p["tau_m"]), decay(p["tau_z"])
    theta = -p["s"] * logit(p["m_rest"])
    c_v, c_m, c_z = 1.0 - a_v, 1.0 - a_m, p["tau_z"] * (1.0 - a_z)            # 各更新の入力の係数
    n_c, n_t = drive.shape
    v, m, z = np.zeros(n_c), np.full(n_c, p["m_rest"]), np.zeros(n_c)
    v_t, m_t, q_t, z_t = (np.empty((n_t, n_c)) for _ in range(4))
    for t in range(n_t):
        h = 1.0 / (1.0 + p["c_zm"] * np.maximum(z, 0.0))
        m = a_m * m + c_m * expit((v - theta) / p["s"]) * h
        q = m * (p["E"] - v) - p["m_rest"] * p["E"]
        z = a_z * z + c_z * q
        v = a_v * v + c_v * (drive[:, t] + p["k_q"] * q - p["g_z"] * z)
        v_t[t], m_t[t], q_t[t], z_t[t] = v, m, q, z
    trace = dict(v=v_t.T.copy(), m=m_t.T.copy(), q=q_t.T.copy(), z=z_t.T.copy())
    trace["ca"] = p["b_c"] * np.array([calcium.observe(row, tau_k, DT, 0.0) for row in trace["z"]])
    return trace


def clipped_fraction(z: np.ndarray, tolerance: float, window: slice) -> np.ndarray:
    """h の中の max(z, 0) が効いた（z_{t−1} < −tolerance）フレームの割合 (C,)。window は t の範囲。z (C, T)。"""
    z_before = np.concatenate([np.zeros((z.shape[0], 1)), z[:, :-1]], axis=1)
    return (z_before[:, window] < -tolerance).mean(axis=1)


# ---------------------------------------------------------------- 損失
def residual_vector(prediction: dict, problem: dict) -> np.ndarray:
    """f = [f_V ⊕ √λ f_Ca]（cps.residual_vector の連結）。‖f‖² = J_V + λ J_Ca。problem：mean_v・d_v・mean_ca・d_ca・lam。"""
    f_v = cps.residual_vector(prediction["v"], problem["mean_v"], problem["d_v"])
    f_ca = cps.residual_vector(prediction["ca"], problem["mean_ca"], problem["d_ca"])
    return np.concatenate([f_v, np.sqrt(problem["lam"]) * f_ca])


def make_residual(problem: dict, region: cps.Region, free: np.ndarray, tally: dict):
    """u_free → f。呼ぶたびに tally の evaluations と、f が非有限だった回数 nonfinite を数える（値は変えない）。problem に drive (C, T)・tau_k も要る。"""
    def residual(u_free):
        x = cps.unit_to_x(region, full_unit(u_free, free))
        f = residual_vector(simulate(problem["drive"], x, problem["tau_k"]), problem)
        tally["evaluations"] += 1
        tally["nonfinite"] += int(not np.isfinite(f).all())
        return f
    return residual


# ---------------------------------------------------------------- 当てはめ
def nonfinite_endpoint(u_free: np.ndarray) -> dict:
    """開始点で残差が有限でなかったときの終点の記録（当てはめは始めない。有効でない終点として残す）。"""
    nan = float("nan")
    return dict(u_free=u_free, status=STATUS_NONFINITE_START, nfev=0, seconds=0.0, optimality=nan, cost=nan, loss=nan, q_opt=nan, valid=False, met=False,
                solver_warnings=0, stage="first")


def fit_starts(residual, starts: np.ndarray, free: np.ndarray, settings: dict) -> list:
    """starts (n_starts, len(free)) の各開始点から cps.fit_series で当てはめる。終点の記録のリスト（start、u（全 10 座標）を足す）。"""
    endpoints = []
    for k, u0 in enumerate(starts):
        series = cps.fit_series(residual, u0, settings) if np.isfinite(residual(u0)).all() else [nonfinite_endpoint(u0)]
        endpoints += [dict(end, start=k, u=full_unit(end["u_free"], free)) for end in series]
    return endpoints


def at_bound(u: np.ndarray, free: np.ndarray, tolerance: float) -> list:
    """自由な係数のうち、座標が範囲の幅の相対 tolerance 以内にあるもの ["名前:low" か "名前:high"]。"""
    flags = []
    for j in free:
        if u[j] <= tolerance:
            flags.append(f"{COEFFICIENTS[j]}:low")
        elif u[j] >= 1.0 - tolerance:
            flags.append(f"{COEFFICIENTS[j]}:high")
    return flags


# ---------------------------------------------------------------- 識別の診断（代表解のまわり）
def cross_sections(residual, u_free: np.ndarray, names: list, step: float) -> list:
    """u_free の各係数（names (len(u_free),)）を ±step（[0, 1] 座標、箱で切る）動かしたときの ‖f‖² の変化。SECTION_COEFFICIENTS の係数だけ。
    行：coefficient、direction（±1）、du（実際に動いた量）、loss0（‖f‖²）、delta_loss。"""
    f0 = residual(u_free)
    loss0 = float(f0 @ f0)
    rows = []
    for j, name in enumerate(names):
        if name not in SECTION_COEFFICIENTS:
            continue
        for direction in (-1, 1):
            u = u_free.copy()
            u[j] = np.clip(u[j] + direction * step, 0.0, 1.0)
            f = residual(u)
            rows.append(dict(coefficient=name, direction=direction, du=float(u[j] - u_free[j]), loss0=loss0, delta_loss=float(f @ f) - loss0))
    return rows


def jacobian(residual, u_free: np.ndarray, step: float) -> np.ndarray:
    """f の u_free に関するヤコビ行列 (len(f), len(u_free))。中心差分（刻み step、箱の端では片側）。"""
    columns = []
    for j in range(len(u_free)):
        low, high = u_free.copy(), u_free.copy()
        low[j], high[j] = max(u_free[j] - step, 0.0), min(u_free[j] + step, 1.0)
        columns.append((residual(high) - residual(low)) / (high[j] - low[j]))
    return np.stack(columns, axis=1)


def curvature_eigen(j: np.ndarray) -> tuple:
    """JᵀJ の固有値（降順）(p,) と、対応する固有ベクトル（列）(p, p)。"""
    values, vectors = np.linalg.eigh(j.T @ j)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


# ---------------------------------------------------------------- 記述（計画書 6 節）
def after_minimum(v: np.ndarray) -> np.ndarray:
    """表現型 1：フレーム 400〜599 での V の最小値 (C,)。v (C, T)。"""
    return v[:, AFTER].min(axis=1)


def peak_ratio(v: np.ndarray, concentrations: list) -> float:
    """表現型 2：10⁻⁵ の山の高さ ÷ 10⁻⁷ の山の高さ。山の高さ = 窓 W での V の最大値。v (C, T)。"""
    height = v[:, cps.WINDOW].max(axis=1)
    return float(height[concentrations.index(-5)] / height[concentrations.index(-7)])


def shifted_mean(mean: np.ndarray) -> np.ndarray:
    """帰無（濃度の並びを入れ替えた Ca）：濃度 c の予測に、学習平均の 1 つ隣（循環）の濃度の波形を使う（10⁻⁹←10⁻⁸ … 10⁻⁵←10⁻⁹）。mean (C, T)。"""
    return np.roll(mean, -1, axis=0)


def count_not_above(j_model: np.ndarray, j_reference: np.ndarray) -> int:
    """fold の数：J_モデル ≤ J_対照（fold ごとの J (folds,)）。"""
    return int(np.sum(np.asarray(j_model) <= np.asarray(j_reference)))
