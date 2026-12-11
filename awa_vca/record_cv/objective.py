"""記録単位 CV の学習の目的関数（docs/voltage/v_record_cv_design.md 4.2・4.3 節）。

記号：W = フレーム 200〜599（|W| = 400）、C = 濃度の数（5）、y′ = 各記録の基準補正済みの波形 (records, 600) %ΔF/F0、
ȳ_c = 濃度 c の学習記録の平均 (600,)、n_c = その記録数。
    a_c = RMS_W(ȳ_c)，  a_floor = median_c RMS_{0..199}(ȳ_c)，  d_c = max(a_c, a_floor)
    ω_c = 1/(C |W| d_c²)，  ω̃_c = d_c⁻² / Σ d⁻²，  H = 1/Σ ω̃²
    f = [√ω_c (v̂_c(t) − ȳ_c(t))]_{c, t∈W} ⊕ √β w，  ‖f‖² + K_T = L_T（記録単位の損失）
    K_T = (1/C) Σ_c σ²_c / d_c²，  σ²_c = mean_{i∈c} mean_W (y′_i − ȳ_c)²
    L_T = (1/C) Σ_c d_c⁻² (1/n_c) Σ_i mean_W (v̂_c − y′_i)² + β‖w‖²
配列：状態 x_by_c (C, 600, n)、予測 v̂ (C, 600)、ヤコビ行列 dv (C, 600, p)。
"""
import numpy as np

from awa_vca.base import ridge_readout
from awa_vca.voltage import metrics as vm
from awa_vca.voltage.passive_voltage import filtered_states

N_WINDOW = 400


def equivalent(a: float, b: float, eps_abs: float, eps_rel: float) -> bool:
    """同値の判定：|a − b| ≤ max(ε_abs, ε_rel·max(|a|, |b|))。"""
    return abs(a - b) <= max(eps_abs, eps_rel * max(abs(a), abs(b)))


def first_equivalent_to_min(values: np.ndarray, eps_abs: float, eps_rel: float) -> int:
    """最小値と同値な最初の添字（値は昇順の優先度の順に並べておく）。"""
    smallest = float(np.min(values))
    return next(i for i, value in enumerate(values) if equivalent(value, smallest, eps_abs, eps_rel))


def window_rms(y: np.ndarray) -> np.ndarray:
    """(..., 600) → (...,)：フレーム 200〜599 の RMS。"""
    return np.sqrt(np.mean(y[..., vm.WINDOW] ** 2, axis=-1))


def pre_rms(y: np.ndarray) -> np.ndarray:
    """(..., 600) → (...,)：フレーム 0〜199 の RMS。"""
    return np.sqrt(np.mean(y[..., vm.PRE] ** 2, axis=-1))


# ---------------------------------------------------------------- 分母（4.2 節）
def denominators(records: np.ndarray, log10_c: np.ndarray, concentrations: list, w2_coefficient: float, w3_ratio: float) -> dict:
    """学習側の records (records, 600)・log10_c (records,) から分母を作る。

    返り値：concentrations、n (C,)、mean (C, 600)、a (C,)、a_floor、d (C,)、floor_active (C,) bool、omega (C,)、omega_tilde (C,)、
    h、warnings {W1, W2, W3}（印。W2 は算出できなければ None）、w2_ratio・w2_threshold・w3_ratio（警告の値。w2_ratio は算出できなければ None）、
    w2_note（W2 を算出できない理由。算出できれば None）。
    停止（ValueError）：n_c = 0、a・a_floor・d・ω の非有限、d ≤ 0、ω ≤ 0。警告は計算を変えない。
    各記録の刺激前 RMS の中央値が 0 のときは、W2 の比の分母が 0 なので W2 を算出不能とし、理由を w2_note に残して続ける。
    """
    n = np.array([int(np.sum(log10_c == c)) for c in concentrations])
    if (n == 0).any():
        raise ValueError(f"学習側に記録の無い濃度がある: n = {n.tolist()}")
    mean = np.array([records[log10_c == c].mean(axis=0) for c in concentrations])
    a = window_rms(mean)
    a_floor = float(np.median(pre_rms(mean)))
    d = np.maximum(a, a_floor)
    if not np.isfinite(np.concatenate([a, [a_floor], d])).all():
        raise ValueError("a・a_floor・d に非有限値がある")
    if (d <= 0).any():
        raise ValueError(f"d ≤ 0: d = {d.tolist()}")
    omega = 1.0 / (len(concentrations) * N_WINDOW * d ** 2)
    if not np.isfinite(omega).all() or (omega <= 0).any():
        raise ValueError(f"ω が非有限か 0 以下: ω = {omega.tolist()}")
    inverse = 1.0 / d ** 2
    omega_tilde = inverse / inverse.sum()
    w2_ratio, w2_flag, w2_note, w2_threshold = w2_warning(a_floor, records, n, w2_coefficient)
    w3 = float(omega.max() / omega.min())
    return dict(concentrations=list(concentrations), n=n, mean=mean, a=a, a_floor=a_floor, d=d, floor_active=a_floor > a,
                omega=omega, omega_tilde=omega_tilde, h=float(1.0 / np.sum(omega_tilde ** 2)),
                warnings=dict(W1=bool((a_floor > a).any()), W2=w2_flag, W3=bool(w3 > w3_ratio)),
                w2_ratio=w2_ratio, w2_threshold=w2_threshold, w2_note=w2_note, w3_ratio=w3)


def w2_warning(a_floor: float, records: np.ndarray, n: np.ndarray, w2_coefficient: float) -> tuple:
    """W2：a_floor ÷ median_i RMS_{0..199}(y′_i) < w2_coefficient/√(max_c n_c)。返り値 (比, 印, 理由, 閾値)。
    中央値が 0 なら比は算出不能：(None, None, 理由, 閾値)。"""
    threshold = float(w2_coefficient / np.sqrt(n.max()))
    record_pre = float(np.median(pre_rms(records)))
    if record_pre == 0.0:
        return None, None, "算出不能：各記録の刺激前 RMS の中央値が 0", threshold
    ratio = float(a_floor / record_pre)
    return ratio, bool(ratio < threshold), None, threshold


def amplitude_scale(scales: dict) -> float:
    """A_T = max_{c, t∈W} |ȳ_c(t)|（学習側だけ）。"""
    return float(np.max(np.abs(scales["mean"][:, vm.WINDOW])))


# ---------------------------------------------------------------- 残差とヤコビ行列（4.3 節）
def residual_vector(v_hat: np.ndarray, scales: dict, w: np.ndarray, beta: float) -> np.ndarray:
    """v̂ (C, 600)、w (n,) → f (C·400 + n,)。データの行は濃度ごとに窓 W の順、罰則の行は √β w。"""
    data = np.sqrt(scales["omega"])[:, None] * (v_hat[:, vm.WINDOW] - scales["mean"][:, vm.WINDOW])
    return np.concatenate([data.ravel(), np.sqrt(beta) * w])


def residual_jacobian(dv: np.ndarray, scales: dict, n: int, beta: float) -> np.ndarray:
    """dv (C, 600, p)（w の列は先頭 n）→ J (C·400 + n, p)。データの行は √ω_c ∂v_c、罰則の行は w の列に √β I。"""
    data = np.sqrt(scales["omega"])[:, None, None] * dv[:, vm.WINDOW, :]
    penalty = np.zeros((n, dv.shape[2]))
    penalty[:, :n] = np.sqrt(beta) * np.eye(n)
    return np.vstack([data.reshape(-1, dv.shape[2]), penalty])


def record_variance_term(records: np.ndarray, log10_c: np.ndarray, scales: dict) -> float:
    """K_T = (1/C) Σ_c σ²_c / d_c²。σ²_c は濃度 c の記録の、平均からの窓 W の二乗偏差の平均。"""
    terms = []
    for c, mean, d in zip(scales["concentrations"], scales["mean"], scales["d"]):
        deviation = records[log10_c == c][:, vm.WINDOW] - mean[vm.WINDOW]
        terms.append(np.mean(deviation ** 2) / d ** 2)
    return float(np.mean(terms))


def loss_direct(v_hat: np.ndarray, records: np.ndarray, log10_c: np.ndarray, scales: dict, w: np.ndarray, beta: float) -> float:
    """記録単位の式から直接計算した L_T（照合用）。記録ごとに窓 W の MSE を取り、濃度で平均してから d_c² で割る。"""
    terms = []
    for c, prediction, d in zip(scales["concentrations"], v_hat, scales["d"]):
        mse = [np.mean((prediction[vm.WINDOW] - y[vm.WINDOW]) ** 2) for y in records[log10_c == c]]
        terms.append(np.mean(mse) / d ** 2)
    return float(np.mean(terms) + beta * np.sum(w ** 2))


# ---------------------------------------------------------------- W2 のリッジと C の初期解
def ridge_design(x_by_c: np.ndarray, scales: dict) -> tuple:
    """Z = 濃度ごとの √ω_c X_c[W] を縦に積んだもの (C·400, n)、y = √ω_c ȳ_c[W] (C·400,)。"""
    z = np.vstack([np.sqrt(omega) * x[vm.WINDOW] for omega, x in zip(scales["omega"], x_by_c)])
    y = np.concatenate([np.sqrt(omega) * mean[vm.WINDOW] for omega, mean in zip(scales["omega"], scales["mean"])])
    return z, y


def ridge_weights(x_by_c: np.ndarray, scales: dict, betas: list) -> list:
    """β ごとのリッジ解 w (n,) のリスト（ridge_readout.ridge_svd）。"""
    z, y = ridge_design(x_by_c, scales)
    return ridge_readout.ridge_svd(z, y, betas)


def passive_initial(x_by_c: np.ndarray, scales: dict, tau_grid: np.ndarray, beta: float, eps_abs: float, eps_rel: float) -> dict:
    """C の初期解：τ_v の各値で x̃ を作りリッジを解き、‖f‖² 最小の τ_v^init と w_C。同値は格子の小さい τ を取る（tau_grid は昇順）。

    返り値：tau_v、w (n,)、f_squared (len(tau_grid),)、index。
    """
    if not np.all(np.diff(tau_grid) > 0):
        raise ValueError(f"τ_v の格子は昇順: {tau_grid}")
    f_squared, weights = [], []
    for tau in tau_grid:
        x_tilde = np.array([filtered_states(x, tau) for x in x_by_c])
        z, y = ridge_design(x_tilde, scales)
        w = ridge_readout.ridge_svd(z, y, [beta])[0]
        f_squared.append(float(np.sum((z @ w - y) ** 2) + beta * np.sum(w ** 2)))
        weights.append(w)
    index = first_equivalent_to_min(np.array(f_squared), eps_abs, eps_rel)
    return dict(tau_v=float(tau_grid[index]), w=weights[index], f_squared=np.array(f_squared), index=index)
