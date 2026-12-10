"""段階 0.5（事前感度解析）の純粋関数（docs/ca_record_cv_plan.md 6 節、6.2.1 節）。ファイルは読まない・書かない。

記号：W = フレーム 200〜599（N_W = 400）、C = 濃度の数（5）、V̂ (C, 600) %ΔF/F0、予測 F̂ (C, 600)、d (C,) = d_c^T、u ∈ [0, 1]^p は座標、
    z は候補ごとの変換した尺度（log の係数は log、θ_g・log A はそのまま）、x は物理の値。座標と値の関係：
        z = z_low + u (z_high − z_low)，  x = exp(z)（log の係数）か z（線形の係数）
    学習損失・評価の J：   L = (1/C) Σ_c mean_W (F̂_c − ȳ_c)² / d_c²
    回復：                 r_c = RMS_W(F̂_fit,c − F̂_true,c) / d_c，  r = √((1/C) Σ_c r_c²)
    識別：                 J̃[(c, t), j] = ∂F̂_c(t)/∂u_j / w_c，  s_i = 特異値，  s_i/√N_rows < k なら識別されない
候補（係数の順）：linear (a, τ_C)、gated (θ_g, s_g, G_g, τ_C)、exp (log A, s_e, τ_C)。τ_K は引数で固定。
"""
import time
import warnings
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa_vca.calcium import kinetics as calcium
from awa_vca.calcium import exp_drive
from awa_vca.calcium import linear_drive
from awa_vca.base.data import FS

DT = 1.0 / FS
WINDOW = slice(200, 600)
N_WINDOW = 400
CANDIDATES = ("linear", "gated", "exp")
COEFFICIENTS = dict(linear=("a", "tau_c"), gated=("theta_g", "s_g", "g_g", "tau_c"), exp=("log_a", "s_e", "tau_c"))
LOG_SCALE = dict(a=True, tau_c=True, theta_g=False, s_g=True, g_g=True, log_a=False, s_e=True)
FIXED_UNIT = 0.5                                   # 識別されない係数を固定する座標（想定領域の中央）
LOG_MARGIN = 10.0                                  # 6.4 節：log の係数の余白（各端 1 桁）
MIN_FOLDS, MIN_SETS = 15, 4                        # 8.1 節の分類の閾値（20 中 15、5 セット中 4）
FRONT_LOWER, BACK_LOWER, NO_DIRECTION = "前者が低い", "後者が低い", "一貫した向きなし"
UNIDENTIFIED, WEAK, IDENTIFIED = "識別されない", "弱識別", "識別される"
NOT_RECOVERED, NOT_NARROWABLE, NARROWED = "合成で回復しなかった", "合成では絞れない", "絞った"


# ---------------------------------------------------------------- 座標
class Region(NamedTuple):
    """候補の想定領域。names (p,)、z_low・z_high (p,)（変換した尺度）、is_log (p,) bool、low・high (p,)（物理の値。設定の値をそのまま持つ）。"""
    names: tuple
    z_low: np.ndarray
    z_high: np.ndarray
    is_log: np.ndarray
    low: np.ndarray
    high: np.ndarray


def make_region(candidate: str, ranges: dict) -> Region:
    """ranges {係数: [下限, 上限]}（物理の値）から想定領域を作る。log の係数は下限が正でなければならない。"""
    names = COEFFICIENTS[candidate]
    is_log = np.array([LOG_SCALE[name] for name in names])
    low = np.array([ranges[name][0] for name in names], float)
    high = np.array([ranges[name][1] for name in names], float)
    if (low >= high).any() or (low[is_log] <= 0).any():
        raise ValueError(f"{candidate}: 想定領域が不正 {ranges}")
    z_low, z_high = low.copy(), high.copy()
    z_low[is_log], z_high[is_log] = np.log(low[is_log]), np.log(high[is_log])
    return Region(names, z_low, z_high, is_log, low, high)


def expand_region(region: Region, factor: float) -> Region:
    """座標の中心を保って、変換した尺度での幅を factor 倍にする。"""
    center, half = (region.z_low + region.z_high) / 2, factor * (region.z_high - region.z_low) / 2
    wide = Region(region.names, center - half, center + half, region.is_log, region.low, region.high)
    return wide._replace(low=z_to_x(wide, wide.z_low), high=z_to_x(wide, wide.z_high))


def unit_to_z(region: Region, u: np.ndarray) -> np.ndarray:
    return region.z_low + u * (region.z_high - region.z_low)


def z_to_unit(region: Region, z: np.ndarray) -> np.ndarray:
    return (z - region.z_low) / (region.z_high - region.z_low)


def z_to_x(region: Region, z: np.ndarray) -> np.ndarray:
    x = z.copy()
    x[region.is_log] = np.exp(z[region.is_log])
    return x


def x_to_z(region: Region, x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, float).copy()
    z[region.is_log] = np.log(z[region.is_log])
    return z


def unit_to_x(region: Region, u: np.ndarray) -> np.ndarray:
    return z_to_x(region, unit_to_z(region, u))


def x_to_unit(region: Region, x: np.ndarray) -> np.ndarray:
    return z_to_unit(region, x_to_z(region, x))


def region_limits(region: Region) -> tuple:
    """(下限, 上限)（物理の値）(p,)。"""
    return region.low, region.high


def sobol_unit(dim: int, seed: int, count: int) -> np.ndarray:
    """scrambled Sobol の count 点 (count, dim)、[0, 1)。count は 2 のべき（先頭の点を除かない）。"""
    m = int(np.log2(count))
    if 2 ** m != count:
        raise ValueError(f"Sobol の点の数は 2 のべき: {count}")
    return qmc.Sobol(d=dim, scramble=True, seed=seed).random_base2(m=m)


# ---------------------------------------------------------------- 候補の予測
def linear_prediction(x: np.ndarray, v_hat: np.ndarray, tau_k: float) -> np.ndarray:
    """η = a V̂。x = (a, τ_C)。(C, 600) → (C, 600)。"""
    a, tau_c = x
    return np.array([linear_drive.predict_calcium(v, a, tau_c, tau_k)["calcium"] for v in v_hat])


def gated_prediction(x: np.ndarray, v_hat: np.ndarray, tau_k: float) -> np.ndarray:
    """η = G_g logistic((V̂ − θ_g)/s_g)、F̂ = ŷ − ŷ_rest（V̂ = 0 の定常値を引く）。x = (θ_g, s_g, G_g, τ_C)。"""
    theta, sigma, g0, tau_c = x
    rest = calcium.rest_level(theta, sigma, g0, tau_c)
    rows = []
    for v in v_hat:
        latent = calcium.accumulate(g0 * calcium.gate(v, theta, sigma), tau_c, DT, rest)
        rows.append(calcium.observe(latent, tau_k, DT, rest) - rest)
    return np.array(rows)


def exp_prediction(x: np.ndarray, v_hat: np.ndarray, tau_k: float) -> np.ndarray:
    """η = exp(log A + V̂/s_e)。x = (log A, s_e, τ_C)。"""
    log_a, sigma, tau_c = x
    return np.array([exp_drive.predict_calcium(v, log_a, sigma, tau_c, tau_k)["calcium"] for v in v_hat])


PREDICTORS = dict(linear=linear_prediction, gated=gated_prediction, exp=exp_prediction)


def predict(candidate: str, x: np.ndarray, v_hat: np.ndarray, tau_k: float) -> np.ndarray:
    """F̂ (C, 600)。非有限値があれば止める（置き換えない）。"""
    prediction = PREDICTORS[candidate](x, v_hat, tau_k)
    if not np.isfinite(prediction).all():
        raise ValueError(f"{candidate}: 予測が有限でない x={x.tolist()}")
    return prediction


# ---------------------------------------------------------------- 損失と推定
def window_loss(prediction: np.ndarray, target: np.ndarray, d: np.ndarray) -> float:
    """L = (1/C) Σ_c mean_W (F̂_c − ȳ_c)² / d_c²。学習損失と評価の J に共通。"""
    return float(np.mean(np.mean((prediction[:, WINDOW] - target[:, WINDOW]) ** 2, axis=1) / d ** 2))


def residual_vector(prediction: np.ndarray, target: np.ndarray, d: np.ndarray) -> np.ndarray:
    """f = (F̂_c(t) − ȳ_c(t)) / (d_c √(C N_W))、(c, t∈W) の順 (C·N_W,)。‖f‖² = L。"""
    scale = d[:, None] * np.sqrt(len(d) * N_WINDOW)
    return ((prediction[:, WINDOW] - target[:, WINDOW]) / scale).ravel()


def first_order_ratio(optimality: float, cost: float) -> float:
    """q_opt = optimality / max(1, cost)。"""
    return optimality / max(1.0, cost)


def full_unit(region: Region, free: np.ndarray, u_free: np.ndarray) -> np.ndarray:
    """自由な係数の座標 u_free から、全座標を作る。固定した係数は FIXED_UNIT。free は添字の配列。"""
    u = np.full(len(region.names), FIXED_UNIT)
    u[free] = u_free
    return u


def run_least_squares(residual, u0: np.ndarray, settings: dict) -> dict:
    """trf、[0, 1] の箱の制約で 1 回当てはめる。settings：ftol、xtol、gtol、max_nfev、tol_opt、jac、x_scale。

    記録：u_free、status、nfev、seconds、optimality、cost、loss（= 2 cost）、q_opt、valid（有限）、met（q_opt ≤ tol_opt かつ有限）、
    solver_warnings（least_squares の中で出た警告の数。値は変えない）。非収束・境界解は例外にしない（終点の記録として返す）。
    """
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = least_squares(residual, u0, bounds=(0.0, 1.0), method="trf", jac=settings["jac"], x_scale=settings["x_scale"],
                               ftol=settings["ftol"], xtol=settings["xtol"], gtol=settings["gtol"], max_nfev=settings["max_nfev"])
    seconds = time.perf_counter() - started
    optimality, cost = float(result.optimality), float(result.cost)
    q_opt = first_order_ratio(optimality, cost)
    valid = bool(np.isfinite(cost) and np.isfinite(optimality) and np.isfinite(result.x).all())
    return dict(u_free=result.x, status=int(result.status), nfev=int(result.nfev), seconds=seconds, optimality=optimality, cost=cost,
                loss=2.0 * cost, q_opt=q_opt, valid=valid, met=bool(valid and q_opt <= settings["tol_opt"]), solver_warnings=len(caught))


def continuation_settings(settings: dict) -> dict:
    """継続：ftol = xtol = None、gtol・max_nfev は settings["continuation"]、他は第 1 段と同じ。"""
    return dict(settings, **settings["continuation"])


def fit_series(residual, u0: np.ndarray, settings: dict) -> list:
    """1 つの開始点：第 1 段 →（有効で q_opt が基準に届かなければ）第 1 段の終点から 1 回だけ継続。終点の記録のリスト（stage = first / continued）。"""
    first = dict(run_least_squares(residual, u0, settings), stage="first")
    if first["met"] or not first["valid"]:
        return [first]
    return [first, dict(run_least_squares(residual, first["u_free"], continuation_settings(settings)), stage="continued")]


def fit_candidate(candidate: str, region: Region, v_hat: np.ndarray, target: np.ndarray, d: np.ndarray, free: np.ndarray,
                  starts: np.ndarray, settings: dict, tau_k: float) -> list:
    """starts (n_starts, len(free)) の各開始点から当てはめる。終点の記録のリスト（start、u（全座標）を足す）。固定した係数は FIXED_UNIT。"""
    def residual(u_free):
        prediction = predict(candidate, unit_to_x(region, full_unit(region, free, u_free)), v_hat, tau_k)
        return residual_vector(prediction, target, d)

    endpoints = []
    for k, start in enumerate(starts):
        for end in fit_series(residual, start, settings):
            endpoints.append(dict(end, start=k, u=full_unit(region, free, end["u_free"])))
    return endpoints


def representative(endpoints: list) -> int:
    """代表解の添字（計画 5.4・5.5 節、V の D と同じ形）。一次最適性の基準を満たす終点（met）のうち学習損失最小（同値なら先のもの）。
    met の終点が無ければ「未達のみ」：有効な終点のうち学習損失最小を返す。呼び出し側は endpoints[i]["met"] が False であることで区別し、
    その点を「回復した点」に数えない。有効な終点も無ければ止める。"""
    met = [i for i, end in enumerate(endpoints) if end["met"]]
    if met:
        return met[int(np.argmin([endpoints[i]["loss"] for i in met]))]
    valid = [i for i, end in enumerate(endpoints) if end["valid"]]
    if not valid:
        raise ValueError("有効な終点が無い")
    return valid[int(np.argmin([endpoints[i]["loss"] for i in valid]))]


# ---------------------------------------------------------------- 回復
def relative_rms_error(fitted: np.ndarray, true: np.ndarray, d: np.ndarray) -> np.ndarray:
    """r_c = RMS_W(F̂_fit,c − F̂_true,c) / d_c → (C,)。"""
    return np.sqrt(np.mean((fitted[:, WINDOW] - true[:, WINDOW]) ** 2, axis=1)) / d


def overall_recovery(r_c: np.ndarray) -> float:
    """r = √((1/C) Σ_c r_c²)。"""
    return float(np.sqrt(np.mean(r_c ** 2)))


def is_recovered(r_by_realization: np.ndarray, threshold: float) -> bool:
    """回復した点：雑音の実現すべてで r ≤ threshold。"""
    return bool(np.all(np.asarray(r_by_realization) <= threshold))


# ---------------------------------------------------------------- 合成の雑音
def residual_waveforms(records: np.ndarray, log10_c: np.ndarray, concentrations: list) -> list:
    """濃度ごとの残差の波形（記録 − その濃度の学習側平均）。[(n_c, 600)] × C。時間の相関を保つ。"""
    return [records[log10_c == c] - records[log10_c == c].mean(axis=0) for c in concentrations]


def bootstrap_noise(rng: np.random.Generator, residuals: list, counts: np.ndarray) -> np.ndarray:
    """濃度 c の残差の波形から counts[c] 本を復元抽出して平均する → (C, 600)。"""
    return np.array([r[rng.integers(0, len(r), size=n)].mean(axis=0) for r, n in zip(residuals, counts)])


def noise_standard_error(sigma: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """se_c = σ_c^T / √n_c。"""
    return sigma / np.sqrt(counts)


# ---------------------------------------------------------------- 局所感度（識別）
def window_derivative(candidate: str, region: Region, z: np.ndarray, v_hat: np.ndarray, tau_k: float, step: float) -> np.ndarray:
    """∂F̂_c(t)/∂u_j（t ∈ W）(C, N_W, p)。u 座標（region の幅を 1）での中心差分、刻み step。"""
    width = region.z_high - region.z_low
    columns = []
    for j in range(len(z)):
        dz = np.zeros(len(z))
        dz[j] = step * width[j]
        plus = predict(candidate, z_to_x(region, z + dz), v_hat, tau_k)[:, WINDOW]
        minus = predict(candidate, z_to_x(region, z - dz), v_hat, tau_k)[:, WINDOW]
        columns.append((plus - minus) / (2.0 * step))
    return np.stack(columns, axis=-1)


def weighted_jacobian(derivative: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """J̃ (C·N_W, p)：行 (c, t) は ∂F̂_c(t)/∂u / w_c。weights (C,)。"""
    return (derivative / weights[:, None, None]).reshape(-1, derivative.shape[-1])


def singular_system(jacobian: np.ndarray) -> tuple:
    """(s (m,)、右特異ベクトル v (m, p)（行が方向 v_i）)。"""
    _, s, vt = np.linalg.svd(jacobian, full_matrices=False)
    return s, vt


def direction_labels(s: np.ndarray, n_rows: int, k: float, weak_ratio: float) -> np.ndarray:
    """識別されない：s_i/√n_rows < k。弱識別：それ以外で s_i/s_max < weak_ratio。残りは識別される。"""
    unidentified = s / np.sqrt(n_rows) < k
    weak = ~unidentified & (s / np.max(s) < weak_ratio)
    return np.where(unidentified, UNIDENTIFIED, np.where(weak, WEAK, IDENTIFIED))


def dominant_coefficients(vt: np.ndarray) -> np.ndarray:
    """方向ごとに |v_i| の成分が最大の係数の添字 (m,)。"""
    return np.argmax(np.abs(vt), axis=1)


def counted_coefficients(labels: np.ndarray, vt: np.ndarray, n_coefficients: int) -> np.ndarray:
    """1 つの真の点で数えられた係数 (p,) bool：識別されない方向のどれかで |v_i| 最大の係数。"""
    counted = np.zeros(n_coefficients, bool)
    counted[dominant_coefficients(vt)[labels == UNIDENTIFIED]] = True
    return counted


def unidentified_coefficients(counted_by_point: np.ndarray, min_points: int) -> np.ndarray:
    """識別されない係数 (p,) bool：min_points 点以上で数えられた係数。counted_by_point (points, p)。"""
    return counted_by_point.sum(axis=0) >= min_points


def linearity_ratios(candidate: str, region: Region, z: np.ndarray, v_hat: np.ndarray, tau_k: float, weights: np.ndarray,
                     s: np.ndarray, vt: np.ndarray) -> tuple:
    """方向 v_i に沿って全幅（座標 1：z ± ½ v_i·幅）動かしたときの、重みつき予測変化の RMS と、線形近似 s_i/√N_rows。

    返り値：(実際の RMS (m,)、線形近似 (m,))。比は 実際 / 線形近似。
    """
    width = region.z_high - region.z_low
    n_rows = len(weights) * N_WINDOW
    actual = []
    for v_i in vt:
        plus = predict(candidate, z_to_x(region, z + 0.5 * width * v_i), v_hat, tau_k)[:, WINDOW]
        minus = predict(candidate, z_to_x(region, z - 0.5 * width * v_i), v_hat, tau_k)[:, WINDOW]
        actual.append(np.sqrt(np.mean(((plus - minus) / weights[:, None]) ** 2)))
    return np.array(actual), s / np.sqrt(n_rows)


# ---------------------------------------------------------------- 境界（6.4 節）
def margin(low: float, high: float, is_log: bool) -> tuple:
    """余白：log の係数は各端 10 倍、線形の係数（θ_g・log A）は区間の幅を各端に足す。"""
    if is_log:
        return low / LOG_MARGIN, high * LOG_MARGIN
    width = high - low
    return low - width, high + width


def decide_bounds(region: Region, true_x: np.ndarray, recovered: np.ndarray) -> list:
    """係数ごとの境界 [{name, status, low, high, widened_low, widened_high, recovered_low、recovered_high、sobol_low、sobol_high、
    initial_low、initial_high、beyond_initial}]。true_x (points, p)（物理の値）、recovered (points,) bool。

    回復した点が無ければ全係数が初期値（NOT_RECOVERED）。回復区間が真の点の範囲と両端で一致した係数は初期値（NOT_NARROWABLE、余白なし）。
    それ以外は回復区間 + 余白（NARROWED）。widened は主の境界にもう 1 回、同じ規則の余白を足したもの。初期の想定領域での切り詰めはしない。
    """
    initial_low, initial_high = region_limits(region)
    rows = []
    for j, name in enumerate(region.names):
        sobol_low, sobol_high = float(true_x[:, j].min()), float(true_x[:, j].max())
        row = dict(name=name, initial_low=float(initial_low[j]), initial_high=float(initial_high[j]), sobol_low=sobol_low, sobol_high=sobol_high)
        if not recovered.any():
            low, high, status, found = row["initial_low"], row["initial_high"], NOT_RECOVERED, (None, None)
        else:
            found = (float(true_x[recovered, j].min()), float(true_x[recovered, j].max()))
            if found == (sobol_low, sobol_high):
                low, high, status = row["initial_low"], row["initial_high"], NOT_NARROWABLE
            else:
                (low, high), status = margin(*found, region.is_log[j]), NARROWED
        widened = margin(low, high, region.is_log[j])
        rows.append(dict(row, status=status, low=low, high=high, widened_low=widened[0], widened_high=widened[1],
                         recovered_low=found[0], recovered_high=found[1],
                         beyond_initial=bool(low < row["initial_low"] or high > row["initial_high"])))
    return rows


# ---------------------------------------------------------------- 対の向きの分類（8.1 節）
def classify_direction(delta_j: np.ndarray, split_sets: np.ndarray) -> dict:
    """fold ごとの ΔJ = J_前者 − J_後者 (folds,)、split_sets (folds,)（各 fold の分割セット）から分類する。

    前者が低い：n_前 ≥ MIN_FOLDS かつ ΔJ の平均 < 0 かつ、分割セットの平均で前者が低いセットが MIN_SETS 以上。後者が低い：逆。それ以外は一貫した向きなし。
    引き分け（ΔJ = 0）はどちらにも数えない。返り値：label、n_front、n_back、mean_delta、sets_front、sets_back。
    """
    delta, sets = np.asarray(delta_j, float), np.asarray(split_sets)
    set_means = np.array([delta[sets == s].mean() for s in sorted(set(sets.tolist()))])
    n_front, n_back = int(np.sum(delta < 0)), int(np.sum(delta > 0))
    sets_front, sets_back, mean = int(np.sum(set_means < 0)), int(np.sum(set_means > 0)), float(delta.mean())
    if n_front >= MIN_FOLDS and mean < 0 and sets_front >= MIN_SETS:
        label = FRONT_LOWER
    elif n_back >= MIN_FOLDS and mean > 0 and sets_back >= MIN_SETS:
        label = BACK_LOWER
    else:
        label = NO_DIRECTION
    return dict(label=label, n_front=n_front, n_back=n_back, mean_delta=mean, sets_front=sets_front, sets_back=sets_back)


# ---------------------------------------------------------------- 第 2 回の承認で開かない条件（10.1 節）の 2・4
def no_recovery_condition(folds_all_without_recovery: int, threshold: int) -> bool:
    """条件 2：対象の全候補（線形・ゲートつき・exp）のどれにも回復した点が無い fold の数が threshold 以上。"""
    return folds_all_without_recovery >= threshold


def false_positive_condition(labels_by_set: dict, max_sets: int) -> bool:
    """条件 4：主の候補（{候補: [組ごとの分類]}）のどれかで、「前者が低い／後者が低い」に当たる組が max_sets 以上。"""
    return any(sum(label != NO_DIRECTION for label in labels) >= max_sets for labels in labels_by_set.values())
