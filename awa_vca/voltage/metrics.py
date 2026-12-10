"""V の評価指標の候補（docs/v_metric_plan.md 第 3 版）。式と 1 対 1 の短い関数だけを置く。

波形は最後の軸が時間（600 フレーム、20 Hz）、単位は %ΔF/F0。個体を束ねたものは (records, 600)。
  基準補正：      y′ = y − mean(y[0:200])
  平滑化：        S_σ y = gaussian_filter1d(y, σ·20, mode="reflect", truncate=4)（σ = 0 なら y のまま）。観測と予測に同じ処理
  誤差：          E = mean_{t∈W} ((S ŷ′)_t − (S y′)_t)²、W = フレーム 200〜599
  分母：          d = max(a, a_floor)、a = sqrt(mean_{t∈W} y′_t²)（非平滑の観測）
  NRMSE：         sqrt(E) ÷ d
  集約：          J_M = mean_{c,s} E_cs、J_N = mean_{c,s} NRMSE_cs（A）、参考 B = sqrt(mean_{c,s} NRMSE_cs²)
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

FS = 20.0
PRE = slice(0, 200)
WINDOW = slice(200, 600)
STIM = slice(200, 400)
POST = slice(400, 600)
TRUNCATE = 4.0


def baseline_correct(v: np.ndarray) -> np.ndarray:
    """v (..., 600) から刺激前（フレーム 0〜199）の平均を引く。"""
    return v - v[..., PRE].mean(axis=-1, keepdims=True)


def smooth(x: np.ndarray, sigma_s: float) -> np.ndarray:
    """中心対称のガウス平滑化（時間の軸 = 最後の軸）。σ = 0 なら複製を返す。float64。"""
    if sigma_s < 0:
        raise ValueError(f"σ は 0 以上: {sigma_s}")
    x = np.asarray(x, dtype=np.float64)
    if sigma_s == 0:
        return x.copy()
    return gaussian_filter1d(x, sigma=sigma_s * FS, axis=-1, mode="reflect", truncate=TRUNCATE)


def kernel_radius(sigma_s: float) -> int:
    """scipy の打ち切りの半径（サンプル）：int(truncate·σ_n + 0.5)。"""
    return int(TRUNCATE * sigma_s * FS + 0.5)


def squared_error(prediction: np.ndarray, observed: np.ndarray, sigma_s: float, window: slice = WINDOW) -> np.ndarray:
    """E = mean_{t∈window} (S ŷ − S y)²。prediction・observed は (..., 600) で放送できる形。"""
    diff = smooth(prediction, sigma_s) - smooth(observed, sigma_s)
    return np.mean(diff[..., window] ** 2, axis=-1)


def response_rms(observed: np.ndarray) -> np.ndarray:
    """a = sqrt(mean_{t∈W} y′²)（非平滑）。"""
    return np.sqrt(np.mean(observed[..., WINDOW] ** 2, axis=-1))


def denominator(observed: np.ndarray, a_floor: float) -> np.ndarray:
    """d = max(a, a_floor)。"""
    if not a_floor > 0:
        raise ValueError(f"a_floor は正: {a_floor}")
    return np.maximum(response_rms(observed), a_floor)


def nrmse(prediction: np.ndarray, observed: np.ndarray, sigma_s: float, a_floor: float) -> np.ndarray:
    """NRMSE = sqrt(E) ÷ d（d は非平滑の観測から。σ によらない）。実データでは 1 つの濃度の観測平均に 1 つの d。"""
    return np.sqrt(squared_error(prediction, observed, sigma_s)) / denominator(observed, a_floor)


def nrmse_given(prediction: np.ndarray, observed: np.ndarray, sigma_s: float, d: float) -> np.ndarray:
    """NRMSE = sqrt(E) ÷ d（d を外から与える。合成試験の固定分母 d_case 用）。"""
    if not (np.ndim(d) == 0 and d > 0):
        raise ValueError(f"d は正のスカラー: {d}")
    return np.sqrt(squared_error(prediction, observed, sigma_s)) / d


def aggregate_m(errors: np.ndarray) -> float:
    """J_M = mean_{c,s} E_cs。errors (concentrations, seeds)。"""
    return float(np.mean(errors))


def aggregate_a(values: np.ndarray) -> float:
    """J_N（A）= mean_{c,s} NRMSE_cs。values (concentrations, seeds)。"""
    return float(np.mean(values))


def aggregate_b(values: np.ndarray) -> float:
    """参考の B = sqrt(mean_{c,s} NRMSE_cs²)。"""
    return float(np.sqrt(np.mean(values ** 2)))


def concentration_means(voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """{c: 基準補正した個体の平均 (600,)}。個体ごとに引いてから平均（個体平均から引いても同じ）。"""
    corrected = baseline_correct(voltage)
    return {c: corrected[log10_c == c].mean(0) for c in sorted(set(log10_c.tolist()))}


def a_floor_from(voltage: np.ndarray, log10_c: np.ndarray) -> float:
    """a_floor = median_c sqrt(mean_{t∈0..199} ȳ′_c,t²)（4 濃度の個体平均の刺激前の RMS の中央値。開発段階の固定の尺度）。"""
    means = concentration_means(voltage, log10_c)
    return float(np.median([np.sqrt(np.mean(m[PRE] ** 2)) for m in means.values()]))
