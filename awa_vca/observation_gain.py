"""パネル共通の観測ゲインの較正に使う純粋関数（docs/fig5_gain_plan.md 2・6・7 節）。

観測の平均波形 ≈ g · p(t)（p は凍結モデルか参照の予測）。g は 1 つの非負の数で、チャネル（V か Ca）ごとに別に推定する。
  N_c' = mean_{t∈W} p_c'(t) ȳ_c'(t)、D_c' = mean_{t∈W} p_c'(t)²（W = 10〜30 s、400 フレーム。c' = 外側の train3 の 3 濃度）
  N = mean_c' N_c'、D = mean_c' D_c'（濃度の等しい重み。個体数によらない）、g* = max(0, N / D)
  J(g) = mean_c' mean_{t∈W} (g p_c' − ȳ_c')² = g² D − 2 g N + mean_c' mean_W ȳ²（g ≥ 0 での最小が g*）
波形の配列は (concentrations, time)（3 濃度 × 600 フレーム）、単位は %ΔF/F0。窓の平均はフレーム 200〜599。
未定義の値は NaN にして、理由の文字列を別に返す（0 や 1 で埋めない）。理由が "" なら定義されている。
  zero_denominator：D = 0（g は NaN。較正できない）
  nonpositive_numerator：N ≤ 0（g = 0 の境界解。除外せず、評価にそのまま入れる）
  zero_gain：g = 0 の予測は 0 の波形なので、倍率によらない量（相関・ピーク時刻・低応答の印・半減時間）は未定義
"""
import numpy as np

from awa_vca import waveform_features as wf
from awa_vca.evaluate import _frames

GAIN_WINDOW = (10, 30)                  # 秒
REFERENCES = ("nearest", "pooled_train3", "pooled_train3_individual")
J_RELATIVE_TOLERANCE = 1e-12            # J(g*) ≤ J(1)·(1 + 相対) + 絶対
J_ABSOLUTE_TOLERANCE = 1e-15
SCALE_FREE_TOLERANCE = 1e-12            # g > 0 の前後で、相関の絶対差がこれ以下（ピーク時刻・半減時間・低応答の印は完全一致）


# ---------------------------------------------------------------- 較正の式
def window_part(waves: np.ndarray) -> np.ndarray:
    """較正の窓（10〜30 s）の部分。waves (..., T) → (..., 400)。"""
    return waves[..., _frames(*GAIN_WINDOW)]


def concentration_terms(predictions: np.ndarray, observed: np.ndarray) -> tuple:
    """N_c' = mean_W(p ȳ)、D_c' = mean_W(p²)。predictions・observed (concentrations, T) → (N_c' (concentrations,)、D_c' (concentrations,))。"""
    if predictions.shape != observed.shape:
        raise ValueError(f"予測と観測の形が違う：{predictions.shape} と {observed.shape}")
    p, y = window_part(predictions), window_part(observed)
    return (p * y).mean(-1), (p * p).mean(-1)


def equal_weight_terms(numerators: np.ndarray, denominators: np.ndarray) -> tuple:
    """N = mean_c' N_c'、D = mean_c' D_c'（濃度の等しい重み）。"""
    return float(numerators.mean()), float(denominators.mean())


def gain_from_terms(numerator: float, denominator: float) -> tuple:
    """g* = max(0, N / D)。返り値：(g、理由)。D = 0 → (NaN, zero_denominator)、N ≤ 0 → (0.0, nonpositive_numerator)。

    D は二乗の平均なので負にならない（負なら入力の誤り）。
    """
    if not (np.isfinite(numerator) and np.isfinite(denominator)) or denominator < 0:
        raise ValueError(f"N・D が有限でない、または D < 0：N = {numerator}、D = {denominator}")
    if denominator == 0:
        return float("nan"), "zero_denominator"
    if numerator <= 0:
        return 0.0, "nonpositive_numerator"
    return float(numerator / denominator), ""


def window_mse(g: float, predictions: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """濃度ごとの mean_W (g p − ȳ)²。predictions・observed (concentrations, T) → (concentrations,)。g は有限。"""
    if not np.isfinite(g):
        raise ValueError(f"g が有限でない：{g}")
    return ((g * window_part(predictions) - window_part(observed)) ** 2).mean(-1)


def objective(g: float, predictions: np.ndarray, observed: np.ndarray) -> float:
    """J(g) = 濃度の平均の window_mse。"""
    return float(window_mse(g, predictions, observed).mean())


def calibrate(predictions: np.ndarray, observed: np.ndarray) -> dict:
    """外側の train3 の 3 濃度で g* を決める。predictions・observed (3, T)。

    返り値：濃度ごとの numerator_c・denominator_c・mse_unadjusted・mse_calibrated（3,）、numerator・denominator（N・D）、
    gain、reason、j_unadjusted = J(1)、j_calibrated = J(g*)。D = 0 では g と較正後の量は NaN。
    """
    numerators, denominators = concentration_terms(predictions, observed)
    numerator, denominator = equal_weight_terms(numerators, denominators)
    gain, reason = gain_from_terms(numerator, denominator)
    unadjusted = window_mse(1.0, predictions, observed)
    calibrated = np.full(len(unadjusted), np.nan) if np.isnan(gain) else window_mse(gain, predictions, observed)
    return dict(numerator_c=numerators, denominator_c=denominators, numerator=numerator, denominator=denominator, gain=gain, reason=reason,
                mse_unadjusted=unadjusted, mse_calibrated=calibrated, j_unadjusted=float(unadjusted.mean()), j_calibrated=float(calibrated.mean()))


def objective_order_bound(j_unadjusted: float) -> float:
    """J(g*) の上限 J(1)·(1 + 1e−12) + 1e−15。"""
    return j_unadjusted * (1 + J_RELATIVE_TOLERANCE) + J_ABSOLUTE_TOLERANCE


def skill(mse: float, observed: np.ndarray) -> float:
    """1 − MSE / MSE_0。MSE_0 = 0 の予測の MSE = mean_t ȳ²（全 600 フレーム）。observed (T,)。記述の列で、判定には使わない。"""
    return float(1.0 - mse / np.mean(observed ** 2))


# ---------------------------------------------------------------- 倍率によらない量
def scale_free_features(prediction: np.ndarray, observed: np.ndarray, channel: str) -> dict:
    """予測 (T,) の、正の倍率で変わらない量：観測との 10〜30 s の相関、ピーク時刻、半減時間、低応答の印（予測は雑音 0）。

    未定義なら NaN と <名前>_reason。低応答の印は 1.0（印あり）か 0.0。observed (T,) は相関の相手。
    """
    f = wf.wave_features(prediction, channel, 0.0)
    pearson, pearson_reason = wf.pearson(prediction, observed)
    return dict(pearson_10_30=pearson, pearson_10_30_reason=pearson_reason, peak_time=f["peak_time"], peak_time_reason=f["peak_time_undefined_reason"],
                half_time=f["half_time"], half_time_reason=f["half_time_undefined_reason"], low_response=float(f["low_response"]))


def undefined_scale_free(reason: str) -> dict:
    """倍率によらない量をすべて未定義（NaN と理由）にする。"""
    return dict(pearson_10_30=float("nan"), pearson_10_30_reason=reason, peak_time=float("nan"), peak_time_reason=reason,
                half_time=float("nan"), half_time_reason=reason, low_response=float("nan"))


def scale_free_after_gain(prediction: np.ndarray, observed: np.ndarray, channel: str, gain: float, reason: str) -> dict:
    """g · p の倍率によらない量。g が NaN（較正できない）→ 理由つきで未定義、g = 0 → zero_gain で未定義、g > 0 → g · p から計算する。"""
    if np.isnan(gain):
        return undefined_scale_free(reason)
    if gain < 0:
        raise ValueError(f"g が負：{gain}")
    if gain == 0:
        return undefined_scale_free("zero_gain")
    return scale_free_features(gain * prediction, observed, channel)


def same_value(a, b, tolerance: float = 0.0) -> bool:
    """両方 NaN、または文字列が等しい、または |a − b| ≤ tolerance。"""
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool((np.isnan(a) and np.isnan(b)) or abs(a - b) <= tolerance)


def require_same_scale_free(before: dict, after: dict) -> None:
    """g > 0 の較正の前後で、倍率によらない量が一致することを確かめる（相関は SCALE_FREE_TOLERANCE、他は完全一致）。違えば実装の誤りとして止める。"""
    for name, value in before.items():
        tolerance = SCALE_FREE_TOLERANCE if name == "pearson_10_30" else 0.0
        if not same_value(value, after[name], tolerance):
            raise ValueError(f"倍率によらない量 {name} が較正の前後で違う：{value} と {after[name]}")


# ---------------------------------------------------------------- 参照の予測（自己の濃度を使わない）
def reference_wave(name: str, x: np.ndarray, log10_c: np.ndarray, sources: list, target: float) -> np.ndarray:
    """target の濃度の参照の予測 (T,)。作る材料は sources の濃度の Fig1D の個体だけ（target を含めない）。x (recordings, T)、log10_c (recordings,)。

    ca_structure_compare.references・ca_weight_compare.pooled_individual_references と同じ規則：
      nearest：sources のうち target に最も近い濃度の平均（同距離は小さい方）
      pooled_train3：sources の濃度ごとの平均の平均
      pooled_train3_individual：sources の全個体の平均（個体数で重み付け）
    """
    if target in sources:
        raise ValueError(f"参照の材料に自己の濃度 {target} が入っている")
    means = {k: x[log10_c == k].mean(0) for k in sources}
    if name == "nearest":
        return means[min(sources, key=lambda k: (abs(k - target), k))]
    if name == "pooled_train3":
        return np.mean([means[k] for k in sources], axis=0)
    if name == "pooled_train3_individual":
        return x[np.isin(log10_c, sources)].mean(0)
    raise ValueError(f"未知の参照：{name}")


def leave_one_out_references(name: str, x: np.ndarray, log10_c: np.ndarray, train3: list) -> np.ndarray:
    """較正に使う参照の予測 p^ref_c' (3, T)（c' ∈ train3）。各 c' を、train3 から c' を除いた 2 濃度から作る。"""
    return np.array([reference_wave(name, x, log10_c, [k for k in train3 if k != c], c) for c in train3])
