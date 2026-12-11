"""C 受動電位（docs/voltage/v_record_cv_design.md 3 節）：電流 I の 1 次の低域フィルタ。

    v_k = a_v v_{k−1} + (1 − a_v) I_k，  v_{−1} = 0，  a_τ = exp(−Δt/τ)，  Δt = 1/FS = 0.05 s

フィルタは線形なので、状態 x (T, n) の各列に同じフィルタをかけた x̃ について v = x̃ w（I = x w）。
時間の軸は先頭（時系列は (time, features)）。τ は s。
"""
import numpy as np
from scipy.signal import lfilter

from awa_vca.base.data import FS

DT = 1.0 / FS            # s


def decay(tau: float) -> float:
    """a_τ = exp(−Δt/τ)。τ [s] は正の有限値。"""
    if not (np.isfinite(tau) and tau > 0):
        raise ValueError(f"τ は正の有限値: {tau}")
    return float(np.exp(-DT / tau))


def first_order_filter(signal: np.ndarray, tau: float) -> np.ndarray:
    """y_k = a y_{k−1} + (1 − a) signal_k，y_{−1} = 0。signal (T,) か (T, n) → 同じ形。"""
    a = decay(tau)
    return lfilter([1.0 - a], [1.0, -a], signal, axis=0)


def passive_voltage(current: np.ndarray, tau_v: float) -> np.ndarray:
    """I (T,) → v (T,)。"""
    return first_order_filter(current, tau_v)


def filtered_states(x: np.ndarray, tau_v: float) -> np.ndarray:
    """x (T, n) → x̃ (T, n)：各列に同じフィルタ。"""
    return first_order_filter(x, tau_v)
