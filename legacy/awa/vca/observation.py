"""観測：潜在 Ca → 蛍光の形（観測フィルタ K）と、データの尺度。

K（B1）：1 次の線形ローパス、DC 利得 1。y[k] = aK y[k−1] + (1−aK) C[k]，aK = exp(−dt/τK)。
τK = 0.4 s は pilot 用の近似（出典未確認、REPORT_A §10.2）。GCaMP の非線形（Hill）と立ち上がり・減衰の非対称は入れていない。
予測の蛍光は基礎状態からの変化 y − y_rest（潜在 C は非負、観測の ΔF/F は負にもなる）。
データの尺度：(F/F0 − 1) × 100（%ΔF/F0）。定数で、データから作らない。
"""
import numpy as np
from scipy.signal import lfilter

SCALE = 100.0


def first_order(C, tauK, dt, y0):
    """C (T,) と k = −1 の y0 から y (T,)。"""
    if not tauK > 0:
        raise ValueError(f"tauK は正: {tauK}")
    a = np.exp(-dt / tauK)
    y, _ = lfilter([1 - a], [1.0, -a], np.asarray(C, float), zi=[a * y0])
    return y


def to_percent(F_over_F0):
    return (np.asarray(F_over_F0, float) - 1.0) * SCALE
