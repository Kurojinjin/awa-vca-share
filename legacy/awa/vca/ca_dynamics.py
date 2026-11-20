"""V 依存ゲート → 有効 Ca 流入 → Ca の蓄積・除去（REPORT_A §4.1）。

  φ[k] = sigmoid((V[k] − θ)/σ)，  J[k] = G0 φ[k]                   σ > 0、G0 ≥ 0
  C[k] = aC C[k−1] + τC (1−aC) J[k]，  aC = exp(−dt/τC)           dC/dt = −C/τC + J を J 一定で厳密に離散化
J ≥ 0、C0 ≥ 0 なら C ≥ 0。一定の J では C → τC·J。
"""
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit


def gate(V, theta, sigma):
    if not sigma > 0:
        raise ValueError(f"sigma は正: {sigma}")
    return expit((np.asarray(V, float) - theta) / sigma)


def influx(V, theta, sigma, G0):
    if not G0 >= 0:
        raise ValueError(f"G0 は 0 以上: {G0}")
    return G0 * gate(V, theta, sigma)


def accumulate(J, tauC, dt, C0):
    """J (T,) と k = −1 の C0 から C (T,)。"""
    if not tauC > 0:
        raise ValueError(f"tauC は正: {tauC}")
    a = np.exp(-dt / tauC)
    C, _ = lfilter([tauC * (1 - a)], [1.0, -a], np.asarray(J, float), zi=[a * C0])
    return C


def steady_state(J, tauC):
    """一定の J に対する C の定常値。"""
    return tauC * J
