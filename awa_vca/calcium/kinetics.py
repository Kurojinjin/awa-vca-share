"""V → Ca の段：ゲート → 一定ゲインの流入 → 蓄積・除去 → 観測フィルタ K。

    φ[k] = sigmoid((V[k] − θ) / σ)                             σ > 0
    J[k] = G0 φ[k]                                             G0 ≥ 0
    C[k] = aC C[k−1] + τC (1 − aC) J[k]，   aC = exp(−dt/τC)    dC/dt = −C/τC + J を J 一定で厳密に離散化
    y[k] = aK y[k−1] + (1 − aK) C[k]，      aK = exp(−dt/τK)    1 次ローパス、DC 利得 1
    予測の蛍光 F̂Ca[k] = y[k] − y_rest

基礎状態（V = 0 のときの定常）：C_rest = y_rest = τC G0 φ(0)。C と y はこの値から始める。
C・J は校正済みの濃度・電流ではなく、潜在 Ca と有効流入率（任意単位）。
τK = 0.4 s は pilot 用の近似（出典未確認）。
"""
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit


def gate(voltage: np.ndarray, theta: float, sigma: float) -> np.ndarray:
    """φ = sigmoid((V − θ)/σ)。(T,) → (T,)"""
    return expit((voltage - theta) / sigma)


def accumulate(influx: np.ndarray, tau_c: float, dt: float, c_start: float) -> np.ndarray:
    """C[k] = aC C[k−1] + τC (1 − aC) J[k]。c_start は C[−1]。(T,) → (T,)"""
    a = np.exp(-dt / tau_c)
    c, _ = lfilter([tau_c * (1 - a)], [1.0, -a], influx, zi=[a * c_start])
    return c


def observe(latent: np.ndarray, tau_k: float, dt: float, y_start: float) -> np.ndarray:
    """観測フィルタ K：y[k] = aK y[k−1] + (1 − aK) C[k]。y_start は y[−1]。(T,) → (T,)"""
    a = np.exp(-dt / tau_k)
    y, _ = lfilter([1 - a], [1.0, -a], latent, zi=[a * y_start])
    return y


def rest_level(theta: float, sigma: float, g0: float, tau_c: float) -> float:
    """C_rest = y_rest = τC · G0 φ(0)。"""
    return float(tau_c * (g0 * expit((0.0 - theta) / sigma)))
