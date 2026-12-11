"""V → Ca の線形駆動（docs/b1/ca_pathway_plan.md 第 2 版）：J = a V̂ → 蓄積・除去 τC → 観測フィルタ K。

    J[k] = a V̂[k]                                           a ≥ 0（V̂ < 0 では流入が負になり、Ca は基線より下がる）
    C[k] = aC C[k−1] + τC (1 − aC) J[k]                      calcium.accumulate
    y[k] = aK y[k−1] + (1 − aK) C[k]                         calcium.observe
    F̂Ca[k] = y[k] − y_rest

基礎状態（V̂ = 0）：J(0) = 0 なので C_rest = y_rest = 0。C と y は 0 から始める。
"""
import numpy as np

from awa_vca.calcium import kinetics as calcium
from awa_vca.base.data import FS


def predict_calcium(voltage: np.ndarray, a: float, tau_c: float, tau_k: float) -> dict:
    """V̂ (T,)（%ΔF/F0）→ influx J、latent_calcium C、filtered y、calcium F̂Ca（いずれも (T,)）。"""
    if not (a >= 0 and tau_c > 0 and tau_k > 0):
        raise ValueError(f"定義域の外：a={a}, tau_c={tau_c}, tau_k={tau_k}")
    dt = 1 / FS
    influx = a * voltage
    latent = calcium.accumulate(influx, tau_c, dt, 0.0)
    filtered = calcium.observe(latent, tau_k, dt, 0.0)
    return dict(influx=influx, latent_calcium=latent, filtered=filtered, calcium=filtered)
