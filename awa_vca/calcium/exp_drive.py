"""V → Ca の指数駆動（docs/b1/ca_pathway_plan.md 第 2 版）：J = A exp(V̂/σ) → 蓄積・除去 τC → 観測フィルタ K。

    J[k] = A exp(V̂[k] / σ) = exp(log A + V̂[k] / σ)         A > 0，σ > 0
    C[k] = aC C[k−1] + τC (1 − aC) J[k]                      calcium.accumulate
    y[k] = aK y[k−1] + (1 − aK) C[k]                         calcium.observe
    F̂Ca[k] = y[k] − y_rest

基礎状態（V̂ = 0 のときの定常）：C_rest = y_rest = τC A。C と y はこの値から始める（gated の A = G0 exp(−θ/σ) にあたる）。
gated の θ ≫ V̂（シグモイドの裾）の近似に当たる。V̂ に定数を足して log A を −c/σ ずらすと流入 J は変わらないが、
基礎状態の定義が V̂ = 0 に結びついているので、F̂Ca は同じにならない（tests/test_ca_pathways.py）。
"""
import numpy as np

from awa_vca.calcium import kinetics as calcium
from awa_vca.base.data import FS


def predict_calcium(voltage: np.ndarray, log_a: float, sigma: float, tau_c: float, tau_k: float) -> dict:
    """V̂ (T,)（%ΔF/F0）→ influx J、latent_calcium C、filtered y、calcium F̂Ca（いずれも (T,)）。exp が非有限なら ValueError。"""
    if not (sigma > 0 and tau_c > 0 and tau_k > 0):
        raise ValueError(f"定義域の外：sigma={sigma}, tau_c={tau_c}, tau_k={tau_k}")
    with np.errstate(over="ignore"):
        influx = np.exp(log_a + voltage / sigma)
    if not np.isfinite(influx).all():
        raise ValueError(f"exp が有限でない：log_a={log_a}, sigma={sigma}, max V̂={np.max(voltage)}")
    dt = 1 / FS
    c_rest = tau_c * np.exp(log_a)
    latent = calcium.accumulate(influx, tau_c, dt, c_rest)
    filtered = calcium.observe(latent, tau_k, dt, c_rest)
    return dict(influx=influx, latent_calcium=latent, filtered=filtered, calcium=filtered - c_rest)
