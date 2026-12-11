"""線形フィルタ（docs/coupled/coupled_evaluation_plan.md 1 節・6 節）の特徴。純粋関数。読み出し（リッジ）は含まない。乱数を使わない。

刺激 u (T,)（data.stimulus）を、対数の間隔で固定した n 個の時定数 τ_j（既定 0.05〜50 s、16 個）の 1 次の指数フィルタに通す：
    y_j[k] = a_j y_j[k−1] + (1 − a_j) u[k]，  a_j = exp(−Δt/τ_j)，  y_j[−1] = 0
特徴 (T, n)（列 j が τ_j）。u = 0 なら特徴も 0（静止状態が固定点）。濃度ごとに作って (C, T, n) に積む。
"""
import numpy as np

from awa_vca.voltage.passive_voltage import first_order_filter


def time_constants(n: int, low: float, high: float) -> np.ndarray:
    """対数の間隔の時定数 (n,) [s]、low〜high を両端に含む。"""
    if not (0 < low < high) or n < 2:
        raise ValueError(f"時定数の範囲か個数が不正: n = {n}、{low}〜{high}")
    return np.geomspace(low, high, n)


def filter_bank(u: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """刺激 u (T,)、τ (n,) → 特徴 (T, n)。"""
    return np.stack([first_order_filter(u, tau) for tau in taus], axis=1)
