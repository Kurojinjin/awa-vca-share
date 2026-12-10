"""V の読み出しのリッジ：濃度ごとのグラム行列で解く（gram_terms・solve_readout）か、設計行列の SVD で全 β を解く（design_matrix・ridge_svd）。

train の全個体・全フレームを等しい重みにしたリッジ
    (Σ_c n_c X_cᵀ X_c + β I) w = Σ_c X_cᵀ (Σ_{i∈c} v_i)
  X_c (T, NV) は濃度 c の状態、n_c はその濃度の個体数。モデルは決定論的なので、同じ濃度の個体は同じ状態を持つ。
  個体を縦に並べた系 [X; X; …] w ≈ [v_1; v_2; …] と同じ解になる（tests/test_ridge_readout.py）。
"""
import numpy as np
from scipy import linalg


def gram_terms(states: dict, voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """濃度ごとの (X_cᵀX_c, X_cᵀ Σ_i v_i, n_c)。states：{c: X_c (T, NV)}、voltage (recordings, T)。"""
    terms = {}
    for c, x in states.items():
        v_sum = voltage[log10_c == c].sum(0)
        terms[c] = (x.T @ x, x.T @ v_sum, int((log10_c == c).sum()))
    return terms


def solve_readout(terms: dict, concentrations: list, beta: float) -> np.ndarray:
    """(Σ n_c X_cᵀX_c + βI) w = Σ X_cᵀ Σ v を、指定した濃度だけで解く。→ w (NV,)"""
    a = sum(terms[c][2] * terms[c][0] for c in concentrations)
    b = sum(terms[c][1] for c in concentrations)
    return linalg.solve(a + beta * np.eye(a.shape[0]), b, assume_a="pos")


def design_matrix(states: dict, voltage: np.ndarray, log10_c: np.ndarray, concentrations: list) -> tuple:
    """設計行列 Z (Σ_c T, NV) と y (Σ_c T,)。濃度ごとに √n_c X_c・Σ_{i∈c} v_i / √n_c を縦に積む（n_c は log10_c == c の記録数）。
    ZᵀZ = Σ n_c X_cᵀX_c、Zᵀy = Σ X_cᵀ Σ_i v_i。states：{c: X_c (T, NV)}、voltage (recordings, T)、log10_c (recordings,)。"""
    z, y = [], []
    for c in concentrations:
        n = int((log10_c == c).sum())
        z.append(np.sqrt(n) * states[c])
        y.append(voltage[log10_c == c].sum(0) / np.sqrt(n))
    return np.vstack(z), np.concatenate(y)


def ridge_svd(z: np.ndarray, y: np.ndarray, betas: list) -> list:
    """Z = U S Vᵀ を 1 回だけ計算し、分解と Uᵀy を全 β で再利用する。w_β = V diag(s / (s² + β)) Uᵀ y。
    小さい特異値は切り捨てない（閾値 0）。返り値：β ごとの w (NV,) のリスト。"""
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    u = np.asfortranarray(u)                         # Uᵀy の和の順序を solver_accuracy_check.svd_all（u[:, keep] が作る配置）と同じにする：ビット単位で一致させるため
    uy = u.T @ y
    return [vt.T @ (s / (s ** 2 + beta) * uy) for beta in betas]
