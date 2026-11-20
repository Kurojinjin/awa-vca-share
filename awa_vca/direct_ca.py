"""直接 Ca（K 付き）：リザバーの状態から Ca を線形に読み出し、観測フィルタ K を通す（docs/ca_pathway_plan.md 第 2 版）。

    F̂Ca = K[x wCa]，切片なし，K の初期状態は 0（x = 0 のとき基礎状態と一致し、刺激前の予測は 0）
    K は線形なので K[x w] = K[x] w。Z = K[x]（各列に K）に対するリッジ
        (Σ_c n_c Z_cᵀ Z_c + β I) w = Σ_c Z_cᵀ (Σ_{i∈c} ca_i)
    を解く。個体を縦に並べた系 [Z; Z; …] w ≈ [ca_1; ca_2; …] と同じ解（train.gram_terms / solve_readout と同じ形）。

旧計画・旧リポジトリの rc_direct_ca（静的な読み出し、K なし）とは別の定義である。
β は train3 の濃度を 1 つずつ外す内側 3 fold で選ぶ：外した濃度の平均波形の MSE の 3 fold 平均が最小のもの（同値なら大きい β）。
"""
import numpy as np
import pandas as pd

from awa_vca import calcium, train
from awa_vca.data import FS


def filter_states(x: np.ndarray, tau_k: float) -> np.ndarray:
    """各列に観測フィルタ K（calcium.observe と同じ式、初期状態 0）。x (T, P) → Z (T, P)。"""
    dt = 1 / FS
    return np.column_stack([calcium.observe(x[:, p], tau_k, dt, 0.0) for p in range(x.shape[1])])


def predict_calcium(x: np.ndarray, w: np.ndarray, tau_k: float) -> np.ndarray:
    """F̂Ca = K[x w]。x (T, P)、w (P,) → (T,)（%ΔF/F0）。観測の Ca は受け取らない。"""
    return calcium.observe(x @ w, tau_k, 1 / FS, 0.0)


def gram_terms(z_states: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> dict:
    """濃度ごとの (Z_cᵀZ_c, Z_cᵀ Σ_i ca_i, n_c)。z_states：{c: Z_c (T, P)}、calcium_obs (recordings, T)。"""
    return train.gram_terms(z_states, calcium_obs, log10_c)


def solve(terms: dict, concentrations: list, beta: float) -> np.ndarray:
    """(Σ n_c Z_cᵀZ_c + βI) w = Σ Z_cᵀ Σ ca を、指定した濃度だけで解く。→ w (P,)"""
    return train.solve_readout(terms, concentrations, beta)


def select_beta(z_states: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, beta_grid: list) -> tuple:
    """内側 3 fold で β を選ぶ。返り値：β、表（beta、inner_held、mse。全 β × 全内側 fold）。

    mse = mean_t (Z_c' w − mean_i ca_i)²（外した濃度 c' の平均波形との差）。
    """
    concentrations = sorted(z_states)
    terms = gram_terms(z_states, calcium_obs, log10_c)
    rows = []
    for beta in beta_grid:
        for held in concentrations:
            w = solve(terms, [c for c in concentrations if c != held], beta)
            error = z_states[held] @ w - calcium_obs[log10_c == held].mean(0)
            rows.append(dict(beta=float(beta), inner_held=held, mse=float(np.mean(error ** 2))))
    table = pd.DataFrame(rows)
    score = table.groupby("beta").mse.mean()
    chosen = float(score[score == score.min()].index.max())
    return chosen, table
