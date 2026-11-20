"""学習：段階 A（V の読み出し、リッジ）→ 段階 B（Ca の係数、有界の非線形最小二乗）。使うのは train の記録だけ。

段階 A：train の全個体・全フレームを等しい重みにしたリッジ
    (Σ_c n_c X_cᵀ X_c + β I) w = Σ_c X_cᵀ (Σ_{i∈c} v_i)
  X_c (T, NV) は濃度 c の RV の状態、n_c はその濃度の個体数。モデルは決定論的なので、同じ濃度の個体は同じ状態を持つ。
  個体を縦に並べた系 [X; X; …] w ≈ [v_1; v_2; …] と同じ解になる（tests/test_model.py）。
  β は train の濃度を 1 つずつ外す内側の検証で選ぶ：外した濃度の全個体・全フレームの RMSE を、外し方で平均して最小のもの（同値なら大きい β）。
段階 B：段階 A の予測 V̂（train の濃度）から F̂Ca を作り、train の全個体・全フレームの二乗誤差を最小にする。
  変数は (θ, log σ, log G0, log τC)。開始点は Sobol（scramble）。各開始点から least_squares（trf、既定の停止条件）。
  train の損失が最小の解を採用する。境界に張り付いた係数と、最適化の終了状態は開始点ごとに記録する（採用は変えない）。
"""
import numpy as np
import pandas as pd
from scipy import linalg
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa_vca.model import CalciumParams, predict_calcium

CA_NAMES = ("theta", "sigma", "g0", "tau_c")


# ---------------------------------------------------------------- 段階 A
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


def select_beta(states: dict, terms: dict, voltage: np.ndarray, log10_c: np.ndarray, beta_grid: list) -> tuple:
    """内側の検証で β を選ぶ。返り値：β、表（β × 外した濃度の RMSE）。"""
    concentrations = sorted(terms)
    rows = []
    for beta in beta_grid:
        for held in concentrations:
            w = solve_readout(terms, [c for c in concentrations if c != held], beta)
            error = voltage[log10_c == held] - states[held] @ w
            rows.append(dict(beta=beta, held_out=held, rmse=float(np.sqrt(np.mean(error ** 2)))))
    table = pd.DataFrame(rows)
    score = table.groupby("beta").rmse.mean()
    chosen = float(score[score == score.min()].index.max())
    return chosen, table


# ---------------------------------------------------------------- 段階 B
def _to_params(p: np.ndarray) -> CalciumParams:
    return CalciumParams(theta=p[0], sigma=np.exp(p[1]), g0=np.exp(p[2]), tau_c=np.exp(p[3]))


def _search_bounds(bounds: dict) -> tuple:
    """config の範囲 → 探索空間 (θ, log σ, log G0, log τC) の下限・上限。"""
    lower = np.array([bounds["theta"][0], np.log(bounds["sigma"][0]), np.log(bounds["g0"][0]), np.log(bounds["tau_c"][0])])
    upper = np.array([bounds["theta"][1], np.log(bounds["sigma"][1]), np.log(bounds["g0"][1]), np.log(bounds["tau_c"][1])])
    return lower, upper


def fit_calcium(voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, tau_k: float,
                bounds: dict, n_starts: int, start_seed: int) -> tuple:
    """voltage_hat：{c: V̂_c (T,)}（train の濃度）、calcium_obs (recordings, T)。返り値：採用した係数、開始点ごとの表。"""
    concentrations = sorted(voltage_hat)
    rows_of = {c: np.flatnonzero(log10_c == c) for c in concentrations}

    def residual(p):
        ca = _to_params(p)
        parts = []
        for c in concentrations:
            pred = predict_calcium(voltage_hat[c], ca, tau_k)["calcium"]
            parts.append((pred[None] - calcium_obs[rows_of[c]]).ravel())
        return np.concatenate(parts)

    lower, upper = _search_bounds(bounds)
    starts = lower + qmc.Sobol(4, scramble=True, seed=start_seed).random(n_starts) * (upper - lower)
    rows = []
    for i, start in enumerate(starts):
        result = least_squares(residual, start, bounds=(lower, upper), method="trf")
        position = (result.x - lower) / (upper - lower)          # 範囲の中の位置 0〜1
        at_bound = [name for name, z in zip(CA_NAMES, position) if z < 0.01 or z > 0.99]
        rows.append(dict(start=i, loss=float(np.mean(result.fun ** 2)), status=int(result.status), nfev=int(result.nfev),
                         at_bound=";".join(at_bound), **vars(_to_params(result.x))))
    table = pd.DataFrame(rows)
    best = table.loc[table.loss.idxmin()]
    return CalciumParams(**{k: float(best[k]) for k in CA_NAMES}), table
