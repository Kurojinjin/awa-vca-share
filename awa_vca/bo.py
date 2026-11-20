"""ベイズ最適化の部品：GP の当てはめ、期待改善量 EI、次の点の提案（docs/search_comparison_plan.md 3 節）。

座標 z ∈ [0, 1]^d（d = 4）。出力 y（本実行では log f、確認では f そのもの）を最小化する。
代理モデル：ConstantKernel × Matern(ν = 2.5、座標ごとの長さ)、alpha = 1e−10（固定）、normalize_y = True。
EI（最小化）：I = y* − μ、EI = I Φ(I/s) + s φ(I/s)（s = 0 では max(I, 0)）。μ と s は gp.predict の値で、y の尺度。
"""
import warnings

import numpy as np
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

ALPHA = 1e-10
N_RESTARTS = 5
CONSTANT_BOUNDS = (1e-3, 1e3)
LENGTH_BOUNDS = (1e-2, 1e1)
LENGTH_START = 0.3
POOL_SIZE = 32768
DUPLICATE_DISTANCE = 1e-6


def fit_gp(z: np.ndarray, y: np.ndarray, random_state: int) -> tuple:
    """z (n, d)、y (n,) → 当てはめた GP、収束警告の文のリスト。"""
    if not (np.isfinite(z).all() and np.isfinite(y).all()):
        raise ValueError("GP の入力に有限でない値がある")
    kernel = ConstantKernel(1.0, CONSTANT_BOUNDS) * Matern([LENGTH_START] * z.shape[1], LENGTH_BOUNDS, nu=2.5)
    gp = GaussianProcessRegressor(kernel, alpha=ALPHA, normalize_y=True, n_restarts_optimizer=N_RESTARTS,
                                  random_state=random_state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.fit(z, y)
    return gp, [str(w.message) for w in caught]


def expected_improvement(mean: np.ndarray, std: np.ndarray, best: float) -> np.ndarray:
    """最小化の EI。mean・std は y の尺度 (m,)。best は評価済みの y の最小値。"""
    improvement = best - mean
    ei = np.maximum(improvement, 0.0)
    positive = std > 0
    u = improvement[positive] / std[positive]
    ei[positive] = improvement[positive] * norm.cdf(u) + std[positive] * norm.pdf(u)
    return ei


def kernel_summary(gp: GaussianProcessRegressor) -> dict:
    """当てはめ後のカーネルの値と、範囲の端に当たったハイパラの名前。"""
    k = gp.kernel_
    constant, lengths = k.k1.constant_value, np.atleast_1d(k.k2.length_scale)
    at_bound = []
    if np.isclose(constant, CONSTANT_BOUNDS[0], rtol=1e-3) or np.isclose(constant, CONSTANT_BOUNDS[1], rtol=1e-3):
        at_bound.append("constant")
    for j, ell in enumerate(lengths):
        if np.isclose(ell, LENGTH_BOUNDS[0], rtol=1e-3) or np.isclose(ell, LENGTH_BOUNDS[1], rtol=1e-3):
            at_bound.append(f"length{j}")
    return dict(constant=float(constant), lengths=";".join(f"{v:.4g}" for v in lengths),
                log_marginal_likelihood=float(gp.log_marginal_likelihood_value_), at_bound=";".join(at_bound))


def choose_candidate(pool: np.ndarray, ei: np.ndarray, std: np.ndarray, z: np.ndarray) -> tuple:
    """候補点の選び方（計画 3 節で固定）。返り値：選んだ添字、規則の名前、重複で飛ばした数。

    - 通常：EI が最大の点。EI が同じ値の点が複数あれば、候補点の番号（Sobol の順）が小さい点
    - EI がすべて 0：事後の標準偏差が最大の点（同値なら番号の小さい点）。標準偏差もすべて 0 なら止める
    - 評価済みの点との距離が DUPLICATE_DISTANCE 未満の点は飛ばして次の点へ。有効な点が無ければ止める
    """
    if ei.max() > 0:
        rule, order = "max_ei", np.argsort(-ei, kind="stable")
    elif std.max() > 0:
        rule, order = "max_std_because_ei_all_zero", np.argsort(-std, kind="stable")
    else:
        raise RuntimeError("EI と事後の標準偏差がすべて 0")
    skipped = 0
    for index in order:
        if np.min(np.linalg.norm(z - pool[index], axis=1)) >= DUPLICATE_DISTANCE:
            return int(index), rule, skipped
        skipped += 1
    raise RuntimeError("有効な候補点が無い（すべて評価済みの点と重複）")


def propose(z: np.ndarray, y: np.ndarray, random_state: int, pool_seed: int) -> tuple:
    """次の点 z_next (d,) と記録（選び方の規則、EI の最大値、重複で飛ばした数、カーネル、警告）。"""
    gp, caught = fit_gp(z, y, random_state)
    pool = qmc.Sobol(z.shape[1], scramble=True, seed=pool_seed).random(POOL_SIZE)
    mean, std = gp.predict(pool, return_std=True)
    ei = expected_improvement(mean, std, float(y.min()))
    index, rule, skipped = choose_candidate(pool, ei, std, z)
    n_ties = int(np.sum(ei == ei[index])) if rule == "max_ei" else int(np.sum(std == std[index]))
    record = dict(selection_rule=rule, ei_max=float(ei.max()), ei_chosen=float(ei[index]), n_ties_at_chosen=n_ties,
                  duplicates_skipped=skipped, warnings=" | ".join(caught), **kernel_summary(gp))
    return pool[index], record
