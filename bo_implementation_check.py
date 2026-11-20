"""BO の探索ループの実装確認（docs/search_comparison_plan.md 第 3 版 3 節）。BO が Sobol に勝つことは合格条件にしない。

使い方（リポジトリの根から）:
    python bo_implementation_check.py

経路 1（恒等変換）：4 次元 Hartmann 関数 h(z)（負の値をとる）を、y = h のまま最小化する
経路 2（対数変換）：正の人工関数 g(z) = h(z) + 3.5（最小は約 0.37）を、y = log g で最小化する
各経路で n0 = 16、N = 48、反復 3 回。共通の初期点 → Sobol 継続 → BO の順に、search_compare.py と同じ関数で回す。
合格条件：全評価が終わる、記録の列がそろう、BO の点が重複しない、最良値が単調に減る、経路 2 で g = exp(y) が成り立つ。
4 次元 Hartmann：h(z) = (1.1 − Σ_i α_i exp(−Σ_j A_ij (z_j − P_ij)²)) / 0.839（Picheny et al. 2013。6 次元版の最初の 4 列）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"                     # numpy を読む前に BLAS を 1 スレッドにする

import numpy as np
import pandas as pd

from awa_vca import bo, output
from search_compare import N_INITIAL, run_bo, run_fixed, sobol_unit

ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
A = np.array([[10, 3, 17, 3.5], [0.05, 10, 17, 0.1], [3, 3.5, 1.7, 10], [17, 8, 0.05, 10]])
P = 1e-4 * np.array([[1312, 1696, 5569, 124], [2329, 4135, 8307, 3736], [2348, 1451, 3522, 2883], [4047, 8828, 8732, 5743]])
SHIFT = 3.5
BUDGET = 48
REPLICATES = [1, 2, 3]


def hartmann4(z: np.ndarray) -> float:
    return float((1.1 - np.sum(ALPHA * np.exp(-np.sum(A * (z - P) ** 2, axis=1)))) / 0.839)


def identity(f: np.ndarray) -> np.ndarray:
    return f


def run_path(folder: str, name: str, objective, transform) -> pd.DataFrame:
    path_folder = os.path.join(folder, name)
    os.makedirs(path_folder)
    for s in REPLICATES:
        sequence = sobol_unit(s, BUDGET)
        shared = run_fixed(path_folder, s, "shared", sequence[:N_INITIAL], objective, 1)
        run_fixed(path_folder, s, "sobol", sequence[N_INITIAL:], objective, N_INITIAL + 1)
        run_bo(path_folder, s, shared, objective, transform, BUDGET, random_state=s, pool_seed_base=s)
    return pd.read_csv(os.path.join(path_folder, "evaluations.csv"))


def checks(name: str, evaluations: pd.DataFrame, positive: bool) -> list:
    rows = []
    for s in REPLICATES:
        e = evaluations[evaluations.replicate == s]
        for arm in ("bo", "sobol"):
            t = pd.concat([e[e.arm == "shared"], e[e.arm == arm]]).sort_values("n")
            best = t.f.cummin().to_numpy()
            z = t[[f"z{j}" for j in range(4)]].to_numpy()
            distances = np.linalg.norm(z[:, None] - z[None], axis=2) + np.eye(len(z))
            rows.append(dict(path=name, replicate=s, arm=arm, n_evaluations=len(t), complete=len(t) == BUDGET,
                             min_pairwise_distance=float(distances.min()), no_duplicates=bool(distances.min() >= bo.DUPLICATE_DISTANCE),
                             best_monotone=bool(np.all(np.diff(best) <= 0)), best_f=float(best[-1]),
                             all_positive=bool((t.f > 0).all()) if positive else np.nan,
                             exp_log_roundtrip=float(np.max(np.abs(np.exp(np.log(t.f)) - t.f))) if positive else np.nan))
    return rows


def main():
    with output.run_folder("bo_implementation_check", "BO の探索ループの実装確認（Hartmann 恒等変換・正の関数で対数変換）") as folder:
        build(folder)


def build(folder: str) -> None:
    identity_eval = run_path(folder, "identity_hartmann", lambda z: dict(f=hartmann4(z)), identity)
    log_eval = run_path(folder, "log_positive", lambda z: dict(f=hartmann4(z) + SHIFT), np.log)
    table = pd.DataFrame(checks("identity_hartmann", identity_eval, False) + checks("log_positive", log_eval, True))
    table.to_csv(os.path.join(folder, "checks.csv"), index=False)
    print(folder)
    print(table.to_string())
    passed = table.complete.all() and table.no_duplicates.all() and table.best_monotone.all()
    if not passed:
        raise ValueError("実装確認の合格条件を満たさない（checks.csv）")


if __name__ == "__main__":
    main()
