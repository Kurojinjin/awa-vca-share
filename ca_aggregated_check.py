"""集約残差による照合。保存済みの採用解（pilot・search_selected）を開始点に、train だけで 1 回ずつ最適化する。

使い方（リポジトリの根から）:
    python ca_aggregated_check.py

集約残差（濃度 c ごと、600 フレーム）:
    r_c^agg(p) = √n_c (ŷ_c(p) − ȳ_c)          ȳ_c は train の個体平均。concat で (4 · 600 = 2 400,)
    Σ (r^agg)² = Σ r² − within                  within は p に依らない → 最小点・勾配・JᵀJ は元の残差と同じ
手順:
  1. 保存解 p* で、目的関数の差・勾配・JᵀJ・特異値の対応を検算する（差分は feasible、h = 1e−5。基準は相対差 ≤ 1e−9）
  2. 同じ bounds・同じ設定（trf、scipy の既定の停止条件）で least_squares を 1 回だけ走らせる。開始点は p*
  3. final cost、停止理由、optimality、係数、train の予測の差を保存する
test は読まない。保存済みの checkpoint・結果は変更しない。多開始点や bounds の拡張はしない。
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.optimize._lsq.common import make_strictly_feasible

from awa_vca import model, output, train
from ca_local_diagnostics import NAMES, PRIMARY_STEP, RUNS, jacobian, load_solution, load_train_data, make_residual

AGREEMENT_TOLERANCE = 1e-9


def make_aggregated_residual(solution: dict, calcium: np.ndarray, log10_c: np.ndarray):
    concentrations = sorted(set(log10_c))
    means = {c: calcium[log10_c == c].mean(0) for c in concentrations}
    weights = {c: np.sqrt((log10_c == c).sum()) for c in concentrations}

    def residual(p: np.ndarray) -> np.ndarray:
        ca = train._to_params(p)
        return np.concatenate([weights[c] * (model.predict_calcium(solution["voltage"][c], ca, solution["tau_k"])["calcium"]
                                             - means[c]) for c in concentrations])
    return residual


def train_predictions(solution: dict, p: np.ndarray, concentrations: list) -> np.ndarray:
    """train の各濃度の Ca 予測 (4, 600)。"""
    ca = train._to_params(p)
    return np.array([model.predict_calcium(solution["voltage"][c], ca, solution["tau_k"])["calcium"] for c in concentrations])


def relative(a, b) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main():
    with output.run_folder("ca_aggregated_check", "集約残差 √n_c(予測 − 条件平均) での照合と 1 回の最適化（train のみ）") as folder:
        build(folder)


def build(folder: str) -> None:
    calcium, log10_c = load_train_data()
    concentrations = sorted(set(log10_c))
    within = sum(float(((calcium[log10_c == c] - calcium[log10_c == c].mean(0)) ** 2).sum()) for c in concentrations)
    check_rows, fit_rows, param_rows = [], [], []
    for name, run_path in RUNS.items():
        s = load_solution(run_path)
        p0, lower, upper = s["p"], s["lower"], s["upper"]
        r_ind = make_residual(s, calcium, log10_c)
        r_agg = make_aggregated_residual(s, calcium, log10_c)

        # 1. 検算
        ri, ra = r_ind(p0), r_agg(p0)
        Ji = jacobian(r_ind, p0, lower, upper, PRIMARY_STEP, "feasible")
        Ja = jacobian(r_agg, p0, lower, upper, PRIMARY_STEP, "feasible")
        checks = {
            "Σ(r_agg)² と Σr² − within": (float(ra @ ra), float(ri @ ri) - within),
            "J_aggᵀ r_agg と Jᵀ r": (Ja.T @ ra, Ji.T @ ri),
            "J_aggᵀ J_agg と Jᵀ J": (Ja.T @ Ja, Ji.T @ Ji),
            "特異値 J_agg と J": (np.linalg.svd(Ja, compute_uv=False), np.linalg.svd(Ji, compute_uv=False)),
        }
        for label, (a, b) in checks.items():
            rel = relative(np.atleast_1d(a), np.atleast_1d(b))
            check_rows.append(dict(model=name, check=label, relative_max_diff=rel, within_tolerance=rel <= AGREEMENT_TOLERANCE,
                                   aggregated=np.array2string(np.atleast_1d(a).ravel()[:4], precision=10),
                                   individual=np.array2string(np.atleast_1d(b).ravel()[:4], precision=10)))

        # 2. 1 回だけの最適化（開始点は保存解。trf は境界上の開始点を内側へずらす）
        actual_start = make_strictly_feasible(p0, lower, upper)
        result = least_squares(r_agg, p0, bounds=(lower, upper), method="trf")
        p1 = result.x

        # 3. 保存
        pred0, pred1 = train_predictions(s, p0, concentrations), train_predictions(s, p1, concentrations)
        mse0, mse1 = float(np.mean(r_ind(p0) ** 2)), float(np.mean(r_ind(p1) ** 2))
        position = (p1 - lower) / (upper - lower)
        fit_rows.append(dict(model=name, status=int(result.status), message=result.message, success=bool(result.success),
                             nfev=int(result.nfev), njev=int(result.njev) if result.njev is not None else np.nan,
                             optimality=float(result.optimality),
                             start_cost_aggregated=0.5 * float(ra @ ra), final_cost_aggregated=float(result.cost),
                             cost_change=float(result.cost) - 0.5 * float(ra @ ra),
                             saved_individual_mse=mse0, new_individual_mse=mse1, individual_mse_change=mse1 - mse0,
                             individual_rmse_change=np.sqrt(mse1) - np.sqrt(mse0),
                             train_prediction_max_abs_diff=float(np.abs(pred1 - pred0).max()),
                             train_prediction_rmse_diff=float(np.sqrt(np.mean((pred1 - pred0) ** 2))),
                             active_mask=" ".join(str(int(a)) for a in result.active_mask),
                             at_bound=";".join(k for k, z in zip(NAMES, position) if z < 0.01 or z > 0.99),
                             start_shift_by_scipy=float(np.max(np.abs(actual_start - p0)))))
        for j, k in enumerate(NAMES):
            param_rows.append(dict(model=name, parameter=k, saved=float(p0[j]), scipy_start=float(actual_start[j]),
                                   new=float(p1[j]), change=float(p1[j] - p0[j]), grad_at_end=float(result.grad[j]),
                                   lower=float(lower[j]), upper=float(upper[j])))
        for key, value in vars(train._to_params(p1)).items():
            param_rows.append(dict(model=name, parameter=f"{key}（元の尺度）", saved=float(vars(train._to_params(p0))[key]),
                                   new=float(value), change=float(value - vars(train._to_params(p0))[key])))

    pd.DataFrame(check_rows).to_csv(os.path.join(folder, "identity_checks.csv"), index=False)
    pd.DataFrame(fit_rows).to_csv(os.path.join(folder, "single_fit.csv"), index=False)
    pd.DataFrame(param_rows).to_csv(os.path.join(folder, "parameters.csv"), index=False)
    print(folder)


if __name__ == "__main__":
    main()
