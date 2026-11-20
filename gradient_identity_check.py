"""勾配の対応 J_aggᵀ r_agg = Jᵀ r の補足検算（ca_aggregated_check.py の後に追加。事後の確認）。

ca_aggregated_check.py では、2 つの残差をそれぞれ差分したので、相対差が 3〜5e−9 になり、事前の基準 1e−9 を超えた。
ここでは予測の差分 dŷ_c（feasible、h = 1e−5）を 1 回だけ作り、両方の積に同じ dŷ_c を使う。
    Jᵀ r        = Σ_c dŷ_cᵀ Σ_{i∈c} (ŷ_c − y_i)
    J_aggᵀ r_agg = Σ_c n_c dŷ_cᵀ (ŷ_c − ȳ_c)
両者が一致すれば、超過分は残差の差分の丸め誤差で、恒等式そのものは成り立つ。最適化はしない。test は読まない。

使い方（リポジトリの根から）:
    python gradient_identity_check.py
"""
import os

import numpy as np
import pandas as pd

from awa_vca import model, output, train
from ca_local_diagnostics import NAMES, PRIMARY_STEP, RUNS, load_solution, load_train_data


def prediction_derivatives(solution: dict, p: np.ndarray, lower: np.ndarray, upper: np.ndarray, concentrations: list) -> dict:
    """{c: dŷ_c (4, 600)}。上限まで h 未満の座標は後退差分、他は中心差分（下限に近い座標は無い）。"""
    def predict(q):
        ca = train._to_params(q)
        return {c: model.predict_calcium(solution["voltage"][c], ca, solution["tau_k"])["calcium"] for c in concentrations}
    if np.any(p - lower < PRIMARY_STEP):
        raise ValueError("下限に近い座標がある（この検算は想定していない）")
    columns = {c: [] for c in concentrations}
    for j in range(len(p)):
        e = np.zeros_like(p)
        e[j] = PRIMARY_STEP
        if upper[j] - p[j] < PRIMARY_STEP:
            a, b, width = predict(p), predict(p - e), PRIMARY_STEP
        else:
            a, b, width = predict(p + e), predict(p - e), 2 * PRIMARY_STEP
        for c in concentrations:
            columns[c].append((a[c] - b[c]) / width)
    return {c: np.array(v) for c, v in columns.items()}, predict(p)


def main():
    with output.run_folder("gradient_identity_check", "勾配の対応 J_aggᵀr_agg = Jᵀr の補足検算（同じ dŷ を使う、最適化なし）") as folder:
        build(folder)


def build(folder: str) -> None:
    calcium, log10_c = load_train_data()
    concentrations = sorted(set(log10_c))
    rows = []
    for name, run_path in RUNS.items():
        s = load_solution(run_path)
        d, base = prediction_derivatives(s, s["p"], s["lower"], s["upper"], concentrations)
        g_individual = sum(d[c] @ (base[c][None] - calcium[log10_c == c]).sum(0) for c in concentrations)
        g_aggregated = sum((log10_c == c).sum() * (d[c] @ (base[c] - calcium[log10_c == c].mean(0))) for c in concentrations)
        rel = float(np.max(np.abs(g_aggregated - g_individual)) / np.max(np.abs(g_individual)))
        rows.append(dict(model=name, relative_max_diff=rel, within_1e9=rel <= 1e-9,
                         **{f"grad_individual_{k}": float(v) for k, v in zip(NAMES, g_individual)},
                         **{f"grad_aggregated_{k}": float(v) for k, v in zip(NAMES, g_aggregated)}))
    pd.DataFrame(rows).to_csv(os.path.join(folder, "gradient_identity.csv"), index=False)
    print(folder)
    print(pd.DataFrame(rows)[["model", "relative_max_diff", "within_1e9"]].to_string())


if __name__ == "__main__":
    main()
