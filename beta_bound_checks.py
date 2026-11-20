"""β の下限・上端の限定確認（2026-11-11 の指示。docs/structure_search_128_revision_plan.md 15 節）。

下限：既存の高精度の手順（solver_accuracy_check.high_precision_case）を、T128-both と S256 の「通常」ケースで、
      β = 1e−12・1e−11・1e−10 にだけ使う（seed 20261109、学習 10⁻⁸・10⁻⁶、予測 10⁻⁵）。許容 1e−6 は変えない。
      比べるもの：svd 対 高精度 ZY、高精度 XV 対 高精度 ZY（solve・eig の行も同じ手順で出るが、判断には使わない）。
上端：解き方の全確認（143635）で svd が β = 1e5（格子の上端）を選んだ 9 件の h を固定し、β = 1e5・1e6・1e7 と予測 0 で、
      内側の MSE と J（内側 3 fold × seed 2 の平均）、予測の RMS、隣の β との J の差、予測 0 との J の差を記録する。
      再最適化・候補の選択の更新・上端の自動の拡張はしない。読むのは train 4 濃度の V だけ（外側 held の V は使わない）。

使い方（複製環境、スレッド 1）:
  python beta_bound_checks.py results/2026-11-11/143635_solver_accuracy --workers 4
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import solver_accuracy_check as sc
import state_diagnostics as sd
from awa_vca import nested_selection as ns
from awa_vca.output import run_folder
from structure_search_128 import load_train

LOWER_CASES = [("T128-both", "通常", [1e-12, 1e-11, 1e-10]), ("S256", "通常", [1e-12, 1e-11, 1e-10])]
UPPER_BETAS = [1e5, 1e6, 1e7]
WINDOW = slice(200, 600)


def edge_groups(solver_folder: str) -> pd.DataFrame:
    """svd が格子の上端を選んだ (構造, ケース, 外側 fold)。beta_selection.csv の eig の行で数える（svd の選択は方法の行で同じ）。"""
    selection = pd.read_csv(os.path.join(solver_folder, "beta_selection.csv"))
    grid = json.load(open(os.path.join(solver_folder, "settings.json")))["betas"]
    top = selection[(selection.method == "eig") & (selection.index_svd == len(grid) - 1)]
    if len(top) != 9:
        raise ValueError(f"上端の選択が 9 件でない：{len(top)}")
    return top[["structure", "case", "outer"]].reset_index(drop=True)


def upper_check(task: tuple) -> list:
    """1 つの (構造, ケース, 外側 fold) で、β ごとと予測 0 の内側の MSE（seed × 内側 fold）。"""
    structure, case, outer, params, voltage, log10_c = task
    kind, n_nodes = ns.STRUCTURES[structure]
    concentrations = sorted(set(log10_c))
    train3 = [c for c in concentrations if c != outer]
    rows = []
    for seed in sd.SEEDS:
        states = ns.readout_states(kind, n_nodes, params, seed, concentrations)
        for held in train3:
            members = [c for c in train3 if c != held]
            observed = voltage[log10_c == held].mean(0)
            weights, _, _ = sc.svd_all(*sc.design(states, voltage, log10_c, members), UPPER_BETAS)
            base = dict(structure=structure, case=case, outer=outer, seed=seed, held=held)
            for beta, w in zip(UPPER_BETAS, weights):
                pred = states[held] @ w
                rows.append(dict(base, beta=beta, mse=float(np.mean((pred - observed) ** 2)),
                                 pred_rms=float(np.sqrt(np.mean(pred[WINDOW] ** 2)))))
            rows.append(dict(base, beta="zero", mse=float(np.mean(observed ** 2)), pred_rms=0.0))
    return rows


def upper_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """J = 内側 3 fold × seed 2 の平均。隣の β との差 J(β) − J(前の β)、予測 0 との差 J(β) − J(0)。"""
    out = []
    for (structure, case, outer), t in rows.groupby(["structure", "case", "outer"]):
        j_zero = t[t.beta == "zero"].mse.mean()
        previous = None
        for beta in UPPER_BETAS:
            s = t[t.beta == beta]
            j = s.mse.mean()
            out.append(dict(structure=structure, case=case, outer=outer, beta=beta, j=j, pred_rms=s.pred_rms.mean(),
                            change_from_previous=float("nan") if previous is None else j - previous, minus_zero=j - j_zero, j_zero=j_zero))
            previous = j
    return pd.DataFrame(out)


def write_report(folder: str, lower: pd.DataFrame, upper: pd.DataFrame, wall: float) -> None:
    lines = ["# β の下限・上端の限定確認（2026-11-11）", "",
             "条件：`beta_bound_checks.py` の docstring。許容（波形の相対差 1e−6）は変えていない。外側 held の V は使っていない。",
             f"実時間 {wall:.1f} s。", "", "## 下限：高精度の基準との差（予測の相対差。基準は同じ定義の 100 桁の解）", "",
             "| 構造 | β | svd 対 ZY | svd 対 XV | XV↔ZY | solve 対 XV | eig 対 XV | 50 桁 対 100 桁（ZY） | svd の高精度の残差（ZY） |",
             "|---|---|---|---|---|---|---|---|---|"]
    pick = lambda t, d, m, col="wave_rel": t[(t.definition == d) & (t.method == m)][col].iloc[0]
    for (structure, beta), t in lower.groupby(["structure", "beta"]):
        gap = t[t.definition == "XV↔ZY"].wave_rel.iloc[0]
        solve = "解けない" if bool(pick(t, "XV", "solve", "failed")) else f"{pick(t, 'XV', 'solve'):.2g}"
        lines.append(f"| {structure} | {beta:.0e} | {pick(t, 'ZY', 'svd'):.2g} | {pick(t, 'XV', 'svd'):.2g} | {gap:.2g} | {solve} | "
                     f"{pick(t, 'XV', 'eig'):.2g} | {pick(t, 'ZY', 'decimal50'):.2g} | {pick(t, 'ZY', 'svd', 'residual_high_precision'):.2g} |")
    lines += ["", "## 上端：svd が β = 1e5 を選んだ 9 件（h は固定）", "",
              "| 構造 | ケース | 外側 | β | J | 予測の RMS | J − J(前の β) | J − J(予測 0) |", "|---|---|---|---|---|---|---|---|"]
    for _, r in upper.iterrows():
        change = "—" if np.isnan(r.change_from_previous) else f"{r.change_from_previous:.3g}"
        lines.append(f"| {r.structure} | {r.case} | {r.outer:g} | {r.beta:.0e} | {r.j:.6g} | {r.pred_rms:.3g} | {change} | {r.minus_zero:.3g} |")
    lines += ["", "表：`lower_high_precision.csv`、`upper_rows.csv`、`upper_summary.csv`。"]
    open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main(solver_folder: str, workers: int) -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"{name}=1 で実行する")
    voltage, log10_c = load_train()
    groups = edge_groups(solver_folder)
    params = {(s, c): p for s, c, p in sc.random_cases()}
    upper_tasks = [(g.structure, g.case, g.outer, params[(g.structure, g.case)], voltage, log10_c) for g in groups.itertuples()]
    betas = json.load(open(os.path.join(solver_folder, "settings.json")))["betas"]
    lower_tasks = [(s, c, chosen, betas, voltage, log10_c) for s, c, chosen in LOWER_CASES]
    with run_folder("beta_bound_checks", "β の下限（T128-both・S256 の通常、1e−12〜1e−10 の高精度）と上端（1e5 を選んだ 9 件の 1e5〜1e7）の限定確認") as folder:
        start = time.perf_counter()
        with ProcessPoolExecutor(workers) as pool:
            lower_rows = pool.map(sc.high_precision_case, lower_tasks)
            upper_rows = list(pool.map(upper_check, upper_tasks))
            lower = pd.DataFrame([r for rows in lower_rows for r in rows])
        wall = time.perf_counter() - start
        upper = pd.DataFrame([r for rows in upper_rows for r in rows])
        summary = upper_summary(upper)
        lower.to_csv(os.path.join(folder, "lower_high_precision.csv"), index=False)
        upper.to_csv(os.path.join(folder, "upper_rows.csv"), index=False)
        summary.to_csv(os.path.join(folder, "upper_summary.csv"), index=False)
        json.dump(dict(solver_folder=solver_folder, lower_cases=LOWER_CASES, upper_betas=UPPER_BETAS, seeds=sd.SEEDS,
                       wave_tolerance=sc.WAVE_TOLERANCE, wall_seconds=wall), open(os.path.join(folder, "settings.json"), "w"), indent=1)
        write_report(folder, lower, summary, wall)
        print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solver_folder")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.solver_folder, args.workers)
