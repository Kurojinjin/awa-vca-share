"""最適化の量の確認（134723）の critic の指摘への追加の確認（保存結果だけ。当てはめ直しはしない。2026-12-08）。

入力：results/2026-12-08/optimization_budget_check/134723（representatives.csv、de.csv、endpoints_u.npz）、本評価の jobs.csv（Fig1D 231132、Fig5AB 案 B 153303）。
出すもの：
1. best_loss どうしの損失の改善（現状の best_loss 比、%）。7 節の基準（現状の best_met 比）と並べる補助。
2. DE だけの損失と、trf で仕上げたあとの損失の差（%）。
3. 現状と各設定の best_loss の終点の座標の距離（u 座標の max |Δu|）。損失が同じでも別の点かを見る。
4. A2 の best_loss の終点で、範囲に張り付いた係数の「外向きの勾配」= 範囲の外へ動いたときの損失 ‖f‖² の減り方（u 座標、3-point 差分）。正なら範囲を広げると損失が下がる向き。
5. 本評価で、代表解の損失が同じ仕事の開始点の最良より 1 % 以上高かった仕事の数（group ごと、判定の split_set 2〜5）。
使い方（リポジトリの直下で）：python optimization_budget_followup.py
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative

import optimization_budget_check as obc
from awa_vca import coupled_update as cu
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder

SOURCE = "results/2026-12-08/optimization_budget_check/134723"
EVALUATIONS = {"Fig1D": "results/2026-12-03/coupled_evaluation/231132", "Fig5AB_case_b": "results/2026-12-04/fig5_coupled_evaluation/153303"}
SETTINGS = ("A1", "A2", "A3", "B")


def best_loss_table(reps: pd.DataFrame, u: np.ndarray) -> pd.DataFrame:
    """問題 × 設定：best_loss の損失の改善（現状の best_loss 比、%）と、現状の best_loss の終点からの max |Δu|。"""
    best = reps[reps.rule == "best_loss"].set_index(["problem", "setting"])
    rows = []
    for (problem, setting), row in best.iterrows():
        if setting == "current":
            continue
        current = best.loc[(problem, "current")]
        rows.append(dict(panel=row.panel, problem=problem, setting=setting, gain_percent=100 * (current.loss - row.loss) / current.loss,
                         max_du=float(np.abs(u[row.endpoint] - u[current.endpoint]).max())))
    return pd.DataFrame(rows)


def de_table(reps: pd.DataFrame, de: pd.DataFrame) -> pd.DataFrame:
    """問題：DE だけの損失、trf 後の損失（B の best_loss）、差（%）。"""
    b = reps[(reps.rule == "best_loss") & (reps.setting == "B")].set_index("problem").loss
    out = de[["problem", "panel", "de_loss", "de_population_sd_max"]].copy()
    out["trf_loss"] = out.problem.map(b)
    out["de_above_trf_percent"] = 100 * (out.de_loss - out.trf_loss) / out.trf_loss
    return out


def outward_gradients(reps: pd.DataFrame, u: np.ndarray) -> pd.DataFrame:
    """A2 の best_loss の終点ごとに、張り付いた係数の外向きの勾配 = −∂L/∂u（上限）、+∂L/∂u（下限）。L = ‖f‖²。"""
    rows = []
    for p in obc.read_problems(dict(obc.FULL), obc.PANELS, False):
        rep = reps[(reps.problem == p["number"]) & (reps.setting == "A2") & (reps.rule == "best_loss")].iloc[0]
        if pd.isna(rep.at_bound):
            continue
        free2 = cu.free_indices(len(p["w_unit"]), True)
        names = [p["region"].names[i] for i in free2]
        residual = cu.make_residual(p["fit"], p["region"], free2, obc.new_tally())
        x = u[rep.endpoint][free2]
        f = residual(x)
        gradient = 2.0 * approx_derivative(residual, x, method="3-point", f0=f, bounds=(0.0, 1.0)).T @ f
        for flag in rep.at_bound.split():
            name, side = flag.split(":")
            g = gradient[names.index(name)]
            rows.append(dict(panel=p["panel"], problem=p["number"], bound=flag, loss=rep.loss, outward_gradient=-g if side == "high" else g))
    return pd.DataFrame(rows)


def representative_gap(folder: str, panel: str) -> pd.DataFrame:
    """本評価の jobs.csv：代表解の損失が開始点の最良より 1 % 以上高い仕事の数（判定の split_set 2〜5、group ごと）。"""
    jobs = pd.read_csv(f"{folder}/jobs.csv")
    jobs = jobs[jobs.start_losses.notna() & jobs.split_set.isin([2, 3, 4, 5])]
    best = jobs.start_losses.map(lambda s: np.nanmin(json.loads(s)))
    jobs = jobs.assign(gap=(jobs.fit_loss - best) / best)
    table = jobs.groupby("group").gap.agg(n_jobs="size", n_worse_1pct=lambda g: int((g > 0.01).sum()), max_gap="max").reset_index()
    return table.assign(panel=panel)


def main() -> int:
    reps = pd.read_csv(f"{SOURCE}/representatives.csv")
    de = pd.read_csv(f"{SOURCE}/de.csv")
    with np.load(f"{SOURCE}/endpoints_u.npz") as z:
        u = z[z.files[0]]
    with run_folder("optimization_budget_followup", "最適化の量の確認の critic の指摘への追加の確認（保存結果だけ）") as out:
        tables = dict(best_loss=best_loss_table(reps, u), de=de_table(reps, de), bounds=outward_gradients(reps, u),
                      representative_gap=pd.concat([representative_gap(f, p) for p, f in EVALUATIONS.items()]))
        for name, table in tables.items():
            table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        bound_summary = tables["bounds"].groupby(["panel", "bound"]).outward_gradient.agg(
            n="size", n_positive=lambda g: int((g > 0).sum()), median="median", min="min", max="max").reset_index()
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(__doc__ + f"\n入力：{SOURCE}\n\n## 結果\n\n"
                    + "1. best_loss どうしの改善（%）と座標の距離\n\n" + markdown_table(tables["best_loss"].round(4))
                    + "\n\n2. DE だけと trf 後\n\n" + markdown_table(tables["de"].round(4))
                    + "\n\n4. 張り付いた係数の外向きの勾配（A2 の best_loss）\n\n" + markdown_table(bound_summary)
                    + "\n\n5. 本評価の代表解と開始点の最良の差\n\n" + markdown_table(tables["representative_gap"].round(3)) + "\n")
        print(bound_summary.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
