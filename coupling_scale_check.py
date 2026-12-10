"""結合モデルの強さの係数のスケールの確認（保存済みの本評価の係数と予測を数えるだけ。当てはめ・時系列の再計算はしない）。

外部レビューの指摘（2026-12-09）を確かめる：
- κ_q = k_q E、γ_z = g_z E τ_z は A_T でそろえていないので、V への寄与 κ_q (1 − v/E) Δm・γ_z (1 − v/E) Δm は
  絶対の大きさ（%ΔF/F0）になり、上限 10 の効き方が A_T（Fig1D 約 2.6、Fig5AB 約 1.0）で変わる。χ_zm は無次元。
- ブレーキの向きの反転（z < 0 で −g_z z > 0）の上界。m_k ≥ 0 なので Δm ≥ −m_rest、v < E なら
  q_k ≥ −(E − v_min) m_rest、z は 0 から始まる凸結合の再帰なので z ≥ τ_z min(0, q_min)。よって
      反転の上界 / A_T = γ_z m_rest (1 − v_min/E) / A_T，  負の流入の上界 / A_T = m_rest (E − v_min) / A_T。
  v_min は保存済みの予測 V̂（5 濃度 × 600 フレーム）の最小。上界の前提 max V̂ < E は仕事ごとに確かめる。
- 事前に固定した分かれ目：反転の上界 / A_T の最大が全パネルで 0.05 未満なら、z の時系列の再計算（③B）は行わない。

対象：判定の 16 fold（split_set 2〜5）× seed 5 の全群。代表解は本評価の規則（best_met）。
使い方：python coupling_scale_check.py
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from awa_vca.check_folder import run_folder

RUNS = {"Fig1D": "results/2026-12-03/coupled_evaluation/231132",
        "Fig5AB_case_A": "results/2026-12-04/fig5_coupled_evaluation/152645",
        "Fig5AB_case_B": "results/2026-12-04/fig5_coupled_evaluation/153303"}
JUDGE_SETS = (2, 3, 4, 5)
REVERSAL_LIMIT = 0.05


def load(panel: str, folder: str) -> pd.DataFrame:
    """jobs.csv の判定の仕事に、係数（物理の値）・A_T = E/2・予測の max/min V̂ を足す。返り値：仕事 1 行。"""
    jobs = pd.read_csv(os.path.join(folder, "jobs.csv"))
    v_hat = np.load(os.path.join(folder, "predictions.npz"))["v_hat"]  # (仕事, 5, 600)、jobs.csv と同じ順
    if len(v_hat) != len(jobs):
        raise ValueError(f"{folder}: 予測 {len(v_hat)} 行と jobs.csv {len(jobs)} 行が違う")
    jobs["v_max"] = v_hat.max(axis=(1, 2))
    jobs["v_min"] = v_hat.min(axis=(1, 2))
    jobs = jobs[jobs.split_set.isin(JUDGE_SETS) & ~jobs.model.isin(["tandem", "filter"])].copy()
    coefficients = pd.DataFrame([json.loads(c) for c in jobs.coefficients], index=jobs.index)
    jobs = jobs.join(coefficients)
    jobs.insert(0, "panel", panel)
    jobs["a_t"] = jobs.e / 2.0
    if not np.isfinite(jobs[["v_max", "v_min", "e"]].to_numpy()).all():
        raise ValueError(f"{folder}: 非有限の予測か E がある")
    return jobs


def derived(jobs: pd.DataFrame) -> pd.DataFrame:
    """A_T でそろえた強さ、θ/A_T、反転と負の流入の上界（式は冒頭の docstring）。"""
    out = jobs.copy()
    out["at_high"] = out.at_bound.fillna("").astype(str)
    out["kappa_q_over_at"] = out.kappa_q / out.a_t
    out["gamma_z_over_at"] = out.get("gamma_z", np.nan) / out.a_t
    out["theta_over_at"] = -out.s * np.log(out.m_rest / (1.0 - out.m_rest)) / out.a_t
    out["v_max_over_e"] = out.v_max / out.e
    out["v_min_over_at"] = out.v_min / out.a_t
    out["reversal_bound"] = out.get("gamma_z", np.nan) * out.m_rest * (1.0 - out.v_min / out.e) / out.a_t
    out["negative_influx_bound"] = out.m_rest * (out.e - out.v_min) / out.a_t
    return out


def high_fraction(rows: pd.DataFrame, name: str) -> float:
    """at_bound に「name:high」がある仕事の割合（本評価の境界の判定、許容 0.01）。"""
    return float(rows.at_high.str.contains(f"{name}:high", regex=False).mean())


def summarize(rows: pd.DataFrame) -> dict:
    """群ごとの要約。中央値・90 % 点・最大・最小と、上限に張り付いた割合。"""
    q = lambda col, p: float(np.nanquantile(rows[col], p))
    summary = dict(n=len(rows), a_t=q("a_t", 0.5),
                   kappa_q_over_at_median=q("kappa_q_over_at", 0.5), kappa_q_high=high_fraction(rows, "kappa_q"),
                   m_rest_median=q("m_rest", 0.5), m_rest_p90=q("m_rest", 0.9), m_rest_max=q("m_rest", 1.0),
                   theta_over_at_min=q("theta_over_at", 0.0), theta_over_at_median=q("theta_over_at", 0.5), theta_over_at_max=q("theta_over_at", 1.0),
                   v_max_over_e_max=q("v_max_over_e", 1.0), v_min_over_at_min=q("v_min_over_at", 0.0),
                   negative_influx_bound_max=q("negative_influx_bound", 1.0))
    if rows.gamma_z.notna().any():
        summary.update(gamma_z_over_at_median=q("gamma_z_over_at", 0.5), gamma_z_high=high_fraction(rows, "gamma_z"),
                       chi_zm_median=q("chi_zm", 0.5), chi_zm_high=high_fraction(rows, "chi_zm"),
                       gamma_z_gt_kappa_q=float((rows.gamma_z > rows.kappa_q).mean()),
                       reversal_bound_median=q("reversal_bound", 0.5), reversal_bound_p90=q("reversal_bound", 0.9),
                       reversal_bound_max=q("reversal_bound", 1.0), reversal_over_limit=int((rows.reversal_bound >= REVERSAL_LIMIT).sum()))
    if "gamma_n" in rows and rows.gamma_n.notna().any():
        summary.update(gamma_n_median=q("gamma_n", 0.5), gamma_n_high=high_fraction(rows, "gamma_n"),
                       chi_n_median=q("chi_n", 0.5), chi_n_high=high_fraction(rows, "chi_n"))
    return summary


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> None:
    jobs = pd.concat([derived(load(panel, folder)) for panel, folder in RUNS.items()], ignore_index=True)
    if (jobs.v_max_over_e >= 1.0).any():
        raise ValueError("max V̂ ≥ E の仕事がある：反転の上界の前提が成り立たない")
    summary = pd.DataFrame([dict(panel=p, group=g, **summarize(rows)) for (p, g), rows in jobs.groupby(["panel", "group"], sort=False)])
    with run_folder("coupling_scale_check", "結合モデルの強さの係数のスケール（κ_q・γ_z が A_T でそろっていないこと）と、ブレーキの反転の上界を、保存済みの係数で確かめる") as out:
        columns = ["panel", "group", "model", "split_set", "outer_fold", "seed", "a_t", "e", "kappa_q", "gamma_z", "chi_zm", "gamma_n", "chi_n",
                   "m_rest", "s", "at_high", "kappa_q_over_at", "gamma_z_over_at", "theta_over_at", "v_max_over_e", "v_min_over_at",
                   "reversal_bound", "negative_influx_bound"]
        jobs[[c for c in columns if c in jobs]].to_csv(os.path.join(out, "jobs_scale.csv"), index=False)
        summary.to_csv(os.path.join(out, "summary.csv"), index=False)
        large_m_rest = jobs[jobs.m_rest > 0.1][["panel", "group", "split_set", "outer_fold", "seed", "m_rest", "s", "theta_over_at", "j_v", "j_ca"]]
        large_m_rest.to_csv(os.path.join(out, "large_m_rest.csv"), index=False)
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(runs=RUNS, judge_sets=JUDGE_SETS, reversal_limit=REVERSAL_LIMIT, argv=sys.argv,
                           script_sha256=sha256(__file__),
                           inputs_sha256={p: {n: sha256(os.path.join(d, n)) for n in ("jobs.csv", "predictions.npz")} for p, d in RUNS.items()}),
                      f, ensure_ascii=False, indent=1)
        print(summary.to_string())
        print(f"m_rest > 0.1 の仕事：{len(large_m_rest)}")
        print(f"出力：{out}")


if __name__ == "__main__":
    main()
