"""H2 の山の誤差の追加の点検（docs/explanatory_models_plan.md 第 3 版 6 節。利用者が承認 2026-12-07）。

対象：main_r3 対 kq_zero_r3、10⁻⁶ の V の山の誤差 P[f, s] = |max_{k∈200..239} V̂ − max V̄_eval| / d（coupled_judgment.peak_error と同じ）。
    Fig1D（231132）、Fig5AB 案 A（152645）・案 B（153303）。保存予測だけを使い、当てはめ直しはしない。
点検：
    6.1 観測と予測に同じガウス平滑化（σ = 0.1 s = 2 フレーム、mode "reflect"、truncate 4.0）をかけた P。平滑化しない値と並べる。窓・定義・分母 d は変えない。
    6.2 記録 1 本抜き：評価側の記録を 1 本ずつ抜いて評価平均を作り直し、P・δ_P・判定を計算し直す（coupled_judgment.leave_one_out と同じ作り方）。
    6.3 収束した仕事だけ：main と kq_zero の両方が met の (fold, seed) の組だけで ΔP を作る。δ_P は全仕事の値（参考）。
判定は既存の共通の基準（coupled_judgment.evaluate_pair・judge_scope）と、既存の判定の関門の結果（hypothesis_verdicts.csv）。新しい採否の基準にはしない。

配列：予測 V̂ (F, S, 5, 600)、評価平均 (F, 5, 600)、P・ΔP (F, S)。

使い方（リポジトリの直下で）：
    python h2_peak_checks.py
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import coupled_judgment as cj
import fig5_data
from awa_vca import data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from beta_scale_check import ALL_C, FOUR_INDEX

RUN_NAME = "h2_peak_checks"
CASES = {
    "Fig1D": ("results/2026-12-03/coupled_evaluation/231132", "configs/coupled_judgment.json", "results/2026-12-04/coupled_judgment/014927/hypothesis_verdicts.csv"),
    "Fig5AB_case_a": ("results/2026-12-04/fig5_coupled_evaluation/152645", "configs/fig5_coupled_judgment.json", "results/2026-12-04/fig5_coupled_judgment/154015/case_a/hypothesis_verdicts.csv"),
    "Fig5AB_case_b": ("results/2026-12-04/fig5_coupled_evaluation/153303", "configs/fig5_coupled_judgment.json", "results/2026-12-04/fig5_coupled_judgment/154015/case_b/hypothesis_verdicts.csv"),
}
MAIN, OPPONENT = "main_r3", "kq_zero_r3"
SIGMAS = {"none": 0, "sigma0.1": 2}      # フレーム


# ---------------------------------------------------------------- 山の誤差
def smooth(x: np.ndarray, sigma: int) -> np.ndarray:
    """時間の軸（最後の軸）に v_metric_plan の仕様のガウス平滑化。sigma = 0 なら元のまま。"""
    if sigma == 0:
        return x
    return gaussian_filter1d(x, sigma, axis=-1, mode="reflect", truncate=4.0)


def peak_error(v_hat: np.ndarray, eval_mean_v: np.ndarray, d_v: np.ndarray, peak: dict, sigma: int) -> np.ndarray:
    """P[f, s] = |max V̂ − max V̄_eval| / d（窓 start〜stop−1、濃度 log10_c）。平滑化は観測・予測の 600 フレームに同じようにかける。d は変えない。"""
    frames, c = slice(peak["start"], peak["stop"]), ALL_C.index(peak["log10_c"])
    d_index = [ALL_C[i] for i in FOUR_INDEX].index(peak["log10_c"])
    predicted = smooth(v_hat[:, :, c], sigma)[:, :, frames].max(axis=-1)
    observed = smooth(eval_mean_v[:, c], sigma)[:, frames].max(axis=-1)
    return np.abs(predicted - observed[:, None]) / d_v[:, d_index][:, None]


def delta_peak(v_main: np.ndarray, v_opp: np.ndarray, eval_mean_v: np.ndarray, d_v: np.ndarray, peak: dict, sigma: int) -> np.ndarray:
    """ΔP[f, s] = P_main − P_kq_zero（負なら main が良い）。"""
    return peak_error(v_main, eval_mean_v, d_v, peak, sigma) - peak_error(v_opp, eval_mean_v, d_v, peak, sigma)


# ---------------------------------------------------------------- 点検
def full_row(delta: np.ndarray, sets: np.ndarray, config: dict, gate: tuple) -> dict:
    """全仕事・全記録での判定（既存の evaluate_pair と関門）。"""
    row = cj.evaluate_pair(delta, sets, config)
    keep = ["delta_med_judge", "delta_p_judge", "wins_judge", "set_neg_judge", "label_judge", "label_all", "label_wins_11", "label_wins_14"]
    return dict({k: row[k] for k in keep}, label=cj.gated(row["label_judge"], *gate))


def leave_one_out_rows(v_main: np.ndarray, v_opp: np.ndarray, run: dict, inputs: dict, sets: np.ndarray, config: dict, gate: tuple, sigma: int, full_label: str) -> list:
    """評価側の記録を 1 本ずつ抜き、その記録を持つ fold の評価平均 V を作り直して判定する。δ_P も作り直す。"""
    rows = []
    for rid in sorted({rid for rec in inputs["records"] for rid in rec["eval_ids"]}):
        mean_v = run["eval_mean_v"].copy()
        for f, rec in enumerate(inputs["records"]):
            if rid in rec["eval_ids"]:
                i = rec["eval_ids"].index(rid)
                mean_v[f] = cj.means_without(rec["eval_v"], rec["eval_c"], i)
                c = int(rec["eval_c"][i])
        row = full_row(delta_peak(v_main, v_opp, mean_v, run["d_v"], config["peak"], sigma), sets, config, gate)
        rows.append(dict(record_id=rid, log10_c=c, **row, label_full=full_label, changed=row["label"] != full_label))
    return rows


def met_cells(run: dict, group: str) -> np.ndarray:
    """group の仕事の met (F, S) bool（既存の収束の判定）。"""
    jobs = run["jobs"].loc[cj.group_cells(run, group).ravel()]
    if jobs.met.isna().any():
        raise ValueError(f"{group} に met の無い仕事がある")
    return jobs.met.astype(bool).to_numpy().reshape(cj.group_cells(run, group).shape)


def converged_row(delta: np.ndarray, pair_ok: np.ndarray, sets: np.ndarray, config: dict, delta_p_full: float) -> dict:
    """両方が met の (f, s) だけの ΔX̄[f]（残った seed の平均）。組の無い fold は除く。基準は既存のまま、δ_P は全仕事の値。"""
    judge = np.isin(sets, config["judge_split_sets"])
    has = pair_ok.any(axis=1)
    keep = judge & has
    x = np.array([delta[f][pair_ok[f]].mean() for f in np.flatnonzero(keep)])
    rules = config["criteria"]["judge"]
    scope = cj.judge_scope(x, sets[keep], delta_p_full, rules["min_wins"], rules["min_sets"])
    return dict(n_pairs_kept=int(pair_ok[judge].sum()), n_pairs_dropped=int((~pair_ok[judge]).sum()), n_folds_kept=int(keep.sum()), n_folds_dropped=int((judge & ~has).sum()),
                delta_med_judge=float(np.median(x)), delta_p_full=delta_p_full, wins_judge=scope["wins"], set_neg_judge=scope["set_neg"], label_judge=scope["label"])


def model_medians(p: np.ndarray, met: np.ndarray, judge: np.ndarray) -> dict:
    """対応をそろえない参考：判定の fold の全仕事と met の仕事だけの P の中央値と件数。"""
    cells = p[judge]
    ok = met[judge]
    return dict(p_median_all=float(np.median(cells)), n_all=int(cells.size), p_median_met=float(np.median(cells[ok])), n_met=int(ok.sum()))


def case_tables(case: str, folder: str, config_path: str, verdicts: str) -> dict:
    with open(config_path) as f:
        config = json.load(f)
    run = cj.read_run(folder)
    inputs = cj.read_inputs(run) if case == "Fig1D" else fig5_data.read_inputs(run)
    v = pd.read_csv(verdicts)
    h2 = v[(v.hypothesis == "H2") & (v.main == MAIN)].iloc[0]
    gate = (bool(h2.gate_ok_main), bool(h2.gate_ok_opponent))
    sets = np.array([key[0] for key in run["keys"]])
    judge = np.isin(sets, config["judge_split_sets"])
    v_main, v_opp = cj.group_predictions(run, MAIN)[0], cj.group_predictions(run, OPPONENT)[0]
    met = {MAIN: met_cells(run, MAIN), OPPONENT: met_cells(run, OPPONENT)}
    out = dict(full=[], loo=[], loo_summary=[], converged=[], models=[])
    for version, sigma in SIGMAS.items():
        head = dict(case=case, version=version)
        delta = delta_peak(v_main, v_opp, run["eval_mean_v"], run["d_v"], config["peak"], sigma)
        full = full_row(delta, sets, config, gate)
        out["full"].append(dict(head, **full))
        loo = pd.DataFrame(leave_one_out_rows(v_main, v_opp, run, inputs, sets, config, gate, sigma, full["label"]))
        out["loo"].append(loo.assign(**head))
        out["loo_summary"].append(dict(head, n_records=len(loo), n_changed=int(loo.changed.sum()), labels=" / ".join(f"{k} {n}" for k, n in loo.label.value_counts().items()),
                                       delta_med_min=float(loo.delta_med_judge.min()), delta_med_max=float(loo.delta_med_judge.max()),
                                       wins_min=int(loo.wins_judge.min()), wins_max=int(loo.wins_judge.max()), delta_p_min=float(loo.delta_p_judge.min()), delta_p_max=float(loo.delta_p_judge.max())))
        out["converged"].append(dict(head, **converged_row(delta, met[MAIN] & met[OPPONENT], sets, config, full["delta_p_judge"])))
        for group, vh in ((MAIN, v_main), (OPPONENT, v_opp)):
            p = peak_error(vh, run["eval_mean_v"], run["d_v"], config["peak"], sigma)
            out["models"].append(dict(head, group=group, **model_medians(p, met[group], judge)))
    return {name: (pd.concat(rows, ignore_index=True) if name == "loo" else pd.DataFrame(rows)) for name, rows in out.items()}


# ---------------------------------------------------------------- 報告
def code_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def write_report(out: str, tables: dict) -> None:
    lines = [
        "# H2 の山の誤差の追加の点検（感度の点検。記述）",
        "",
        "- 計画：docs/explanatory_models_plan.md 第 3 版 6 節（利用者が承認 2026-12-07）。設定は結果を見る前に固定した。設定と入力の sha256 は config.json。",
        "- 対象：main_r3 対 kq_zero_r3、10⁻⁶ の V の山の誤差（フレーム 200〜239、|max V̂ − max V̄_eval| / d）。保存予測だけを使い、当てはめ直しはしていない。",
        "- 判定は既存の共通の基準と関門の結果を使った。既存の主の評価（平滑化しない値）を置き換えない。新しい採否の基準にはしない。",
        "- sigma0.1：観測と予測の 600 フレームに、同じガウス平滑化（σ = 0.1 s、mode reflect、truncate 4.0）をかけた。分母 d・窓・定義は変えていない。",
        "  平滑化は 4.5 Hz を含む速い成分への感度を下げる（4.5 Hz の振幅は約 0.02 倍）。4.5 Hz を雑音と認定したわけではない。",
        "- ΔX = P_main − P_kq_zero（負なら main が良い）。判定の 16 fold（split_set 2〜5）。",
        "",
        "## 全仕事・全記録（平滑化しない値が既存の値）",
        "",
        markdown_table(tables["full"]),
        "",
        "## 記録 1 本抜き（評価平均を作り直し、δ_P も作り直す。当てはめ直しなし）",
        "",
        markdown_table(tables["loo_summary"]),
        "",
        "- n_changed：全記録での判定から変わった記録の数。記録ごとの値は loo.csv。",
        "",
        "## 収束した仕事だけ（main と kq_zero の両方が met の (fold, seed) の組。補足）",
        "",
        markdown_table(tables["converged"]),
        "",
        "- δ_P は全仕事の値（seed の組が欠けるため。参考）。組が残らない fold は除いた（n_folds_dropped）。",
        "",
        "## モデルごとの山の誤差の中央値（対応をそろえない参考）",
        "",
        markdown_table(tables["models"]),
        "",
        "## 読み",
        "",
        "（統合の文書に反映するときに追記する）",
        "",
    ]
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))


def main() -> int:
    with run_folder(RUN_NAME, "H2 の山の誤差の追加の点検（同じ平滑化 σ 0.1 s・記録 1 本抜き・収束した仕事だけ）") as out:
        parts = [case_tables(case, *paths) for case, paths in CASES.items()]
        tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in parts[0]}
        for name, table in tables.items():
            table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        sha256 = {path: data.file_sha256(path) for path in ["h2_peak_checks.py", "coupled_judgment.py", "fig5_data.py"]}
        for folder, config_path, verdicts in CASES.values():
            sha256[config_path] = data.file_sha256(config_path)
            sha256[verdicts] = data.file_sha256(verdicts)
            for name in ("jobs.csv", "predictions.npz", "folds.npz"):
                sha256[f"{folder}/{name}"] = data.file_sha256(os.path.join(folder, name))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(code_commit=code_commit(), cases=CASES, main=MAIN, opponent=OPPONENT, sigmas=SIGMAS, smoothing="gaussian_filter1d mode=reflect truncate=4.0", sha256=sha256),
                      f, indent=1, ensure_ascii=False)
        write_report(out, tables)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
