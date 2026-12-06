"""χ_zm の上限を 1000 に広げた感度確認（docs/chi_zm_sensitivity_plan.md、2026-12-04 利用者が承認）。

main_r3・direct_r3 を、元の本評価と同じ点（α・input_scale）・fold・seed で当てはめ直す。変えるのは bounds.chi_zm_high（100 → 1000）だけ。
パネル：Fig1D（元 231132、点は 121543）と Fig5AB 案 B（元 153303、点は 141606）。
集計（元の本評価と、同じ fold・seed の組で比べる）：
    ΔJ_wide[f, s] = J(上限 1000) − J(上限 100)（J・J_V・J_Ca・H2 の山の誤差）。δ_P_old = 元の J の seed の組の差から、coupled_judgment.delta_p と同じ作り方。
    読み（計画書 4 節で固定）：
        変わらない = |中央値| < δ_P_old
        上限が制約 = 良くなった fold（seed 平均 < 0）が 12/16 以上 かつ 中央値 < −δ_P_old
        それ以外 = 中間（数値を並べる）
    上流：上限 1000 どうしの主 − 直接の経路の ΔJ に共通の基準（coupled_judgment.evaluate_pair）。10⁻⁹ の関門はかけない（共通の基準のラベルだけを、元と並べる）。
    当てはめ：χ_zm の分布、上限 1000 に張り付いた割合、収束、張り付いた係数の数、途中の非有限。
    帰無：判定の fold の J の中央値を、null_noise_comparison/195204 の 3 つの帰無と並べる（ラベルは出さない）。
p 値・検定・信頼区間は使わない。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python chi_zm_sensitivity.py --smoke                    動作確認（1 fold・seed 1 個・開始点 1、集計なし。scratchpad に書く）
    setsid nohup python chi_zm_sensitivity.py < /dev/null > logs/chi_zm_sensitivity.log 2>&1 &
    pkill -f chi_zm_sensitivity.py                          止める
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import copy
import json
import sys
import time

import numpy as np
import pandas as pd

import coupled_evaluation as ce
import coupled_judgment as cj
import coupled_search as cs
import fig5_coupled_evaluation as fe
import fig5_data
from awa_vca import data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "chi_zm_sensitivity"
CHI_ZM_HIGH = 1000.0
GROUPS = ("main_r3", "direct_r3")
QUANTITIES = ("J", "J_V", "J_Ca", "peak")
PANELS = [
    dict(name="fig1d", label="Fig1D", config="configs/coupled_evaluation.json", judgment="configs/coupled_judgment.json",
         search="results/2026-12-03/coupled_search/121543", original="results/2026-12-03/coupled_evaluation/231132", null_noise="fig1d"),
    dict(name="fig5_case_b", label="Fig5AB 案 B", config="configs/fig5_coupled_evaluation.json", judgment="configs/fig5_coupled_judgment.json",
         search="results/2026-12-04/fig5_coupled_search/141606", original="results/2026-12-04/fig5_coupled_evaluation/153303", null_noise="fig5_case_b"),
]
NULL_NOISE = "results/2026-12-04/null_noise_comparison/195204"
CODE_FILES = ["chi_zm_sensitivity.py", "coupled_search.py", "coupled_evaluation.py", "coupled_judgment.py", "fig5_coupled_evaluation.py", "fig5_data.py",
              "awa_vca/coupled_update.py", "awa_vca/coupled_direct.py"]


# ---------------------------------------------------------------- 当てはめ
def panel_setup(panel: dict) -> tuple:
    """元の設定で選択の表を読み（第 1 段との照合はそのまま通す）、上限だけを置き換えた設定と、2 つの group の点を返す。"""
    with open(panel["config"]) as f:
        config = json.load(f)
    if panel["name"] == "fig1d":
        selection, _ = ce.read_selection(panel["search"], config)
    else:
        selection, _ = fe.read_selection(panel["search"], config, "B")
    points = [p for p in ce.evaluation_points(selection, False) if p[1] in GROUPS]
    if sorted(p[1] for p in points) != sorted(GROUPS):
        raise ValueError(f"{panel['search']} の選択の表に {GROUPS} がそろっていない")
    wide = copy.deepcopy(config)
    wide["bounds"]["chi_zm_high"] = CHI_ZM_HIGH
    return wide, points


def fit_panel(panel: dict, out: str, processes: int, smoke: bool) -> None:
    """1 パネルの当てはめ → out/<name>/（jobs.csv・predictions.npz・folds.*・config.json、coupled_judgment.read_run で読める形）。"""
    config, points = panel_setup(panel)
    fold_keys = [(s, o) for s in config["split_sets"] for o in config["outer_folds"]]
    seeds, n_starts, max_nfev = config["seeds"], config["starts"]["n_starts"], config["fit"]["max_nfev"]
    if smoke:
        fold_keys, seeds, n_starts, max_nfev = fold_keys[:1], seeds[:1], 1, config["smoke"]["max_nfev"]
    folds = cs.read_folds(config, fold_keys) if panel["name"] == "fig1d" else fig5_data.read_folds(config, fold_keys)
    jobs = cs.make_jobs(points, fold_keys, seeds)
    context = cs.make_context(config, folds, config["e_factor"], config["beta"], n_starts, max_nfev)
    started = time.perf_counter()
    print(f"{panel['label']}：仕事 {len(jobs)} 個、プロセス {processes}", flush=True)
    results = cs.run_jobs(jobs, context, processes)
    target = os.path.join(out, panel["name"])
    os.makedirs(target)
    cs.write_outputs(target, results, folds)
    with open(os.path.join(target, "config.json"), "w") as f:
        json.dump(dict(config=config, points=[dict(model=m, group=g, point=p) for m, g, p in points], seconds_total=time.perf_counter() - started,
                       n_starts=n_starts, max_nfev=max_nfev, smoke=smoke), f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- 集計
def quantities(run: dict, group: str, judgment: dict) -> dict:
    """group の (F, S)：J・J_V・J_Ca（jobs.csv）と H2 の山の誤差。"""
    jobs = run["jobs"].loc[cj.group_cells(run, group).ravel()]
    shape = cj.group_cells(run, group).shape
    j_v, j_ca = jobs.j_v.to_numpy().reshape(shape), jobs.j_ca.to_numpy().reshape(shape)
    return dict(J=j_v + j_ca, J_V=j_v, J_Ca=j_ca, peak=cj.peak_error(cj.group_predictions(run, group)[0], run, judgment))


def change_row(old: np.ndarray, new: np.ndarray, judge: np.ndarray) -> dict:
    """元と上限 1000 の (F, S) → ΔJ_wide の分布、良くなった fold の数、δ_P_old、計画書 4 節の読み。"""
    d_bar = (new - old).mean(axis=1)[judge]
    dp_old = cj.delta_p(cj.seed_pair_diffs(old), judge)
    med = float(np.median(d_bar))
    better = int((d_bar < 0).sum())
    if abs(med) < dp_old:
        reading = "変わらない"
    elif better >= 12 and med < -dp_old:
        reading = "上限が制約"
    else:
        reading = "中間"
    q25, q75 = np.percentile(d_bar, [25, 75])
    return dict(old_median=float(np.median(old.mean(axis=1)[judge])), new_median=float(np.median(new.mean(axis=1)[judge])), delta_median=med,
                delta_q25=float(q25), delta_q75=float(q75), delta_min=float(d_bar.min()), delta_max=float(d_bar.max()), n_better=better, n_folds=int(judge.sum()),
                delta_p_old=dp_old, reading=reading)


def fit_row(run: dict, group: str) -> dict:
    """当てはめの性質：χ_zm の分布、上限 1000・旧上限 100 を超えた割合、収束、張り付いた係数の数、途中の非有限。"""
    jobs = run["jobs"][run["jobs"].group == group]
    chi = np.array([json.loads(c)["chi_zm"] for c in jobs.coefficients])
    q25, med, q75 = np.percentile(chi, [25, 50, 75])
    at_high = jobs.at_bound.fillna("").str.contains("chi_zm:high")
    stops = jobs.nonfinite_stops if "nonfinite_stops" in jobs else pd.Series(np.nan, index=jobs.index)
    return dict(n_jobs=len(jobs), chi_zm_q25=float(q25), chi_zm_median=float(med), chi_zm_q75=float(q75), chi_zm_at_high=float(at_high.mean()),
                chi_zm_over_100=float((chi > 100.0 * (1 + 1e-9)).mean()), met_fraction=float(jobs.met.mean()), at_bound_mean=float(jobs.n_at_bound.mean()),
                nonfinite_stops=float(stops.sum()))


def summarize_panel(panel: dict, out: str) -> dict:
    with open(panel["judgment"]) as f:
        judgment = json.load(f)
    old, new = cj.read_run(panel["original"]), cj.read_run(os.path.join(out, panel["name"]))
    if old["keys"] != new["keys"] or old["seeds"] != new["seeds"] or not np.allclose(old["eval_mean_v"], new["eval_mean_v"]):
        raise ValueError(f"{panel['label']}：fold・seed・評価平均が元の本評価と違う")
    sets = np.array([key[0] for key in old["keys"]])
    judge = np.isin(sets, judgment["judge_split_sets"])
    q_old = {g: quantities(old, g, judgment) for g in GROUPS}
    q_new = {g: quantities(new, g, judgment) for g in GROUPS}
    changes = pd.DataFrame([dict(group=g, quantity=q, **change_row(q_old[g][q], q_new[g][q], judge)) for g in GROUPS for q in QUANTITIES])
    fits = pd.DataFrame([dict(group=g, bound=b, **fit_row(run, g)) for g in GROUPS for b, run in (("100", old), ("1000", new))])
    upstream = []
    for bound, q in (("100", q_old), ("1000", q_new)):
        for name in ("J", "J_V", "J_Ca"):
            row = cj.evaluate_pair(q["main_r3"][name] - q["direct_r3"][name], sets, judgment)
            upstream.append(dict(bound=bound, quantity=name, delta_med_judge=row["delta_med_judge"], delta_p_judge=row["delta_p_judge"],
                                 wins_judge=row["wins_judge"], set_neg_judge=row["set_neg_judge"], label_judge=row["label_judge"], label_all=row["label_all"]))
    nulls = pd.read_csv(os.path.join(NULL_NOISE, panel["null_noise"], "folds.csv"))
    null_j = {n: float(np.median((nulls[f"j_{n}_v"] + nulls[f"j_{n}_ca"]).to_numpy()[judge])) for n in ("original", "noise_corrected", "smoothed")}
    null_rows = [dict(predictor=f"{g}（上限 {b}）", j_median=float(np.median(q[g]["J"].mean(axis=1)[judge]))) for g in GROUPS for b, q in (("100", q_old), ("1000", q_new))]
    null_rows += [dict(predictor=f"帰無（{n}）", j_median=v) for n, v in null_j.items()]
    return dict(changes=changes, fits=fits, upstream=pd.DataFrame(upstream), nulls=pd.DataFrame(null_rows))


def report_text(out: str, tables: dict, sha256: dict) -> str:
    lines = ["# χ_zm の上限を 1000 に広げた感度確認", "",
             f"- 計画：docs/chi_zm_sensitivity_plan.md（2026-12-04 利用者が承認）。結果：{out}。コードと入力の sha256 は config.json。",
             "- 変えたのは bounds.chi_zm_high（100 → 1000）だけ。main_r3・direct_r3 を、元の本評価と同じ点・20 fold・seed 5 で当てはめ直した。",
             "- 開始点は単位座標の Sobol なので、同じ seed でも χ_zm の物理の開始値は元と違う。点は上限 100 での探索で選んだもの。",
             "- ΔJ_wide = J(上限 1000) − J(上限 100)、判定の 16 fold の seed 平均。δ_P_old = 元の J の seed の揺れ。読み（計画書 4 節で固定）：変わらない = |中央値| < δ_P_old、"
             "上限が制約 = 良くなった fold が 12/16 以上かつ中央値 < −δ_P_old、それ以外 = 中間。peak は H2 の 10⁻⁶ の V の山の誤差。",
             "- 上流の判定は共通の基準のラベルだけ（10⁻⁹ の関門はかけない）。p 値・検定・信頼区間は使わない。", ""]
    for label, t in tables.items():
        lines += [f"## {label}", "",
                  "### J の変化（上限 1000 − 上限 100）", "", markdown_table(t["changes"], 4), "",
                  "### 当てはめの性質", "", markdown_table(t["fits"], 3), "",
                  "- chi_zm_at_high：その上限（100 か 1000）に張り付いた割合。chi_zm_over_100：χ_zm が 100 を超えた割合。", "",
                  "### 上流（主 − 直接の経路）の共通の基準", "", markdown_table(t["upstream"], 4), "",
                  "### 判定の fold の J（V + Ca）の中央値と帰無", "", markdown_table(t["nulls"], 4), ""]
    lines += ["## 何を支持し、何を支持しないか", "", "- 数値と、計画書で固定した読み（reading 列）だけを置く。解釈は handoff と中間報告に書く。", ""]
    return "\n".join(lines)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=9)
    parser.add_argument("--smoke", help="動作確認：このフォルダ（scratchpad）に書く。集計はしない")
    args = parser.parse_args(argv)
    if args.smoke:
        for panel in PANELS:
            fit_panel(panel, args.smoke, args.processes, True)
        return 0
    with run_folder(RUN_NAME, "χ_zm の上限を 1000 に広げた感度確認（main_r3・direct_r3、Fig1D 231132・Fig5AB 案 B 153303 と同じ点・fold・seed）") as out:
        print(out, flush=True)
        for panel in PANELS:
            fit_panel(panel, out, args.processes, False)
        tables = {panel["label"]: summarize_panel(panel, out) for panel in PANELS}
        for panel in PANELS:
            for name, frame in tables[panel["label"]].items():
                frame.to_csv(os.path.join(out, panel["name"], f"{name}.csv"), index=False)
        sha256 = {path: data.file_sha256(path) for path in CODE_FILES + [p["config"] for p in PANELS] + [p["judgment"] for p in PANELS]}
        sha256.update({f"{p['original']}/jobs.csv": data.file_sha256(os.path.join(p["original"], "jobs.csv")) for p in PANELS})
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(chi_zm_high=CHI_ZM_HIGH, groups=GROUPS, panels=PANELS, processes=args.processes, sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(out, tables, sha256))
        for label, t in tables.items():
            print(label)
            print(markdown_table(t["changes"], 4))
            print(markdown_table(t["upstream"], 4))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
