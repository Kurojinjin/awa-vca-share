"""最適化の量の確認（docs/coupled/optimization_budget_check_plan.md 第 2 版）。main（r = 3）の当てはめの量・方法を増やすと、学習側の損失と Ca の形が変わるか。

問題：Fig1D・Fig5AB 案 B の split_set 1 の外側 4 fold × seed 20261211・20261212 = パネルごと 8 問題。格子の点は本評価の main_r3（jobs.csv の point）。
    使うのは各 fold の外側学習の 4 濃度（10⁻⁸〜10⁻⁵）の濃度平均だけ（外側評価は読まない）。当てはめは coupled_search.run_coupled と同じ問題の作り方。
設定（開始点 64 は Sobol。1 開始点の 1 段 = least_squares 1 回 + 継続 1 回まで）：
    現状 = A1 の先頭 4 開始点の代表解。A1 = 64 点・2 段・max_nfev 400。A2 = 同じ 64 点・max_nfev 2,000。
    A3 = 第 2 段だけ（Sobol 64 点を動的な 9 係数で作り、w はリッジ解）・max_nfev 2,000。
    B = differential_evolution（rand1bin、tol 0、popsize 15、maxiter 1,000、seed = 問題の seed、polish なし、目的 = ‖f‖²）→ その最良点から trf（max_nfev 2,000）。
代表解：best_loss（有効な終点のうち損失最小）と best_met（cps.representative）。判定の基準は計画 7 節の固定値（このファイルの定数）。現状は両方の規則で best_met の代表解に固定する。
C（差分の確認）：A2・A3・B の best_loss の終点で、ヤコビアンを least_squares と同じ差分と刻み 10 倍の差分で計算する（当てはめ直しはしない）。
配列：座標 u (9 + r,) ∈ [0, 1]、予測 V・Ca (5, 600) %ΔF/F0、目標 (4, 600)（学習側の濃度平均、褪色を除いた Ca）。時刻は 1 / 20 s 刻み。
結果：results/<日付>/optimization_budget_check/<時刻>/（REPORT.md、endpoints.csv、representatives.csv、shape.csv、judgment.csv、unreachable.csv、singular.csv、
    summary.csv、saturation.csv、de.csv、arrays.npz、図）。smoke は --out のフォルダに書き、results には何も残さない。

使い方（リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.search_checks.optimization_budget --smoke --out <scratchpad のフォルダ>     動作確認（1 問題、開始点 2、max_nfev 5、DE maxiter 2）
    python -m analyses.search_checks.optimization_budget --timing                                 1 問題の時間の実測（A1・A2・A3 の開始点 4 つと B）
    nohup python -m analyses.search_checks.optimization_budget --processes 18 > logs/optimization_budget_check.log 2>&1 &    本番
    tail -f logs/optimization_budget_check.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.search_checks.optimization_budget           （止める。結果フォルダの README の状態は「失敗」になる）
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing
import sys
import time

sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import differential_evolution
from scipy.optimize._lsq.common import CL_scaling_vector
from scipy.optimize._numdiff import approx_derivative

from analyses.coupled_fig1d import search as cs
from awa_vca.base import response_timing as dp
from analyses.coupled_fig5 import data as fig5_data
from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import update as cu
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.base.timebase import FOUR, FOUR_INDEX
from analyses.readout_stage3.prediction_timing import read_t50

RUN_NAME = "optimization_budget_check"
CODE_FILES = ["analyses/search_checks/optimization_budget.py", "analyses/coupled_fig1d/search.py", "analyses/coupled_fig5/data.py", "awa_vca/coupled/update.py", "awa_vca/calcium/prior_sensitivity.py",
              "awa_vca/base/response_timing.py", "analyses/readout_stage3/prediction_timing.py"]
PANELS = {"Fig1D": ("results/2026-12-03/coupled_evaluation/231132", cs.read_folds),
          "Fig5AB_case_b": ("results/2026-12-04/fig5_coupled_evaluation/153303", fig5_data.read_folds)}
SPLIT_SET, FOLDS, SEEDS = 1, (1, 2, 3, 4), (20261211, 20261212)
SETTINGS = ("A1", "A2", "A3", "B")
ALL_SETTINGS = ("current",) + SETTINGS
RULES = ("best_loss", "best_met")
EARLY, LATER = slice(200, 260), slice(260, 320)        # 刺激開始から 0〜3 s、3〜6 s
JUDGED = (-7, -6, -5)                                     # 判定に使う濃度（log10）。目標・予測の (4, 600) では FOUR.index で引く
# 計画 7 節の必要な幅（t50 [s]、早い山の比）。(パネル, 濃度) → (t50, 比)。結果を見る前に固定した値
WIDTHS = {("Fig1D", -7): (0.436, 0.227), ("Fig1D", -6): (0.343, 0.263), ("Fig1D", -5): (0.351, 0.199),
          ("Fig5AB_case_b", -7): (0.285, 0.078), ("Fig5AB_case_b", -6): (0.297, 0.168), ("Fig5AB_case_b", -5): (0.489, 0.210)}
LOSS_GAIN = 0.01                                          # 損失の基準：現状より相対 1 % 以上低い
N_CONCENTRATIONS, N_PROBLEMS, N_FOLDS, N_FLIPS = 2, 6, 3, 3    # 3 濃度中 2、8 問題中 6、4 fold 中 3、差分で裏返った問題 8 中 3
VALLEY = 1e-3                                             # 最良の谷の幅：最良値から相対 0.1 % 以内の終点の数
SATURATION_K, SATURATION_REPEATS, SATURATION_SEED = (4, 8, 16, 32), 1000, 20261208
MISMATCH_LABEL = "未収束の解による可能性あり"
FULL = dict(n_starts=64, n_current=4, de_maxiter=1000, budgets=dict(A1=400, A2=2000, A3=2000, B=2000))
SMOKE = dict(n_starts=2, n_current=2, de_maxiter=2, budgets=dict(A1=5, A2=5, A3=5, B=5))
LIMITS = ["8 問題は 4 fold × 2 seed で、独立な 8 回ではない。fold の間で学習の記録は大きく重なる。",
          "split_set 1 は格子の選択に使った fold なので、選んだ点の損失は低い方向に偏っている可能性がある。",
          "設定の間で、予算・開始点の次元・評価の回数は完全にはそろわない。A3 は段の有無と開始点の次元が同時に変わる。評価の回数は実測して並べる。",
          "Ca の閾値の検討の途中で、判定の split_set 2〜5 の学習側の予測（seed の幅）を一度見た（外側評価は見ていない）。閾値そのものは split_set 1 だけから作り直した。",
          "結論は今の係数の範囲の中に限る。"]
PROBLEMS, PLAN = [], {}                                   # 仕事が使う問題と設定（init_worker が入れる。仕事の中では読むだけ）


# ---------------------------------------------------------------- 問題
def main_point(folder: str) -> dict:
    """本評価の main_r3 の格子の点（jobs.csv の point 列。1 種類でなければ止める）。"""
    points = pd.read_csv(f"{folder}/jobs.csv").query("group == 'main_r3'").point.unique()
    if len(points) != 1:
        raise ValueError(f"{folder}: main_r3 の点が 1 つでない: {points}")
    return json.loads(points[0])


def build_problem(panel: str, config: dict, fold: dict, seed: int, point: dict, plan: dict) -> dict:
    """coupled_search.run_coupled の問題の作り方（当てはめ前まで）。cs.CONTEXT に config が入っていること。"""
    xi = cs.rms_components(cs.single_states(seed, point), point["r"])
    sv, sca = fold["scales"]["v"], fold["scales"]["ca"]
    fit = dict(xi=xi[FOUR_INDEX], e=config["e_factor"] * fold["peak"], tau_k=config["tau_k"], beta=config["beta"], scales_v=sv, mean_v=sv["mean"], d_v=sv["d"],
               mean_ca=sca["mean"], d_ca=sca["d"], a_t=fold["a_t"])
    region = cu.make_region(fold["a_t"], point["r"], config["bounds"]["chi_zm_high"])
    settings = {name: cs.make_context(config, {}, config["e_factor"], config["beta"], plan["n_starts"], budget)["settings"] for name, budget in plan["budgets"].items()}
    return dict(panel=panel, split_set=fold["split_set"], outer_fold=fold["outer_fold"], seed=seed, xi=xi, fit=fit, region=region, settings=settings,
                w_unit=cu.ridge_start(fit["xi"], sv, fit["beta"], region), tolerance=config["tolerances"]["boundary"], point=point)


def read_problems(plan: dict, panels: dict, one_fold: bool) -> list:
    """パネルごとに fold × seed の問題を作り、number を振る（パネル・fold・seed の順）。one_fold なら各パネルの先頭 1 問題だけ。"""
    problems = []
    for panel, (folder, read_folds) in panels.items():
        config, point = json.load(open(f"{folder}/config.json"))["config"], main_point(folder)
        folds = read_folds(config, [(SPLIT_SET, o) for o in FOLDS])
        cs.init_worker(dict(config=config))
        pairs = [(o, seed) for o in FOLDS for seed in SEEDS]
        for o, seed in pairs[:1] if one_fold else pairs:
            problems.append(dict(build_problem(panel, config, folds[(SPLIT_SET, o)], seed, point, plan), number=len(problems)))
    return problems


# ---------------------------------------------------------------- 当てはめの仕事
def init_worker(problems: list, plan: dict) -> None:
    PROBLEMS[:] = problems
    PLAN.update(plan)


def new_tally() -> dict:
    return dict(evaluations=0, nonfinite=0)


def endpoint_rows(p: dict, setting: str, start: int, stages: list, seq0: int = 0) -> list:
    """stages = [(段の番号, 自由な座標の添字, 終点のリスト, tally)] → [(行の dict, u)]。series_evaluations = その開始点・その段の評価の回数（継続の行にも同じ値を入れる）。"""
    rows = []
    for number, free, ends, tally in stages:
        for k, e in enumerate(ends):
            row = dict(problem=p["number"], panel=p["panel"], outer_fold=p["outer_fold"], seed=p["seed"], setting=setting, start=start, fit_stage=number, stage=e["stage"],
                       last=k == len(ends) - 1, loss=e["loss"], q_opt=e["q_opt"], status=e["status"], nfev=e["nfev"], valid=e["valid"], met=e["met"],
                       solver_warnings=e["solver_warnings"], series_evaluations=tally["evaluations"], series_nonfinite=tally["nonfinite"], seconds=e["seconds"],
                       at_bound=" ".join(cu.at_bound(e["u"], free, p["region"].names, p["tolerance"])), seq=seq0 + len(rows))
            rows.append((row, e["u"]))
    return rows


def run_start(job: dict) -> dict:
    """A1・A2（2 段）か A3（第 2 段だけ）の開始点 1 つ。返り値：rows（[(行, u)]）、seconds。"""
    p, setting, k = PROBLEMS[job["problem"]], job["setting"], job["start"]
    region, r = p["region"], len(p["w_unit"])
    n, free1, free2 = len(region.names), cu.free_indices(r, False), cu.free_indices(r, True)
    settings, started = p["settings"][setting], time.perf_counter()
    if setting == "A3":
        start = np.hstack([cps.sobol_unit(cu.N_DYNAMIC, p["seed"], PLAN["n_starts"])[k], p["w_unit"]])[None]
        tally = new_tally()
        ends = cu.fit_stage(cu.make_residual(p["fit"], region, free2, tally), start, free2, n, settings, 2)
        stages = [(2, free2, ends, tally)]
    else:
        sobol = cps.sobol_unit(len(free1) - r, p["seed"], PLAN["n_starts"])[k][None]
        fitted = cu.fit_two_stage(p["fit"], region, sobol, p["w_unit"], settings)
        stages = [(1, free1, fitted["first"], fitted["tally_first"]), (2, free2, fitted["second"], fitted["tally_second"])]
    return dict(job=job, rows=endpoint_rows(p, setting, k, stages), de=None, seconds=time.perf_counter() - started)


def run_de(job: dict) -> dict:
    """B：全自由座標（9 + r）の [0, 1] の箱で differential_evolution → 最良点から trf。非有限の目的は inf を返し、回数を tally に数える。"""
    p, started = PROBLEMS[job["problem"]], time.perf_counter()
    region, r = p["region"], len(p["w_unit"])
    n, free2 = len(region.names), cu.free_indices(r, True)
    tally_de, tally_trf = new_tally(), new_tally()
    residual = cu.make_residual(p["fit"], region, free2, tally_de)

    def objective(u):
        f = residual(u)
        return float(f @ f) if np.isfinite(f).all() else np.inf

    de = differential_evolution(objective, [(0.0, 1.0)] * len(free2), popsize=15, maxiter=PLAN["de_maxiter"], seed=p["seed"], polish=False,
                                strategy="rand1bin", tol=0)       # 2026-12-08 の 1 問題の確認で決めた（計画 14 節）
    de_seconds = time.perf_counter() - started
    ends = cu.fit_stage(cu.make_residual(p["fit"], region, free2, tally_trf), de.x[None], free2, n, p["settings"]["B"], 2)
    info = dict(problem=p["number"], panel=p["panel"], outer_fold=p["outer_fold"], seed=p["seed"], de_loss=float(de.fun), de_nit=int(de.nit), de_nfev=int(de.nfev),
                de_evaluations=tally_de["evaluations"], de_nonfinite=tally_de["nonfinite"], de_success=bool(de.success), de_message=str(de.message), de_seconds=de_seconds,
                de_population_sd_max=float(np.std(de.population, axis=0).max()))           # 集団が 1 点に潰れたかの確認（計画 14 節）
    return dict(job=job, rows=endpoint_rows(p, "B", 0, [(2, free2, ends, tally_trf)]), de=dict(info=info, u=de.x), seconds=time.perf_counter() - started)


def run_job(job: dict) -> dict:
    return run_de(job) if job["setting"] == "B" else run_start(job)


def make_jobs(problems: list, plan: dict) -> list:
    """重い順（B、A2・A3、A1）。仕事の単位は（問題 × 設定 × 開始点）、B は（問題）。"""
    jobs = [dict(problem=p["number"], setting="B", start=0) for p in problems]
    for setting in ("A2", "A3", "A1"):
        jobs += [dict(problem=p["number"], setting=setting, start=k) for k in range(plan["n_starts"]) for p in problems]
    return jobs


def run_jobs(jobs: list, problems: list, plan: dict, processes: int) -> list:
    started, results = time.perf_counter(), []
    with multiprocessing.Pool(processes, initializer=init_worker, initargs=(problems, plan)) as pool:
        for n, result in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
            job, last = result["job"], result["rows"][-1][0]
            print(f"{n}/{len(jobs)} {time.perf_counter() - started:.0f}s 問題 {job['problem']} {job['setting']} 開始点 {job['start']} {result['seconds']:.1f}s "
                  f"loss {last['loss']:.4g} q_opt {last['q_opt']:.3g} status {last['status']}", flush=True)
            results.append(result)
    return results


def collect(results: list) -> tuple:
    """仕事の結果 → (endpoints の DataFrame、u (行数, 9 + r)、de の DataFrame、de の u)。行は (問題, 設定, 開始点, 段, seq) の順。"""
    rows = [(row, u) for result in results for row, u in result["rows"]]
    table = pd.DataFrame([row for row, _ in rows])
    order = table.sort_values(["problem", "setting", "start", "fit_stage", "seq"]).index.to_numpy()
    u = np.array([rows[i][1] for i in order])
    de = sorted((r["de"] for r in results if r["de"] is not None), key=lambda d: d["info"]["problem"])
    return table.loc[order].reset_index(drop=True), u, pd.DataFrame([d["info"] for d in de]), np.array([d["u"] for d in de])


# ---------------------------------------------------------------- 代表解
def best_loss_index(ends: list) -> int:
    """有効な終点のうち損失最小（同値は先）。有効な終点が無ければ止める。"""
    valid = [i for i, e in enumerate(ends) if e["valid"]]
    if not valid:
        raise ValueError("有効な終点が無い")
    return valid[int(np.argmin([ends[i]["loss"] for i in valid]))]


def setting_ends(endpoints: pd.DataFrame, problem: int, setting: str, n_current: int) -> pd.DataFrame:
    """(問題, 設定) の第 2 段の、開始点ごとの最後の終点（開始点の順）。現状 = A1 の先頭 n_current 開始点。"""
    name = "A1" if setting == "current" else setting
    rows = endpoints[(endpoints.problem == problem) & (endpoints.setting == name) & (endpoints.fit_stage == 2) & endpoints["last"]]
    return rows[rows.start < n_current] if setting == "current" else rows


def pick(rows: pd.DataFrame, rule: str) -> pd.Series:
    ends = rows.to_dict("records")
    return rows.iloc[best_loss_index(ends) if rule == "best_loss" else cps.representative(ends)]


def early_ratio(trace: np.ndarray) -> float:
    y = dp.smooth(trace, dp.PEAK_SIGMA)        # σ 0.25 s（5 フレーム）
    return float(y[EARLY].max() / y[LATER].mean())


def shape_of(trace: np.ndarray, target: np.ndarray) -> dict:
    """予測と目標（どちらも (600,)）→ 早い山の比（予測・目標）、t50 の遅れ = 予測 − 目標（未算出は NaN。置き換えない）。"""
    t_pred, t_target = read_t50(trace, "none")["t50"], read_t50(target, "none")["t50"]
    return dict(ratio=early_ratio(trace), target_ratio=early_ratio(target), t50=t_pred, target_t50=t_target, lag=t_pred - t_target)


def representatives(problems: list, endpoints: pd.DataFrame, u: np.ndarray, n_current: int) -> tuple:
    """(設定, 規則) ごとの代表解 → (representatives の DataFrame、shape の DataFrame、予測 V・Ca (行数, 5, 600))。現状の規則は 2 つとも出す（比較の基準は best_met）。"""
    reps, shapes, v_all, ca_all = [], [], [], []
    for p in problems:
        for setting in ALL_SETTINGS:
            rows = setting_ends(endpoints, p["number"], setting, n_current)
            for rule in RULES:
                best = pick(rows, rule)
                x = cu.physical(p["region"], u[best.name])
                sim = cu.simulate(p["xi"], x, p["fit"]["e"], p["fit"]["tau_k"])
                if not (np.isfinite(sim["v"]).all() and np.isfinite(sim["ca"]).all()):
                    raise ValueError(f"代表解の予測が有限でない: 問題 {p['number']} {setting} {rule}")
                key = dict(problem=p["number"], panel=p["panel"], outer_fold=p["outer_fold"], seed=p["seed"], setting=setting, rule=rule)
                n_flags = len(best.at_bound.split())
                reps.append(dict(key, rep=len(reps), endpoint=int(best.name), start=int(best.start), loss=best.loss, q_opt=best.q_opt, met=bool(best.met), status=int(best.status),
                                 nfev=int(best.nfev), at_bound=best.at_bound, n_at_bound=n_flags, n_valid=int(rows.valid.sum()), n_met=int(rows.met.sum()), n_starts=len(rows)))
                for signal in ("ca", "v"):
                    for c in JUDGED:
                        j = FOUR.index(c)
                        shapes.append(dict(key, signal=signal, c=c, **shape_of(sim[signal][FOUR_INDEX][j], p["fit"][f"mean_{signal}"][j])))
                v_all.append(sim["v"])
                ca_all.append(sim["ca"])
    return pd.DataFrame(reps), pd.DataFrame(shapes), np.array(v_all), np.array(ca_all)


# ---------------------------------------------------------------- 判定（計画 7 節。純粋関数）
def loss_gains(current: np.ndarray, new: np.ndarray) -> np.ndarray:
    """損失の改善 = (現状 − 新) / 現状（問題ごと）。"""
    return (np.asarray(current) - np.asarray(new)) / np.asarray(current)


def cell_gains(target_ratio, current_ratio, new_ratio, current_lag, new_lag) -> tuple:
    """Ca の形の改善の幅（絶対値で測る。目標を通り越す・遅れが負になるのは改善に数えない）。
    比の改善 = |目標 − 現状| − |目標 − 新|、t50 の改善 = |現状の遅れ| − |新しい遅れ|。"""
    ratio_gain = np.abs(np.subtract(target_ratio, current_ratio)) - np.abs(np.subtract(target_ratio, new_ratio))
    return ratio_gain, np.abs(current_lag) - np.abs(new_lag)


def cell_improved(ratio_gain, t50_gain, width_ratio, width_t50) -> np.ndarray:
    """その濃度で「改善した」：比の改善か t50 の改善の少なくとも一方が必要な幅以上。未算出（NaN）は満たさない。"""
    return (np.asarray(ratio_gain) >= width_ratio) | (np.asarray(t50_gain) >= width_t50)


def problem_improved(cells: np.ndarray) -> np.ndarray:
    """cells (問題, 3 濃度) bool → 問題が「Ca の形が改善した」：3 濃度のうち 2 以上。"""
    return cells.sum(axis=1) >= N_CONCENTRATIONS


def passes(flags: np.ndarray) -> bool:
    """パネルが基準を満たす：そのような問題が 6 以上（8 問題中）。"""
    return int(np.sum(flags)) >= N_PROBLEMS


def folds_both_seeds(flags: np.ndarray) -> tuple:
    """flags (fold, seed) bool → (2 seed がともに満たした fold の数、4 fold 中 3 以上か)。"""
    n = int(np.all(flags, axis=1).sum())
    return n, n >= N_FOLDS


def unreachable(current_ratio_error, current_lag, width_ratio, width_t50) -> np.ndarray:
    """届かないセル：現状の誤差が両方とも必要な幅より小さい（誤差が 0 になっても通らない）。未算出（NaN）は含めない（別に数える）。"""
    return (np.asarray(current_ratio_error) < width_ratio) & (np.abs(current_lag) < width_t50)


def verdict(passes_met: bool, passes_loss: bool) -> str:
    """best_met で満たせば「満たした」。best_loss だけで満たせば「未収束の解による可能性あり」。"""
    return "満たした" if passes_met else MISMATCH_LABEL if passes_loss else "満たさない"


def judge_inputs(reps: pd.DataFrame, shapes: pd.DataFrame, panel: str, setting: str, rule: str) -> dict:
    """パネル・設定・規則 → 問題の順（fold・seed の順）の配列。現状は best_met の代表解。ca の形は (問題, 3 濃度)。"""
    def side(table, name, rule_name):
        return table[(table.panel == panel) & (table.setting == name) & (table.rule == rule_name)].sort_values(["outer_fold", "seed", "problem"])
    cur_reps, new_reps = side(reps, "current", "best_met"), side(reps, setting, rule)
    out = dict(problem=new_reps.problem.to_numpy(), loss_current=cur_reps.loss.to_numpy(), loss_new=new_reps.loss.to_numpy())
    ca = shapes[shapes.signal == "ca"]
    for name, table in (("current", side(ca, "current", "best_met")), ("new", side(ca, setting, rule))):
        for key in ("ratio", "lag", "target_ratio"):
            out[f"{key}_{name}"] = table.pivot(index="problem", columns="c", values=key).loc[out["problem"], list(JUDGED)].to_numpy()
    out["width_t50"] = np.array([WIDTHS[(panel, c)][0] for c in JUDGED])
    out["width_ratio"] = np.array([WIDTHS[(panel, c)][1] for c in JUDGED])
    return out


def judge_one(a: dict, n_folds: int, n_seeds: int) -> dict:
    """judge_inputs の配列 → 損失・Ca の形・副次・届かないセルの数。"""
    loss_ok = loss_gains(a["loss_current"], a["loss_new"]) >= LOSS_GAIN
    ratio_gain, t50_gain = cell_gains(a["target_ratio_current"], a["ratio_current"], a["ratio_new"], a["lag_current"], a["lag_new"])
    cells = cell_improved(ratio_gain, t50_gain, a["width_ratio"], a["width_t50"])
    ca_ok = problem_improved(cells)
    n_secondary, secondary = folds_both_seeds(ca_ok.reshape(n_folds, n_seeds))
    stuck = unreachable(np.abs(a["target_ratio_current"] - a["ratio_current"]), a["lag_current"], a["width_ratio"], a["width_t50"])
    return dict(n_loss=int(loss_ok.sum()), loss_pass=passes(loss_ok), n_ca=int(ca_ok.sum()), ca_pass=passes(ca_ok), n_secondary_folds=n_secondary,
                secondary_pass=secondary, n_cells_improved=int(cells.sum()), n_cells_unreachable=int(stuck.sum()), n_cells_undefined=int(np.isnan(ratio_gain + t50_gain).sum()),
                n_problems=len(loss_ok))


def judgment_table(reps: pd.DataFrame, shapes: pd.DataFrame, panels: list, n_folds: int, n_seeds: int) -> pd.DataFrame:
    """設定 × パネル × 規則の判定。loss_verdict・ca_verdict は 2 つの規則をまとめたラベル（7 節）。"""
    rows = []
    for panel in panels:
        for setting in SETTINGS:
            by_rule = {rule: judge_one(judge_inputs(reps, shapes, panel, setting, rule), n_folds, n_seeds) for rule in RULES}
            loss_verdict = verdict(by_rule["best_met"]["loss_pass"], by_rule["best_loss"]["loss_pass"])
            ca_verdict = verdict(by_rule["best_met"]["ca_pass"], by_rule["best_loss"]["ca_pass"])
            rows += [dict(panel=panel, setting=setting, rule=rule, **by_rule[rule], loss_verdict=loss_verdict, ca_verdict=ca_verdict) for rule in RULES]
    return pd.DataFrame(rows)


def b_versus_a3(reps: pd.DataFrame, panels: list) -> pd.DataFrame:
    """B の best_loss が A3 の best_loss より相対 1 % 以上低い問題の数（8 節の行）。"""
    rows = []
    for panel in panels:
        def loss(setting):
            t = reps[(reps.panel == panel) & (reps.setting == setting) & (reps.rule == "best_loss")].sort_values("problem")
            return t.loss.to_numpy()
        gains = loss_gains(loss("A3"), loss("B"))
        rows.append(dict(panel=panel, n_b_lower=int((gains >= LOSS_GAIN).sum()), n_problems=len(gains), b_lower_pass=passes(gains >= LOSS_GAIN), median_relative_gain=float(np.median(gains))))
    return pd.DataFrame(rows)


def unreachable_table(reps: pd.DataFrame, shapes: pd.DataFrame, panels: list) -> pd.DataFrame:
    """問題 × 濃度の「届かない」の印（現状だけで決まる）。ratio_reachable・t50_reachable = 現状の誤差が必要な幅以上（未算出は False）。"""
    rows = []
    for panel in panels:
        cur = shapes[(shapes.panel == panel) & (shapes.setting == "current") & (shapes.rule == "best_met") & (shapes.signal == "ca")]
        for r in cur.itertuples():
            wt, wr = WIDTHS[(panel, r.c)]
            error = abs(r.target_ratio - r.ratio)
            rows.append(dict(panel=panel, problem=r.problem, outer_fold=r.outer_fold, seed=r.seed, c=r.c, ratio_error=error, lag=r.lag, width_ratio=wr, width_t50=wt,
                             ratio_reachable=bool(error >= wr), t50_reachable=bool(abs(r.lag) >= wt), unreachable=bool(unreachable(error, r.lag, wr, wt)),
                             undefined=bool(np.isnan(error + r.lag))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C：平らさと差分の確認
def q_opt_at(f: np.ndarray, jac: np.ndarray, u: np.ndarray) -> float:
    """least_squares（trf、[0, 1] の箱）の optimality / max(1, cost) を、f・J・u から計算する（Coleman–Li の v で重みづけた勾配の無限大ノルム）。"""
    g = jac.T @ f
    v, _ = CL_scaling_vector(u, g, np.zeros_like(u), np.ones_like(u))
    return cps.first_order_ratio(float(np.linalg.norm(g * v, ord=np.inf)), 0.5 * float(f @ f))


def jacobian_pair(residual, u: np.ndarray) -> tuple:
    """(f, {差分の名前: J})。今の差分 = least_squares の jac = '3-point'（rel_step 既定 = eps^(1/3)）と同じ呼び方。刻みを 0.1 倍・10 倍にしたものも出す。"""
    f = residual(u)
    step = np.finfo(float).eps ** (1.0 / 3.0)
    jacs = dict(current=approx_derivative(residual, u, method="3-point", f0=f, bounds=(0.0, 1.0)))
    for name, factor in (("x0.1", 0.1), ("x10", 10.0)):
        jacs[name] = approx_derivative(residual, u, method="3-point", rel_step=factor * step, f0=f, bounds=(0.0, 1.0))
    return f, jacs


def singular_rows(p: dict, setting: str, rep: pd.Series, u: np.ndarray) -> list:
    """A2・A3・B の best_loss の終点 1 つ → 3 通りの差分（今・刻み 0.1 倍・10 倍）の行。J^T J の特異値 = J の特異値の 2 乗（最大との比）。最小の方向で |v| の大きい係数 3 つ。"""
    free2 = cu.free_indices(len(p["w_unit"]), True)
    f, jacs = jacobian_pair(cu.make_residual(p["fit"], p["region"], free2, new_tally()), u[free2])
    tol, rows = p["settings"][setting]["tol_opt"], []
    for name, jac in jacs.items():
        _, s, vt = np.linalg.svd(jac, full_matrices=False)
        ratio = (s / s[0]) ** 2
        top = np.argsort(-np.abs(vt[-1]))[:3]
        q = q_opt_at(f, jac, u[free2])
        rows.append(dict(problem=p["number"], panel=p["panel"], outer_fold=p["outer_fold"], seed=p["seed"], setting=setting, difference=name, q_opt=q, met=bool(q <= tol),
                         stored_q_opt=rep.q_opt, stored_met=bool(rep.met), min_ratio=float(ratio[-1]), smallest_direction=" ".join(f"{p['region'].names[free2[i]]}:{vt[-1][i]:+.2f}" for i in top),
                         **{f"ratio_{i + 1}": float(x) for i, x in enumerate(ratio)}))
    return rows


def singular_table(problems: list, reps: pd.DataFrame, u: np.ndarray) -> pd.DataFrame:
    rows = []
    for p in problems:
        for setting in ("A2", "A3", "B"):
            rep = reps[(reps.problem == p["number"]) & (reps.setting == setting) & (reps.rule == "best_loss")].iloc[0]
            rows += singular_rows(p, setting, rep, u[rep.endpoint])
    return pd.DataFrame(rows)


def flip_table(singular: pd.DataFrame) -> pd.DataFrame:
    """パネル × 設定：今の差分と刻み 0.1 倍・10 倍の差分で met が裏返った問題の数（側ごとと、どちらかで）と、met に頼る読みの保留（どちらかでの裏返りが 8 問題中 3 以上）。
    0.1 倍では保たれ 10 倍だけで裏返るなら、粗い刻みの打ち切り誤差による裏返りと読める（REPORT で側ごとに示す）。"""
    both = singular.pivot(index=["panel", "setting", "problem"], columns="difference", values="met").reset_index()
    both["flip_fine"] = both["current"] != both["x0.1"]
    both["flip_coarse"] = both["current"] != both["x10"]
    both["flip"] = both.flip_fine | both.flip_coarse
    table = both.groupby(["panel", "setting"]).agg(n_flipped_fine=("flip_fine", "sum"), n_flipped_coarse=("flip_coarse", "sum"), n_flipped=("flip", "sum"),
                                                   n_problems=("flip", "size")).reset_index()
    table["hold_met_reading"] = table.n_flipped >= N_FLIPS
    return table


# ---------------------------------------------------------------- 要約（収束・谷・評価の回数・飽和・seed 間）
def summary_table(problems: list, endpoints: pd.DataFrame, de: pd.DataFrame, n_current: int) -> pd.DataFrame:
    """(問題, 設定) ごと：最終終点の数・met・予算で止まった数（status 0）・nfev の中央値・評価の回数（全段の合計。B は DE を足す）・最良の谷の幅・最良損失。"""
    rows = []
    for p in problems:
        for setting in ALL_SETTINGS:
            ends = setting_ends(endpoints, p["number"], setting, n_current)
            name = "A1" if setting == "current" else setting
            series = endpoints[(endpoints.problem == p["number"]) & (endpoints.setting == name) & endpoints["last"]]
            if setting == "current":
                series = series[series.start < n_current]
            valid_loss = ends.loss[ends.valid]
            evaluations = int(series.series_evaluations.sum()) + (int(de[de.problem == p["number"]].de_evaluations.iloc[0]) if setting == "B" else 0)
            rows.append(dict(problem=p["number"], panel=p["panel"], outer_fold=p["outer_fold"], seed=p["seed"], setting=setting, n_ends=len(ends), n_valid=int(ends.valid.sum()),
                             n_met=int(ends.met.sum()), n_budget_stop=int((ends.status == 0).sum()), nfev_median=float(ends.nfev.median()), evaluations=evaluations,
                             seconds=float(series.seconds.sum()), best_loss=float(valid_loss.min()), valley_width=int((valid_loss <= valid_loss.min() * (1 + VALLEY)).sum())))
    return pd.DataFrame(rows)


def saturation_table(problems: list, endpoints: pd.DataFrame, n_current: int) -> pd.DataFrame:
    """A1・A2・A3 の最終終点の損失（無効は inf）から k 点を重複なしで 1,000 回取り出し、最良損失の中央値と 10・90 % 点（記述）。k は全点数より小さいものだけ。"""
    rows = []
    for p in problems:
        for s, setting in enumerate(("A1", "A2", "A3")):
            ends = setting_ends(endpoints, p["number"], setting, n_current)
            losses = np.where(ends.valid, ends.loss, np.inf)
            rng = np.random.default_rng([SATURATION_SEED, p["number"], s])
            for k in (k for k in SATURATION_K if k < len(losses)):
                chosen = np.argsort(rng.random((SATURATION_REPEATS, len(losses))), axis=1)[:, :k]
                q10, median, q90 = np.percentile(losses[chosen].min(axis=1), [10, 50, 90])
                rows.append(dict(problem=p["number"], panel=p["panel"], setting=setting, k=k, median=median, q10=q10, q90=q90, best_all=float(losses.min())))
    return pd.DataFrame(rows, columns=["problem", "panel", "setting", "k", "median", "q10", "q90", "best_all"])


def seed_diff_table(reps: pd.DataFrame) -> pd.DataFrame:
    """fold ごとの 2 seed の損失の相対差 (max − min) / min の、パネル・設定・規則ごとの fold 中央値（参考。2 seed なので記述）。"""
    g = reps.groupby(["panel", "setting", "rule", "outer_fold"]).loss.agg(["max", "min"]).reset_index()
    g["relative_diff"] = (g["max"] - g["min"]) / g["min"]
    return g.groupby(["panel", "setting", "rule"], sort=False).relative_diff.median().reset_index()


# ---------------------------------------------------------------- 図
def waterfall_figure(problems: list, endpoints: pd.DataFrame, reps: pd.DataFrame, panel: str, path: str, n_current: int) -> None:
    mine = [p for p in problems if p["panel"] == panel]
    fig, axes = plt.subplots(int(np.ceil(len(mine) / 4)), 4, figsize=(15, 3.6 * int(np.ceil(len(mine) / 4))), squeeze=False)
    for ax, p in zip(axes.ravel(), mine):
        for setting, color in (("A1", "tab:blue"), ("A2", "tab:orange"), ("A3", "tab:green")):
            ends = setting_ends(endpoints, p["number"], setting, n_current)
            ax.semilogy(np.arange(1, len(ends) + 1), np.sort(ends.loss[ends.valid].to_numpy()), ".-", color=color, ms=3, lw=0.8, label=setting)
        for setting, style in (("current", ":"), ("B", "--")):
            loss = reps[(reps.problem == p["number"]) & (reps.setting == setting) & (reps.rule == "best_loss")].loss.iloc[0]
            ax.axhline(loss, color="black", ls=style, lw=0.8, label=f"{'現状' if setting == 'current' else 'B'}（best_loss）")
        ax.set_title(f"fold {p['outer_fold']} seed {p['seed']}", fontsize=9)
        ax.set_xlabel("終点の順位（損失の昇順）")
        ax.set_ylabel("学習側の損失")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{panel}：開始点ごとの最終損失（ウォーターフォール）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def saturation_figure(saturation: pd.DataFrame, panel: str, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, setting in zip(axes, ("A1", "A2", "A3")):
        for number, g in saturation[(saturation.panel == panel) & (saturation.setting == setting)].groupby("problem"):
            ax.plot(g.k, g["median"] / g.best_all, "o-", ms=3, lw=0.8, label=f"問題 {number}")
        ax.set_xscale("log", base=2)
        ax.set_title(setting, fontsize=9)
        ax.set_xlabel("開始点の数 k（64 点から重複なしで 1,000 回）")
    axes[0].set_ylabel("k 点の最良損失の中央値 / 64 点の最良")
    fig.suptitle(f"{panel}：開始点の数に対する飽和（取り出し方の記述）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def waveform_figure(problems: list, reps: pd.DataFrame, v_all: np.ndarray, ca_all: np.ndarray, panel: str, rule: str, path: str) -> None:
    """代表解（規則 rule）の Ca・V の予測の、問題をまたいだ時刻ごとの中央値を、現状と重ねる。灰 = 学習側の目標の中央値。"""
    mine = [p for p in problems if p["panel"] == panel]
    t = np.arange(600) / 20.0
    fig, axes = plt.subplots(2, len(JUDGED), figsize=(14, 6), sharex=True, squeeze=False)
    colors = dict(current="black", A1="tab:blue", A2="tab:orange", A3="tab:green", B="tab:red")
    for i, signal in enumerate(("ca", "v")):
        wave = ca_all if signal == "ca" else v_all
        for k, c in enumerate(JUDGED):
            ax, j = axes[i, k], FOUR.index(c)
            ax.axvspan(10, 20, color="0.93", zorder=0)
            ax.plot(t, np.median([p["fit"][f"mean_{signal}"][j] for p in mine], axis=0), color="0.55", lw=2.0, label="学習側の目標")
            for setting in ALL_SETTINGS:
                rows = reps[(reps.panel == panel) & (reps.setting == setting) & (reps.rule == rule)].rep.to_numpy()
                ax.plot(t, np.median(wave[rows][:, FOUR_INDEX[j]], axis=0), color=colors[setting], lw=1.0, label="現状" if setting == "current" else setting)
            ax.set_xlim(8, 30)
            ax.set_title(f"{'Ca' if signal == 'ca' else 'V'} 10^{c}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("時刻 (s)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{panel}：代表解（{rule}）の予測、問題をまたいだ中央値（灰の帯は刺激）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def singular_figure(singular: pd.DataFrame, panel: str, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    columns = [c for c in singular.columns if c.startswith("ratio_")]
    for ax, setting in zip(axes, ("A2", "A3", "B")):
        for r in singular[(singular.panel == panel) & (singular.setting == setting)].itertuples():
            ax.semilogy(np.arange(1, len(columns) + 1), [getattr(r, c) for c in columns], "-" if r.difference == "current" else "--", lw=0.8, color=f"C{r.problem % 10}")
        ax.set_title(f"{setting}（実線 = 今の差分、破線 = 刻み 10 倍）", fontsize=8)
        ax.set_xlabel("特異値の番号")
    axes[0].set_ylabel("J^T J の特異値 / 最大")
    fig.suptitle(f"{panel}：best_loss の終点での J^T J の特異値", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- REPORT
def stage_table(reps: pd.DataFrame, panel: str, rule: str) -> pd.DataFrame:
    """問題 × 設定の代表解の損失（段階ごと）と、現状に対する相対差の中央値の行。"""
    t = reps[(reps.panel == panel) & (reps.rule == rule)].pivot(index=["outer_fold", "seed"], columns="setting", values="loss")[list(ALL_SETTINGS)].reset_index()
    return t


def aggregate_summary(summary: pd.DataFrame) -> pd.DataFrame:
    g = summary.groupby(["panel", "setting"], sort=False)
    return g.agg(n_problems=("problem", "size"), met_fraction=("n_met", lambda x: x.sum() / summary.loc[x.index, "n_ends"].sum()),
                 budget_stop_fraction=("n_budget_stop", lambda x: x.sum() / summary.loc[x.index, "n_ends"].sum()), nfev_median=("nfev_median", "median"),
                 evaluations_median=("evaluations", "median"), seconds_median=("seconds", "median"), valley_width_median=("valley_width", "median"),
                 best_loss_median=("best_loss", "median")).reset_index()


def bound_table(reps: pd.DataFrame) -> pd.DataFrame:
    """代表解ごとの張り付いた係数の名前と数（パネル × 設定 × 規則）。"""
    rows = []
    for (panel, setting, rule), g in reps.groupby(["panel", "setting", "rule"], sort=False):
        names = pd.Series([n for s in g.at_bound for n in s.split()]).value_counts()
        rows.append(dict(panel=panel, setting=setting, rule=rule, n_with_bound=int((g.n_at_bound > 0).sum()), n_problems=len(g),
                         coefficients=" ".join(f"{n}×{c}" for n, c in names.items())))
    return pd.DataFrame(rows)


def shape_summary(shapes: pd.DataFrame, signal: str) -> pd.DataFrame:
    """パネル × 設定 × 規則 × 濃度：早い山の比（目標・予測）と t50 の遅れの中央値（問題をまたぐ。未算出は数だけ別）。"""
    s = shapes[shapes.signal == signal]
    return s.groupby(["panel", "setting", "rule", "c"], sort=False).agg(target_ratio=("target_ratio", "median"), ratio=("ratio", "median"), lag=("lag", "median"),
                                                                          n_lag_undefined=("lag", lambda x: int(x.isna().sum()))).reset_index()


def mismatch_detail(reps: pd.DataFrame, judgment: pd.DataFrame) -> pd.DataFrame:
    """食い違い（best_loss だけで満たした）のパネル・設定で、best_loss の代表解の q_opt・止まり方・張り付いた係数を問題ごとに出す。"""
    flagged = judgment[(judgment.loss_verdict == MISMATCH_LABEL) | (judgment.ca_verdict == MISMATCH_LABEL)][["panel", "setting"]].drop_duplicates()
    rows = reps[reps.rule == "best_loss"].merge(flagged, on=["panel", "setting"])
    return rows[["panel", "setting", "outer_fold", "seed", "loss", "q_opt", "met", "status", "at_bound"]]


def report_text(args: argparse.Namespace, out: str, plan: dict, tables: dict, seconds: float) -> str:
    """REPORT.md：条件・数値・限界（計画 9 節）。解釈は計画 8 節に従って利用者が行う（ここでは書かない）。"""
    def t(name, digits=4):
        return markdown_table(tables[name], digits)
    sections = [
        "# 最適化の量の確認", "",
        "計画：docs/coupled/optimization_budget_check_plan.md 第 2 版。結果を見る前に固定した基準（7 節）をそのまま適用した。この文書は条件と数値だけで、8 節の読みは書かない。", "",
        "## 条件", "",
        f"- 結果フォルダ：{out}。引数：processes {args.processes}、smoke {args.smoke}。全体の壁時計 {seconds:.0f} s。scipy {scipy.__version__}、numpy {np.__version__}。",
        f"- 問題：パネルごとに split_set {SPLIT_SET} の fold {list(FOLDS)} × seed {list(SEEDS)}（合計 {len(tables['problems'])} 問題）。格子の点：{tables['points']}。",
        f"- 開始点 {plan['n_starts']}（Sobol。現状は先頭 {plan['n_current']} 点）、max_nfev {plan['budgets']}（継続も同じ値で 1 回）、DE maxiter {plan['de_maxiter']}（popsize 15、polish なし）。",
        f"- 判定の定数：損失 {LOSS_GAIN:.0%}、濃度 {N_CONCENTRATIONS}/3、問題 {N_PROBLEMS}/8、fold {N_FOLDS}/4、保留 {N_FLIPS}/8。必要な幅は {WIDTHS}。",
        "- 現状は A1 の先頭開始点の best_met の代表解。判定の比較の基準は、両方の規則とも現状の best_met の代表解（計画 4 節の定義どおり）。",
        "- t50・早い山の比が未算出（NaN）の問題・濃度は、改善の幅が定義できないので「改善した」に数えない（計画に規定なし。数は judgment.csv の n_cells_undefined と shape.csv）。", "",
        "## 段階ごとの学習側の損失（現状 → A1 → A2 → A3 → B）", ""]
    for panel in tables["panels"]:
        for rule in RULES:
            sections += [f"### {panel}、{rule}", "", markdown_table(stage_table(tables["reps"], panel, rule), 5), ""]
    sections += ["## 収束・谷の幅・評価の回数（設定ごと、問題の中央値）", "", t("summary_aggregate"), "",
                 "- met_fraction：開始点の最終終点（第 2 段の最後）のうち q_opt ≤ 1e-6 の割合。budget_stop_fraction：status 0（予算で停止）の割合。evaluations：全段の残差の評価の回数（B は DE を含む）。"
                 "valley_width：最良の損失から相対 0.1 % 以内の終点の数。問題ごとの値は summary.csv。", "",
                 "## 開始点の数に対する飽和（取り出し方の記述。区間推定ではない）", "", t("saturation_aggregate"), "",
                 "- 値は k 点を重複なしで 1,000 回取り出した最良損失の中央値 ÷ 64 点の最良 − 1 の、問題の中央値。10・90 % 点は saturation.csv。", "",
                 "## 範囲に張り付いた係数（代表解）", "", t("bounds"), "",
                 "## Ca の形（代表解、学習側の目標に対して。問題の中央値）", "", t("shape_ca"), "",
                 "- ratio = 予測の早い山の比、target_ratio = 目標の比、lag = t50 の予測 − 目標（s）。V の同じ指標は shape.csv（記述。判定には使わない）。", "",
                 "## V の形（記述）", "", t("shape_v"), "",
                 "## 判定（計画 7 節）", "", t("judgment"), "",
                 "- n_loss：損失が現状より相対 1 % 以上低い問題の数。n_ca：Ca の形が改善した問題（3 濃度中 2 以上）の数。n_secondary_folds：2 seed ともに改善した fold の数（4 中 3 以上で secondary_pass）。",
                 "- n_cells_unreachable：現状の誤差が両方の必要な幅より小さいセルの数（誤差が 0 になっても通らない。問題 × 濃度）。詳細は unreachable.csv。", "",
                 "### 食い違い（best_loss だけで満たした）の解", "", t("mismatch") if len(tables["mismatch"]) else "なし", "",
                 "### B 対 A3（best_loss、8 節）", "", t("b_vs_a3"), "",
                 "### 2 seed の間の損失差（参考）", "", t("seed_diff"), "",
                 "## C：平らさと差分の確認（A2・A3・B の best_loss の終点）", "",
                 "met の裏返り（今の差分と刻み 0.1 倍・10 倍の間。側ごとと、どちらかで）と、met に頼る読みの保留（どちらかでの裏返りが 8 問題中 3 以上）：", "", t("flips"), "",
                 f"- 保存した q_opt と、今の差分で計算し直した q_opt の最大の相対差：{tables['q_opt_max_diff']:.3g}。特異値・最小の方向の係数・q_opt は singular.csv。", "",
                 "## DE（B）の記録", "", t("de"), "",
                 "## 失敗・非収束", "",
                 f"- 無効な終点（非有限）：{tables['n_invalid']} 個。第 2 段の最終終点のうち met でないもの：{tables['n_not_met']} / {tables['n_final']}。DE の非有限の目的の回数は上の表（de_nonfinite）。", "",
                 "## 限界（計画 9 節）", ""] + [f"- {item}" for item in LIMITS] + [""]
    return "\n".join(sections)


# ---------------------------------------------------------------- 実行
def analyze(out: str, plan: dict, problems: list, endpoints: pd.DataFrame, u: np.ndarray, de: pd.DataFrame, de_u: np.ndarray, args: argparse.Namespace, seconds: float) -> None:
    n_current = plan["n_current"]
    panels = list(dict.fromkeys(p["panel"] for p in problems))
    n_folds = len(set((p["outer_fold"]) for p in problems if p["panel"] == panels[0]))
    n_seeds = len([p for p in problems if p["panel"] == panels[0]]) // n_folds
    reps, shapes, v_all, ca_all = representatives(problems, endpoints, u, n_current)
    judgment = judgment_table(reps, shapes, panels, n_folds, n_seeds)
    singular, saturation = singular_table(problems, reps, u), saturation_table(problems, endpoints, n_current)
    flips, summary = flip_table(singular), summary_table(problems, endpoints, de, n_current)
    judgment = judgment.merge(flips[["panel", "setting", "hold_met_reading"]], on=["panel", "setting"], how="left")
    judgment["hold_met_reading"] = judgment.hold_met_reading.map({True: "保留", False: "保留しない"}).fillna("C の対象外（A1）")
    reached = unreachable_table(reps, shapes, panels)
    stored = singular[singular.difference == "current"]
    final = endpoints[(endpoints.fit_stage == 2) & endpoints["last"]]
    excess = saturation.assign(excess=saturation["median"] / saturation.best_all - 1).groupby(["panel", "setting", "k"], sort=False).excess.median().reset_index()
    for name, table in dict(endpoints=endpoints, representatives=reps, shape=shapes, judgment=judgment, unreachable=reached, singular=singular, summary=summary,
                            saturation=saturation, de=de).items():
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    np.savez_compressed(os.path.join(out, "arrays.npz"), endpoint_u=u, de_u=de_u, rep_v=v_all, rep_ca=ca_all, rep_index=reps.rep.to_numpy())
    for panel in panels:
        waterfall_figure(problems, endpoints, reps, panel, os.path.join(out, f"waterfall_{panel}.png"), n_current)
        saturation_figure(saturation, panel, os.path.join(out, f"saturation_{panel}.png"))
        singular_figure(singular, panel, os.path.join(out, f"singular_{panel}.png"))
        for rule in RULES:
            waveform_figure(problems, reps, v_all, ca_all, panel, rule, os.path.join(out, f"waveforms_{panel}_{rule}.png"))
    tables = dict(problems=problems, panels=panels, points={p["panel"]: p["point"] for p in problems}, reps=reps, summary_aggregate=aggregate_summary(summary), saturation_aggregate=excess,
                  bounds=bound_table(reps), shape_ca=shape_summary(shapes, "ca"), shape_v=shape_summary(shapes, "v"), judgment=judgment,
                  mismatch=mismatch_detail(reps, judgment), b_vs_a3=b_versus_a3(reps, panels), seed_diff=seed_diff_table(reps), flips=flips, de=de.drop(columns=["de_message"]),
                  q_opt_max_diff=float((stored.q_opt - stored.stored_q_opt).abs().div(stored.stored_q_opt.abs().clip(lower=1e-300)).max()),
                  n_invalid=int((~endpoints.valid).sum()), n_not_met=int((~final.met).sum()), n_final=len(final))
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(args, out, plan, tables, seconds))
    sha = {path: data.file_sha256(path) for path in CODE_FILES}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(plan=plan, args=vars(args), panels={k: v[0] for k, v in PANELS.items()}, split_set=SPLIT_SET, folds=FOLDS, seeds=SEEDS, widths={f"{k[0]}|{k[1]}": v for k, v in WIDTHS.items()},
                       points=tables["points"], sha256=sha, seconds=seconds, versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)), f, indent=1, ensure_ascii=False)
    print(markdown_table(judgment, 3))


def run_all(out: str, plan: dict, args: argparse.Namespace) -> None:
    started = time.perf_counter()
    problems = read_problems(plan, PANELS, one_fold=args.smoke)
    jobs = make_jobs(problems, plan)
    print(f"問題 {len(problems)}、仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
    results = run_jobs(jobs, problems, plan, args.processes)
    endpoints, u, de, de_u = collect(results)
    endpoints.to_csv(os.path.join(out, "endpoints.csv"), index=False)        # 解析が止まっても終点は残す
    np.savez_compressed(os.path.join(out, "endpoints_u.npz"), u=u, de_u=de_u)
    analyze(out, plan, problems, endpoints, u, de, de_u, args, time.perf_counter() - started)


def run_timing(args: argparse.Namespace) -> None:
    """Fig1D・fold 1・seed 20261211 の 1 問題で、A1・A2・A3 の開始点 4 つ（本番の max_nfev）と B（本番の設定）を並列に 1 回ずつ。時間と評価の回数から本番を見積もる。"""
    problems = read_problems(FULL, {"Fig1D": PANELS["Fig1D"]}, one_fold=True)
    jobs = [dict(problem=0, setting="B", start=0)] + [dict(problem=0, setting=s, start=k) for s in ("A2", "A3", "A1") for k in range(4)]
    results = run_jobs(jobs, problems, FULL, args.processes)
    rows = []
    for r in results:
        evaluations = sum({(row["fit_stage"], row["start"]): row["series_evaluations"] for row, _ in r["rows"]}.values())
        rows.append(dict(setting=r["job"]["setting"], start=r["job"]["start"], seconds=r["seconds"], evaluations=evaluations + (r["de"]["info"]["de_evaluations"] if r["de"] else 0),
                         nfev=sum(row["nfev"] for row, _ in r["rows"]), n_endpoints=len(r["rows"]), final_loss=r["rows"][-1][0]["loss"]))
    table = pd.DataFrame(rows).sort_values(["setting", "start"])
    print(table.to_string())
    per_start = table[table.setting != "B"].groupby("setting").seconds.mean()
    cpu = 16 * (FULL["n_starts"] * per_start.sum() + table[table.setting == "B"].seconds.iloc[0])
    print(f"1 開始点の平均（s）：{per_start.round(2).to_dict()}、B 1 問題 {table[table.setting == 'B'].seconds.iloc[0]:.0f} s")
    print(f"16 問題の見積もり：CPU {cpu / 3600:.2f} 時間、18 プロセスで壁時計 約 {cpu / 18 / 60:.0f} 分以上（B が 1 つの仕事 {table[table.setting == 'B'].seconds.iloc[0] / 60:.1f} 分で下限）")


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=18, help="並列のプロセス数（既定 18）")
    parser.add_argument("--smoke", action="store_true", help="動作確認（各パネル 1 問題、開始点 2、max_nfev 5、DE maxiter 2）。--out に書く")
    parser.add_argument("--timing", action="store_true", help="1 問題の時間の実測（何も書かない）")
    parser.add_argument("--out", help="--smoke の書き込み先（既存の空でないフォルダは使わない）")
    args = parser.parse_args(argv[1:])
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    if args.timing:
        run_timing(args)
    elif args.smoke:
        if not args.out or os.path.exists(args.out) and os.listdir(args.out):
            parser.error("--smoke には存在しないか空の --out が要る")
        os.makedirs(args.out, exist_ok=True)
        run_all(args.out, SMOKE, args)
    else:
        with run_folder(RUN_NAME, "main の最適化の量の確認（開始点 64・予算 2,000・DE、学習側の損失と Ca の形）") as out:
            print(out, flush=True)
            run_all(out, FULL, args)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
