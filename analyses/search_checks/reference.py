"""探し方の確認（別系統の参照）：5 モデルを A3 と DE で当てはめ直す（docs/current/search_coverage_check_plan.md 第 3 版 11.3 (a)・11.8、2026-12-09）。

問題：Fig1D と Fig5AB 案 B の、判定の split_set 2〜5 の outer fold 1 × seed 20261221 × 5 モデル（r = 3）＝ 40 問題。
  格子の点・fold・外側の設定は、本評価（analyses/search_checks/coverage.py と同じ元の config・第 1 段の選択）。当てはめに使うのは外側学習だけ、評価側の X は保存のためだけに計算する。
探し方（analyses/search_checks/optimization_budget.py の A3・B を 5 モデルに広げたもの。判定の基準は持たず、全終点を保存する）：
    A3 = 第 2 段だけ（全自由係数）、Sobol 64 点（動的な自由係数の数の次元。w はリッジ解、direct の w_z は 0）、max_nfev 2,000（継続も同じ値で 1 回）。
         開始点の次元は、そのモデルの第 2 段の動的な自由係数の数（main 9、oneway 7、kq_zero 8、g5 10、direct 9）。main は optimization_budget_check の A3 と同じ。
    B  = differential_evolution（rand1bin、tol 0、popsize 15、maxiter 1,000、seed = 問題の seed、polish なし、目的 = ‖f‖²）→ その最良点から trf（max_nfev 2,000）。
  係数の並び・範囲・残差は、モデルごとの make_region・make_residual（main・oneway・kq_zero は coupled_update、g5 は coupled_voltage_brake、direct は coupled_direct）。
保存：endpoints.csv（問題 × 探し方 × 開始点の終点。学習損失・q_opt・status・at_bound・評価側の X・係数。search_coverage_check.endpoint_row と同じ列）、
    de.csv（B の DE の記録）、REPORT.md、config.json。解析（参照との差・感度分析）は analyses/search_checks/sufficiency_summary.py。
--datasets・--models・--problems・--outer-folds：問題を選ぶ（--outer-folds の既定は 1。2026-12-10 の案 B main の 16 fold の診断で足した）（11.8：g5 だけ split_set 2・4 に減らすときは、2 回に分けて走らせる）。--problems は split_set の番号。
--timing：Fig1D・split_set 2 の 5 モデルで、A3 の開始点 4 つと B（DE maxiter 2）の時間を測り、本番の見積もりを出す（何も書かない）。
    B の本番の時間 = DE の 1 評価あたりの秒 × 本番の DE の評価の回数（15 × 次元 × 1001）+ DE の後の trf の秒（実測）。DE を最後まで回さず、評価の回数で外挿する。
--smoke：各データの先頭 1 問題 × 選んだモデル、開始点 2、max_nfev 5、DE maxiter 2（動作確認。--out に書く）。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.search_checks.reference --timing
    python -m analyses.search_checks.reference --smoke --out <scratchpad のフォルダ>
    nohup python -m analyses.search_checks.reference --processes 18 > logs/search_reference_check.log 2>&1 &              本番（全 40 問題）
    nohup python -m analyses.search_checks.reference --processes 18 --models main oneway kq_zero direct ... / --models g5 --problems 2 4 ...    縮小（11.8）
    tail -f logs/search_reference_check.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.search_checks.reference           （止める。結果フォルダの README の状態は「失敗」になる）
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import heapq
import json
import multiprocessing
import sys
import time

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import differential_evolution

from analyses.coupled_fig1d import search as cs
from analyses.search_checks import optimization_budget as obc
from analyses.search_checks import coverage as scc
from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import direct as cd
from awa_vca.coupled import update as cu
from awa_vca.coupled import voltage_brake as cb
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "search_reference_check"
DATASET_NAMES = ("fig1d", "fig5_b")
SPLIT_SETS, OUTER_FOLDS, SEED = (2, 3, 4, 5), (1, 2, 3, 4), 20261221
FULL = dict(n_starts=64, de_maxiter=1000, budgets=dict(A3=2000, B=2000))
SMOKE = dict(n_starts=2, de_maxiter=2, budgets=dict(A3=5, B=5))
TIMING = dict(FULL, de_maxiter=2)
DE_POPSIZE = 15
TIMING_STARTS = 4
PROBLEMS, PLAN = [], {}                                   # 仕事が使う問題と設定（init_worker が入れる。仕事の中では読むだけ）


# ---------------------------------------------------------------- 問題
def model_setup(model: str, p: dict) -> dict:
    """モデルの第 2 段：region、自由な座標 free、residual_for(free, tally)、開始点の w の部分 tail（リッジの w。direct は w_z = 0 の座標 0.5 も）。"""
    fit, r, fixed = p["fit"], len(p["w_unit"]), scc.FIXED[model]
    if model == "g5":
        region = cb.make_region(fit["a_t"], r)
        tail = cu.ridge_unit(fit["xi"], fit["scales_v"], fit["beta"], region.z_low[cb.N_BRAKE:], region.z_high[cb.N_BRAKE:])
        return dict(region=region, free=cb.free_indices(r, True), tail=tail, residual_for=lambda free, tally: cb.make_residual(fit, region, free, tally))
    if model == "direct":
        region = cd.make_region(fit["a_t"], r, p["chi_zm_high"])
        w = cu.ridge_unit(fit["xi"], fit["scales_v"], fit["beta"], region.z_low[cu.N_DYNAMIC:cu.N_DYNAMIC + r], region.z_high[cu.N_DYNAMIC:cu.N_DYNAMIC + r])
        return dict(region=region, free=cd.free_indices(r, True), tail=np.concatenate([w, np.full(r, 0.5)]),
                    residual_for=lambda free, tally: cd.make_residual(fit, region, free, tally))
    region = cu.make_region(fit["a_t"], r, p["chi_zm_high"])
    return dict(region=region, free=cu.free_indices(r, True, fixed), tail=p["w_unit"], residual_for=lambda free, tally: cu.make_residual(fit, region, free, tally, fixed))


def read_problems(plan: dict, datasets: tuple, split_sets: tuple, outer_folds: tuple, models: tuple, judgment: dict) -> list:
    """データ × split_set × outer fold × モデルの問題（number を振る）。点は本評価の第 1 段の選択。"""
    problems = []
    for name in datasets:
        spec = scc.DATASETS[name]
        with open(spec["config"]) as f:
            config = json.load(f)
        points = {model: point for model, _, point in scc.read_points(spec, config)}
        keys = [(s, o) for s in split_sets for o in outer_folds]
        folds = spec["read_folds"](config, keys)
        cs.init_worker(dict(config=config))
        for key in keys:
            for model in models:
                p = obc.build_problem(model, config, folds[key], SEED, points[model], plan)
                problems.append(dict(p, number=len(problems), dataset=name, model=model, fold=folds[key], judgment=judgment,
                                     chi_zm_high=config["bounds"]["chi_zm_high"]))
    return problems


# ---------------------------------------------------------------- 仕事
def init_worker(problems: list, plan: dict) -> None:
    PROBLEMS[:] = problems
    PLAN.update(plan)


def key_of(p: dict, method: str, start: int) -> dict:
    return dict(problem=p["number"], dataset=p["dataset"], model=p["model"], split_set=p["split_set"], outer_fold=p["outer_fold"], seed=p["seed"], method=method, start=start)


def run_start(job: dict) -> dict:
    """A3 の開始点 1 つ：第 2 段だけ、Sobol の点 + w の部分から trf（継続 1 回まで）。"""
    p, started = PROBLEMS[job["problem"]], time.perf_counter()
    s = model_setup(p["model"], p)
    sobol = cps.sobol_unit(len(s["free"]) - len(s["tail"]), p["seed"], PLAN["n_starts"])[job["start"]]
    tally = dict(evaluations=0, nonfinite=0)
    ends = cu.fit_stage(s["residual_for"](s["free"], tally), np.concatenate([sobol, s["tail"]])[None], s["free"], len(s["region"].names), p["settings"]["A3"], 2)
    row = dict(key_of(p, "A3", job["start"]), **scc.endpoint_row(p["model"], ends[-1], s["free"], s["region"], p, p["fold"], p["judgment"]),
               evaluations=tally["evaluations"], seconds=time.perf_counter() - started)
    return dict(job=job, row=row, de=None, seconds=row["seconds"])


def run_de(job: dict) -> dict:
    """B：第 2 段の全自由座標の [0, 1] の箱で differential_evolution → 最良点から trf。非有限の目的は inf を返す。"""
    p, started = PROBLEMS[job["problem"]], time.perf_counter()
    s = model_setup(p["model"], p)
    tally_de, tally_trf = dict(evaluations=0, nonfinite=0), dict(evaluations=0, nonfinite=0)
    residual = s["residual_for"](s["free"], tally_de)

    def objective(u):
        f = residual(u)
        return float(f @ f) if np.isfinite(f).all() else np.inf

    de = differential_evolution(objective, [(0.0, 1.0)] * len(s["free"]), popsize=DE_POPSIZE, maxiter=PLAN["de_maxiter"], seed=p["seed"], polish=False,
                                strategy="rand1bin", tol=0)
    de_seconds = time.perf_counter() - started
    ends = cu.fit_stage(s["residual_for"](s["free"], tally_trf), de.x[None], s["free"], len(s["region"].names), p["settings"]["B"], 2)
    seconds = time.perf_counter() - started
    row = dict(key_of(p, "B", 0), **scc.endpoint_row(p["model"], ends[-1], s["free"], s["region"], p, p["fold"], p["judgment"]), evaluations=tally_trf["evaluations"], seconds=seconds)
    info = dict(key_of(p, "B", 0), de_loss=float(de.fun), de_nit=int(de.nit), de_nfev=int(de.nfev), de_evaluations=tally_de["evaluations"], de_nonfinite=tally_de["nonfinite"],
                de_success=bool(de.success), de_message=str(de.message), de_seconds=de_seconds, de_population_sd_max=float(np.std(de.population, axis=0).max()),
                n_free=len(s["free"]))
    return dict(job=job, row=row, de=info, seconds=seconds)


def run_job(job: dict) -> dict:
    return run_de(job) if job["method"] == "B" else run_start(job)


def make_jobs(problems: list, n_starts: int) -> list:
    """重い順：B（モデルが重い順）、A3 の開始点（同じ順）。"""
    order = sorted(problems, key=lambda p: scc.SLOW_FIRST.index(p["model"]))
    return [dict(problem=p["number"], method="B", start=0) for p in order] + [dict(problem=p["number"], method="A3", start=k) for p in order for k in range(n_starts)]


def run_jobs(jobs: list, problems: list, plan: dict, processes: int) -> list:
    started, results = time.perf_counter(), []
    with multiprocessing.Pool(processes, initializer=init_worker, initargs=(problems, plan)) as pool:
        for n, result in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
            row = result["row"]
            print(f"{n}/{len(jobs)} {time.perf_counter() - started:.0f}s 問題 {row['problem']} {row['dataset']} {row['model']} fold {row['split_set']}-{row['outer_fold']} "
                  f"{row['method']} 開始点 {row['start']} {result['seconds']:.1f}s loss {row['loss']:.4g} q_opt {row['q_opt']:.3g} status {row['status']}", flush=True)
            results.append(result)
    return results


# ---------------------------------------------------------------- 時間の見積もり
def estimate_wall(durations: list, processes: int) -> float:
    """仕事の秒のリスト → 長い順に、空いたプロセスへ割り当てたときの壁時計（秒）。"""
    loads = [0.0] * processes
    heapq.heapify(loads)
    for d in sorted(durations, reverse=True):
        heapq.heappush(loads, heapq.heappop(loads) + d)
    return max(loads)


def timing_table(results: list) -> pd.DataFrame:
    """モデルごと：A3 の 1 開始点の秒・評価の回数、DE の 1 評価の秒、B の本番の見積もり（DE の評価を本番の回数に外挿 + DE の後の trf の実測）。"""
    rows = []
    for model in scc.MODELS:
        starts = [r["row"] for r in results if r["row"]["model"] == model and r["row"]["method"] == "A3"]
        de = next(r for r in results if r["row"]["model"] == model and r["row"]["method"] == "B")
        info = de["de"]
        full_evaluations = info["de_nfev"] / (TIMING["de_maxiter"] + 1) * (FULL["de_maxiter"] + 1)
        per_evaluation = info["de_seconds"] / info["de_nfev"]
        trf_seconds = de["seconds"] - info["de_seconds"]
        rows.append(dict(model=model, a3_start_seconds=float(np.mean([r["seconds"] for r in starts])), a3_start_evaluations=float(np.mean([r["evaluations"] for r in starts])),
                         de_ms_per_evaluation=1000 * per_evaluation, de_full_evaluations=full_evaluations, trf_after_de_seconds=trf_seconds,
                         b_seconds_estimate=per_evaluation * full_evaluations + trf_seconds, n_free=info["n_free"]))
    return pd.DataFrame(rows)


def estimate_totals(table: pd.DataFrame, n_problems: dict, processes: int) -> dict:
    """n_problems {モデル: 問題の数}（2 データ分）→ CPU 時間と、18 プロセスの壁時計の見積もり（A3 の 64 開始点は別々の仕事、B は 1 仕事）。"""
    durations, cpu = [], 0.0
    for r in table.itertuples():
        n = n_problems[r.model]
        durations += [r.a3_start_seconds] * (FULL["n_starts"] * n) + [r.b_seconds_estimate] * n
        cpu += n * (FULL["n_starts"] * r.a3_start_seconds + r.b_seconds_estimate)
    return dict(cpu_hours=cpu / 3600, wall_hours=estimate_wall(durations, processes) / 3600)


def run_timing(args: argparse.Namespace, judgment: dict) -> None:
    problems = read_problems(TIMING, ("fig1d",), (2,), (1,), scc.MODELS, judgment)
    jobs = [dict(problem=p["number"], method="B", start=0) for p in problems] + [dict(problem=p["number"], method="A3", start=k) for p in problems for k in range(TIMING_STARTS)]
    table = timing_table(run_jobs(jobs, problems, TIMING, args.processes))
    print(table.to_string())
    full = estimate_totals(table, {m: 2 * len(SPLIT_SETS) for m in scc.MODELS}, args.processes)
    reduced = estimate_totals(table, {m: 2 * (2 if m == "g5" else len(SPLIT_SETS)) for m in scc.MODELS}, args.processes)
    print(f"本番の見積もり（全 40 問題、{args.processes} プロセス）：CPU {full['cpu_hours']:.2f} 時間、壁時計 {full['wall_hours']:.2f} 時間")
    print(f"縮小（g5 だけ split_set 2・4、36 問題）：CPU {reduced['cpu_hours']:.2f} 時間、壁時計 {reduced['wall_hours']:.2f} 時間")


# ---------------------------------------------------------------- 実行
def report_text(args: argparse.Namespace, out: str, plan: dict, endpoints: pd.DataFrame, de: pd.DataFrame, seconds: float) -> str:
    """REPORT.md：条件と数値だけ（解釈は analyses/search_checks/sufficiency_summary.py）。"""
    best = endpoints[endpoints.valid].groupby(["dataset", "model", "split_set", "outer_fold", "method"]).loss.min().unstack("method").reset_index()
    return "\n".join([
        "# 探し方の確認（別系統の参照）", "",
        "- 計画：docs/current/search_coverage_check_plan.md 第 3 版 11.3 (a)・11.8。analyses/search_checks/optimization_budget.py の A3・B を 5 モデルに広げた。",
        f"- 結果フォルダ：{out}。引数：processes {args.processes}、datasets {args.datasets}、models {args.models}、problems（split_set）{sorted(endpoints.split_set.unique().tolist())}、outer_folds {sorted(endpoints.outer_fold.unique().tolist())}、smoke {args.smoke}。全体の壁時計 {seconds:.0f} s。コードの sha256 は config.json。",
        f"- 問題：{endpoints.groupby(['dataset', 'model', 'split_set', 'outer_fold']).ngroups} 個（データ {args.datasets} × split_set {sorted(endpoints.split_set.unique().tolist())} × outer fold {sorted(endpoints.outer_fold.unique().tolist())} × モデル {args.models}）、seed {SEED}、r = 3。",
        f"- 条件：A3 = 第 2 段だけ・Sobol {plan['n_starts']} 点・max_nfev {plan['budgets']['A3']}。B = DE（rand1bin、tol 0、popsize {DE_POPSIZE}、maxiter {plan['de_maxiter']}、polish なし）→ trf max_nfev {plan['budgets']['B']}。",
        "", "## 問題ごとの最良の学習損失（有効な終点）", "", markdown_table(best, 5), "",
        "## DE の記録", "", markdown_table(de.drop(columns=["de_message", "problem"]), 4), "",
        "- 全終点は endpoints.csv（A3 は開始点ごと、B は 1 終点）。参照 = A3・B・本評価の 64 開始点の学習損失最小は、analyses/search_checks/sufficiency_summary.py で作る。", ""])


def run_all(out: str, plan: dict, args: argparse.Namespace, judgment: dict) -> None:
    started = time.perf_counter()
    split_sets = args.problems[:1] if args.smoke else args.problems
    outer_folds = args.outer_folds[:1] if args.smoke else args.outer_folds
    datasets = args.datasets
    problems = read_problems(plan, tuple(datasets), tuple(split_sets), tuple(outer_folds), tuple(args.models), judgment)
    jobs = make_jobs(problems, plan["n_starts"])
    print(f"問題 {len(problems)}、仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
    results = run_jobs(jobs, problems, plan, args.processes)
    endpoints = pd.DataFrame([r["row"] for r in sorted(results, key=lambda r: (r["row"]["problem"], r["row"]["method"], r["row"]["start"]))])
    de = pd.DataFrame([r["de"] for r in sorted((r for r in results if r["de"] is not None), key=lambda r: r["de"]["problem"])])
    endpoints.to_csv(os.path.join(out, "endpoints.csv"), index=False)
    de.to_csv(os.path.join(out, "de.csv"), index=False)
    seconds = time.perf_counter() - started
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(args, out, plan, endpoints, de, seconds))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(plan=plan, args=vars(args), seed=SEED, outer_folds=outer_folds, split_sets=split_sets, datasets=list(datasets), seconds=seconds,
                       sha256={path: data.file_sha256(path) for path in scc.code_files() + ["analyses/search_checks/reference.py"]},
                       versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)), f, indent=1, ensure_ascii=False)
    print(markdown_table(endpoints[endpoints.valid].groupby(["dataset", "model", "method"]).loss.median().unstack("method").reset_index(), 5))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=18, help="並列のプロセス数（既定 18）")
    parser.add_argument("--models", nargs="+", default=list(scc.MODELS), choices=scc.MODELS, help="当てはめるモデル（既定は 5 つ全部）")
    parser.add_argument("--problems", nargs="+", type=int, default=list(SPLIT_SETS), choices=SPLIT_SETS, help="split_set の番号（既定は 2〜5）")
    parser.add_argument("--outer-folds", nargs="+", type=int, default=[1], choices=OUTER_FOLDS, help="outer fold の番号（既定は 1）")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES, help="データ（既定は両方）")
    parser.add_argument("--smoke", action="store_true", help="動作確認（各データの先頭 1 問題、開始点 2、max_nfev 5、DE maxiter 2）。--out に書く")
    parser.add_argument("--timing", action="store_true", help="時間の実測と本番の見積もり（何も書かない）")
    parser.add_argument("--out", help="--smoke の書き込み先（存在しないか空のフォルダ）")
    args = parser.parse_args(argv[1:])
    if multiprocessing.get_start_method() != "fork":
        raise RuntimeError("fork でないと、仕事の関数が子のプロセスに渡らない")
    scc.check_threads()
    with open(scc.JUDGMENT_CONFIG) as f:
        judgment = json.load(f)
    if args.timing:
        run_timing(args, judgment)
    elif args.smoke:
        if not args.out or os.path.exists(args.out) and os.listdir(args.out):
            parser.error("--smoke には存在しないか空の --out が要る")
        os.makedirs(args.out, exist_ok=True)
        run_all(args.out, SMOKE, args, judgment)
    else:
        with run_folder(RUN_NAME, f"探し方の確認（別系統の参照）：A3（Sobol 64）と DE、{len(args.models)} モデル × {args.datasets} × split_set {args.problems} × outer fold {args.outer_folds}") as out:
            print(out, flush=True)
            run_all(out, FULL, args, judgment)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
