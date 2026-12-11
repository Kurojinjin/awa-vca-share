"""探し方の確認：判定の 16 fold を、開始点 64 で当てはめ直す（docs/current/search_coverage_check_plan.md 第 3 版 3・4・7 節、2026-12-09）。

仕事 1 つ = (モデル, fold, seed)。モデルは main・oneway・kq_zero・g5・direct（r = 3）、fold は判定の split_set 2〜5 の 16 個、seed は評価用の 5 個（20261221〜25）。
  データごとに 400 仕事（Fig1D、Fig5AB 案 A、案 B。1 回の実行で 1 データ）。split_set 1・r = 5・10・20・tandem・filter は当てはめ直さない。
設定：元の本評価（analyses/coupled_fig1d/evaluation.py・analyses/coupled_fig5/evaluation.py）の config・第 1 段の選択の点をそのまま使い、開始点の数だけ 4 → 64 にする。
  Sobol の列は同じ seed の同じ列なので、先頭 4 点は元の 4 開始点と一致する（実行の前に確かめ、終わった後の照合は first_starts.csv に残す）。
  評価のスクリプトは変えない。その関数（選択の表・仕事・文脈・fold）と coupled_search の当てはめを使う。
  main() を呼ばずにここで回すのは、1 回の当てはめから、全 64 終点の評価側の X と 2 つの代表解の予測を残すため。
代表解：best_loss（representative_rule_sensitivity.best_loss_endpoint。有効な終点のうち学習損失最小。主）、best_met（元の規則。q_opt ≤ 1e-6 のうち損失最小、無ければ best_loss）。

保存（結果フォルダ。データごと）：
    endpoints.csv：仕事 × 開始点（64）の終点。学習損失・q_opt・status・at_bound・評価側の X（j = J_V + J_Ca、j_v、j_ca、peak、post）・係数（物理の値、JSON）。
      X は coupled_judgment の定義（j_v・j_ca は coupled_search.score_row、peak は peak_error、post は post_stimulus_error）。
      無効な終点（損失が非有限）と、予測が非有限の終点は X を NaN にして valid・prediction_finite に残す。
    best_loss/・best_met/：代表解ごとの本評価と同じ形（jobs.csv・predictions.npz・folds.csv・folds.npz・config.json）。判定のスクリプトがそのまま読める。
    first_starts.csv：先頭 4 終点の学習損失と、元の jobs.csv の start_losses との最大相対差（全仕事。不一致も除外しない）。
    config.json、REPORT.md。
--smoke：各 5 モデル 1 仕事（fold 2-1、seed 1 個）、開始点 8（先頭 4 点の照合には 64 は要らない。時間のため）。--out に書き、results には何も残さない。
  先頭 4 終点が元の start_losses と相対 1e-9 で一致しなければ止める。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.search_checks.coverage fig1d --smoke --out <scratchpad のフォルダ>     動作確認
    nohup sh -c 'for d in fig1d fig5_a fig5_b; do python -m analyses.search_checks.coverage $d --processes 18; sleep 2; done' > logs/search_coverage_check.log 2>&1 &    本番（3 データを順に）
    tail -f logs/search_coverage_check.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.search_checks.coverage           （止める。結果フォルダの README の状態は「失敗」になる。sh の for も止めるなら pkill -f "for d in fig1d"）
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

import numpy as np
import pandas as pd
import scipy
import threadpoolctl

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import evaluation as fce
from analyses.coupled_fig1d import evaluation as ce
from analyses.coupled_fig5 import data as fd
from analyses.search_checks import optimization_budget as obc
from analyses.search_checks import representative_rule_sensitivity as rrs
from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import update as cu
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "search_coverage_check"
MODELS = ("main", "oneway", "kq_zero", "g5", "direct")
SLOW_FIRST = ("g5", "direct", "main", "oneway", "kq_zero")        # 重い仕事を先に流す
GROUPS = [f"{model}_r3" for model in MODELS]
FIXED = dict(main=None, oneway=cs.ONE_WAY, kq_zero=cs.KQ_ZERO, g5=None, direct=None)       # 固定する係数（coupled_search の fit_* と同じ）
JUDGE_SETS = [2, 3, 4, 5]
N_STARTS, N_ORIGINAL, N_SMOKE_STARTS = 64, 4, 8
TOLERANCE = 1e-9
X_NAMES = ("j", "j_v", "j_ca", "peak", "post")
RULES = ("best_loss", "best_met")
JUDGMENT_CONFIG = "configs/coupled_judgment.json"                 # peak・post の窓（Fig5AB の判定の config と同じ）
DATASETS = dict(
    fig1d=dict(label="Fig1D", config="configs/coupled_evaluation.json", search="results/2026-12-03/coupled_search/121543", case=None,
               original="results/2026-12-09/representative_rule_sensitivity/093744", read_folds=cs.read_folds),
    fig5_a=dict(label="Fig5AB 案 A", config="configs/fig5_coupled_evaluation.json", search="results/2026-12-03/coupled_search/121543", case="A",
                original="results/2026-12-09/representative_rule_sensitivity/104235", read_folds=fd.read_folds),
    fig5_b=dict(label="Fig5AB 案 B", config="configs/fig5_coupled_evaluation.json", search="results/2026-12-04/fig5_coupled_search/141606", case="B",
                original="results/2026-12-09/representative_rule_sensitivity/104858", read_folds=fd.read_folds),
)


# ---------------------------------------------------------------- 入力（境界の検査はここ）
def read_points(spec: dict, config: dict) -> list:
    """第 1 段の選択の表から、5 モデルの r = 3 の点 [(モデル, group, point)]。無ければ止める。"""
    if spec["case"] is None:
        selection, _ = ce.read_selection(spec["search"], config)
    else:
        selection, _ = fce.read_selection(spec["search"], config, spec["case"])
    missing = sorted(set(GROUPS) - set(selection.group))
    if missing:
        raise ValueError(f"選択の表に無い group: {missing}")
    return ce.evaluation_points(selection[selection.group.isin(GROUPS)], False)


def check_sobol_prefix(seeds: list) -> None:
    """Sobol の先頭 4 点が、4 点で作った列と同じ（開始点の次元は 7〜10）。違えば止める。"""
    for dim in range(7, 11):
        for seed in seeds:
            if not np.array_equal(cps.sobol_unit(dim, seed, N_STARTS)[:N_ORIGINAL], cps.sobol_unit(dim, seed, N_ORIGINAL)):
                raise ValueError(f"Sobol の先頭 {N_ORIGINAL} 点が {N_ORIGINAL} 点の列と違う: dim {dim}、seed {seed}")


def check_threads() -> None:
    """BLAS・OpenMP のスレッド数が 1 であること。"""
    counts = {info["internal_api"]: info["num_threads"] for info in threadpoolctl.threadpool_info()}
    if any(n != 1 for n in counts.values()):
        raise RuntimeError(f"スレッド数が 1 でない: {counts}")


# ---------------------------------------------------------------- 終点の評価（評価側の X）
def one_fold_run(fold: dict) -> dict:
    """coupled_judgment の peak_error・post_stimulus_error が読む run の形（fold 1 個）。"""
    return dict(eval_mean_v=fold["eval_mean"]["v"][None], eval_mean_ca=fold["eval_mean"]["ca"][None],
                d_v=fold["scales"]["v"]["d"][None], d_ca=fold["scales"]["ca"]["d"][None])


def x_values(v: np.ndarray, ca: np.ndarray, fold: dict, judgment: dict) -> dict:
    """予測 V̂・Ĉa (5, 600) → 評価側の X（j = J_V + J_Ca、j_v、j_ca、peak、post）。判定のスクリプトと同じ関数で作る。"""
    scores, run = cs.score_row(v, ca, fold), one_fold_run(fold)
    return dict(j=scores["j_v"] + scores["j_ca"], j_v=scores["j_v"], j_ca=scores["j_ca"],
                peak=float(cj.peak_error(v[None, None], run, judgment)[0, 0]), post=float(cj.post_stimulus_error(v[None, None], ca[None, None], run, judgment)[0, 0]))


def evaluation_values(simulate, x: np.ndarray, valid: bool, p: dict, fold: dict, judgment: dict) -> dict:
    """物理の係数 x の評価側の X。無効な終点・非有限の予測は X を NaN にして prediction_finite = False（記録として残す）。"""
    nan = dict.fromkeys(X_NAMES, np.nan)
    if not valid:
        return dict(prediction_finite=False, **nan)
    prediction = simulate(p["xi"], x, p["fit"]["e"], p["fit"]["tau_k"])
    if not (np.isfinite(prediction["v"]).all() and np.isfinite(prediction["ca"]).all()):
        return dict(prediction_finite=False, **nan)
    return dict(prediction_finite=True, **x_values(prediction["v"], prediction["ca"], fold, judgment))


def endpoint_row(model: str, end: dict, free: np.ndarray, region: cps.Region, p: dict, fold: dict, judgment: dict) -> dict:
    """第 2 段の終点 1 つ → 学習損失・収束・境界・評価側の X・係数（物理の値、JSON）。"""
    x = cu.physical(region, end["u"], FIXED[model])
    return dict(loss=end["loss"], q_opt=end["q_opt"], status=end["status"], valid=end["valid"], met=end["met"], nfev=end["nfev"],
                at_bound=" ".join(cu.at_bound(end["u"], free, region.names, p["tolerance"])), coefficients=json.dumps(dict(zip(region.names, x.tolist()))),
                **evaluation_values(cs.COUPLED[model][1], x, end["valid"], p, fold, judgment))


# ---------------------------------------------------------------- 仕事
def representative_result(job: dict, solution: dict, p: dict, fold: dict, seconds: float) -> dict:
    """代表解 1 つ → dict(row（jobs.csv の 1 行。coupled_search.run_job と同じ列）、v_hat・ca_hat (5, 600))。"""
    prediction = cs.COUPLED[job["model"]][1](p["xi"], solution["x"], p["fit"]["e"], p["fit"]["tau_k"])
    info = dict(cs.fit_info(solution, p["tolerance"]), e=p["fit"]["e"])
    row = dict(job=job["job"], model=job["model"], group=job["group"], point=json.dumps(job["point"]), split_set=job["split_set"], outer_fold=job["outer_fold"],
               seed=job["seed"], **cs.score_row(prediction["v"], prediction["ca"], fold), **info, seconds=seconds)
    return dict(row=row, v_hat=prediction["v"], ca_hat=prediction["ca"])


def run_job(job: dict) -> dict:
    """仕事 1 つ。返り値：job、best_loss・best_met（representative_result）、endpoints（64 終点の行）。例外はそのまま上げる。"""
    started, c = time.perf_counter(), cs.CONTEXT
    model, fold = job["model"], c["folds"][(job["split_set"], job["outer_fold"])]
    p = obc.build_problem(model, c["config"], fold, job["seed"], job["point"], dict(n_starts=c["n_starts"], budgets={}))
    solution = cs.COUPLED[model][0](p["fit"], job["point"]["r"], job["seed"])
    fitted = solution["fitted"]
    ends = cu.last_endpoints(fitted["second"])
    if len(ends) != c["n_starts"]:
        raise ValueError(f"第 2 段の終点の数 {len(ends)} が開始点の数 {c['n_starts']} と違う")
    endpoints = [dict(job=job["job"], model=model, split_set=job["split_set"], outer_fold=job["outer_fold"], seed=job["seed"], start=end["start"],
                      **endpoint_row(model, end, fitted["free_second"], solution["region"], p, fold, c["judgment"])) for end in ends]
    best = rrs.best_loss_endpoint(fitted)
    by_rule = dict(best_loss=dict(solution, best=best, x=cu.physical(solution["region"], best["u"], FIXED[model])), best_met=solution)
    seconds = time.perf_counter() - started
    return dict(job=job["job"], endpoints=endpoints, **{rule: representative_result(job, by_rule[rule], p, fold, seconds) for rule in RULES})


def run_jobs(jobs: list, context: dict, processes: int) -> list:
    """仕事を multiprocessing.Pool で並べて、job の順の結果のリストを返す。1 つでも例外が出れば全体が止まる。"""
    started, results = time.perf_counter(), []
    with multiprocessing.Pool(processes, initializer=cs.init_worker, initargs=(context,)) as pool:
        for n, result in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
            row = result["best_loss"]["row"]
            print(f"{n}/{len(jobs)} {time.perf_counter() - started:.0f}s job {row['job']} {row['group']} fold {row['split_set']}-{row['outer_fold']} seed {row['seed']} "
                  f"{row['seconds']:.1f}s J_V {row['j_v']:.4g} J_Ca {row['j_ca']:.4g}", flush=True)
            results.append(result)
    return sorted(results, key=lambda result: result["job"])


def make_run_jobs(points: list, fold_keys: list, seeds: list) -> list:
    """仕事のリスト（job 番号は coupled_search.make_jobs のもの）。重いモデルが先。"""
    return sorted(cs.make_jobs(points, fold_keys, seeds), key=lambda job: SLOW_FIRST.index(job["model"]))


# ---------------------------------------------------------------- 先頭 4 終点の照合
def first_start_check(endpoints: pd.DataFrame, original_jobs: pd.DataFrame) -> pd.DataFrame:
    """仕事ごとに、先頭 N_ORIGINAL 開始点の学習損失と、元の jobs.csv の start_losses の最大相対差。
    NaN の位置が違えば inf。元の仕事が無い・開始点の数が違えば止める。"""
    keys = ["split_set", "outer_fold", "seed"]
    original = original_jobs.assign(model=original_jobs.group.str.replace("_r3", "", regex=False)).set_index(["model"] + keys)
    rows = []
    for key, g in endpoints.groupby(["model"] + keys):
        new = g.sort_values("start").loss.to_numpy()[:N_ORIGINAL]
        old = np.array(json.loads(original.loc[key, "start_losses"]))
        if new.shape != old.shape:
            raise ValueError(f"{key}：開始点の数が元と違う（{new.shape} と {old.shape}）")
        same_nan = np.array_equal(np.isnan(new), np.isnan(old))
        diff = np.abs(new - old) / np.maximum(np.abs(old), 1e-300)
        rows.append(dict(zip(["model"] + keys, key), max_relative_difference=float(np.nanmax(diff, initial=0.0)) if same_nan else np.inf))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 実行
def write_config(folder: str, config: dict, args: dict, context: dict, info: dict) -> None:
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(dict(config=config, args=args, effective_fit=context["settings"], run=info), f, indent=1, ensure_ascii=False)


def report_text(name: str, spec: dict, out: str, info: dict, models: pd.DataFrame, check: pd.DataFrame) -> str:
    """REPORT.md：条件と数値だけ（解釈は analyses/search_checks/sufficiency_summary.py）。"""
    bad = check[check.max_relative_difference > TOLERANCE]
    return "\n".join([
        f"# 探し方の確認：開始点 {info['n_starts']}（{spec['label']}）", "",
        "- 計画：docs/current/search_coverage_check_plan.md 第 3 版。元の本評価の設定のまま、開始点の数だけ 4 → 64（Sobol。先頭 4 点は元の 4 開始点）。評価のスクリプトは変えていない。",
        f"- 結果フォルダ：{out}。引数：dataset {name}、processes {info['processes']}、smoke {info['smoke']}。設定：{spec['config']}、第 1 段：{spec['search']}、元の結果：{spec['original']}。コードの sha256 は config.json。",
        f"- 仕事：{info['n_jobs']} 個（モデル {len(MODELS)} × fold {len(info['folds'])}（判定の split_set {JUDGE_SETS}）× seed {len(info['seeds'])}）。seed {info['seeds']}。全体の壁時計 {info['seconds_total']:.0f} s。",
        f"- 条件：開始点 {info['n_starts']}、max_nfev {info['max_nfev']}、継続 1 回、w の罰則 β・E の倍率は元の config。代表解は best_loss（主）と best_met。",
        "- 保存：endpoints.csv（全終点、評価側の X・係数つき）、best_loss/・best_met/（本評価と同じ形）、first_starts.csv（先頭 4 終点の照合）。", "",
        "## モデルごと（best_loss の代表解）", "", markdown_table(models, 4), "",
        "## 先頭 4 終点の元の結果との照合", "",
        f"- {len(check)} 仕事、最大相対差 {check.max_relative_difference.max():.3g}、許容 {TOLERANCE:g} を超えた仕事 {len(bad)}（除外していない。一覧は first_starts.csv）。", ""])


def run(name: str, args: argparse.Namespace, out: str) -> None:
    spec = DATASETS[name]
    started = time.perf_counter()
    with open(spec["config"]) as f:
        config = json.load(f)
    with open(JUDGMENT_CONFIG) as f:
        judgment = json.load(f)
    n_starts = N_SMOKE_STARTS if args.smoke else N_STARTS
    points = read_points(spec, config)                                  # 第 1 段との照合は元の config（開始点 4）で行う
    config = dict(config, starts=dict(config["starts"], n_starts=n_starts), split_sets=JUDGE_SETS)
    check_threads()
    check_sobol_prefix(config["seeds"])
    fold_keys = [(s, o) for s in JUDGE_SETS for o in config["outer_folds"]]
    folds = spec["read_folds"](config, fold_keys)
    jobs = make_run_jobs(points, fold_keys, config["seeds"])
    if args.smoke:
        jobs = [next(job for job in jobs if job["model"] == model) for model in MODELS]
        folds = {key: folds[key] for key in {(job["split_set"], job["outer_fold"]) for job in jobs}}
    context = dict(cs.make_context(config, folds, config["e_factor"], config["beta"], n_starts, config["fit"]["max_nfev"]), judgment=judgment)
    print(f"仕事 {len(jobs)} 個、開始点 {n_starts}、プロセス {args.processes}", flush=True)
    results = run_jobs(jobs, context, args.processes)
    endpoints = pd.DataFrame([row for result in results for row in result["endpoints"]])
    endpoints.to_csv(os.path.join(out, "endpoints.csv"), index=False)
    check = first_start_check(endpoints, pd.read_csv(os.path.join(spec["original"], "jobs.csv")))
    check.to_csv(os.path.join(out, "first_starts.csv"), index=False)
    print(f"先頭 {N_ORIGINAL} 終点の照合：{len(check)} 仕事、最大相対差 {check.max_relative_difference.max():.3g}", flush=True)
    if args.smoke and (check.max_relative_difference > TOLERANCE).any():
        raise ValueError(f"先頭 {N_ORIGINAL} 終点が元の start_losses と相対 {TOLERANCE:g} で一致しない（first_starts.csv）")
    info = dict(n_jobs=len(jobs), folds=[f"{s}-{o}" for s, o in fold_keys], seeds=sorted({job["seed"] for job in jobs}), processes=args.processes, smoke=args.smoke,
                seconds_total=time.perf_counter() - started, n_starts=n_starts, max_nfev=config["fit"]["max_nfev"], search_folder=spec["search"], original=spec["original"],
                sha256={path: data.file_sha256(path) for path in [spec["config"], JUDGMENT_CONFIG] + code_files()},
                versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
    for rule in RULES:
        folder = os.path.join(out, rule)
        os.makedirs(folder)
        table = cs.write_outputs(folder, [result[rule] for result in results], folds)
        write_config(folder, config, dict(case=spec["case"], dataset=name, rule=rule), context, info)
    write_config(out, config, dict(case=spec["case"], dataset=name, processes=args.processes, smoke=args.smoke), context, info)
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(name, spec, out, info, cs.model_summary(pd.read_csv(os.path.join(out, "best_loss", "jobs.csv"))), check))
    print(markdown_table(cs.model_summary(table), 4))


def code_files() -> list:
    return cs.CODE_FILES + ["analyses/coupled_fig1d/evaluation.py", "analyses/coupled_fig5/evaluation.py", "analyses/coupled_fig5/data.py", "analyses/search_checks/optimization_budget.py", "analyses/search_checks/representative_rule_sensitivity.py",
                            "analyses/search_checks/coverage.py"]


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--processes", type=int, default=18, help="並列のプロセス数（既定 18）")
    parser.add_argument("--smoke", action="store_true", help="動作確認（5 モデル 1 仕事、開始点 8）。--out に書く")
    parser.add_argument("--out", help="--smoke の書き込み先（存在しないか空のフォルダ）")
    args = parser.parse_args(argv[1:])
    if multiprocessing.get_start_method() != "fork":
        raise RuntimeError("fork でないと、仕事の関数が子のプロセスに渡らない")
    if args.smoke:
        if not args.out or os.path.exists(args.out) and os.listdir(args.out):
            parser.error("--smoke には存在しないか空の --out が要る")
        os.makedirs(args.out, exist_ok=True)
        run(args.dataset, args, args.out)
    else:
        spec = DATASETS[args.dataset]
        with run_folder(RUN_NAME, f"探し方の確認：開始点 {N_STARTS}（{spec['label']}、判定の 16 fold × seed 5 × 5 モデル、元 {spec['original']}）") as out:
            print(out, flush=True)
            run(args.dataset, args, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
