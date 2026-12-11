"""段階 3（docs/coupled/ca_readout_state_plan.md）：Ca の読み出し元を分けたモデル（awa_vca/coupled/readout_state.py）の当てはめ。

比較の相手は保存した main_r3（Fig1D 231132、Fig5AB 案 B 153303）。設定・点・fold・seed は、その結果フォルダの config.json と jobs.csv から読む（同じ値を使うため）。
段は 2 つ（計画 6 節）：
- train_check（段 2）：split_set 1 の 4 fold × 5 seed。実装・動作の確認だけ（評価側の J・t50・分類は計算しない）。
  量：学習損失（main との比、入れ子の破れの件数と原因）、met、τ_c の境界、nfev、非有限、所要時間。
- evaluation（段 3）：判定の 20 fold × 5 seed。jobs.csv に評価側の J も入れ（coupled_search.score_row）、coupled_judgment.read_run で読める形で書く。判定は別のスクリプト。
結果：results/<日付>/ca_readout_state/<時刻>/（jobs.csv、predictions.npz、folds.csv・folds.npz、pairs.csv（train_check）、config.json、REPORT.md）。

使い方（リポジトリの直下で。本番は利用者の確認のあと）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.readout_stage3.state Fig1D train_check --smoke                         動作確認（1 fold × 1 seed、max_nfev 5）
    nohup python -m analyses.readout_stage3.state Fig1D train_check --processes 18 > logs/ca_readout_state.log 2>&1 &
    tail -f logs/ca_readout_state.log ／ 止める：pkill -f analyses.readout_stage3.state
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

from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import data as fig5_data
from awa_vca.coupled import readout_state as cr
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.base.timebase import FOUR, FOUR_INDEX

RUN_NAME = "ca_readout_state"
MAIN_GROUP = "main_r3"
PANELS = dict(Fig1D=dict(folder="results/2026-12-03/coupled_evaluation/231132", read_folds=cs.read_folds, eligible=[-8, -6, -5]),
              Fig5AB_case_b=dict(folder="results/2026-12-04/fig5_coupled_evaluation/153303", read_folds=fig5_data.read_folds, eligible=[-5]))
NEST_TOLERANCE = 1e-6               # 新の学習損失 > main の学習損失 × (1 + 1e-6) を入れ子の破れと数える
CODE_FILES = ["analyses/readout_stage3/state.py", "awa_vca/coupled/readout_state.py", "awa_vca/coupled/update.py", "analyses/coupled_fig1d/search.py", "analyses/coupled_fig5/data.py"]


# ---------------------------------------------------------------- 入力（保存した main）
def read_main(panel: str) -> dict:
    """保存した main の config・jobs（main_r3）・予測。main_r3 の点が 1 つでなければ止める。"""
    folder = PANELS[panel]["folder"]
    with open(os.path.join(folder, "config.json")) as f:
        saved = json.load(f)
    jobs = pd.read_csv(os.path.join(folder, "jobs.csv"))
    with np.load(os.path.join(folder, "predictions.npz")) as p:
        if not np.array_equal(p["job"], jobs.job.to_numpy()):
            raise ValueError(f"{folder}：predictions.npz の job が jobs.csv と違う")
        v_hat, ca_hat = p["v_hat"], p["ca_hat"]
    main = jobs[jobs.group == MAIN_GROUP]
    points = main.point.unique()
    if len(points) != 1:
        raise ValueError(f"{folder}：{MAIN_GROUP} の点が 1 つでない: {points}")
    return dict(folder=folder, config=saved["config"], run=saved["run"], jobs=main, v_hat=v_hat[main.index], ca_hat=ca_hat[main.index], point=json.loads(points[0]))


# ---------------------------------------------------------------- 仕事
def run_job(job: dict) -> dict:
    """1 仕事：当てはめと予測。row に学習側の量を入れ、evaluation の段では評価側の J も入れる。"""
    c, point = cs.CONTEXT, job["point"]
    started = time.perf_counter()
    fold = c["folds"][(job["split_set"], job["outer_fold"])]
    xi = cs.rms_components(cs.single_states(job["seed"], point), point["r"])
    e = c["e_factor"] * fold["peak"]
    scales_v, scales_ca = fold["scales"]["v"], fold["scales"]["ca"]
    problem = dict(xi=xi[FOUR_INDEX], e=e, tau_k=c["tau_k"], beta=c["beta"], scales_v=scales_v, mean_v=scales_v["mean"], d_v=scales_v["d"],
                   mean_ca=scales_ca["mean"], d_ca=scales_ca["d"], a_t=fold["a_t"])
    solution = cr.fit_model(problem, fold["a_t"], point["r"], job["seed"], c["n_starts"], c["settings"], c["chi_zm_high"])
    prediction = cr.simulate(xi, solution["x"], e, c["tau_k"])
    v_hat, ca_hat = prediction["v"], prediction["ca"]
    if not (np.isfinite(v_hat).all() and np.isfinite(ca_hat).all()):
        raise ValueError(f"予測に非有限値がある: 仕事 {job['job']}")
    x = dict(zip(solution["region"].names, solution["x"]))
    train = dict(train_j_v=cs.j_score(v_hat[FOUR_INDEX], scales_v["mean"], scales_v["d"]), train_j_ca=cs.j_score(ca_hat[FOUR_INDEX], scales_ca["mean"], scales_ca["d"]))
    scores = cs.score_row(v_hat, ca_hat, fold) if c["stage"] == "evaluation" else train
    row = dict(job=job["job"], model="readout_state", group="readout_state_r3", point=json.dumps(point), split_set=job["split_set"], outer_fold=job["outer_fold"],
               seed=job["seed"], **scores, **cs.fit_info(solution, c["tolerance"]), end_status=end_statuses(solution), e=e, tau_c=x["tau_c"], tau_z=x["tau_z"],
               seconds=time.perf_counter() - started)
    return dict(row=row, v_hat=v_hat, ca_hat=ca_hat)


def run_jobs(jobs: list, context: dict, processes: int) -> list:
    started = time.perf_counter()
    results = []
    with multiprocessing.Pool(processes, initializer=cs.init_worker, initargs=(context,)) as pool:
        for n, result in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
            row = result["row"]
            print(f"{n}/{len(jobs)} {time.perf_counter() - started:.0f}s job {row['job']} fold {row['split_set']}-{row['outer_fold']} seed {row['seed']} "
                  f"{row['seconds']:.1f}s met {row['met']} τ_c {row['tau_c']:.3g} τ_z {row['tau_z']:.3g}", flush=True)
            results.append(result)
    return sorted(results, key=lambda result: result["row"]["job"])


# ---------------------------------------------------------------- 学習側の量（train_check）
def paired_rows(jobs: pd.DataFrame, main: dict) -> pd.DataFrame:
    """(fold, seed) で新と main を対応させた行：学習損失、met、nfev、τ_c・τ_z、入れ子の破れ。"""
    keys = ["split_set", "outer_fold", "seed"]
    columns = keys + ["fit_loss", "met", "status", "n_met", "nfev_total", "train_j_v", "train_j_ca"]
    pair = jobs[columns + ["tau_c", "tau_z", "at_bound", "end_status", "seconds", "nonfinite_evaluations", "nonfinite_stops"]].merge(main["jobs"][columns], on=keys, suffixes=("", "_main"), validate="one_to_one")
    if len(pair) != len(jobs):
        raise ValueError(f"main と対応しない仕事がある: {len(jobs) - len(pair)} 個")
    log_ratio = np.log(pair.tau_c / pair.tau_z)
    return pair.assign(nest_broken=pair.fit_loss > pair.fit_loss_main * (1 + NEST_TOLERANCE), log_ratio=log_ratio,
                       tau_c_at_bound=pair.at_bound.fillna("").str.contains("tau_c:"))


def end_statuses(solution: dict) -> str:
    """第 2 段の開始点ごとの最後の終点の status（0 = max_nfev で打ち切り、正 = 収束の判定で終了、負 = 非有限）を空白区切りで。"""
    return " ".join(str(int(e["status"])) for e in cr.cu.last_endpoints(solution["fitted"]["second"]))


def train_summary(pair: pd.DataFrame) -> pd.DataFrame:
    """段 2 の一覧（1 行）：収束、入れ子の破れ、τ_c の境界、nfev、非有限、所要時間。評価側の量・t50 は含めない。"""
    return pd.DataFrame([dict(
        n_jobs=len(pair), met_new=int(pair.met.sum()), met_main=int(pair.met_main.sum()), met_both=int((pair.met & pair.met_main).sum()),
        nest_broken=int(pair.nest_broken.sum()), loss_ratio_median=float((pair.fit_loss / pair.fit_loss_main).median()),
        nfev_new_median=float(pair.nfev_total.median()), nfev_main_median=float(pair.nfev_total_main.median()),
        tau_c_at_bound=int(pair.tau_c_at_bound.sum()), nonfinite_evaluations=int(pair.nonfinite_evaluations.sum()), nonfinite_stops=int(pair.nonfinite_stops.sum()),
        seconds_median=float(pair.seconds.median()), seconds_max=float(pair.seconds.max()))])


# ---------------------------------------------------------------- 実行
def fold_keys(main: dict, stage: str) -> list:
    keys = sorted({(int(s), int(o)) for s, o in zip(main["jobs"].split_set, main["jobs"].outer_fold)})
    return [key for key in keys if key[0] == 1] if stage == "train_check" else keys


def report_text(args: argparse.Namespace, out: str, main: dict, info: dict, tables: dict) -> str:
    lines = [f"# 段階 3：Ca の読み出し元を分けたモデルの当てはめ（{args.panel}、{args.stage}）", "",
             "- 計画：docs/coupled/ca_readout_state_plan.md。モデル：awa_vca/coupled/readout_state.py。比較の相手：保存した main_r3（" + main["folder"] + "）。",
             f"- 結果フォルダ：{out}。点 {main['point']}、fold {info['folds']}、seed {info['seeds']}、開始点 {info['n_starts']}、max_nfev {info['max_nfev']}、"
             f"β {info['beta']:g}、E = {info['e_factor']} × 学習側の V の最大、τ_K {info['tau_k']} s。壁時計 {info['seconds_total']:.0f} s（{args.processes} プロセス）。",
             f"- smoke：{args.smoke}。コードの sha256 は config.json。"]
    if args.stage == "train_check":
        lines += ["", "## 学習側の一覧（評価側は計算していない）", "", markdown_table(tables["summary"], 4), "",
                  f"- nest_broken：新の学習損失が main の学習損失 × (1 + {NEST_TOLERANCE:g}) を超えた仕事の数（入れ子の破れ。最適化の結果で、構造の効果とは読めない）。",
                  "- tau_c_at_bound：τ_c が範囲の幅の 1 % 以内に張り付いた仕事の数。nfev：全終点の関数評価の合計の中央値。seconds：1 仕事の壁時計。",
                  "- 位置づけ：実装・動作の確認（計画 6 節の段 2）。評価側の J・t50・分類は計算していない。新しいモデルの改善の根拠にはしない。仕事ごとの対応は pairs.csv。",
                  "", "## 入れ子の破れの仕事（原因の記録。end_status は第 2 段の開始点ごとの最後の終点の status：0 = max_nfev で打ち切り）", "",
                  markdown_table(tables["broken"], 6) if len(tables["broken"]) else "なし"]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    main = read_main(args.panel)
    config, saved_run = main["config"], main["run"]
    keys = fold_keys(main, args.stage)
    seeds = config["seeds"]
    n_starts, max_nfev = saved_run["n_starts"], saved_run["max_nfev"]
    if args.smoke:
        keys, seeds, max_nfev = keys[:1], seeds[:1], 5
    purpose = f"段階 3 の当てはめ（{args.panel}、{args.stage}、fold {len(keys)} × seed {len(seeds)}{'、smoke' if args.smoke else ''}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        started = time.perf_counter()
        folds = PANELS[args.panel]["read_folds"](config, keys)
        e_factor, beta = saved_run.get("e_factor", config["e_factor"]), saved_run.get("beta", config["beta"])
        context = dict(cs.make_context(config, folds, e_factor, beta, n_starts, max_nfev), stage=args.stage)
        jobs = [dict(job=i, point=main["point"], split_set=s, outer_fold=o, seed=seed) for i, ((s, o), seed) in enumerate((k, sd) for k in keys for sd in seeds)]
        print(f"仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
        results = run_jobs(jobs, context, args.processes)
        table = cs.write_outputs(out, results, folds)
        tables = {}
        if args.stage == "train_check":
            pair = paired_rows(table, main)
            pair.to_csv(os.path.join(out, "pairs.csv"), index=False)
            tables["summary"] = train_summary(pair)
            tables["broken"] = pair[pair.nest_broken][["split_set", "outer_fold", "seed", "fit_loss", "fit_loss_main", "met", "met_main", "status", "n_met", "end_status",
                                                       "nfev_total", "nfev_total_main"]]
        info = dict(n_jobs=len(jobs), folds=[f"{s}-{o}" for s, o in keys], seeds=seeds, processes=args.processes, seconds_total=time.perf_counter() - started,
                    e_factor=e_factor, beta=beta, tau_k=config["tau_k"], n_starts=n_starts, max_nfev=max_nfev, main_folder=main["folder"],
                    sha256={path: data.file_sha256(path) for path in CODE_FILES}, versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), effective_fit=context["settings"], run=info), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(args, out, main, info, tables))
        for table_ in tables.values():
            print(markdown_table(table_, 4))


def main_cli(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("panel", choices=list(PANELS))
    parser.add_argument("stage", choices=["train_check", "evaluation"])
    parser.add_argument("--processes", type=int, default=18)
    parser.add_argument("--smoke", action="store_true", help="1 fold × 1 seed、max_nfev 5（scratchpad 相当の動作確認。結果は消してよい）")
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main_cli(sys.argv[1:]))
