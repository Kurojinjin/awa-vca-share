"""Fig5AB の N2 での結合モデルと比べる相手の本評価（第 2 段。docs/coupled/fig5_coupled_plan.md 3 節）。

analyses/coupled_fig1d/evaluation.py（Fig1D の第 2 段）と同じ手順を、Fig5AB の全 20 fold（split_set 1〜5 × outer fold 1〜4）× 評価用の seed 5 個に当てはめる。
モデル・当てはめ・採点は coupled_search の関数をそのまま使う。違いはデータと分割（analyses/coupled_fig5/data.py）と、使う点の出どころだけ。判定の集計は含めない（analyses/coupled_fig5/judgment.py）。
- 案 A：Fig1D の第 1 段（results/2026-12-03/coupled_search/121543）の selection.csv の、config["groups"]（r = 3 の 5 モデル）の点。Fig5AB からは何も選ばない。
- 案 B：Fig5AB の第 1 段（analyses/coupled_fig5/search.py）の selection.csv の同じ 5 モデルの点。
--case は取り違えの検査：A は第 1 段の分割表が本評価と違う、B は同じでなければ止める。案ごとに別の結果フォルダになる。
結果：results/<日付>/fig5_coupled_evaluation/<時刻>/（jobs.csv、predictions.npz、folds.csv、folds.npz、config.json、REPORT.md）。Fig1D の第 2 段と同じ形。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig5.evaluation configs/fig5_coupled_evaluation.json results/2026-12-03/coupled_search/121543 --case A --smoke      動作確認
    setsid nohup python -m analyses.coupled_fig5.evaluation configs/fig5_coupled_evaluation.json results/2026-12-03/coupled_search/121543 --case A --processes 9 < /dev/null > logs/fig5_coupled_evaluation_a.log 2>&1 &
    setsid nohup python -m analyses.coupled_fig5.evaluation configs/fig5_coupled_evaluation.json results/<日付>/fig5_coupled_search/<時刻> --case B --processes 9 < /dev/null > logs/fig5_coupled_evaluation_b.log 2>&1 &
    tail -f logs/fig5_coupled_evaluation_a.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.coupled_fig5.evaluation             （止める。結果フォルダの README の状態は「失敗」になる）
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import scipy

from analyses.coupled_fig1d import evaluation as ce
from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import data as fig5_data
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "fig5_coupled_evaluation"
CODE_FILES = cs.CODE_FILES + ["analyses/coupled_fig1d/evaluation.py", "analyses/coupled_fig5/evaluation.py", "analyses/coupled_fig5/data.py", "analyses/splits/fig5.py"]
SHARED = [key for key in ce.SHARED if key != "splits"]       # 案 A の第 1 段は Fig1D の分割表を使うので、分割表は照合しない（--case で別に確かめる）


def read_selection(search_folder: str, config: dict, case: str) -> tuple:
    """第 1 段の結果フォルダ → (選択の表、第 1 段の config)。共通の設定が違う、評価用の seed が探索用と重なる、
    --case と第 1 段の分割表が合わない（A は違う、B は同じ）、config["groups"] が選択の表に無い、のどれでも止める。"""
    with open(os.path.join(search_folder, "config.json")) as f:
        searched = json.load(f)["config"]
    different = [key for key in SHARED if searched[key] != config[key]]
    if different:
        raise ValueError(f"第 1 段と設定が違う: {different}")
    overlap = sorted(set(searched["seeds"]) & set(config["seeds"]))
    if overlap:
        raise ValueError(f"評価用の seed が探索用の seed と重なる: {overlap}")
    if (searched["splits"] == config["splits"]) != (case == "B"):
        raise ValueError(f"--case {case} と第 1 段の分割表が合わない（第 1 段 {searched['splits']}、本評価 {config['splits']}）")
    selection = pd.read_csv(os.path.join(search_folder, "selection.csv"))
    missing = sorted(set(config["groups"]) - set(selection.group))
    if missing:
        raise ValueError(f"選択の表に無い group: {missing}")
    return selection[selection.group.isin(config["groups"])].reset_index(drop=True), searched


def report_text(config: dict, args: argparse.Namespace, out: str, info: dict, tables: dict) -> str:
    """REPORT.md：条件と数値だけ（判定・解釈は書かない）。"""
    return "\n".join([
        f"# Fig5AB の N2 での結合モデルと比べる相手の本評価（第 2 段、案 {args.case}）", "",
        f"- 位置づけ：{config['design']}",
        f"- 結果フォルダ：{out}。設定：{args.config}（sha256 `{info['sha256'][args.config]}`）、第 1 段：{args.search_folder}（{info['search_splits']}）、"
        f"引数：processes {args.processes}、case {args.case}、smoke {args.smoke}。コードの sha256 は config.json。",
        f"- データ：{config['recordings']}（117 記録）、分割表 {config['splits']}。元ファイルの sha256 は読む前に data/source_manifest.csv と照合した。",
        f"- 仕事：{info['n_jobs']} 個（点 {info['n_points']} × fold {len(info['folds'])} × seed {len(info['seeds'])}）。seed {info['seeds']}（第 1 段の seed {info['search_seeds']} と重ならない）。"
        f"全体の壁時計 {info['seconds_total']:.0f} s（{info['processes']} プロセス）。",
        f"- 条件：w の罰則 β = {config['beta']:g}、E = {config['e_factor']} × 学習側の V′ の濃度平均の窓の最大、開始点 {info['n_starts']}（Sobol）、max_nfev {info['max_nfev']}、継続 1 回。",
        "- 採点：外側評価の濃度平均への J = (1/4) Σ_c MSE_c/d_c²（4 濃度、窓 200〜599、d は学習側、Ca は褪色を除いた目標）。判定の集計はこの結果に含めない。",
        "", "## 使った点（第 1 段の選択）", "", markdown_table(tables["points"], 4), "",
        "## モデルごと", "", markdown_table(tables["models"], 4), "",
        "- seconds：1 仕事の壁時計（1 コア）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。",
        "- 仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）、fold ごとの評価側の濃度平均と分母は folds.npz。",
        "", "## Fig1D の第 2 段との違い", "", *fig5_data.DIFFERENCES, ""])


def run(config: dict, args: argparse.Namespace) -> None:
    smoke = config["smoke"]
    selection, searched = read_selection(args.search_folder, config, args.case)
    fold_keys = [(s, o) for s in config["split_sets"] for o in config["outer_folds"]]
    seeds = config["seeds"]
    if args.smoke:
        fold_keys, seeds = fold_keys[:smoke["n_folds"]], seeds[:smoke["n_seeds"]]
    n_starts = smoke["n_starts"] if args.smoke else config["starts"]["n_starts"]
    max_nfev = smoke["max_nfev"] if args.smoke else config["fit"]["max_nfev"]
    points = ce.evaluation_points(selection, False)
    purpose = f"Fig5AB の N2 での結合モデルと比べる相手の本評価：第 2 段（案 {args.case}、{len(points)} 点 × {len(fold_keys)} fold × seed {len(seeds)}{'、smoke' if args.smoke else ''}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        started = time.perf_counter()
        folds = fig5_data.read_folds(config, fold_keys)
        jobs = cs.make_jobs(points, fold_keys, seeds)
        context = cs.make_context(config, folds, config["e_factor"], config["beta"], n_starts, max_nfev)
        print(f"仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
        results = cs.run_jobs(jobs, context, args.processes)
        table = cs.write_outputs(out, results, folds)
        info = dict(n_jobs=len(jobs), n_points=len(points), folds=[f"{s}-{o}" for s, o in fold_keys], seeds=seeds, search_seeds=searched["seeds"], processes=args.processes,
                    seconds_total=time.perf_counter() - started, n_starts=n_starts, max_nfev=max_nfev, search_splits=searched["splits"],
                    sha256={path: data.file_sha256(path) for path in [args.config] + CODE_FILES},
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
        tables = dict(points=selection[["group", "point"]], models=cs.model_summary(table))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), effective_fit=context["settings"], run=info), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, info, tables))
        print(markdown_table(tables["models"], 4))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("search_folder", help="第 1 段の結果フォルダ（selection.csv を読む。案 A は Fig1D の第 1 段、案 B は analyses/coupled_fig5/search.py の結果）")
    parser.add_argument("--case", required=True, choices=["A", "B"], help="A = Fig1D の点を流用、B = Fig5AB の探索で選んだ点")
    parser.add_argument("--processes", type=int, default=9, help="並列のプロセス数（既定 9）")
    parser.add_argument("--smoke", action="store_true", help="動作確認（設定の smoke の値：fold 1、seed 1 個、開始点 1、max_nfev 5）")
    args = parser.parse_args(argv[1:])
    with open(args.config) as f:
        run(json.load(f), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
