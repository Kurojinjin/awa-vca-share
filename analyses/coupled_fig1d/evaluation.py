"""結合モデルと比べる相手の本評価（第 2 段。docs/coupled/coupled_evaluation_plan.md 2 節・6 節・6.1 節）。

第 1 段（analyses/coupled_fig1d/search.py）の選択の表（selection.csv）の点で、全 20 fold（split_set 1〜5 × outer fold 1〜4）× 評価用の seed 5 個（探索用の 3 個と重ならない）を当てはめて、
外側評価の J_V・J_Ca（4 濃度）を採点し、予測（V̂・Ĉa、5 濃度 × 600、10⁻⁹ を含む）・係数・境界・収束とともに保存する。
モデル・当てはめ・採点は analyses/coupled_fig1d/search.py と同じ関数を使う。判定（ΔJ・δ_P・勝ち数など）の集計はこのスクリプトに入れない（保存した jobs.csv・predictions.npz から後で作る）。
感度：--beta（w の罰則、既定は設定の 1e-4）、--e-factor（E = 倍率 × 学習側の V′ の濃度平均の窓の最大、既定は設定の 2.0）。--h1-only は主と一方向の r = 3 の組だけ。
結果：results/<日付>/coupled_evaluation/<時刻>/（jobs.csv、predictions.npz、folds.csv、folds.npz、config.json、REPORT.md）。第 1 段と同じ形。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig1d.evaluation configs/coupled_evaluation.json results/<日付>/coupled_search/<時刻> --smoke     動作確認（fold 1、seed 1 個、max_nfev 5）
    nohup python -m analyses.coupled_fig1d.evaluation configs/coupled_evaluation.json results/<日付>/coupled_search/<時刻> --processes 18 > logs/coupled_evaluation.log 2>&1 &    本番
    nohup python -m analyses.coupled_fig1d.evaluation ... --h1-only --processes 18 > logs/coupled_evaluation_h1.log 2>&1 &                     H1 の組だけ
    nohup python -m analyses.coupled_fig1d.evaluation ... --beta 3.1622776601683795e-08 ... / --e-factor 1.5 ...                              感度（別の結果フォルダになる）
    tail -f logs/coupled_evaluation.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.coupled_fig1d.evaluation           （止める。結果フォルダの README の状態は「失敗」になる）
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

from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from analyses.coupled_fig1d.search import BETAS, CODE_FILES, make_context, make_jobs, model_summary, read_folds, run_jobs, write_outputs

RUN_NAME = "coupled_evaluation"
SHARED = ["splits", "reservoir", "stimulus_concentrations", "train_concentrations", "tau_k", "e_factor", "beta", "denominators", "starts", "fit", "bounds", "tolerances", "filter"]
H1_GROUPS = ["main_r3", "oneway_r3"]


def read_selection(search_folder: str, config: dict) -> tuple:
    """第 1 段の結果フォルダ → (選択の表、第 1 段の config)。共通の設定が第 1 段と違う、評価用の seed が探索用と重なる、のどちらでも止める。"""
    with open(os.path.join(search_folder, "config.json")) as f:
        searched = json.load(f)["config"]
    different = [key for key in SHARED if searched[key] != config[key]]
    if different:
        raise ValueError(f"第 1 段と設定が違う: {different}")
    overlap = sorted(set(searched["seeds"]) & set(config["seeds"]))
    if overlap:
        raise ValueError(f"評価用の seed が探索用の seed と重なる: {overlap}")
    return pd.read_csv(os.path.join(search_folder, "selection.csv")), searched


def evaluation_points(selection: pd.DataFrame, h1_only: bool) -> list:
    """選択の表 → [(モデル, group, point)]。h1_only なら主と一方向の r = 3 だけ（無ければ止める）。"""
    if h1_only:
        missing = sorted(set(H1_GROUPS) - set(selection.group))
        if missing:
            raise ValueError(f"選択の表に無い group: {missing}")
        selection = selection[selection.group.isin(H1_GROUPS)]
    return [(row.model, row.group, json.loads(row.point)) for row in selection.itertuples()]


def report_text(config: dict, args: argparse.Namespace, out: str, info: dict, tables: dict) -> str:
    """REPORT.md：条件と数値だけ（判定・解釈は書かない）。"""
    return "\n".join([
        "# 結合モデルと比べる相手の本評価（第 2 段）", "",
        f"- 位置づけ：{config['design']}",
        f"- 結果フォルダ：{out}。設定：{args.config}（sha256 `{info['sha256'][args.config]}`）、第 1 段：{args.search_folder}、"
        f"引数：processes {args.processes}、beta {info['beta']:g}、e_factor {info['e_factor']}、h1_only {args.h1_only}、smoke {args.smoke}。コードの sha256 は config.json。",
        f"- 仕事：{info['n_jobs']} 個（点 {info['n_points']} × fold {len(info['folds'])} × seed {len(info['seeds'])}）。seed {info['seeds']}（第 1 段の seed {info['search_seeds']} と重ならない）。"
        f"全体の壁時計 {info['seconds_total']:.0f} s（{info['processes']} プロセス）。",
        f"- 条件：w の罰則 β = {info['beta']:g}、E = {info['e_factor']} × 学習側の V′ の濃度平均の窓の最大、開始点 {info['n_starts']}（Sobol）、max_nfev {info['max_nfev']}、継続 1 回、"
        f"リッジの β は内側 3 fold で選ぶ（候補 {len(BETAS)} 点）。第 1 段の β = {info['search_beta']:g}、E の倍率 = {info['search_e_factor']}。",
        "- 採点：外側評価の濃度平均への J = (1/4) Σ_c MSE_c/d_c²（4 濃度、窓 200〜599、d は学習側、Ca は褪色を除いた目標）。判定の集計はこの結果に含めない。",
        "", "## 使った点（第 1 段の選択）", "", markdown_table(tables["points"], 4), "",
        "## モデルごと", "", markdown_table(tables["models"], 4), "",
        "- seconds：1 仕事の壁時計（1 コア）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。",
        "- 仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）、fold ごとの評価側の濃度平均と分母は folds.npz。", ""])


def run(config: dict, args: argparse.Namespace) -> None:
    smoke = config["smoke"]
    selection, searched = read_selection(args.search_folder, config)
    beta = args.beta if args.beta is not None else config["beta"]
    e_factor = args.e_factor if args.e_factor is not None else config["e_factor"]
    fold_keys = [(s, o) for s in config["split_sets"] for o in config["outer_folds"]]
    seeds = config["seeds"]
    if args.smoke:
        fold_keys, seeds = fold_keys[:smoke["n_folds"]], seeds[:smoke["n_seeds"]]
    n_starts = smoke["n_starts"] if args.smoke else config["starts"]["n_starts"]
    max_nfev = smoke["max_nfev"] if args.smoke else config["fit"]["max_nfev"]
    points = evaluation_points(selection, args.h1_only)
    purpose = f"結合モデルと比べる相手の本評価：第 2 段（{len(points)} 点 × {len(fold_keys)} fold × seed {len(seeds)}、beta {beta:g}、e_factor {e_factor}"\
              f"{'、H1 の組だけ' if args.h1_only else ''}{'、smoke' if args.smoke else ''}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        started = time.perf_counter()
        folds = read_folds(config, fold_keys)
        jobs = make_jobs(points, fold_keys, seeds)
        context = make_context(config, folds, e_factor, beta, n_starts, max_nfev)
        print(f"仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
        results = run_jobs(jobs, context, args.processes)
        table = write_outputs(out, results, folds)
        files = [args.config, "analyses/coupled_fig1d/evaluation.py"] + CODE_FILES
        info = dict(n_jobs=len(jobs), n_points=len(points), folds=[f"{s}-{o}" for s, o in fold_keys], seeds=seeds, search_seeds=searched["seeds"], processes=args.processes,
                    seconds_total=time.perf_counter() - started, beta=beta, e_factor=e_factor, search_beta=searched["beta"], search_e_factor=searched["e_factor"],
                    n_starts=n_starts, max_nfev=max_nfev, search_folder=args.search_folder,
                    sha256={path: data.file_sha256(path) for path in files}, versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
        tables = dict(points=selection[selection.group.isin([p[1] for p in points])][["group", "point"]], models=model_summary(table))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), effective_fit=context["settings"], run=info), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, info, tables))
        print(markdown_table(tables["models"], 4))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("search_folder", help="第 1 段（analyses/coupled_fig1d/search.py）の結果フォルダ（selection.csv を読む）")
    parser.add_argument("--processes", type=int, default=18, help="並列のプロセス数（既定 18）")
    parser.add_argument("--beta", type=float, default=None, help="w の罰則 β（感度。既定は設定の値）")
    parser.add_argument("--e-factor", type=float, default=None, help="E の倍率（感度。既定は設定の値）")
    parser.add_argument("--h1-only", action="store_true", help="主と一方向の r = 3 の組だけ")
    parser.add_argument("--smoke", action="store_true", help="動作確認（設定の smoke の値：fold 1、seed 1 個、開始点 1、max_nfev 5）")
    args = parser.parse_args(argv[1:])
    with open(args.config) as f:
        run(json.load(f), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
