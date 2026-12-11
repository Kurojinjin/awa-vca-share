"""Fig5AB の N2 での結合モデルと比べる相手の探索（第 1 段。docs/coupled/fig5_coupled_plan.md 3 節の案 B）。

analyses/coupled_fig1d/search.py（Fig1D の第 1 段）と同じ手順を、Fig5AB の split_set 1 の 4 fold に当てはめる。違いはデータと分割（analyses/coupled_fig5/data.py）と、対象が r = 3 の 5 モデルだけなことだけ。
仕事 1 つ = (モデル, 格子の点, fold, seed)。モデル 5（main・oneway・kq_zero・g5・direct）× 格子 20 点（α × input_scale）× 4 fold × 探索用の seed 3 個 = 1,200 仕事。
12 回（fold × seed）の J_V + J_Ca の平均が最小の点を、モデルごとに選ぶ。モデル・当てはめ・採点・選択は coupled_search の関数をそのまま使う。
結果：results/<日付>/fig5_coupled_search/<時刻>/（jobs.csv、predictions.npz、folds.csv、folds.npz、point_means.csv、selection.csv、config.json、REPORT.md）。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig5.search configs/fig5_coupled_search.json --smoke                動作確認（仕事 5 個、max_nfev 5）
    setsid nohup python -m analyses.coupled_fig5.search configs/fig5_coupled_search.json --processes 18 < /dev/null > logs/fig5_coupled_search.log 2>&1 &    本番
    tail -f logs/fig5_coupled_search.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.coupled_fig5.search           （止める。結果フォルダの README の状態は「失敗」になる）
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

from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import data as fig5_data
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "fig5_coupled_search"
CODE_FILES = cs.CODE_FILES + ["analyses/coupled_fig5/search.py", "analyses/coupled_fig5/data.py", "analyses/splits/fig5.py"]


def search_points(config: dict) -> list:
    """[(モデル, group, point)]：config["models"] × r × α × input_scale（r は大きい方から）。モデルが coupled_search.COUPLED に無ければ止める。"""
    unknown = sorted(set(config["models"]) - set(cs.COUPLED))
    if unknown:
        raise ValueError(f"coupled_search.COUPLED に無いモデル: {unknown}")
    grid = config["grid"]
    return [(model, f"{model}_r{r}", dict(r=r, alpha=alpha, input_scale=scale))
            for r in sorted(grid["r"], reverse=True) for alpha in grid["alpha"] for scale in grid["input_scale"] for model in config["models"]]


def report_text(config: dict, args: argparse.Namespace, out: str, info: dict, tables: dict) -> str:
    """REPORT.md：条件と数値だけ（解釈は書かない）。"""
    r = config["reservoir"]
    return "\n".join([
        "# Fig5AB の N2 での結合モデルと比べる相手の探索（第 1 段、案 B）", "",
        f"- 位置づけ：{config['design']}",
        f"- 結果フォルダ：{out}。設定：{args.config}（sha256 `{info['sha256'][args.config]}`）、引数：processes {args.processes}、smoke {args.smoke}。コードの sha256 は config.json。",
        f"- データ：{config['recordings']}（117 記録）、分割表 {config['splits']}。元ファイルの sha256 は読む前に data/source_manifest.csv と照合した。",
        f"- 仕事：{info['n_jobs']} 個（fold {info['folds']}、seed {info['seeds']}）。全体の壁時計 {info['seconds_total']:.0f} s（{info['processes']} プロセス）。",
        f"- リザバー：N = {r['n_nodes']}、density = {r['density']}、spectral_radius = {r['spectral_radius']}。結合モデル：E = {info['e_factor']} × 学習側の V′ の濃度平均の窓の最大、"
        f"β = {info['beta']:g}、τ_K = {config['tau_k']} s、χ_zm の上限 {config['bounds']['chi_zm_high']:g}、開始点 {info['n_starts']}（Sobol）、max_nfev {info['max_nfev']}、継続 1 回。",
        f"- 選択の規則：モデルごとに、{info['n_cells']} 回（fold × seed）の J_V + J_Ca の平均が最小の点。",
        "", "## 選ばれた点", "", markdown_table(tables["selection"].drop(columns=["n"]), 4), "",
        "## モデルごと", "", markdown_table(tables["models"], 4), "",
        "- seconds：1 仕事の壁時計（1 コア）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。",
        "- 全点の平均は point_means.csv、仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）。",
        "", "## Fig1D の第 1 段との違い", "", *fig5_data.DIFFERENCES, ""])


def run(config: dict, args: argparse.Namespace) -> None:
    smoke = config["smoke"]
    if args.smoke:
        config = dict(config, outer_folds=smoke["outer_folds"], seeds=config["seeds"][:smoke["n_seeds"]],
                      grid=dict(r=smoke["r"], alpha=smoke["alpha"], input_scale=smoke["input_scale"]))
    n_starts = smoke["n_starts"] if args.smoke else config["starts"]["n_starts"]
    max_nfev = smoke["max_nfev"] if args.smoke else config["fit"]["max_nfev"]
    fold_keys = [(config["split_set"], o) for o in config["outer_folds"]]
    purpose = f"Fig5AB の N2 での結合モデルと比べる相手の探索：第 1 段（案 B、split_set {config['split_set']}、seed {config['seeds']}{'、smoke' if args.smoke else ''}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        started = time.perf_counter()
        folds = fig5_data.read_folds(config, fold_keys)
        jobs = cs.make_jobs(search_points(config), fold_keys, config["seeds"])
        context = cs.make_context(config, folds, config["e_factor"], config["beta"], n_starts, max_nfev)
        print(f"仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
        results = cs.run_jobs(jobs, context, args.processes)
        table = cs.write_outputs(out, results, folds)
        n_cells = len(fold_keys) * len(config["seeds"])
        means, selection = cs.select_points(table, n_cells)
        means.to_csv(os.path.join(out, "point_means.csv"), index=False)
        selection.to_csv(os.path.join(out, "selection.csv"), index=False)
        info = dict(n_jobs=len(jobs), folds=[f"{s}-{o}" for s, o in fold_keys], seeds=config["seeds"], processes=args.processes, seconds_total=time.perf_counter() - started,
                    e_factor=config["e_factor"], beta=config["beta"], n_starts=n_starts, max_nfev=max_nfev, n_cells=n_cells,
                    sha256={path: data.file_sha256(path) for path in [args.config] + CODE_FILES},
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
        tables = dict(selection=selection, models=cs.model_summary(table))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), effective_fit=context["settings"], run=info), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, info, tables))
        print(markdown_table(tables["selection"], 4))
        print(markdown_table(tables["models"], 4))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--processes", type=int, default=9, help="並列のプロセス数（既定 9）")
    parser.add_argument("--smoke", action="store_true", help="動作確認（設定の smoke の値：仕事 5 個、開始点 1、max_nfev 5）")
    args = parser.parse_args(argv[1:])
    with open(args.config) as f:
        run(json.load(f), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
