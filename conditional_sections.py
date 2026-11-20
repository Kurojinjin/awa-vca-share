"""軸ごとの条件付きの断面（docs/structure_search_128_revision_plan.md 7 節）。選択（h*・β*・構造）には使わない。

使い方（リポジトリの根から、複製環境 /data/opt/conda_envs/awa_vca_tpe/bin/python で）:
    python conditional_sections.py results/YYYY-MM-DD/HHMMSS_<探索> --workers 8                      # 本探索：wide・tpe・予算 512 の h* 60 個（約 2,300 点の内側 J）
    python conditional_sections.py <短い確認のフォルダ> --budget 16 --structures T128 --reps 1 --workers 4   # 短い確認

対象：wide 系列・tpe 方法・予算 --budget（既定 512）の選択（selections.jsonl の h*）。探索の結果フォルダは読むだけで、書かない（h*・snapshot は上書きしない）。
各 h* で、その構造の探索変数の 1 つだけを wide の範囲で 13 点（np.geomspace、両端を含む。α は上端の 1 を含む）に動かし、他の変数は h* に固定する。
各点で、探索と同じ計算（structure_search_128.point_states と fold_record：選択用 seed 5 つ、その fold の train3 だけ、plan.json の格子）で内側の J(h)・J(h, β)・β* を求める。
確認：各 h* そのものの J を同じ計算で再計算し、記録の J と == で一致することを確かめる（hstar_check.csv に書いた後、1 つでも違えば断面を計算せずに止まる）。
外側 held の観測は、fold_record が得点の関数に渡す前に除く（探索と同じ）。
出力（新しい結果フォルダ）：config.json、hstar_check.csv、sections.csv、REPORT.md（件数と定義だけ）。並列は ProcessPoolExecutor（スレッド 1）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"                     # numpy を読む前に BLAS を 1 スレッドにする

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from awa_vca import output
from awa_vca.data import file_sha256
from awa_vca.nested_selection import RANGES, STRUCTURES, params_to_unit, search_space, verified_plan_betas
from structure_search_128 import fold_record, load_train, point_states, read_records, stream_dir

SERIES, METHOD, RANGE = "wide", "tpe", "wide"
BUDGET = 512
N_POINTS = 13
FOLDS = [0, 1, 2, 3]


# ---------------------------------------------------------------- 選択の読み込み
def load_selection(folder: str, structure: str, rep: int, fold: int, budget: int) -> dict:
    """wide・tpe の stream の selections.jsonl から、予算 budget の h* をちょうど 1 つ読む（無い・複数なら ValueError）。"""
    path = os.path.join(stream_dir(folder, SERIES, structure, rep, METHOD, fold), "selections.jsonl")
    chosen = [s for s in read_records(path) if s["budget"] == budget]
    if len(chosen) != 1:
        raise ValueError(f"{path}: 予算 {budget} の選択が {len(chosen)} 個（1 個であること）")
    return chosen[0]


def section_values(lo: float, hi: float) -> np.ndarray:
    """範囲 [lo, hi] を対数で等間隔に N_POINTS 点（両端を含む。np.geomspace は両端をちょうど lo・hi にする）。"""
    return np.geomspace(lo, hi, N_POINTS)


# ---------------------------------------------------------------- 1 点の内側の得点（探索と同じ計算）
def evaluate(structure: str, rep: int, fold: int, trial: int, params: dict, voltage: np.ndarray, log10_c: np.ndarray, betas: list, sha: str) -> dict:
    """探索の tpe_points と同じ：その fold の train3 の濃度だけで選択用 seed 5 つの状態を作り、fold_record で内側の J を求める。"""
    kind, _ = STRUCTURES[structure]
    concentrations = sorted(set(log10_c))
    train3 = [c for c in concentrations if c != concentrations[fold]]
    z = params_to_unit(params, search_space(kind, RANGE))
    key = dict(series=SERIES, method=METHOD, structure=structure, rep=rep, fold=fold)
    return fold_record(key, trial, params, z, point_states(structure, params, train3), voltage, log10_c, betas, sha, {})


def check_hstar(task: tuple) -> dict:
    """h* の J を再計算して、記録の J と == で比べる。"""
    selection, voltage, log10_c, betas, sha = task
    record = evaluate(selection["structure"], selection["rep"], selection["fold"], selection["trial"], selection["params"], voltage, log10_c, betas, sha)
    return dict(structure=selection["structure"], rep=selection["rep"], fold=selection["fold"], trial=selection["trial"],
                j_recorded=selection["j"], j_recomputed=record["j"], j_equal=record["j"] == selection["j"],
                beta_index_recorded=selection["beta_index"], beta_index_recomputed=record["beta_index"])


def section_rows(task: tuple) -> list:
    """1 つの h* の、全軸 × 13 点の内側の J・β*・beta_index・J(h, β)。動かす軸以外は h* に固定。"""
    selection, voltage, log10_c, betas, sha = task
    structure, kind = selection["structure"], STRUCTURES[selection["structure"]][0]
    rows = []
    for axis, (lo, hi) in search_space(kind, RANGE).items():
        for point, value in enumerate(section_values(lo, hi)):
            params = dict(selection["params"], **{axis: float(value)})
            record = evaluate(structure, selection["rep"], selection["fold"], selection["trial"], params, voltage, log10_c, betas, sha)
            rows.append(dict(structure=structure, rep=selection["rep"], fold=selection["fold"], axis=axis, point=point, value=float(value),
                             hstar_value=selection["params"][axis], hstar_j=selection["j"], j=record["j"], beta=record["beta"],
                             beta_index=record["beta_index"], j_beta=json.dumps(record["j_beta"].tolist())))
    return rows


# ---------------------------------------------------------------- 実行
def compute_sections(folder: str, structures: list, reps: list, folds: list, budget: int, voltage: np.ndarray, log10_c: np.ndarray,
                     workers: int, out: str) -> tuple:
    """h* の確認（hstar_check.csv）→ 断面（sections.csv）。out に書く。h* の J が 1 つでも記録と違えば、断面の前に ValueError。"""
    with open(os.path.join(folder, "plan.json")) as f:
        betas, sha = verified_plan_betas(json.load(f))
    selections = [load_selection(folder, s, r, f, budget) for s in structures for r in reps for f in folds]
    tasks = [(s, voltage, log10_c, betas, sha) for s in selections]
    with ProcessPoolExecutor(workers) as pool:
        check = pd.DataFrame(list(pool.map(check_hstar, tasks)))
        check.to_csv(os.path.join(out, "hstar_check.csv"), index=False)
        if not check.j_equal.all():
            raise ValueError(f"h* の J が記録と一致しない: {int((~check.j_equal).sum())} / {len(check)}（{out}/hstar_check.csv）")
        sections = pd.DataFrame([row for rows in pool.map(section_rows, tasks) for row in rows])
    sections.to_csv(os.path.join(out, "sections.csv"), index=False)
    return check, sections


def write_report(out: str, folder: str, budget: int, check: pd.DataFrame, sections: pd.DataFrame, workers: int) -> None:
    per_axis = sections.groupby(["structure", "axis"]).size().rename("n_rows").reset_index()
    lines = ["# 軸ごとの条件付きの断面（選択には使わない）", "",
             f"- 探索の結果フォルダ：{folder}（読むだけ。h*・snapshot は上書きしていない）。対象：系列 {SERIES}、方法 {METHOD}、予算 {budget} の h*：{len(check)} 個。",
             f"- 各 h* で、その構造の探索変数の 1 つだけを wide の範囲（{RANGES[RANGE]}）で {N_POINTS} 点（対数で等間隔、両端を含む。α は上端の 1 を含む）に動かし、他の変数は h* に固定した。",
             "- 各点の内側の J(h)・J(h, β)・β* は、探索と同じ計算（point_states と fold_record：選択用 seed 5 つ、その fold の train3 だけ、plan.json の格子）。"
             "β* は格子の全点から選び、同値は大きい β。外側 held の観測は、fold_record が得点の関数に渡す前に除いている。",
             f"- h* の確認：記録の J と再計算の J が == で一致：{int(check.j_equal.sum())} / {len(check)}。",
             f"- 出力：sections.csv（{len(sections)} 行：構造・反復・fold・軸・点の番号・変数の値・J・β*・beta_index・j_beta。hstar_value・hstar_j は h* の値と記録の J）、hstar_check.csv（{len(check)} 行）。",
             f"- 並列：ProcessPoolExecutor {workers} プロセス（スレッド 1）。", "",
             "## 構造 × 軸の行数", "```", per_axis.to_string(index=False), "```"]
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="探索の結果フォルダ（読むだけ）")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--structures", nargs="+", choices=list(STRUCTURES), default=list(STRUCTURES))
    parser.add_argument("--reps", type=int, nargs="+", default=None, help="既定は plan.json の反復")
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    parser.add_argument("--name", default="conditional_sections", help="結果フォルダの名前")
    args = parser.parse_args()
    with open(os.path.join(args.folder, "plan.json")) as f:
        reps = args.reps or json.load(f)["reps"]
    voltage, log10_c = load_train()
    with output.run_folder(args.name, f"軸ごとの条件付きの断面（探索 {args.folder}、{SERIES}・{METHOD}・予算 {args.budget}、構造 {args.structures}、反復 {reps}）") as out:
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(search_folder=args.folder, plan_sha256=file_sha256(os.path.join(args.folder, "plan.json")), series=SERIES, method=METHOD,
                           budget=args.budget, structures=args.structures, reps=reps, folds=args.folds, n_points=N_POINTS, range=RANGE,
                           workers=args.workers, argv=sys.argv), f, indent=1, ensure_ascii=False)
        check, sections = compute_sections(args.folder, args.structures, reps, args.folds, args.budget, voltage, log10_c, args.workers, out)
        write_report(out, args.folder, args.budget, check, sections, args.workers)
    print(out)


if __name__ == "__main__":
    main()
