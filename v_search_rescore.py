"""上位候補の行列 seed 依存の診断（docs/v_search_plan.md 8 節の 1、2026-11-12 の利用者の決定）。探索の後に実行する。

対象：各範囲・構造の全探索履歴（両方法・全反復。共有の初期点は 1 回）の J_N(h) の上位 10 候補。
  並べ方は代表候補と同じ（J_N → 反復 → Sobol を先 → 論理評価番号）。同じ h・β* の候補は重複として除き、記録する（先の 1 つを残す）。
再採点：h と探索で選ばれた β* を固定し（β は選び直さない）、再採点用の行列 seed 20261124〜20261133 の 10 個で、同じ 4 濃度 LOCO の N0 を計算する。
  再選択はしない。順位が変わっても代表候補は置き換えない。観測データへの選択の偏り全体ではなく、主に行列 seed の集合への依存を見る診断。
件数：最大 2 範囲 × 5 構造 × 10 候補 = 100 候補、1 候補あたり 4 fold × 10 seed = 40 の読み出しの組（合計最大 4,000）。
出力（新しい結果フォルダ）：rescore.csv（選択用 seed と再採点用 seed の J_N・濃度別の N0・M0・順位、代表候補の印）、duplicates.csv、config.json、REPORT.md（表だけ）
使い方：python v_search_rescore.py <探索の結果フォルダ>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import structure_search_128 as ss
import v_search as vs
from awa_vca.data import file_sha256
from awa_vca.nested_selection import STRUCTURES, readout_states
from awa_vca.output import run_folder

TOP_K = 10
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]


def history(folder: str, series: str, structure: str) -> list:
    """範囲・構造の全履歴の記録（各反復の Sobol の全記録と TPE の自分の記録）。"""
    rows = []
    for rep in vs.REPS:
        for method in vs.METHODS:
            rows += ss.read_records(os.path.join(vs.stream_dir(folder, series, structure, rep, method), "evaluations.jsonl"))
    return rows


def top_candidates(rows: list, k: int) -> tuple:
    """代表候補と同じ並べ方で上位 k（同じ h・β* の重複を除く）。返り値：(上位の記録、除いた重複の表)。"""
    ordered = sorted(rows, key=lambda r: (r["j"], r["rep"], 0 if r["method"] == "sobol" else 1, r["trial"]))
    kept, seen, duplicates = [], {}, []
    for r in ordered:
        key = (json.dumps(r["params"], sort_keys=True), r["beta_index"])
        if key in seen:
            duplicates.append(dict(series=r["series"], structure=r["structure"], rep=r["rep"], method=r["method"], trial=r["trial"], j=r["j"],
                                   same_as=seen[key]))
            continue
        seen[key] = f"rep{r['rep']}_{r['method']}_trial{r['trial']}"
        kept.append(r)
        if len(kept) == k:
            break
    return kept, duplicates


def rescore(record: dict, voltage: np.ndarray, log10_c: np.ndarray, plan: dict, seeds: list) -> dict:
    """h と β* を固定して、別の行列 seed で N0 を計算する（β の格子から選び直さない）。"""
    kind, n_nodes = STRUCTURES[record["structure"]]
    states = [readout_states(kind, n_nodes, record["params"], seed, CONCENTRATIONS) for seed in seeds]
    scores = vs.n0_scores(states, voltage, log10_c, plan["a_floor"], [record["beta"]])
    nrmse, e = scores["nrmse"][:, :, 0], scores["e"][:, :, 0]
    if not np.isfinite(nrmse).all():
        raise ValueError("再採点の NRMSE に有限でない値がある")
    return dict(j_rescore=float(nrmse.mean()), m0_rescore=float(e.mean()),
                **{f"n0_rescore_c{int(c)}": float(nrmse[:, f].mean()) for f, c in enumerate(CONCENTRATIONS)})


def selection_values(record: dict) -> dict:
    nrmse = np.array(record["nrmse_at_beta"])
    return dict(j_select=record["j"], m0_select=float(record["m0_beta"][record["beta_index"]]),
                **{f"n0_select_c{int(c)}": float(nrmse[:, f].mean()) for f, c in enumerate(CONCENTRATIONS)})


def rescore_table(folder: str, voltage: np.ndarray, log10_c: np.ndarray, plan: dict, seeds: list, k: int) -> tuple:
    rows, duplicates = [], []
    for series in vs.RANGES:
        for structure in STRUCTURES:
            records = history(folder, series, structure)
            if not records:
                continue
            top, dup = top_candidates(records, k)
            duplicates += dup
            for rank, r in enumerate(top, start=1):
                rows.append(dict(series=series, structure=structure, rank_select=rank, representative=rank == 1, rep=r["rep"], method=r["method"],
                                 trial=r["trial"], beta=r["beta"], params=json.dumps(r["params"]), **selection_values(r),
                                 **rescore(r, voltage, log10_c, plan, seeds)))
    table = pd.DataFrame(rows)
    if not table.empty:
        table["j_diff"] = table.j_rescore - table.j_select
        table["rank_rescore"] = table.groupby(["series", "structure"]).j_rescore.rank(method="first").astype(int)
    return table, pd.DataFrame(duplicates)


def main(folder: str) -> None:
    plan = vs.load_plan(folder)
    seeds = plan["rescore_seeds"]
    if set(seeds) & (set(plan["selection_seeds"]) | set(plan["final_evaluation_seeds"])):
        raise ValueError("再採点用の seed が選択用・最終評価用と重なる")
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(plan["a_floor"], voltage, log10_c)
    table, duplicates = rescore_table(folder, voltage, log10_c, plan, seeds, TOP_K)
    with run_folder("v_search_rescore", f"上位候補の行列 seed 依存の診断（{folder}）") as out:
        table.to_csv(os.path.join(out, "rescore.csv"), index=False)
        duplicates.to_csv(os.path.join(out, "duplicates.csv"), index=False)
        json.dump(dict(search_folder=folder, top_k=TOP_K, rescore_seeds=seeds, beta="探索で選ばれた β* を固定（選び直さない）",
                       code_sha256={f: file_sha256(f) for f in ["v_search_rescore.py", "v_search.py", "v_metrics.py"]}),
                  open(os.path.join(out, "config.json"), "w"), indent=1, ensure_ascii=False)
        cols = ["series", "structure", "rank_select", "rank_rescore", "representative", "j_select", "j_rescore", "j_diff"]
        lines = ["# 上位候補の行列 seed 依存の診断（表だけ）", "",
                 "- h と β* を固定し、再採点用の行列 seed で同じ 4 濃度 LOCO の N0 を計算した。再選択はせず、代表候補は置き換えない。",
                 "- 行列 seed の依存を別の集合で点検したもので、選択の偏り（勝者の呪い）を除いたものではない。", "",
                 "```", table[cols].to_string() if not table.empty else "（候補なし）", "```"]
        open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(out)


if __name__ == "__main__":
    main(sys.argv[1])
