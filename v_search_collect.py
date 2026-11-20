"""v_search.py の結果フォルダの集約（docs/v_search_plan.md）。記録を読むだけで、候補の得点は計算し直さない。

書くもの（結果フォルダの直下。何度実行しても同じ記録から同じ表になる）:
  evaluations.csv   評価ごとの要約（J_N、β*、M0 の β* での値、濃度別の N0・M0、時間）
  snapshots.csv     stream ごとの snapshot（256・512・1,024）
  rep_best.csv      範囲・構造・反復・方法ごとの最良点（予算の最大）
  representatives.csv  代表候補：範囲・構造ごとに、両方法・全反復の全履歴（共有の初期点は 1 回）で J_N(h) 最小。
                    同値は 反復の番号 → Sobol を先 → 論理評価番号 の小さい方
  improvement.csv   stream ごとの最良の J_N の推移（snapshot の間の変化。延長・打ち切りの判断には使わない）
  references.csv    同じ J_N の定義での対照：予測 0（無応答の基準予測）、train3 の平均波形（濃度によらない波形予測の基準。基準補正した
                    3 濃度の個体平均を等しい重みで平均）、各 stream の Sobol の点の J_N の中央値（探索分布での典型的な得点の参照。帰無モデルではない）
  REPORT.md（表だけ）
使い方：python v_search_collect.py <結果フォルダ> [--status 完了]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import v_metrics as vm
from awa_vca import output
from v_search import load_train, method_rows, stream_dir

CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]


def read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def summary_row(r: dict) -> dict:
    """1 評価の要約。濃度別の値は β* での seed の平均。"""
    row = {k: r[k] for k in ("series", "method", "structure", "rep", "trial", "j", "beta_index", "beta", "sec_state", "sec_solve", "sec_propose")}
    row["m0"] = float(r["m0_beta"][r["beta_index"]])
    for f, c in enumerate(CONCENTRATIONS):
        row[f"n0_c{int(c)}"] = float(np.mean(np.array(r["nrmse_at_beta"])[:, f]))
        row[f"m0_c{int(c)}"] = float(np.mean(np.array(r["e_at_beta"])[:, f]))
    row["e_stim"] = float(np.mean(r["e_stim_at_beta"]))
    row["e_post"] = float(np.mean(r["e_post_at_beta"]))
    row.update({f"param_{k}": v for k, v in r["params"].items()})
    return row


def stream_keys(folder: str) -> list:
    out = []
    for d in sorted(glob.glob(os.path.join(folder, "streams", "*"))):
        series, structure, rep, method = os.path.basename(d).rsplit("_", 3)
        out.append((series, structure, int(rep.removeprefix("rep")), method))
    return out


def all_evaluations(folder: str) -> pd.DataFrame:
    """各（範囲・構造・反復）の Sobol の全記録と、TPE の自分の記録（共有の初期点は Sobol 側の 1 回だけ）。"""
    rows = []
    for series, structure, rep, method in stream_keys(folder):
        for r in read_jsonl(os.path.join(stream_dir(folder, series, structure, rep, method), "evaluations.jsonl")):
            rows.append(summary_row(r))
    return pd.DataFrame(rows)


def representatives(evaluations: pd.DataFrame) -> pd.DataFrame:
    """範囲・構造ごとに J_N(h) 最小。同値は 反復 → Sobol を先 → 論理評価番号。"""
    order = evaluations.assign(method_order=evaluations.method.map({"sobol": 0, "tpe": 1}))
    order = order.sort_values(["series", "structure", "j", "rep", "method_order", "trial"], kind="stable")
    return order.groupby(["series", "structure"], as_index=False).head(1).drop(columns="method_order").reset_index(drop=True)


def rep_best(folder: str) -> pd.DataFrame:
    rows = []
    for series, structure, rep, method in stream_keys(folder):
        method_records = method_rows(folder, series, structure, rep, method)
        if not method_records:
            continue
        best = min(method_records, key=lambda r: (r["j"], r["trial"]))
        rows.append(dict(summary_row(best), stream_method=method, n_logical=len(method_records)))
    return pd.DataFrame(rows)


def snapshots(folder: str) -> pd.DataFrame:
    rows = []
    for series, structure, rep, method in stream_keys(folder):
        for r in read_jsonl(os.path.join(stream_dir(folder, series, structure, rep, method), "selections.jsonl")):
            rows.append(dict(series=series, structure=structure, rep=rep, stream_method=method, budget=r["budget"], trial=r["trial"],
                             source_method=r["method"], j=r["j"], beta=r["beta"], params=json.dumps(r["params"])))
    return pd.DataFrame(rows)


def improvement(snaps: pd.DataFrame) -> pd.DataFrame:
    if snaps.empty:
        return snaps
    wide = snaps.pivot_table(index=["series", "structure", "rep", "stream_method"], columns="budget", values="j").reset_index()
    budgets = sorted(snaps.budget.unique())
    for a, b in zip(budgets[:-1], budgets[1:]):
        wide[f"rel_gain_{a}_{b}"] = (wide[a] - wide[b]) / wide[a]
    return wide


def references(folder: str, evaluations: pd.DataFrame) -> pd.DataFrame:
    """同じ J_N の定義（濃度の算術平均。seed は無い）での対照。"""
    plan = json.load(open(os.path.join(folder, "plan.json")))
    voltage, log10_c = load_train()
    means = vm.concentration_means(voltage, log10_c)
    rows = []
    zero, mean3 = [], []
    for c in CONCENTRATIONS:
        y = means[c]
        train3 = np.mean([means[o] for o in CONCENTRATIONS if o != c], axis=0)
        zero.append(float(vm.nrmse(np.zeros(600), y, 0.0, plan["a_floor"])))
        mean3.append(float(vm.nrmse(train3, y, 0.0, plan["a_floor"])))
    rows.append(dict(reference="zero", meaning="無応答の基準予測", j=float(np.mean(zero)), **{f"n0_c{int(c)}": v for c, v in zip(CONCENTRATIONS, zero)}))
    rows.append(dict(reference="train3_mean", meaning="濃度によらない波形予測の基準（基準補正した 3 濃度の個体平均を等しい重みで平均。読み出しの学習の記録数の重みとは別）",
                     j=float(np.mean(mean3)), **{f"n0_c{int(c)}": v for c, v in zip(CONCENTRATIONS, mean3)}))
    sobol = evaluations[evaluations.method == "sobol"]
    for (series, structure, rep), g in sobol.groupby(["series", "structure", "rep"]):
        rows.append(dict(reference="sobol_median", meaning="探索分布での典型的な得点の参照（帰無モデルではない）", series=series, structure=structure,
                         rep=rep, j=float(g.j.median()), n=len(g)))
    return pd.DataFrame(rows)


def main(folder: str, status: str = None) -> None:
    evaluations = all_evaluations(folder)
    snaps = snapshots(folder)
    tables = dict(evaluations=evaluations, snapshots=snaps, rep_best=rep_best(folder), representatives=representatives(evaluations),
                  improvement=improvement(snaps), references=references(folder, evaluations))
    for name, table in tables.items():
        table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
    lines = ["# 4 濃度 LOCO での V の探索の集約（表だけ）", "", f"- 結果フォルダ：{folder}。評価 {len(evaluations)} 件。",
             "- J_N は選択に使った分割の得点で、選択から独立した性能の推定ではない。", ""]
    for name in ("representatives", "rep_best", "improvement", "references"):
        cols = [c for c in tables[name].columns if not c.startswith("param_") and c != "params"]
        lines += [f"## {name}", "", "```", tables[name][cols].to_string(), "```", ""]
    open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    if status:
        day_folder, subfolder = os.path.split(folder.rstrip("/"))
        plan = json.load(open(os.path.join(folder, "plan.json")))
        output.write_status(day_folder, dict(time=f"{subfolder[0:2]}:{subfolder[2:4]}:{subfolder[4:6]}", subfolder=subfolder,
                                             purpose=f"4 濃度 LOCO での V の探索（{plan['name']}）"), status)
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--status")
    args = parser.parse_args()
    main(args.folder, args.status)
