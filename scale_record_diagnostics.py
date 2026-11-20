"""input_scale と β* の関係の、保存した記録だけでの診断（2026-11-12 の指示 3 節）。状態・読み出し・得点は再計算しない。

読むもの：本探索の各 stream の evaluations.jsonl（params・j・beta・gram_trace）と、外側の評価と同じ読み込みの 480 snapshot。
  gram_trace は記録の tr G = ‖Z‖_F²（選択用 seed 5 × 内側 fold 3）。正規化した β：λ = β ÷ (tr G の平均 ÷ d)（d は読み出しの幅）。
  Gram の固有値・状態の尺度（ユニットの SD など）・予測の波形は記録に無い。
表：
  relation.csv：系列 × 構造 × 外側 fold ごとに、各 stream の自分の記録（Sobol 512、TPE 384。共有の初期点を二重に数えない）の、
    log10 input_scale と log10 β*・log10 tr G・log10 λ* の Spearman 順位相関と、log10 tr G の log10 input_scale への最小二乗の傾き。
  near.csv：stream（方法の系列の最初の 512 評価）ごとに、J ≤ (1 + NEAR) × J(h*) の点の数、そのうち input_scale の z < 0.05 の数、
    input_scale・β*・λ* の log10 の幅（最大 − 最小）、β* が格子の端の数。
  hstar.csv：480 snapshot の h* の input_scale・β*・tr G・λ*。
使い方：python scale_record_diagnostics.py results/2026-11-11/153312_structure_search_128
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import structure_search_128 as ss
from awa_vca.nested_selection import STRUCTURES, readout_width, verified_plan_betas
from awa_vca.output import run_folder
from outer_evaluation_128 import expected_streams, load_snapshots

NEAR = 0.01                    # 近い J：h* の J の 1% 以内（記述用に事前に固定）
LOW_Z = 0.05


def slim(record: dict, width: int) -> dict:
    trace = float(np.mean(record["gram_trace"]))
    return dict(trial=record["logical_evaluation"], input_scale=record["params"]["input_scale"], z_input=record["z"][list(record["params"]).index("input_scale")],
                j=record["j"], beta=record["beta"], beta_index=record["beta_index"], gram_trace=trace, lam=record["beta"] / (trace / width))


def stream_rows(folder: str, key: tuple, own: bool) -> pd.DataFrame:
    """own：その stream の evaluations.jsonl だけ。そうでなければ方法の系列（TPE は Sobol の最初の n_init 点 ＋ 自分の記録）。"""
    series, structure, rep, method, fold = key
    width = readout_width(*STRUCTURES[structure])
    if own:
        records = ss.read_records(os.path.join(ss.stream_dir(folder, series, structure, rep, method, fold), "evaluations.jsonl"))
    else:
        records = ss.method_rows(folder, series, structure, rep, method, fold)[:512]
    return pd.DataFrame([slim(r, width) for r in records])


def relation(t: pd.DataFrame) -> pd.Series:
    x = np.log10(t.input_scale)
    return pd.Series(dict(n=len(t), rho_beta=stats.spearmanr(x, np.log10(t.beta))[0], rho_trace=stats.spearmanr(x, np.log10(t.gram_trace))[0],
                          rho_lambda=stats.spearmanr(x, np.log10(t.lam))[0], slope_trace=np.polyfit(x, np.log10(t.gram_trace), 1)[0]))


def near_summary(t: pd.DataFrame, n_beta: int) -> dict:
    best = t.j.min()
    near = t[t.j <= (1 + NEAR) * best]
    span = lambda v: float(np.log10(v.max()) - np.log10(v.min()))
    return dict(n_near=len(near), n_near_low_input=int((near.z_input < LOW_Z).sum()), span_input=span(near.input_scale),
                span_beta=span(near.beta), span_lambda=span(near.lam), n_near_beta_edge=int(near.beta_index.isin([0, n_beta - 1]).sum()))


def main(folder: str) -> None:
    plan = json.load(open(os.path.join(folder, "plan.json")))
    betas, _ = verified_plan_betas(plan)
    keys = [v[:5] for v in expected_streams(plan).values()]
    own, near = [], []
    for key in keys:
        t = stream_rows(folder, key, own=True)
        own.append(t.assign(series=key[0], structure=key[1], rep=key[2], method=key[3], fold=key[4]))
        near.append(dict(zip(["series", "structure", "rep", "method", "fold"], key), **near_summary(stream_rows(folder, key, own=False), len(betas))))
    records = pd.concat(own, ignore_index=True)
    rel = records.groupby(["series", "structure", "fold"])[["input_scale", "beta", "gram_trace", "lam"]].apply(relation).reset_index()
    rows = []
    for s in load_snapshots(folder):
        t = stream_rows(folder, (s["series"], s["structure"], s["rep"], s["search_method"], s["fold"]), own=False)
        r = t[t.trial == s["trial"]].iloc[0]
        rows.append(dict(series=s["series"], structure=s["structure"], rep=s["rep"], method=s["search_method"], fold=s["fold"], budget=s["budget"],
                         input_scale=r.input_scale, z_input=r.z_input, beta=r.beta, gram_trace=r.gram_trace, lam=r.lam, j=r.j))
    with run_folder("scale_record_diagnostics", f"input_scale と β* の関係の、記録だけの診断（探索 {folder}）") as out:
        rel.to_csv(os.path.join(out, "relation.csv"), index=False)
        pd.DataFrame(near).to_csv(os.path.join(out, "near.csv"), index=False)
        pd.DataFrame(rows).to_csv(os.path.join(out, "hstar.csv"), index=False)
        json.dump(dict(search_folder=folder, near=NEAR, low_z=LOW_Z), open(os.path.join(out, "config.json"), "w"), indent=1)
        print(out)


if __name__ == "__main__":
    main(sys.argv[1])
