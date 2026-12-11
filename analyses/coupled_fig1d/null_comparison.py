"""学習平均（帰無）との組比較と、収束の有無による再集計（docs/coupled/null_comparison_plan.md、2026-12-04 利用者が承認）。

新しい当てはめはしない。入力は本評価の結果フォルダ（analyses/coupled_fig1d/evaluation.py の出力）。読み込み・J の計算・共通の基準は coupled_judgment のものを使う。
記号：F = fold（20）、S = seed（5）、4 濃度 = 10⁻⁸〜10⁻⁵、W = フレーム 200〜599。

1. 帰無との組比較
    ΔJ_null[f, s] = J_モデル[f, s] − J_学習平均[f]（J・J_V・J_Ca。負ならモデルが帰無より良い）
    判定は coupled_judgment.evaluate_pair（共通の基準 ①〜③、δ_P は seed の組の差から。帰無は seed によらないので、モデルの seed の揺れだけ）。
    「支持」→「帰無より良い」、「悪い」→「帰無より悪い」と読み替える。10⁻⁹ の関門はかけず、関門の結果を並べる。
    濃度ごとの内訳：Q_c = mean_W (ŷ_c − ȳ_c)² / d_c²（J = (1/4) Σ_c Q_c）を、モデル（seed 平均）と帰無で並べる。
2. 収束の有無（seed の単位）
    印 = met（代表解が一次最適性の基準を満たした）、または 境界に張り付いた係数が無い（n_at_bound = 0）。
    (a) 印あり・なしの仕事に分けた ΔJ_null の分布、(b) 同じ fold の中での差 mean(印あり) − mean(印なし)（両方ある fold だけ）、
    (c) 印ありの seed だけの ΔJ̄_null[f]（印ありの seed が無い fold は除き、その数を書く）。
    読み方（計画書で固定）：
        未収束が原因 = (c) の中央値 ≤ 0 かつ (b) で印ありのほうが良い fold が過半数
        収束しても負けが残る = (c) の中央値 > 0 かつ (b) で印ありのほうが良い fold が過半数でない
        それ以外 = 切り分けられない
p 値・検定・信頼区間は使わない。fold のばらつきは四分位範囲と最小〜最大で書く（利用者の判断）。

使い方（リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig1d.null_comparison configs/coupled_judgment.json results/<日付>/coupled_evaluation/<時刻>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig1d import search as cs
from awa_vca.base import data
from awa_vca.record_cv import scoring as rs
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.base.timebase import ALL_C, FOUR_INDEX

RUN_NAME = "null_comparison"
CODE_FILES = ["analyses/coupled_fig1d/null_comparison.py", "analyses/coupled_fig1d/judgment.py", "analyses/coupled_fig1d/search.py"]
QUANTITIES = ("J", "J_V", "J_Ca")
NULL_LABELS = {"支持": "帰無より良い", "悪い": "帰無より悪い"}
PRIMARY = ["main_r3", "oneway_r3", "kq_zero_r3", "g5_r3", "direct_r3", "tandem", "filter"]
FOUR_C = [ALL_C[i] for i in FOUR_INDEX]


# ---------------------------------------------------------------- 1. 帰無との組比較
def null_deltas(j_v: np.ndarray, j_ca: np.ndarray, train_j_v: np.ndarray, train_j_ca: np.ndarray) -> dict:
    """モデルの J_V・J_Ca (F, S)、学習平均の J_V・J_Ca (F,) → ΔJ_null (F, S)（J・J_V・J_Ca）。"""
    v, ca = j_v - train_j_v[:, None], j_ca - train_j_ca[:, None]
    return {"J": v + ca, "J_V": v, "J_Ca": ca}


def spread(values: np.ndarray) -> dict:
    """値 (n,) → 中央値・四分位・最小・最大。"""
    q25, med, q75 = np.percentile(values, [25, 50, 75])
    return dict(median=float(med), q25=float(q25), q75=float(q75), min=float(values.min()), max=float(values.max()))


def null_row(delta: np.ndarray, sets: np.ndarray, judge: np.ndarray, config: dict) -> dict:
    """ΔJ_null (F, S) → 共通の基準の判定（ラベルは帰無向けに読み替え）と、判定の fold の ΔJ̄ の分布。"""
    row = cj.evaluate_pair(delta, sets, config)
    row = {k: NULL_LABELS.get(v, v) if k.startswith("label") else v for k, v in row.items()}
    return dict(row, **{f"fold_{k}": v for k, v in spread(delta.mean(axis=1)[judge]).items()})


def null_judgments(measures: dict, inputs: dict, gates: pd.DataFrame, sets: np.ndarray, judge: np.ndarray, config: dict) -> pd.DataFrame:
    """全 group × J・J_V・J_Ca の帰無との判定。関門は並べるだけ。"""
    rows = []
    for group, m in measures.items():
        deltas = null_deltas(m["j_v"], m["j_ca"], inputs["train_j_v"], inputs["train_j_ca"])
        gate = gates.set_index("group").loc[group]
        for q in QUANTITIES:
            rows.append(dict(group=group, primary=group in PRIMARY, quantity=q, gate_n_pass=int(gate.n_pass), gate_ok=bool(gate.gate_ok),
                             **null_row(deltas[q], sets, judge, config)))
    return pd.DataFrame(rows)


def concentration_terms(prediction: np.ndarray, mean: np.ndarray, d: np.ndarray) -> np.ndarray:
    """予測・評価平均 (4, 600)、d (4,) → Q_c (4,)。J = mean_c Q_c。"""
    return rs.normalized_mse(rs.window_mse(prediction, mean), d)


def by_concentration(run: dict, folds: dict, groups: list, judge: np.ndarray) -> pd.DataFrame:
    """group（seed 平均）と帰無の Q_c を、判定の fold の中央値で並べる。ΔQ̄_c[f] = Q̄_c,モデル[f] − Q_c,帰無[f]。"""
    rows = []
    for name, hat_key, mean_key, d_key in (("V", "v", "eval_mean_v", "d_v"), ("Ca", "ca", "eval_mean_ca", "d_ca")):
        null = np.array([concentration_terms(folds[key]["scales"][hat_key]["mean"], run[mean_key][f][FOUR_INDEX], run[d_key][f]) for f, key in enumerate(run["keys"])])
        for group in groups:
            prediction = cj.group_predictions(run, group)[0 if hat_key == "v" else 1]           # (F, S, 5, 600)
            model = np.array([[concentration_terms(prediction[f, s][FOUR_INDEX], run[mean_key][f][FOUR_INDEX], run[d_key][f]) for s in range(prediction.shape[1])]
                              for f in range(prediction.shape[0])]).mean(axis=1)                # (F, 4)
            delta = model - null
            for c, log10_c in enumerate(FOUR_C):
                rows.append(dict(group=group, signal=name, log10_c=log10_c, model_median=float(np.median(model[judge, c])), null_median=float(np.median(null[judge, c])),
                                 n_better=int((delta[judge, c] < 0).sum()), n_folds=int(judge.sum()), **{f"delta_{k}": v for k, v in spread(delta[judge, c]).items()}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. 収束の有無
def flags(run: dict, group: str) -> dict:
    """group の仕事ごとの印 (F, S)：met（一次最適性の基準を満たした）、no_bound（境界に張り付いた係数が無い）。"""
    jobs = run["jobs"].loc[cj.group_cells(run, group).ravel()]
    if jobs.met.isna().any() or jobs.n_at_bound.isna().any():
        raise ValueError(f"group {group} に met・n_at_bound の無い仕事がある（最適化をしないモデルは対象外）")
    shape = cj.group_cells(run, group).shape
    return dict(met=jobs.met.astype(bool).to_numpy().reshape(shape), no_bound=(jobs.n_at_bound.to_numpy() == 0).reshape(shape))


def pooled(delta: np.ndarray, flag: np.ndarray) -> dict:
    """(a) 判定の fold の仕事を印あり・なしに分けた ΔJ_null の中央値・四分位・件数。delta・flag (F, S)。"""
    out = {}
    for side, mask in (("flagged", flag), ("unflagged", ~flag)):
        values = delta[mask]
        out[f"{side}_n"] = int(values.size)
        out.update({f"{side}_{k}": v for k, v in (spread(values) if values.size else dict.fromkeys(("median", "q25", "q75", "min", "max"), np.nan)).items()})
    return out


def within_fold(delta: np.ndarray, flag: np.ndarray) -> dict:
    """(b) 印あり・なしの seed が両方ある fold での、mean(印あり) − mean(印なし)。負なら印ありが良い。delta・flag (F, S)。"""
    both = flag.any(axis=1) & (~flag).any(axis=1)
    diff = np.array([delta[f][flag[f]].mean() - delta[f][~flag[f]].mean() for f in np.flatnonzero(both)])
    return dict(within_n_folds=int(both.sum()), within_n_flagged_better=int((diff < 0).sum()), within_median=float(np.median(diff)) if diff.size else np.nan)


def flagged_only(delta: np.ndarray, flag: np.ndarray) -> dict:
    """(c) 印ありの seed だけで作った ΔJ̄_null[f]。印ありの seed が無い fold は除く。delta・flag (F, S)。"""
    keep = flag.any(axis=1)
    d_bar = np.array([delta[f][flag[f]].mean() for f in np.flatnonzero(keep)])
    return dict(only_n_folds=int(keep.sum()), only_n_dropped=int((~keep).sum()), only_n_better=int((d_bar < 0).sum()),
                only_median=float(np.median(d_bar)) if d_bar.size else np.nan)


def reading(row: dict) -> str:
    """計画書で固定した読み方。"""
    majority = row["within_n_flagged_better"] > row["within_n_folds"] / 2
    if row["only_median"] <= 0 and majority:
        return "未収束が原因"
    if row["only_median"] > 0 and not majority:
        return "印ありでも負けが残る"
    return "切り分けられない"


def convergence_split(run: dict, measures: dict, inputs: dict, judge: np.ndarray) -> pd.DataFrame:
    """最適化をする group（met のあるもの）× 印 × J・J_V・J_Ca。判定の 16 fold だけを使う。"""
    rows = []
    for group, m in measures.items():
        if run["jobs"][run["jobs"].group == group].met.isna().all():
            continue
        deltas = null_deltas(m["j_v"], m["j_ca"], inputs["train_j_v"], inputs["train_j_ca"])
        for flag_name, flag in flags(run, group).items():
            for q in QUANTITIES:
                delta, f = deltas[q][judge], flag[judge]
                row = dict(group=group, primary=group in PRIMARY, flag=flag_name, quantity=q, flagged_fraction=float(f.mean()),
                           all_median=float(np.median(delta.mean(axis=1))), **pooled(delta, f), **within_fold(delta, f), **flagged_only(delta, f))
                rows.append(dict(row, reading=reading(row)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 保存
def report_text(args: argparse.Namespace, out: str, run: dict, sha256: dict, tables: dict) -> str:
    nj, cs_, bc = tables["null_judgments"], tables["convergence_split"], tables["null_by_concentration"]
    head = nj[nj.primary][["group", "quantity", "delta_med_judge", "fold_q25", "fold_q75", "fold_min", "fold_max", "delta_p_judge", "wins_judge", "set_neg_judge",
                           "label_judge", "label_all", "gate_n_pass"]]
    sens = nj[~nj.primary].pivot_table(index="group", columns="quantity", values="label_judge", aggfunc="first").reset_index()
    conv = cs_[cs_.primary][["group", "flag", "quantity", "flagged_fraction", "all_median", "flagged_n", "flagged_median", "unflagged_n", "unflagged_median",
                             "within_n_folds", "within_n_flagged_better", "within_median", "only_n_folds", "only_median", "only_n_better", "reading"]]
    conc = bc[bc.group.isin(PRIMARY)][["group", "signal", "log10_c", "model_median", "null_median", "delta_median", "delta_q25", "delta_q75", "n_better", "n_folds"]]
    return "\n".join([
        "# 学習平均（帰無）との組比較と、収束の有無による再集計",
        "",
        f"- 計画：docs/coupled/null_comparison_plan.md（2026-12-04 利用者が承認）。入力：{args.eval_folder}（jobs.csv の sha256 `{sha256['jobs.csv']}`）。結果：{out}。コードの sha256 は config.json。",
        f"- 当てはめはしていない。保存した予測から J を計算し直し、jobs.csv と一致を確かめた（coupled_judgment.group_measures）。fold {len(run['keys'])}、seed {len(run['seeds'])}、判定は split_set 2〜5 の 16 fold。",
        "- 帰無 = 外側学習の記録の 4 濃度の濃度平均を予測にしたもの（seed によらない）。ΔJ_null = J_モデル − J_帰無。負ならモデルが帰無より良い。",
        "- 判定は共通の基準 ①〜③（δ_P はモデルの seed の揺れだけ）。10⁻⁹ の関門はかけず、通った fold の数（gate_n_pass、20 のうち）を並べる。p 値・検定・信頼区間は使わない。",
        "- tandem・filter はリッジの読み出しで、最適化をしないので 2 の対象にしない。",
        "",
        "## 1. 帰無との組比較（主の比較：r = 3 と tandem・filter、判定の 16 fold）",
        "",
        markdown_table(head, 3),
        "",
        "- delta_med_judge：ΔJ̄_null[f] の中央値。fold_q25〜q75：四分位、fold_min〜max：範囲。wins：モデルが帰無より良い fold の数。set_neg：組の中央値が負の組の数（4 のうち）。label_all：20 fold の併記。",
        "",
        "### 感度：r = 5・10・20 の判定",
        "",
        markdown_table(sens, 3),
        "",
        "### 濃度ごとの内訳（Q_c = 窓の MSE / d_c²、判定の fold の中央値）",
        "",
        markdown_table(conc, 3),
        "",
        "- delta = Q̄_c,モデル − Q_c,帰無（fold ごと、seed 平均）。n_better：モデルが良い fold の数。J は 4 濃度の Q_c の平均。",
        "",
        "## 2. 収束の有無による再集計（判定の 16 fold、seed の単位）",
        "",
        markdown_table(conv, 3),
        "",
        "- flag：met = 代表解が一次最適性の基準を満たした。no_bound = 境界に張り付いた係数が無い。flagged_fraction：印ありの仕事の割合。all_median：全 seed の ΔJ̄_null の中央値。",
        "- flagged・unflagged：印あり・なしの仕事（fold × seed）の ΔJ_null の中央値と件数。within：印あり・なしの seed が両方ある fold で mean(印あり) − mean(印なし)、"
        "within_n_flagged_better はそれが負の fold の数。only：印ありの seed だけの ΔJ̄_null[f]（印ありの無い fold は除く）。",
        "- reading（計画書で固定）：未収束が原因 = only_median ≤ 0 かつ within で印ありが良い fold が過半数。印ありでも負けが残る = only_median > 0 かつ過半数でない。それ以外 = 切り分けられない。"
        "計画書の「同程度」は数値の閾値を決めていないので、only_median と all_median を並べて読む。",
        "- どの読みでも、言えるのは「この探索範囲・この最適化の設定で」まで。構造の限界とは書かない（τ_m・χ_zm・γ_z の境界解が多い）。",
        "",
        "## 何を支持し、何を支持しないか",
        "",
        "- 数値の表だけをここに置く。解釈は critic を通した後に handoff と計画書に書く。",
        "",
    ])


def run_null_comparison(config: dict, args: argparse.Namespace) -> None:
    run = cj.read_run(args.eval_folder)
    purpose = f"学習平均との組比較と収束の有無による再集計（{args.eval_folder}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        inputs = cj.read_inputs(run)
        folds = cs.read_folds(run["config"], run["keys"])
        sets = np.array([key[0] for key in run["keys"]])
        judge = np.isin(sets, config["judge_split_sets"])
        groups = sorted(run["jobs"].group.unique())
        measures = {g: cj.group_measures(run, inputs, g, config) for g in groups}
        gates = pd.DataFrame([cj.gate_row(g, measures[g], inputs, config) for g in groups])
        tables = dict(null_judgments=null_judgments(measures, inputs, gates, sets, judge, config),
                      null_by_concentration=by_concentration(run, folds, groups, judge),
                      convergence_split=convergence_split(run, measures, inputs, judge))
        for name, frame in tables.items():
            frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        sha256 = {name: data.file_sha256(os.path.join(args.eval_folder, name)) for name in ("jobs.csv", "predictions.npz", "folds.npz")}
        sha256.update({path: data.file_sha256(path) for path in [args.config] + CODE_FILES})
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), sha256=sha256, versions=dict(numpy=np.__version__, pandas=pd.__version__)), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(args, out, run, sha256, tables))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="configs/coupled_judgment.json（判定の基準を共有する）")
    parser.add_argument("eval_folder", help="本評価の結果フォルダ")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    run_null_comparison(config, args)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
