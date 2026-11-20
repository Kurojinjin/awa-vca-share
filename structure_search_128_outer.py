"""外側の評価（docs/structure_search_128_plan.md 4・7・8 節、系列は改訂計画 docs/structure_search_128_revision_plan.md）。探索を確定した後に、別のスクリプトとして実行する。

**実データでは、まだ実行しない**（128 ノードでの外側 held の性能の計算・閲覧は未承認）。関数は合成データで確かめる
（tests/test_structure_search_128.py）。本実行の後に承認を得てから、次のように使う。

使い方（リポジトリの根から、複製環境で）:
    python structure_search_128_outer.py results/YYYY-MM-DD/HHMMSS_<探索> --protocol nested --name outer_nested     # 入れ子の外側の評価
    python structure_search_128_outer.py results/YYYY-MM-DD/HHMMSS_<探索> --protocol s1 --name outer_s1             # 非入れ子の S1（別のプロトコル）

nested：探索の保存した選択（selections.jsonl の h*・β*）を固定し、評価用 seed 20261114〜18 で、その fold の train3 の V で読み出しを（探索と同じ設計行列の SVD の経路で）解き直し、
  外側 held の V を評価する（全 600 フレームの MSE、10〜30 s の Pearson、peak の比）。評価用 seed ごとに状態の大きさ（診断 c）も記録する。
  副：同じ gated の Ca の段を train3 で推定し、held の Ca を評価する（ca_structure_compare の推定・指標を再利用）。Ca は構造の採用・序列・簡潔さに使わない。
  補助：T128 の h* で読み出しを [xS, xV] にする。β は ①T128 の β* のまま、②選択用 seed と内側のデータだけで J(h*, β) を最小にする β を選び直す。
β の格子：探索の結果フォルダの plan.json の betas（hash を再計算して beta_grid_sha256 と照合する）。コードに格子の値は無い。
s1：**Sobol の方法だけの補助比較**（入れ子の主の評価ではない）。held を含む 4 fold で選ぶ旧プロトコル。Sobol の点（全 fold で共通）の S1 を
  選択用 seed で計算して h*・β* を選び、評価用 seed で S1 を評価する。選択に使った得点で、選択後の性能の評価とは区別する。
  TPE の stream は fold ごとに点が違うので、s1 は Sobol の方法だけ。入れ子との違いは「選択・評価のプロトコルによる結果の違い」で、その全部を選択による楽観に帰さない。
指標（V、外側 held の個体平均に対して。awa_vca/waveform_features の定義）：
  MSE：全 600 フレーム。Pearson：10〜30 s（wf.pearson。どちらかが窓で定数なら NaN と zero_variance）。
  振幅の比：V の peak（10〜14 s の最大、evaluate.features）の予測 ÷ 実測の個体平均。分母が低応答（peak ≤ 0 または peak < 3 × 雑音）か ≤ 0 なら
  NaN と理由（wf.ratio、low_response・nonpositive_denominator）。雑音 = peak 窓での SEM の時間平均（wf.mean_wave_features）。
  全 600 フレームの Pearson と SD の比は使わない。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import json
import time

import numpy as np
import pandas as pd

from awa_vca import data, model, output, train
from awa_vca import waveform_features as wf
from awa_vca.evaluate import features
from awa_vca.nested_selection import (EVALUATION_SEEDS, SELECTION_SEEDS, STRUCTURES, best_index, fold_scores, objective,
                                      raw_states, readout_features, readout_states, s1_scores, state_magnitude, verified_plan_betas, window_sd)
from ca_structure_compare import TAU_K, fit_calcium_logged, held_metrics
from run import check_source_hashes
from search_compare import append_csv

CONFIG = "configs/search_selected.json"


# ---------------------------------------------------------------- V の指標
def v_metrics(vhat: np.ndarray, observed: np.ndarray) -> dict:
    """予測 V̂ (T,) と、held の個体 (recordings, T)（%ΔF/F0）の指標。個体平均に対して、MSE（全 600 フレーム）、Pearson（10〜30 s）、
    V の peak（10〜14 s）の予測 ÷ 実測。未定義は NaN と理由の列（zero_variance、low_response、nonpositive_denominator）。"""
    mean = observed.mean(0)
    pearson, pearson_reason = wf.pearson(vhat, mean)
    observed_features = wf.mean_wave_features(observed, "voltage")
    peak_hat = features(vhat, "voltage")["peak"]
    peak_ratio, peak_reason = wf.ratio(peak_hat, observed_features["peak"], observed_features["low_response"])
    return dict(v_mse=wf.mse(vhat, mean), v_pearson=pearson, v_pearson_undefined_reason=pearson_reason, v_peak_predicted=peak_hat,
                v_peak_observed=observed_features["peak"], v_peak_ratio=peak_ratio, v_peak_ratio_undefined_reason=peak_reason,
                v_observed_low_response=observed_features["low_response"])


# ---------------------------------------------------------------- 1 fold・1 seed
def solve_fold(kind: str, n_nodes: int, params: dict, readout: str, seed: int, beta: float, voltage: np.ndarray,
               log10_c: np.ndarray, held: float) -> dict:
    """評価用 seed の状態から、train3 で読み出しを解き直す（β は固定）。held の観測は、解いた後の評価にだけ使う。

    返り値：vhat {c: (600,)}（全濃度）、magnitude {c: 各状態の、フレーム 200〜599 でのユニットごとの SD の平均}（診断 c。fold の行には held の濃度の値を記録する）。
    """
    concentrations = sorted(set(log10_c))
    raw = raw_states(kind, n_nodes, params, seed, concentrations)
    features = {c: readout_features(readout, r) for c, r in raw.items()}
    z, y = train.design_matrix(features, voltage, log10_c, [c for c in concentrations if c != held])
    w = train.ridge_svd(z, y, [beta])[0]
    return dict(vhat={c: features[c] @ w for c in concentrations}, magnitude={c: state_magnitude(r) for c, r in raw.items()})


def magnitude_columns(kind: str, magnitude: list) -> dict:
    """状態の大きさの列。単一は x、二段は xS・xV。当てはまらない列は NaN。"""
    if kind == "single":
        return dict(state_sd_x=magnitude[0], state_sd_xs=np.nan, state_sd_xv=np.nan)
    return dict(state_sd_x=np.nan, state_sd_xs=magnitude[0], state_sd_xv=magnitude[1])


def ca_columns(vhat: dict, held: float, calcium: np.ndarray, log10_c: np.ndarray, bounds: dict) -> dict:
    """同じ gated の Ca の段を train3 で推定し、held の Ca を評価する（副）。"""
    train3 = log10_c != held
    train_concentrations = [c for c in sorted(set(log10_c)) if c != held]
    ca, table = fit_calcium_logged({c: vhat[c] for c in train_concentrations}, calcium[train3], log10_c[train3], bounds)
    prediction = model.predict_calcium(vhat[held], ca, TAU_K)["calcium"]
    best = table.loc[table.loss.idxmin()]
    return dict(**held_metrics(prediction, calcium[log10_c == held], "ca_"), ca_train_mse=float(best.loss), ca_status=int(best.status),
                ca_at_bound=best.at_bound, **{f"ca_coef_{k}": float(v) for k, v in vars(ca).items()})


def evaluate_fold(selection: dict, variant: dict, voltage: np.ndarray, calcium: np.ndarray, log10_c: np.ndarray, seeds: list,
                  bounds: dict = None) -> tuple:
    """選んだ (h*, β) を固定した 1 fold の外側評価。variant：readout（読み出しの種類）、beta、beta_rule。
    bounds が None でなければ Ca も評価する。返り値：V の行（評価用 seed ごと）、Ca の行。"""
    kind, n_nodes = STRUCTURES[selection["structure"]]
    held = sorted(set(log10_c))[selection["fold"]]
    key = dict(series=selection["series"], method=selection["method"], structure=selection["structure"], rep=selection["rep"],
               fold=selection["fold"], budget=selection["budget"], held_out=held, readout=variant["readout"],
               beta_rule=variant["beta_rule"], beta=variant["beta"])
    v_rows, ca_rows = [], []
    for seed in seeds:
        solved = solve_fold(kind, n_nodes, selection["params"], variant["readout"], seed, variant["beta"], voltage, log10_c, held)
        v_rows.append(dict(**key, eval_seed=seed, **v_metrics(solved["vhat"][held], voltage[log10_c == held]),
                           **magnitude_columns(kind, solved["magnitude"][held])))
        if bounds is not None:
            ca_rows.append(dict(**key, eval_seed=seed, **ca_columns(solved["vhat"], held, calcium, log10_c, bounds)))
    return v_rows, ca_rows


def reselect_beta(selection: dict, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> float:
    """T128 の h* で読み出しを [xS, xV] にしたとき、選択用 seed と train3 の内側のデータだけで、格子 betas の中で J(h*, β) を最小にする β（同値は大きい β）。"""
    kind, n_nodes = STRUCTURES[selection["structure"]]
    held = sorted(set(log10_c))[selection["fold"]]
    train3 = log10_c != held
    concentrations = [c for c in sorted(set(log10_c)) if c != held]
    states_by_seed = [readout_states("both", n_nodes, selection["params"], seed, concentrations) for seed in SELECTION_SEEDS]
    scores = fold_scores(states_by_seed, voltage[train3], log10_c[train3], betas)
    return betas[objective(scores["mse"], betas)[2]]


def variants(selection: dict, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> list:
    """主：その構造の読み出し、選んだ β。T128 には補助（[xS, xV]、β 固定と β 選び直し）。"""
    kind, _ = STRUCTURES[selection["structure"]]
    out = [dict(readout=kind, beta=selection["beta"], beta_rule="selected", with_ca=True)]
    if selection["structure"] == "T128":
        out.append(dict(readout="both", beta=selection["beta"], beta_rule="fixed_from_T128", with_ca=False))
        out.append(dict(readout="both", beta=reselect_beta(selection, voltage, log10_c, betas), beta_rule="reselected_inner", with_ca=False))
    return out


# ---------------------------------------------------------------- 非入れ子の S1（旧プロトコル）
def s1_select(kind: str, n_nodes: int, candidates: list, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> dict:
    """held を含む 4 fold の S1 で、候補（params の列）から (h*, β*) を選ぶ（β は格子 betas から）。h：f 最小で同値は番号の小さい方。β：同値は大きい β。"""
    results = [objective(s1_scores(kind, n_nodes, p, SELECTION_SEEDS, voltage, log10_c, betas), betas) for p in candidates]
    index = best_index([r[1] for r in results])
    return dict(index=index, params=candidates[index], f=results[index][1], beta=betas[results[index][2]])


def s1_fresh(kind: str, n_nodes: int, params: dict, beta: float, voltage: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """選んだ (h*, β*) を固定し、評価用 seed で S1 を評価する。返り値 (評価用 seed, 4 fold) の MSE。"""
    return s1_scores(kind, n_nodes, params, EVALUATION_SEEDS, voltage, log10_c, [beta])[:, :, 0]


# ---------------------------------------------------------------- 探索フォルダの読み込み
def read_jsonl(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_selections(search_folder: str, args) -> list:
    """探索の stream ごとの selections.jsonl から、指定の系列・構造・反復・方法・予算のものを集める。"""
    out = []
    for name in sorted(os.listdir(os.path.join(search_folder, "streams"))):
        path = os.path.join(search_folder, "streams", name, "selections.jsonl")
        if not os.path.exists(path):
            continue
        out += [s for s in read_jsonl(path) if s["series"] in args.series and s["structure"] in args.structures and s["rep"] in args.reps
                and s["method"] in args.method and (args.budgets is None or s["budget"] in args.budgets)]
    return out


def sobol_candidates(search_folder: str, series: str, structure: str, rep: int, budget: int) -> list:
    """Sobol の最初の budget 点の params（外側 fold に依らず共通。fold 0 の記録から読む）。"""
    rows = read_jsonl(os.path.join(search_folder, "streams", f"{series}_{structure}_rep{rep}_sobol_fold0", "evaluations.jsonl"))
    if len(rows) < budget:
        raise ValueError(f"Sobol の記録が {len(rows)} 点しか無い（予算 {budget}）")
    return [r["params"] for r in rows[:budget]]


# ---------------------------------------------------------------- 実行
def run_nested(folder: str, search_folder: str, args, voltage, calcium, log10_c, bounds, betas: list) -> None:
    for selection in load_selections(search_folder, args):
        print(f"{selection['series']} {selection['method']} {selection['structure']} rep{selection['rep']} fold{selection['fold']} "
              f"予算 {selection['budget']} {time.strftime('%H:%M:%S')}", flush=True)
        for variant in variants(selection, voltage, log10_c, betas):
            v_rows, ca_rows = evaluate_fold(selection, variant, voltage, calcium, log10_c, EVALUATION_SEEDS,
                                            bounds if variant["with_ca"] else None)
            for row in v_rows:
                append_csv(os.path.join(folder, "outer_v.csv"), row)
            for row in ca_rows:
                append_csv(os.path.join(folder, "outer_ca.csv"), row)


def run_s1(folder: str, search_folder: str, args, voltage, log10_c, betas: list) -> None:
    budgets = args.budgets or [256]
    for series in args.series:
        for structure in args.structures:
            kind, n_nodes = STRUCTURES[structure]
            for rep in args.reps:
                for budget in budgets:
                    print(f"S1 {series} {structure} rep{rep} 予算 {budget} {time.strftime('%H:%M:%S')}", flush=True)
                    chosen = s1_select(kind, n_nodes, sobol_candidates(search_folder, series, structure, rep, budget), voltage, log10_c, betas)
                    key = dict(series=series, structure=structure, rep=rep, budget=budget, protocol="s1_non_nested",
                               note="Sobol の方法だけの補助比較（選択に使った得点を含む旧プロトコル）")
                    append_csv(os.path.join(folder, "s1_selection.csv"),
                               dict(**key, trial=chosen["index"] + 1, beta=chosen["beta"], f_selection=chosen["f"], params=json.dumps(chosen["params"])))
                    mse = s1_fresh(kind, n_nodes, chosen["params"], chosen["beta"], voltage, log10_c)
                    for s, seed in enumerate(EVALUATION_SEEDS):
                        for f in range(mse.shape[1]):
                            append_csv(os.path.join(folder, "s1_fresh.csv"), dict(**key, eval_seed=seed, fold=f, mse=float(mse[s, f])))


def write_report(folder: str, args) -> None:
    """条件・定義・出力ファイルの REPORT.md。数値の集計・解釈は、外側の評価を見る承認の後に別に行う（ここでは行数だけ）。"""
    files = [f for f in ("outer_v.csv", "outer_ca.csv", "s1_selection.csv", "s1_fresh.csv") if os.path.exists(os.path.join(folder, f))]
    counts = {f: len(pd.read_csv(os.path.join(folder, f))) for f in files}
    lines = [f"# 外側の評価（{args.protocol}）：128 ノード基準の探索の結果の評価", "",
             f"- 探索の結果フォルダ：{args.search_folder}。評価用 seed：{EVALUATION_SEEDS}（選択に使っていない）。系列 {args.series}、構造 {args.structures}、反復 {args.reps}、方法 {args.method}、予算 {args.budgets}",
             "- 条件：N2・Fig1D・train 4 濃度・密度 0.2・スペクトル半径 0.9・128 ノード基準・入れ子の濃度 LOCO。結論は「整合する」の段階にとどまる。",
             "- V の指標：MSE は全 600 フレーム。Pearson は 10〜30 s（wf.pearson、未定義は zero_variance）。振幅の比は V の peak（10〜14 s）の予測 ÷ 実測"
             "（wf.ratio、低応答・nonpositive_denominator は NaN と理由）。全 600 フレームの Pearson と SD の比は使わない。",
             "- Ca は副の評価で、構造の採用・序列・簡潔さの判断に使わない。" if args.protocol == "nested" else
             "- **非入れ子の S1 は、Sobol の方法だけの補助比較**。held を含む 4 fold で選ぶ旧プロトコルで、選択に使った得点を含む。"
             "入れ子との違いは選択・評価のプロトコルによる結果の違いで、その全部を選択による楽観に帰さない。",
             "- 出力（行数）：" + "、".join(f"{f} {n}" for f, n in counts.items()),
             "- 数値の集計・図・解釈は、この REPORT には含めない（外側の評価の閲覧の承認の後に、別に行う）。"]
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("search_folder")
    parser.add_argument("--protocol", choices=["nested", "s1"], required=True)
    parser.add_argument("--series", nargs="+", default=["current", "wide"])
    parser.add_argument("--structures", nargs="+", default=list(STRUCTURES))
    parser.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--method", nargs="+", default=["sobol", "tpe"])
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings)
    voltage, calcium, log10_c = data.load_traces(recordings)
    bounds = json.load(open(CONFIG))["calcium"]["bounds"]
    betas, sha = verified_plan_betas(json.load(open(os.path.join(args.search_folder, "plan.json"))))
    with output.run_folder(args.name, f"外側の評価（{args.protocol}、探索 {args.search_folder}）") as folder:
        json.dump(dict(search_folder=args.search_folder, protocol=args.protocol, evaluation_seeds=EVALUATION_SEEDS, betas=betas, beta_grid_sha256=sha,
                       argv=vars(args)), open(os.path.join(folder, "config.json"), "w"), indent=1, ensure_ascii=False)
        if args.protocol == "nested":
            run_nested(folder, args.search_folder, args, voltage, calcium, log10_c, bounds, betas)
        else:
            run_s1(folder, args.search_folder, args, voltage, log10_c, betas)
        write_report(folder, args)
    print(folder)


if __name__ == "__main__":
    main()
