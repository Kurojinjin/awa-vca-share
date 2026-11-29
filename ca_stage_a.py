"""段階 A の凍結の段（docs/ca_stage_a_scope.md 2・5・6 節、docs/ca_record_cv_plan_v4_appendix_d.md D6）。

全 20 fold について、外側学習 48 の Ca だけで各候補（直接 Ca・線形・ゲートつき・exp・線形の整流版）を学習し、外側評価の記録に対する予測を作って、
凍結の台帳（予測ファイルごとの sha256、その一覧の sha256、採点スクリプトの sha256）に残す。外側評価の Ca は読まない（採点の段 ca_stage_a_score.py が、台帳の照合の後で読む）。
腕（Ca に渡す V）：モデル V の A（主）・B・C・D1・D2（C は付録 E）、観測 V（濃度別平均・各記録）、V̂_A への摂動 4 通り。
行（同じ腕・候補の変種）：主（τ_K = 0.4 s）、τ_K = 0.2 s・0.8 s、広げた境界、係数の固定（段階 0.5 の fixing.csv）、σ の下限解と内部解の入れ替え。
計画からの逸脱：内側 V̂ の学び直しと、その感度は実装しない（利用者の決定。理由は DEVIATION、run_info.json と REPORT.md に記録）。
使い方：
    python ca_stage_a.py configs/ca_stage_a.json timing 1-1 300
    python ca_stage_a.py configs/ca_stage_a.json freeze
    python ca_stage_a.py configs/ca_stage_a.json resume results/YYYY-MM-DD/ca_stage_a/HHMMSS
状態の sha256 は 1 スレッドで作った値と照合するので、numpy を読む前にスレッド数を 1 にする（付録 B3。並列は 4 プロセスで行い、threadpool_limits(1) も使う）。
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time

import numpy as np
import pandas as pd

import ca_prior_sensitivity as run05
from awa_vca import ca_data as cd
from awa_vca import ca_stage_a as sa
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

RUN_NAME = "ca_stage_a"
PURPOSE_FREEZE = "Ca 計画の段階 A：凍結の段（20 fold、外側学習 48 の Ca だけで学習し、外側評価の予測を凍結の台帳に残す。外側評価の Ca は読まない）"
PURPOSE_TIMING = "Ca 計画の段階 A：時間測定（1 fold、全体の見込みと条件 3 の判定）"
SCORE_CODE_FILES = ["ca_stage_a_score.py", "awa_vca/ca_stage_a_scoring.py", "awa_vca/ca_stage_a_inputs.py", "awa_vca/ca_data.py", "awa_vca/ca_prior_sensitivity.py",
                    "awa_vca/record_cv_data.py", "awa_vca/record_cv_scoring.py", "awa_vca/record_cv_objective.py", "awa_vca/record_cv_tasks.py", "awa_vca/data.py",
                    "awa_vca/check_folder.py", "awa_vca/train.py", "awa_vca/model.py", "awa_vca/calcium.py", "awa_vca/passive_voltage.py", "awa_vca/voltage_amplification.py",
                    "awa_vca/voltage_fit.py", "awa_vca/voltage_stability.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/delay_models.py", "awa_vca/linear_drive.py",
                    "awa_vca/exp_drive.py", "awa_vca/__init__.py", "v_metrics.py"]
CODE_FILES = ["ca_stage_a.py", "ca_prior_sensitivity.py", "awa_vca/ca_stage_a.py", "awa_vca/direct_ca.py", "awa_vca/direct_ca_inner.py"]
TABLES = ["fits", "swaps", "prediction_summary", "denominators", "voltage_negative", "arm_differences", "perturbation_size", "voltage_error"]
SENTENCE_OLD_RULE = "第 3.4 版の規則のままなら、段階 A は開かない（計画書 15 節）。"
DEVIATION = dict(
    item="内側 V̂ の学び直しと、その感度（外側の凍結 V̂ を内側で使う版）は実装しない（計画 第 3.5 版 3 節からの逸脱。利用者の決定、docs/ca_stage_a_scope.md 6 節の 1）",
    reason="内側で選ぶのは直接 Ca の β だけで、これは V̂ に依らない",
    limit="上流の点 h と D の動態が、外側学習 48 の V で選ばれていること（内側の検証記録の V の情報が残る。Ca は入らない）",
    cost="計算量の見積もりから、内側 V̂ の分（D1・D2 の読み出しの学び直しなど）を外す")
EXCLUSION_DEVIATION = dict(
    item="exp × 広げた境界（wide_bounds）の行は、全腕・全 fold で当てない（設定の exclusions。利用者の決定 2026-11-30、付録 E の (a)）",
    reason="凍結の段 035128 が、fold 2-1 × 広げた境界 × 振幅 × 1.2 × exp の当てはめで、trf のヤコビ行列の非有限値で止まった（流入の指数の最大 577 は log(float max) 709.78 より小さかった）。"
           "trf の中の積（J の列のノルム、Jᵀf、JᵀJ、½‖f‖²）で、指数の 2 倍を超える経路が無いことを確かめきれないので、境界の中での指数の最大の限界を 300 とし（付録 E）、"
           "これを超えうる広げた境界の exp（全腕で 403〜1237）を当てない。主の境界での最大は約 125",
    limit="exp は感度の候補、広げた境界は感度の行なので、主の分類・判定には影響しない。広げた境界の exp の ΔJ は表に出ない")
OBS_RECORDS_DEVIATION = dict(
    item="観測 V（各記録）の腕の外側評価の予測は、外側評価の各記録の V′ で予測し、濃度ごとに記録で平均する（第 3.5 版 4 節の表の評価「同上」＝濃度別平均の V′ からの逸脱。利用者の決定 2026-11-30）",
    reason="学習と同じ作り方（予測の平均）にするため。候補は非線形なので、平均の V′ の予測と、予測の平均は一致しない",
    limit="診断の感度の腕で、判定には使わない")
ARM_C_DEVIATION = dict(
    item="モデル V の腕に C を感度として足した（第 3.5 版の A・B・D1・D2 からの変更。利用者の決定 2026-11-30、付録 E）。直接 Ca の上流は C 自身の上流の状態 x。E は入れていない（理由は計画書に記載なし）",
    reason="C は、2026-11-27 に利用者が挙げた「図の主モデルに最も近い V（明示の電位を持つ C・D1・D2）」の一つ。外側評価の Ca を読む前の変更",
    limit="検出力は腕 A でだけ確かめた。8.2 節の一致は 5 腕で判定するので、4 腕のときより定義上当たりにくい。境界は変わらない（C の V̂ の窓 W の範囲 −0.807〜2.201 は [−2, 6] の内側）")
DEVIATIONS = [DEVIATION, ARM_C_DEVIATION, EXCLUSION_DEVIATION, OBS_RECORDS_DEVIATION]


# ================================================================ 設定・実行の記録
def deviation_lines(deviations: list) -> list:
    """計画からの逸脱を REPORT.md の行にする（項目・理由・限界）。"""
    return [line for d in deviations for line in (f"- {d['item']}", f"  - 理由：{d['reason']}。", f"  - 限界：{d['limit']}。")]


def check_config(config: dict) -> None:
    """設定の読み込みの境界：主の行があり、σ の入れ替えの元の行が、対象の候補を持つこと。"""
    rows, swap = config["rows"], config["sigma_swap"]
    if "main" not in rows or swap["source_row"] not in rows:
        raise ValueError("設定に主の行（main）か σ の入れ替えの元の行が無い")
    if not set(swap["candidates"]) <= set(rows[swap["source_row"]]["candidates"]):
        raise ValueError("σ の入れ替えの候補が、元の行の候補に無い")
    if config["timing"]["records_arm"] not in config["arms"] or config["timing"]["standard_arm"] not in config["arms"]:
        raise ValueError("時間測定の腕が、設定の腕に無い")


def load_config(path: str) -> dict:
    with open(path) as f:
        config = json.load(f)
    check_config(config)
    return config


def run_info(config: dict, config_path: str) -> dict:
    """結果フォルダに残す実行の条件：計画書の sha256（付録 D を含む）、境界・摂動・固定の表の sha256、設定とコード（採点の段のコードを含む）の sha256、git の HEAD、
    開始点の seed・max_nfev、行・腕、計画からの逸脱。計画書が固定の値と違えば止まる。"""
    plans = inp.plan_record(config)
    files = [config_path] + CODE_FILES + SCORE_CODE_FILES
    return dict(plans=plans, sha256={path: data.file_sha256(path) for path in files}, git=run05.git_state(files + [p["path"] for p in plans.values()]),
                inputs_sha256=dict(bounds_manifest=config["bounds"]["manifest_sha256"], perturbation=config["perturbation"]["sha256"], fixing=config["fixing"]["sha256"],
                                   record_cv_manifest=config["record_cv"]["manifest_sha256"]),
                starts=config["starts"], max_nfev=config["fit"]["max_nfev"], rows=list(config["rows"]), arms=config["arms"], deviations=DEVIATIONS)


# ================================================================ fold の処理
def run_fold(task: tuple) -> dict:
    """1 fold を最後まで処理する（作業プロセスの入口）。task = (config, split_set, outer_fold, score_folder)。"""
    config, split_set, outer_fold, score_folder = task
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    fold = inp.read_fold_inputs(config, pairs, splits, score_folder, split_set, outer_fold)
    ctx = sa.fold_context(fold, config, inp.load_perturbations(config), inp.load_fixing(config))
    return dict(sa.collect(sa.fold_steps(ctx)), info=sa.fold_info(fold))


# ================================================================ 始める前の検査
def precheck_frozen(config: dict, tasks: list) -> pd.DataFrame:
    """全 20 fold：凍結 V̂（A・B・C・D1・D2）を freeze_manifest と照合し、直接 Ca の上流の状態の sha256 を記録と照合する。境界 20 組の sha256 も確かめる。違えば止める。"""
    concentrations, rows = config["log10_concentrations"], []
    for _, s, f, folder in tasks:
        inp.load_bounds(config, s, f)
        frozen = {arm: cd.frozen_voltage(folder, s, f, arm, concentrations) for arm in config["frozen"]["model_arms"]}
        for arm, v in frozen.items():
            states = inp.upstream_states(v["refit_folder"], arm, concentrations)
            rows.append(dict(split_set=s, outer_fold=f, arm=arm, refit_folder=v["refit_folder"], predictions_sha256=v["sha256"], state_sha256=states["state_sha256"],
                             h=states["phi"]["h"]))
    return pd.DataFrame(rows)


LOG_FLOAT_MAX = float(np.log(np.finfo(float).max))     # ≈ 709.78：exp の指数がこれを超えると倍精度で溢れる（参考に記録する）


def exp_exponent_max(v: np.ndarray, log_a: list, s_e: list) -> float:
    """境界 log A ∈ [log_a]、s_e ∈ [s_e] の中での、指数 log A + V/s_e の最大値。V の最大が正なら s_e の下限、負なら上限で最大になる。"""
    v_max = float(np.max(v))
    return float(log_a[1] + v_max / (s_e[0] if v_max > 0 else s_e[1]))


def exp_overflow_rows(config: dict, tasks: list) -> pd.DataFrame:
    """全 20 fold × exp を当てる行 × 腕 × 入力（学習・評価）について、exp の指数の境界の中での最大値を規則で点検する（利用者の指示 2026-11-30）。
    列：fold、行、腕、入力、境界の種類、V の最大、指数の最大、溢れうる（> 設定の exp_overflow.limit、付録 E）、設定の exclusions に載っているか。"""
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    perturbations, concentrations = inp.load_perturbations(config), config["log10_concentrations"]
    excluded = {(e["row"], e["arm"], e["candidate"]) for e in config["exclusions"]}
    rows = []
    for _, split_set, outer_fold, folder in tasks:
        fold = inp.read_fold_inputs(config, pairs, splits, folder, split_set, outer_fold)
        arms = sa.arm_inputs(fold, perturbations, config["arms"], concentrations)
        for row, spec in config["rows"].items():
            if "exp" not in spec["candidates"]:
                continue
            bounds = {name: fold["bounds"]["exp"][name][spec["bounds"]] for name in ("log_a", "s_e")}
            for arm, inputs in arms.items():
                for name in ("train", "evaluation"):
                    exponent = exp_exponent_max(inputs[name], bounds["log_a"], bounds["s_e"])
                    rows.append(dict(split_set=split_set, outer_fold=outer_fold, row=row, arm=arm, input=name, bounds=spec["bounds"], v_max=float(np.max(inputs[name])),
                                     exponent_max=exponent, overflow=exponent > config["exp_overflow"]["limit"], excluded=(row, arm, "exp") in excluded))
    return pd.DataFrame(rows)


def exp_overflow_summary(table: pd.DataFrame, limit: float) -> dict:
    """run_info に残す点検の要約。溢れる組が exclusions に無ければ止める。"""
    hits = table[table.overflow]
    not_excluded = hits[~hits.excluded]
    if len(not_excluded):
        raise ValueError("exp の指数が溢れる組が、設定の exclusions に無い（重い計算は始めていない）:\n" + not_excluded.to_string(index=False))
    combos = (hits.assign(fold=hits.split_set.astype(str) + "-" + hits.outer_fold.astype(str))
              .groupby(["row", "arm"]).agg(n_folds=("fold", "nunique"), n_rows=("fold", "size"), inputs=("input", lambda x: ",".join(sorted(set(x)))),
                                           exponent_max=("exponent_max", "max")).reset_index())
    return dict(rule=f"指数 log A + V/s_e の境界の中での最大値 > {limit:g}（付録 E。log(float max) = {LOG_FLOAT_MAX:.2f}、その半分 {LOG_FLOAT_MAX / 2:.2f} より余裕を持たせた値。exp を当てる全 fold × 行 × 腕 × 学習・評価の入力）", limit=limit,
                n_checked=int(len(table)), n_combinations=int(table.groupby(["row", "arm"]).ngroups), n_overflow=int(len(hits)),
                overflow=combos.to_dict("records"), exponent_max_not_excluded=float(table[~table.excluded].exponent_max.max()))


def start_checks(config: dict, config_path: str, tasks: list, out: str) -> None:
    """重い計算の前の検査：計画書・摂動・固定の表の sha256（run_info.json）→ 全 20 fold の基線の事前検査 → 凍結 V̂・状態・境界の照合 → exp の指数の溢れの点検。違えば止める。"""
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info(config, config_path), f, indent=1, ensure_ascii=False)
    inp.load_perturbations(config)
    inp.load_fixing(config)
    precheck = run05.precheck_baselines(config)
    precheck.to_csv(os.path.join(out, "baseline_precheck.csv"), index=False)
    failed = precheck[~precheck.within_tolerance]
    if len(failed):
        raise ValueError("正規化の事前検査に失敗した fold がある（重い計算は始めていない）:\n" + failed.to_string(index=False))
    precheck_frozen(config, tasks).to_csv(os.path.join(out, "frozen_precheck.csv"), index=False)
    overflow = exp_overflow_rows(config, tasks)
    overflow.to_csv(os.path.join(out, "exp_overflow_check.csv"), index=False)
    record_in_run_info(out, "exp_overflow_check", exp_overflow_summary(overflow, config["exp_overflow"]["limit"]))
    print("事前検査（正規化・凍結 V̂・状態の sha256・境界の sha256・exp の指数の溢れ）：20 fold すべて通過", flush=True)


def record_in_run_info(out: str, key: str, value: dict) -> None:
    """run_info.json に項目を足す（始める前の検査の結果）。"""
    path = os.path.join(out, "run_info.json")
    with open(path) as f:
        info = json.load(f)
    with open(path, "w") as f:
        json.dump(dict(info, **{key: value}), f, indent=1, ensure_ascii=False)


# ================================================================ 凍結の台帳
def write_ledger(config: dict, config_path: str, out: str, recorded: dict, infos: list) -> str:
    """凍結の台帳 freeze_manifest.json（frozen/ の全ファイルの sha256、予測ファイルの一覧の sha256、採点の段のコードの sha256、設定・計画書の sha256、git）と、
    その sha256 を書いた freeze_sha256.txt を作る。実行の始めに記録したコードの sha256 が今と違えば止める。返り値：manifest の sha256。"""
    scoring = {path: data.file_sha256(path) for path in SCORE_CODE_FILES}
    freezing = {path: data.file_sha256(path) for path in CODE_FILES}
    if any(recorded["sha256"][path] != sha for path, sha in {**scoring, **freezing}.items()):
        raise ValueError("実行の始めに記録した凍結の段か採点の段のコードの sha256 が、今と違う")
    files = inp.frozen_listing(out)
    predictions = {name: sha for name, sha in files.items() if name.startswith(os.path.join("frozen", "predictions"))}
    manifest = dict(created_jst=time.strftime("%Y-%m-%d %H:%M:%S"), files=files, predictions_listing_sha256=inp.listing_sha256(predictions), n_prediction_files=len(predictions),
                    scoring_code=scoring, freeze_code=freezing, config_path=config_path, config_sha256=data.file_sha256(config_path), plans=recorded["plans"], git=recorded["git"],
                    eval_calcium=dict(read=False, columns_read_total=sum(i["separation"]["eval_columns_read"] for i in infos), folds=len(infos)),
                    deviations=recorded["deviations"])
    path = os.path.join(out, "freeze_manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    sha = data.file_sha256(path)
    with open(os.path.join(out, "freeze_sha256.txt"), "w") as f:
        f.write(sha + "\n")
    return sha


# ================================================================ 集計・報告
def to_frames(results: list) -> dict:
    """fold ごとの表を連結する（fold の順）。"""
    return {name: pd.DataFrame([row for result in results for row in result["tables"].get(name, [])]) for name in TABLES}


def freeze_summary(frames: dict) -> dict:
    """凍結の段の要約（外側評価の Ca を使わない量だけ）：未達の数、β が格子の端の fold の数（腕ごと）、下限が効いた濃度の数、観測 V の腕の刺激前の予測の大きさ。"""
    fits, summary, denominators = frames["fits"], frames["prediction_summary"], frames["denominators"]
    nonlinear = fits[fits.candidate != "direct"]
    unmet = nonlinear.groupby(["row", "candidate"]).agg(fits=("met", "size"), unmet=("representative", lambda x: int((x == sa.UNMET).sum()))).reset_index()
    grid_end = fits[fits.candidate == "direct"].groupby(["row", "arm"]).agg(folds=("at_grid_end", "size"), at_grid_end=("at_grid_end", "sum")).reset_index()
    outer = denominators[denominators.scope == "outer"]
    floor = outer.groupby("concentration").agg(folds=("floor_active", "size"), floor_active=("floor_active", "sum"), d_median=("d", "median"), a_floor_median=("a_floor", "median")).reset_index()
    observed = summary[(summary.row == "main") & summary.arm.isin(["obs_mean", "obs_records"])]
    pre = observed.groupby(["arm", "candidate"]).max_abs_pre_stimulus.agg(["median", "max"]).reset_index()
    return dict(unmet=unmet, grid_end=grid_end, floor=floor, pre_stimulus=pre)


def freeze_report(config: dict, config_path: str, out: str, manifest_sha: str, summary: dict, infos: list) -> str:
    """REPORT.md の本文：状態、計画からの逸脱、外側評価の Ca を読んでいない記録、凍結の台帳、事前の記述の要約、採点の段のコマンド。"""
    separation = sum(i["separation"]["eval_columns_read"] for i in infos)
    table = run05.markdown_table
    lines = ["# 段階 A：凍結の段", "",
             f"- {SENTENCE_OLD_RULE}",
             f"- 範囲：docs/ca_stage_a_scope.md。設定：{config_path}。腕 {len(config['arms'])}（{', '.join(config['arms'])}）、行 {len(config['rows'])}（{', '.join(config['rows'])}）と σ の入れ替え。"
             f"開始点 {config['starts']['n_starts']}（seed {config['starts']['seed']}）、max_nfev {config['fit']['max_nfev']}。",
             f"- 外側評価の Ca は読んでいない：20 fold で、読んだ記録 = 外側学習 48、外側評価の Ca の列を読んだ数 = {separation}。外側評価の V′（Ca ではない）は読んだ。", "",
             "## 計画からの逸脱", *deviation_lines(DEVIATIONS), f"- {DEVIATION['cost']}。", "",
             "## 凍結の台帳", f"- 台帳：{os.path.join(out, 'freeze_manifest.json')}（sha256 `{manifest_sha}`、freeze_sha256.txt に同じ値）。",
             "- 予測ファイルは frozen/predictions/<セット>-<fold>.npz（名前 = 行:腕:候補、各 (5, 600)）。台帳に、ファイルごとの sha256、その一覧の sha256、採点の段のコードの sha256を記録した。",
             "- 直接 Ca は V̂ を通らないので、観測 V・摂動の腕は腕 A の直接 Ca の予測を共有する（名前は 行:A:direct。採点の段が腕から上流の腕を引く）。", "",
             "## 事前の記述（Ca の外側得点を見る前に出すもの。詳細は frozen/*.csv）",
             "- 当てはめの数と、代表解が「未達のみ」だった数", table(summary["unmet"]), "",
             "- 直接 Ca の β が格子の端（10⁻¹² か 10⁵）の fold の数（腕は上流の腕。観測 V・摂動の腕は A と共有。格子は広げない）", table(summary["grid_end"]), "",
             "- 外側 48 の d_c^T の下限（a_floor^T）が効いた fold の数（濃度ごと）", table(summary["floor"]), "",
             "- 観測 V の腕の刺激前（0〜199）の予測の最大絶対値（主の行。fold をまとめた中央値と最大）", table(summary["pre_stimulus"]), "",
             "## 次の段", f"- 凍結を確認し、利用者が承認してから、採点の段を実行する：`python ca_stage_a_score.py {config_path} {out} {manifest_sha}`", ""]
    return "\n".join(lines)


def finish(config: dict, config_path: str, out: str) -> None:
    """20 fold の結果 → frozen/（予測 npz・事前の記述の表）→ 凍結の台帳 → run_info.json に外側評価の Ca を読んでいないことを追記 → REPORT.md。"""
    results = run05.load_results(os.path.join(out, "work"))
    os.makedirs(os.path.join(out, "frozen", "predictions"))
    for result in results:
        info = result["info"]
        np.savez(os.path.join(out, "frozen", "predictions", f"{info['split_set']}-{info['outer_fold']}.npz"), **result["predictions"])
    frames = to_frames(results)
    for name, frame in frames.items():
        frame.to_csv(os.path.join(out, "frozen", f"{name}.csv"), index=False)
    infos = [r["info"] for r in results]
    with open(os.path.join(out, "run_info.json")) as f:
        recorded = json.load(f)
    manifest_sha = write_ledger(config, config_path, out, recorded, infos)
    recorded["eval_calcium_read"] = dict(read=False, columns_read_total=sum(i["separation"]["eval_columns_read"] for i in infos), folds=len(infos))
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(recorded, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(infos, f, indent=1, ensure_ascii=False, default=str)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(freeze_report(config, config_path, out, manifest_sha, freeze_summary(frames), infos))
    print(out)
    print(f"凍結の台帳の sha256: {manifest_sha}")


# ================================================================ 実行
def run_freeze(config: dict, config_path: str) -> None:
    """新しい結果フォルダで：事前検査 → fold ごとの処理（work/ に原子的に保存、最初の 4 fold の見込みが上限を超えたら止める）→ finish。"""
    tasks = run05.tasks_for(config)
    with run_folder(RUN_NAME, PURPOSE_FREEZE) as out:
        print(out, flush=True)
        start_checks(config, config_path, tasks, out)
        os.makedirs(os.path.join(out, "work"))
        run05.run_folds(tasks, os.path.join(out, "work"), run_fold, config["processes"], config["time_guard"])
        finish(config, config_path, out)


def run_resume(config: dict, config_path: str, out: str) -> None:
    """止まった freeze の結果フォルダ out で、未完の fold だけを処理して finish する。計画書・設定・コード（採点の段を含む）の sha256 が記録と違えば止める。"""
    with open(os.path.join(out, "run_info.json")) as f:
        recorded = json.load(f)
    current = run_info(config, config_path)
    if recorded["plans"] != current["plans"] or recorded["sha256"] != current["sha256"]:
        raise ValueError("計画書・設定・コードの sha256 が、最初の実行の記録と違う。再開しない")
    if not pd.read_csv(os.path.join(out, "baseline_precheck.csv")).within_tolerance.all():
        raise ValueError("最初の実行で正規化の事前検査に失敗している。再開しない")
    with open(os.path.join(out, "resume.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 再開（終わっていた fold {len(run05.done_folds(os.path.join(out, 'work')))}/20）\n")
    run05.run_folds(run05.tasks_for(config), os.path.join(out, "work"), run_fold, config["processes"], config["time_guard"])
    finish(config, config_path, out)


# ================================================================ 時間測定
FORMULA = ("T_fold = t_読み込み + t_文脈 + t_記述 + Σ_(行, 腕, 候補) t(境界, 腕の種類, 候補)（直接 Ca は t_直接。固定の行は、固定で当てはめ直す fold の割合を掛ける。σ の入れ替えは当てはめなし）；"
           "壁時計 = 20 · T_fold / processes。腕の種類 = 標準（モデル V・観測 V（濃度別平均）・摂動）か、観測 V（各記録）。内側 V̂ の学び直しは含めない。")


def refit_fractions(fixing: dict) -> dict:
    """固定の行で当てはめ直す fold の割合 {候補: 割合}（20 fold 中、固定する係数がある fold）。"""
    return {c: float(np.mean([bool(names) for (_, _, candidate), names in fixing.items() if candidate == c])) for c in ("linear", "gated", "exp")}


def fold_seconds(seconds: dict, config: dict, fractions: dict) -> float:
    """1 fold の CPU 秒の見積もり（FORMULA）。seconds：load・context・description・direct・'<境界>:<腕の種類>:<候補>' の測った秒。"""
    records_arm = config["timing"]["records_arm"]
    total = seconds["load"] + seconds["context"] + seconds["description"]
    for row, arm, candidate in sa.units(config):
        spec = config["rows"][row]
        if candidate == "direct":
            total += seconds["direct"]
            continue
        kind = "records" if arm == records_arm else "standard"
        factor = 1.0 if spec["free_coefficients"] == "all" else fractions[candidate]
        total += factor * seconds[f"{spec['bounds']}:{kind}:{candidate}"]
    return total


def projection(seconds: dict, config: dict, fractions: dict) -> dict:
    """全体の見込み：CPU 時間、4 並列の壁時計、条件 3（壁時計が condition3_hours を超えたら開かない）の判定。"""
    fold = fold_seconds(seconds, config, fractions)
    wall = len(inp.FOLDS) * fold / config["processes"] / 3600
    return dict(seconds_per_fold=fold, cpu_hours=len(inp.FOLDS) * fold / 3600, wall_hours=wall, processes=config["processes"], formula=FORMULA,
                condition3_hours=config["timing"]["condition3_hours"], condition3_hit=wall > config["timing"]["condition3_hours"])


def timing_row(config: dict, bounds: str) -> str:
    """境界の種類（main・sensitivity）を代表する行（全係数を自由にする行のうち最初のもの）。"""
    return next(row for row, spec in config["rows"].items() if spec["bounds"] == bounds and spec["free_coefficients"] == "all")


def timing_steps(box: dict, config: dict, fold: dict, perturbations: list, fixing: dict) -> list:
    """時間を測る単位 [(名前, 関数)]：文脈・記述・直接 Ca 1 回・当てはめ（境界 2 種 × 腕の種類 2 × 非線形の 4 候補。設定の exclusions の組は測らない）。順に実行する。"""
    arms = (("standard", config["timing"]["standard_arm"]), ("records", config["timing"]["records_arm"]))
    steps = [("context", lambda: box.update(ctx=sa.fold_context(fold, config, perturbations, fixing))),
             ("description", lambda: (sa.reference_step(box["ctx"]), sa.description_step(box["ctx"]))),
             ("direct", lambda: sa.direct_step(box["ctx"], "main", "A"))]
    excluded = {(e["row"], e["arm"], e["candidate"]) for e in config["exclusions"]}
    for bounds in ("main", "sensitivity"):
        row = timing_row(config, bounds)
        for kind, arm in arms:
            for candidate in [c for c in sa.BASE_MODEL if (row, arm, c) not in excluded]:
                steps.append((f"{bounds}:{kind}:{candidate}", lambda r=row, a=arm, c=candidate: sa.nonlinear_step(box["ctx"], r, a, c, {})))
    return steps


def run_timing(config: dict, config_path: str, fold_key: str, limit_seconds: float) -> None:
    """1 fold で単位ごとの時間を測る。経過時間が上限を超えたら、次の単位に進まずに、測れた分を保存して止まる（見込みは全単位が測れたときだけ）。"""
    inp.plan_record(config)
    run05.check_record_cv(config)
    split_set, outer_fold = (int(x) for x in fold_key.split("-"))
    folders = cd.score_folders(config["frozen"]["fold_1_1_score_folder"], config["frozen"]["score_index"], inp.FOLDS)
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    perturbations, fixing = inp.load_perturbations(config), inp.load_fixing(config)
    started = time.monotonic()
    fold = inp.read_fold_inputs(config, pairs, splits, folders[(split_set, outer_fold)], split_set, outer_fold)
    units, box, limit_reached = [dict(unit="load", seconds=time.monotonic() - started)], {}, False
    with run_folder(RUN_NAME, PURPOSE_TIMING) as out:
        try:
            for name, function in timing_steps(box, config, fold, perturbations, fixing):
                if time.monotonic() - started > limit_seconds:
                    limit_reached = True
                    break
                unit_started = time.perf_counter()
                function()
                units.append(dict(unit=name, seconds=time.perf_counter() - unit_started))
        finally:
            pd.DataFrame(units).to_csv(os.path.join(out, "units.csv"), index=False)          # 単位の途中で例外が出ても、測れた分は残す（例外は止めずに上げる）
        elapsed = time.monotonic() - started
        table = pd.DataFrame(units)
        result = None if limit_reached else projection(table.set_index("unit").seconds.to_dict(), config, refit_fractions(fixing))
        with open(os.path.join(out, "timing.json"), "w") as f:
            json.dump(dict(fold=fold_key, limit_seconds=limit_seconds, elapsed_seconds=elapsed, limit_reached=limit_reached, projection=result), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(run_info(config, config_path), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(timing_report(config, fold_key, limit_seconds, elapsed, table, result))
        print(out)
        print(table.to_string(index=False))
        print(f"経過 {elapsed:.0f} s（上限 {limit_seconds:.0f} s、{'上限に達して止めた（見込みは出せない）' if limit_reached else '全単位を測れた'}）")
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=1))


def timing_report(config: dict, fold_key: str, limit_seconds: float, elapsed: float, table: pd.DataFrame, result) -> str:
    """時間測定の REPORT.md：測った単位、全体の見込み、条件 3 の判定。内側 V̂ の分は含めない。"""
    lines = ["# 段階 A：時間測定", "", f"- fold {fold_key}、上限 {limit_seconds:.0f} s、経過 {elapsed:.0f} s。内側 V̂ の学び直しの分は含めない（実装しない。{DEVIATION['reason']}）。",
             "- 測った単位（秒）", run05.markdown_table(table), ""]
    if result is None:
        return "\n".join(lines + ["- 上限に達して止めたので、見込みは出せない（条件 3 は判定できない）。", ""])
    verdict = "当たる（開かない）" if result["condition3_hit"] else "当たらない"
    return "\n".join(lines + [f"- 見込み式：{FORMULA}", f"- 1 fold {result['seconds_per_fold']:.0f} s、全体の CPU {result['cpu_hours']:.2f} 時間、{result['processes']} 並列の壁時計 {result['wall_hours']:.2f} 時間。",
                              f"- 条件 3（{result['condition3_hours']} 時間超なら開かない）：{verdict}。", ""])


def main(argv: list) -> int:
    if len(argv) < 3:
        raise ValueError("使い方: python ca_stage_a.py <設定> freeze | resume <結果フォルダ> | timing <セット>-<fold> [秒の上限]")
    config = load_config(argv[1])
    if argv[2] == "freeze":
        run_freeze(config, argv[1])
    elif argv[2] == "resume":
        run_resume(config, argv[1], argv[3])
    elif argv[2] == "timing":
        run_timing(config, argv[1], argv[3], float(argv[4]) if len(argv) > 4 else float(config["timing"]["limit_seconds"]))
    else:
        raise ValueError(f"モードは freeze・resume・timing: {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
