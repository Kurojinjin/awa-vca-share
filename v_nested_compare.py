"""並列構造とリザバーを使わない時系列モデルを加えた V の比較：train 4 濃度の入れ子の LOCO（docs/v_structure_extension_plan.md 第 3 版）。

使い方（リポジトリの根から、複製環境 /data/opt/conda_envs/awa_vca_tpe/bin/python で）:
    python v_nested_compare.py --timing                                      # 短い時間の測定（実データの外側の評価はしない）
    python v_nested_compare.py --prepare --name v_nested_compare --scale main --manifest <凍結の manifest> --manifest-sha256 <sha256>
                                                                             # manifest を照合してから、結果フォルダと plan.json だけ作る
    python v_nested_compare.py --resume <結果フォルダ> --series wide --structures P128 --reps 1 --method sobol            # Sobol ジョブ（外側 4 fold を共有）
    python v_nested_compare.py --resume <結果フォルダ> --series wide --structures P128 --reps 1 --method tpe --folds 0     # TPE ジョブ
    python v_nested_compare.py --check-search <結果フォルダ>                  # 探索の完全性の確認（外側の得点は計算しない）
    python v_nested_compare.py --outer <結果フォルダ>                         # 外側の評価・DL と NL・表。探索の完全性の確認を通らなければ始めない
    並列の探索は run_v_nested_compare.sh（探索と完全性の確認まで。外側の評価は含めない）。
順序（計画 3 節・利用者の決定）：全ての探索と、各予算の時点での内側の情報による選択を確定してから、実データの外側の評価へ進む。

入れ子の LOCO：外側 fold k は TRAIN_C[k] を外す。残る 3 濃度（選択用）で内側の LOCO（2 濃度で学習、1 濃度で検証、3 fold）をし、
  J_inner(h, β) = 3 fold × 選択用 seed 10 個の N0 の平均（集約 A）。β*(h) は J_inner(h, β) 最小（同値は大きい β）、h は J_inner(h) 最小。
  外側の濃度の記録は、内側の得点の関数に渡す前に除く。外側の評価は、選んだ h・β* で選択用 3 濃度の全記録から読み出しを解き直し、
  外側の濃度を、外側の評価用 seed 10 個（20261134〜43）で予測する。
継承（直近の V 探索 155550_v_search と同じ）：基準補正、窓 200〜599、N0・M0、凍結した a_floor、記録和のリッジ・SVD（切り捨てなし）、β の 35 点の格子、
  密度 0.2・スペクトル半径 0.9、選択用 seed 10 個、反復 3 回、Sobol（共有の初期 128 点）と TPE、登録・seed・同値の規則、記録の形式（structure_search_128 の関数）。
追加：P128（awa_vca/parallel_reservoir.py）、DL・NL（awa_vca/delay_models.py。β だけを選ぶ。探索・seed・反復は無い）。
規模：main は current・wide、予算 1,024（snapshot 128・256・512・1,024）。reduced は wide だけ、予算 512（snapshot 128・256・512）。
  どちらを採るかは、--timing の見積り（36 時間以内なら main）だけで決める（計画 7 節）。
10⁻⁷ は読み込まない（v_search.load_train が test の行を除く）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import contextlib
import heapq
import json
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import optuna
import pandas as pd

import structure_search_128 as ss
import v_metrics as vm
import v_search as vs
from awa_vca import data, delay_models, output, parallel_reservoir, train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import RANGES as SPACE_RANGES
from awa_vca.nested_selection import (DENSITY, SPECTRAL_RADIUS, STRUCTURES, load_beta_grid, params_to_unit, readout_states, search_space,
                                      sobol_unit, unit_to_params, verified_plan_betas)
from run import check_source_hashes

PLAN = "docs/v_structure_extension_plan.md"
MODELS = ["S128", "S256", "T128-tied", "T128", "T128-both", "P128"]         # リザバーの 6 構造。Q2 の同値のときの順（計画 4.1 節）
DELAY_MODELS = ["DL", "NL"]
SERIES = {"current": dict(scramble_offset=0, code=0), "wide": dict(scramble_offset=100, code=1)}
TRAIN_C = [-9.0, -8.0, -6.0, -5.0]
FOLDS = [0, 1, 2, 3]                                                          # 外側 fold k は TRAIN_C[k] を外す
INTERPOLATION_FOLDS, EXTRAPOLATION_FOLDS, WITHOUT_MINUS9 = [1, 2], [0, 3], [1, 2, 3]
OUTER_SEEDS = list(range(20261134, 20261144))
SEED_HALVES = {"half_a": OUTER_SEEDS[:5], "half_b": OUTER_SEEDS[5:]}
N_INIT = 128
SCALES = {"main": dict(series=["current", "wide"], budgets=[128, 256, 512, 1024]),
          "reduced": dict(series=["wide"], budgets=[128, 256, 512])}
REPS = [1, 2, 3]
METHODS = ["sobol", "tpe"]
MAX_TRIAL = 9999
ARMS = {"main": 1.0, "sensitivity": 1.5}                                      # β* と β* × 3/2（計画 10 節の注 2）
FLOOR_FACTORS = {"n0": 1.0, "n0_floor_half": 0.5, "n0_floor_double": 2.0}     # a_floor の感度は、固定した予測の再採点だけ
EDGE = 0.05
BETA_GRID = "configs/beta_grid_search_35.json"
TIME_LIMIT_HOURS = 36.0
WORKERS = 10
CODE_FILES = ["v_nested_compare.py", "run_v_nested_compare.sh", "awa_vca/parallel_reservoir.py", "awa_vca/delay_models.py", "v_search.py",
              "v_metrics.py", "structure_search_128.py", "structure_search_128_collect.py", "awa_vca/nested_selection.py", "run.py", "awa_vca/train.py", "awa_vca/reservoir.py",
              "awa_vca/single_reservoir.py", "awa_vca/data.py", "awa_vca/output.py", PLAN, vs.PRIMARY_METRIC, BETA_GRID, "data/recordings.csv"]


# ---------------------------------------------------------------- モデル・探索範囲・seed
def model_space(structure: str, series: str) -> dict:
    """変数 → (下限, 上限)（対数で一様）。P128 の漏れ率・入力スケールは、既存の漏れ率・input_scale と同じ範囲。"""
    if structure == "P128":
        r = SPACE_RANGES[series]
        return dict(alpha_1=r["leak"], alpha_2=r["leak"], input_scale_1=r["input_scale"], input_scale_2=r["input_scale"])
    return search_space(STRUCTURES[structure][0], series)


def model_states(structure: str, params: dict, seed: int, concentrations: list) -> dict:
    """{c: (600, d)}：読み出しに入る状態。h・行列 seed・刺激だけで決まり、観測を含まない。"""
    if structure == "P128":
        return parallel_reservoir.readout_states(params, seed, concentrations, DENSITY, SPECTRAL_RADIUS)
    kind, n_nodes = STRUCTURES[structure]
    return readout_states(kind, n_nodes, params, seed, concentrations)


def base_seed(series: str, structure: str, rep: int, fold: int) -> int:
    """TPE の基本 seed。（範囲、構造、反復、外側 fold）ごとに固定。試行 n の seed = 基本 seed + n（n ≤ 9,999）。
    v_search（200,000,000 台）・structure_search_128（100,000,000 台）と重ならない。"""
    index = ((SERIES[series]["code"] * len(MODELS) + MODELS.index(structure)) * 10 + rep) * 10 + fold
    return 300_000_000 + index * 10_000


def scramble_seed(series: str, rep: int) -> int:
    return SERIES[series]["scramble_offset"] + rep


def selection_concentrations(fold: int) -> list:
    return [c for c in TRAIN_C if c != TRAIN_C[fold]]


def check_seed_sets() -> None:
    """外側の評価用 seed が、既存の選択用・診断用・最終評価用と重ならないこと。"""
    used = set(vs.SELECTION_SEEDS) | set(vs.RESCORE_SEEDS) | set(vs.FINAL_EVALUATION_SEEDS)
    if used & set(OUTER_SEEDS) or len(set(OUTER_SEEDS)) != len(OUTER_SEEDS):
        raise ValueError(f"外側の評価用 seed が既存の seed と重なる: {sorted(used & set(OUTER_SEEDS))}")


# ---------------------------------------------------------------- 内側の得点
def inner_scores(states_by_seed: list, voltage: np.ndarray, log10_c: np.ndarray, fold: int, a_floor: float, betas: list) -> dict:
    """外側 fold の選択用 3 濃度だけで内側の LOCO。外側の濃度の記録は、得点の関数に渡す前に除く。
    states_by_seed：seed ごとの {c: (600, d)}（選択用 3 濃度を含む）。返り値：nrmse・e・e_stim・e_post (S, 3, B)、d (3,)。"""
    keep = log10_c != TRAIN_C[fold]
    v, c = voltage[keep], log10_c[keep]
    targets = vs.held_targets(v, c, a_floor)
    if sorted(targets) != selection_concentrations(fold):
        raise ValueError(f"内側の濃度が選択用 3 濃度でない: {sorted(targets)}")
    corrected = vm.baseline_correct(v)
    results = [vs.loco_n0(states, corrected, c, targets, betas) for states in states_by_seed]
    out = {k: np.stack([r[k] for r in results]) for k in ("nrmse", "e", "e_stim", "e_post")}
    out["d"] = np.array([targets[x][1] for x in sorted(targets)])
    return out


def inner_record(key: dict, trial: int, params: dict, z: np.ndarray, scores: dict, plan: dict, seconds: dict, optuna_info: dict = None) -> dict:
    """1 評価の記録。structure_search_128.select_at が読む項目（fold・held_out・trial・params・z・beta・j など）を含む。"""
    j_beta, j, index = vs.objective_n0(scores["nrmse"])
    optuna_info = optuna_info or dict(optuna_trial_number=None, complete_before_ask=None)
    return dict(**key, held_out=TRAIN_C[key["fold"]], trial=trial, logical_evaluation=trial, **optuna_info, params=params, z=z,
                beta_grid_sha256=plan["beta_grid_sha256"], primary_metric_sha256=plan["primary_metric_sha256"],
                j_beta=j_beta, j=j, beta_index=index, beta=plan["betas"][index], m0_beta=scores["e"].mean(axis=(0, 1)),
                nrmse_at_beta=scores["nrmse"][:, :, index], e_stim_at_beta=scores["e_stim"][:, :, index],
                e_post_at_beta=scores["e_post"][:, :, index], d=scores["d"], **seconds)


# ---------------------------------------------------------------- Sobol・TPE ジョブ
def run_sobol(folder: str, series: str, structure: str, rep: int, voltage: np.ndarray, log10_c: np.ndarray, plan: dict) -> None:
    """Sobol の点 1〜max(budgets) を、点ごとに 4 濃度の状態を一度作り、外側 4 fold の内側の得点を fold ごとに計算する（状態の共有）。"""
    budgets = plan["budgets"]
    space = model_space(structure, series)
    z_all = sobol_unit(len(space), scramble_seed(series, rep), max(budgets))
    with contextlib.ExitStack() as stack:
        for fold in FOLDS:
            stack.enter_context(ss.stream_lock(ss.stream_dir(folder, series, structure, rep, "sobol", fold)))
        paths, rows, keys = {}, {}, {}
        for fold in FOLDS:
            paths[fold] = os.path.join(ss.stream_dir(folder, series, structure, rep, "sobol", fold), "evaluations.jsonl")
            rows[fold] = ss.read_records(paths[fold])
            vs.check_rows(rows[fold], plan)
            ss.check_sobol_rows(rows[fold], z_all, plan["beta_grid_sha256"])
            keys[fold] = dict(series=series, method="sobol", structure=structure, rep=rep, fold=fold)
            ss.ensure_selections(folder, keys[fold], budgets)
        for n in range(1, max(budgets) + 1):
            todo = [f for f in FOLDS if len(rows[f]) < n]
            if not todo:
                continue
            params = unit_to_params(z_all[n - 1], space)
            perf = time.perf_counter()
            states_by_seed = [model_states(structure, params, seed, TRAIN_C) for seed in plan["selection_seeds"]]
            sec_state = time.perf_counter() - perf
            for f in todo:
                perf = time.perf_counter()
                scores = inner_scores(states_by_seed, voltage, log10_c, f, plan["a_floor"], plan["betas"])
                seconds = dict(sec_state=sec_state, state_shared_folds=len(todo), sec_solve=time.perf_counter() - perf, sec_propose=None)
                record = inner_record(keys[f], n, params, z_all[n - 1], scores, plan, seconds)
                ss.append_record(paths[f], record)
                rows[f].append(record)
                if n in budgets:
                    ss.ensure_selections(folder, keys[f], budgets)
            if n % 32 == 0:
                print(f"Sobol {series} {structure} rep{rep} 点 {n}/{max(budgets)} {time.strftime('%H:%M:%S')}", flush=True)


def run_tpe(folder: str, series: str, structure: str, rep: int, fold: int, voltage: np.ndarray, log10_c: np.ndarray, plan: dict) -> None:
    """（範囲、構造、反復、外側 fold）の TPE。同じ fold の Sobol の最初の n_init 点を完了した試行として登録し、続きを提案する。"""
    budgets, n_init = plan["budgets"], plan["n_init"]
    sobol_rows = ss.read_records(os.path.join(ss.stream_dir(folder, series, structure, rep, "sobol", fold), "evaluations.jsonl"))
    if len(sobol_rows) < n_init:
        raise ValueError(f"Sobol の最初の {n_init} 点が無い（{series} {structure} rep{rep} fold{fold}: {len(sobol_rows)} 点）")
    vs.check_rows(sobol_rows[:n_init], plan)
    directory = ss.stream_dir(folder, series, structure, rep, "tpe", fold)
    with ss.stream_lock(directory):
        space = model_space(structure, series)
        key = dict(series=series, method="tpe", structure=structure, rep=rep, fold=fold)
        path = os.path.join(directory, "evaluations.jsonl")
        rows = ss.read_records(path)
        vs.check_rows(rows, plan)
        study, _ = ss.open_study(directory, f"{series}_{structure}_rep{rep}_fold{fold}", space, sobol_rows[:n_init], n_init, rows,
                                 plan["beta_grid_sha256"])
        if ss.complete_count(study) != n_init + len(rows):
            raise ValueError(f"journal の完了数 {ss.complete_count(study)} ≠ n_init + 記録 {n_init + len(rows)}（{directory}）")
        ss.ensure_selections(folder, key, budgets)
        seed0 = base_seed(series, structure, rep, fold)
        concentrations = selection_concentrations(fold)
        for n in range(n_init + len(rows) + 1, max(budgets) + 1):
            seen = ss.complete_count(study)
            if seen != n - 1:
                raise ValueError(f"提案の直前の完了試行の数 {seen} ≠ n − 1 = {n - 1}（{directory}）")
            perf = time.perf_counter()
            study.sampler = ss.make_sampler(seed0 + n)
            trial = study.ask()
            params = {name: trial.suggest_float(name, lo, hi, log=True) for name, (lo, hi) in space.items()}
            sec_propose = time.perf_counter() - perf
            perf = time.perf_counter()
            states_by_seed = [model_states(structure, params, seed, concentrations) for seed in plan["selection_seeds"]]
            sec_state = time.perf_counter() - perf
            perf = time.perf_counter()
            scores = inner_scores(states_by_seed, voltage, log10_c, fold, plan["a_floor"], plan["betas"])
            seconds = dict(sec_state=sec_state, state_shared_folds=1, sec_solve=time.perf_counter() - perf, sec_propose=sec_propose)
            record = inner_record(key, n, params, params_to_unit(params, space), scores, plan, seconds,
                                  dict(optuna_trial_number=trial.number, complete_before_ask=seen))
            record["tpe_seed"] = seed0 + n
            ss.append_record(path, record)                    # 記録（fsync）→ tell
            study.tell(trial, record["j"])
            if n in budgets:
                ss.ensure_selections(folder, key, budgets)
            if n % 32 == 0:
                print(f"TPE {series} {structure} rep{rep} fold{fold} 点 {n}/{max(budgets)} {time.strftime('%H:%M:%S')}", flush=True)


# ---------------------------------------------------------------- 外側の評価
def pick_representative(rows: list) -> dict:
    """代表候補の規則（既存と同じ）：J_inner → 反復 → Sobol を先 → 論理評価番号。"""
    return min(rows, key=lambda r: (r["j"], r["rep"], 0 if r["method"] == "sobol" else 1, r["trial"]))


def budget_selections(folder: str, series: str, structure: str, fold: int, budget: int) -> list:
    """全反復・両方法の、予算 budget の時点の選択（selections.jsonl）。1 つでも無ければ止まる。"""
    out = []
    for rep in REPS:
        for method in METHODS:
            rows = [r for r in ss.read_records(os.path.join(ss.stream_dir(folder, series, structure, rep, method, fold), "selections.jsonl"))
                    if r["budget"] == budget]
            if len(rows) != 1:
                raise ValueError(f"予算 {budget} の選択が 1 行でない: {series} {structure} rep{rep} {method} fold{fold}（{len(rows)} 行）")
            out.append(rows[0])
    return out


def selection_record(folder: str, selection: dict) -> dict:
    """選択に対応する評価の記録（内側の fold ごとの N0 を含む）。"""
    rows = ss.method_rows(folder, selection["series"], selection["structure"], selection["rep"], selection["method"], selection["fold"])
    record = rows[selection["trial"] - 1]
    if record["trial"] != selection["trial"] or record["j"] != selection["j"]:
        raise ValueError(f"選択と評価の記録が合わない: {selection}")
    return record


def outer_predictions(states_by_seed: list, voltage: np.ndarray, log10_c: np.ndarray, fold: int, betas: list) -> np.ndarray:
    """選択用 3 濃度の全記録で読み出しを解き直し、外側の濃度を予測する。返り値 (len(betas), seeds, 600)。外側の記録は学習に入らない。"""
    corrected = vm.baseline_correct(voltage)
    out = []
    for states in states_by_seed:
        z, y = train.design_matrix(states, corrected, log10_c, selection_concentrations(fold))
        out.append([states[TRAIN_C[fold]] @ w for w in train.ridge_svd(z, y, betas)])
    return np.array(out).transpose(1, 0, 2)


def outer_target(voltage: np.ndarray, log10_c: np.ndarray, fold: int) -> np.ndarray:
    """外側の濃度の基準補正した個体平均 (600,)。"""
    return vm.concentration_means(voltage, log10_c)[TRAIN_C[fold]]


def outer_score(prediction: np.ndarray, target: np.ndarray, a_floor: float) -> dict:
    """prediction (..., 600) → N0（a_floor の 1・0.5・2 倍）、m0 = E、e_stim、e_post。"""
    e = vm.squared_error(prediction, target, 0.0)
    out = {name: np.sqrt(e) / vm.denominator(target, a_floor * factor) for name, factor in FLOOR_FACTORS.items()}
    return dict(out, m0=e, e_stim=vm.squared_error(prediction, target, 0.0, vm.STIM), e_post=vm.squared_error(prediction, target, 0.0, vm.POST))


def arm_betas(beta: float) -> list:
    return [beta * factor for factor in ARMS.values()]


def candidate_rows(candidate: dict, predictions: np.ndarray, target: np.ndarray, a_floor: float, seeds: list) -> list:
    """候補の外側の得点を、条件 × seed の行にする。predictions (arms, seeds, 600)。"""
    rows = []
    for a, arm in enumerate(ARMS):
        scores = outer_score(predictions[a], target, a_floor)
        for s, seed in enumerate(seeds):
            rows.append(dict(candidate, arm=arm, beta_arm=arm_betas(candidate["beta"])[a], seed=seed, **{k: float(v[s]) for k, v in scores.items()}))
    return rows


def delay_selection(model: str, voltage: np.ndarray, log10_c: np.ndarray, fold: int, plan: dict) -> dict:
    """DL・NL の内側の選択（β だけ）。予測は確定的なので 1 回で決まる。"""
    states = delay_models.readout_states(model, TRAIN_C)
    scores = inner_scores([states], voltage, log10_c, fold, plan["a_floor"], plan["betas"])
    _, j, index = vs.objective_n0(scores["nrmse"])
    return dict(model=model, fold=fold, j=j, beta_index=index, beta=plan["betas"][index], nrmse_inner=scores["nrmse"][0, :, index],
                states=states)


def q2_choice(representatives: dict) -> str:
    """Q2 の手順：6 構造の代表候補のうち J_inner 最小。同値は MODELS の順で前のもの。representatives：{構造: 選択}。"""
    return min(MODELS, key=lambda m: (representatives[m]["j"], MODELS.index(m)))


def outer_candidates(folder: str, plan: dict) -> list:
    """外側で評価する候補：各予算の代表候補（role = representative）と、最終予算の反復ごとの最良（role = rep_best）。"""
    final = max(plan["budgets"])
    out = []
    for series in plan["series"]:
        for structure in MODELS:
            for fold in FOLDS:
                for budget in plan["budgets"]:
                    selections = budget_selections(folder, series, structure, fold, budget)
                    out.append(dict(pick_representative(selections), role="representative"))
                    if budget == final:
                        for rep in REPS:
                            out.append(dict(pick_representative([s for s in selections if s["rep"] == rep]), role="rep_best"))
    return out


def evaluate_outer(folder: str, plan: dict, voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """外側の評価をすべて計算する。返り値：表（DataFrame）と予測。"""
    seeds = plan["outer_seeds"]
    targets = {f: outer_target(voltage, log10_c, f) for f in FOLDS}
    rows, predictions, index, cache = [], [], [], {}
    for c in outer_candidates(folder, plan):
        key = (c["series"], c["structure"], c["fold"], c["rep"], c["method"], c["trial"])
        if key not in cache:
            states = [model_states(c["structure"], c["params"], seed, TRAIN_C) for seed in seeds]
            cache[key] = len(predictions)
            predictions.append(outer_predictions(states, voltage, log10_c, c["fold"], arm_betas(c["beta"])))
            index.append(dict(zip(("series", "structure", "fold", "rep", "method", "trial"), key)))
        info = dict(series=c["series"], model=c["structure"], fold=c["fold"], held_out=TRAIN_C[c["fold"]], budget=c["budget"], role=c["role"],
                    rep=c["rep"], method=c["method"], trial=c["trial"], j_inner=c["j"], beta=c["beta"], params=json.dumps(c["params"]),
                    prediction_index=cache[key])
        rows += candidate_rows(info, predictions[cache[key]], targets[c["fold"]], plan["a_floor"], seeds)
    delay_rows, delay_predictions, delay_choices = [], {}, []
    for model in DELAY_MODELS:
        for fold in FOLDS:
            choice = delay_selection(model, voltage, log10_c, fold, plan)
            pred = outer_predictions([choice["states"]], voltage, log10_c, fold, arm_betas(choice["beta"]))
            delay_predictions[(model, fold)] = pred[:, 0]
            delay_choices.append(dict(model=model, fold=fold, held_out=TRAIN_C[fold], j_inner=choice["j"], beta=choice["beta"],
                                      beta_index=choice["beta_index"], beta_at_edge=choice["beta_index"] in (0, len(plan["betas"]) - 1),
                                      **{f"n0_inner_c{int(c)}": float(v) for c, v in zip(selection_concentrations(fold), choice["nrmse_inner"])}))
            for series in plan["series"]:
                info = dict(series=series, model=model, fold=fold, held_out=TRAIN_C[fold], budget=None, role="delay", rep=None, method=None,
                            trial=None, j_inner=choice["j"], beta=choice["beta"], params=None, prediction_index=None)
                delay_rows += candidate_rows(info, np.repeat(pred, len(seeds), axis=1), targets[fold], plan["a_floor"], seeds)
    reference_rows = []
    for fold in FOLDS:
        means = vm.concentration_means(voltage, log10_c)
        refs = dict(zero=np.zeros(600), fixed_mean=np.mean([means[c] for c in selection_concentrations(fold)], axis=0))
        for name, pred in refs.items():
            scores = outer_score(pred, targets[fold], plan["a_floor"])
            for series in plan["series"]:
                for arm in ARMS:
                    reference_rows.append(dict(series=series, model=name, fold=fold, held_out=TRAIN_C[fold], role="reference", arm=arm,
                                               **{k: float(v) for k, v in scores.items()}))
    return dict(seed_rows=pd.DataFrame(rows + delay_rows), references=pd.DataFrame(reference_rows), delay_choices=pd.DataFrame(delay_choices),
                predictions=np.array(predictions), prediction_index=pd.DataFrame(index), delay_predictions=delay_predictions)


# ---------------------------------------------------------------- 集約の表（記述だけ。判定の規則は無い）
def model_fold_table(seed_rows: pd.DataFrame, references: pd.DataFrame, final: int) -> pd.DataFrame:
    """最終予算の代表候補・DL・NL・参照の、（範囲、条件、モデル、fold）ごとの seed 平均と、評価用 seed の 2 組の平均。"""
    main = seed_rows[(seed_rows.role == "delay") | ((seed_rows.role == "representative") & (seed_rows.budget == final))]
    out = []
    for (series, arm, model, fold), g in main.groupby(["series", "arm", "model", "fold"], sort=False):
        row = dict(series=series, arm=arm, model=model, fold=fold, held_out=TRAIN_C[fold], j_inner=g.j_inner.iloc[0], beta=g.beta.iloc[0],
                   **{k: g[k].mean() for k in ("n0", "n0_floor_half", "n0_floor_double", "m0", "e_stim", "e_post")},
                   n0_seed_min=g.n0.min(), n0_seed_max=g.n0.max())
        for half, seeds in SEED_HALVES.items():
            row[f"n0_{half}"] = g[g.seed.isin(seeds)].n0.mean()
        row["n0_half_diff"] = row["n0_half_a"] - row["n0_half_b"]
        row["inner_outer_diff"] = row["n0"] - row["j_inner"]
        out.append(row)
    refs = references.groupby(["series", "arm", "model", "fold"], as_index=False, sort=False).first()
    return pd.concat([pd.DataFrame(out), refs.drop(columns=["role"])], ignore_index=True)


def q2_table(seed_rows: pd.DataFrame, final: int, series_list: list) -> pd.DataFrame:
    """Q2 の手順で選んだ構造（範囲・外側 fold ごと、主条件の選択を感度条件でも使う）。"""
    rep = seed_rows[(seed_rows.role == "representative") & (seed_rows.budget == final) & (seed_rows.arm == "main")]
    out = []
    for series in series_list:
        for fold in FOLDS:
            g = rep[(rep.series == series) & (rep.fold == fold)].groupby("model").first()
            chosen = q2_choice({m: dict(j=g.loc[m, "j_inner"]) for m in MODELS})
            out.append(dict(series=series, fold=fold, held_out=TRAIN_C[fold], chosen=chosen, j_inner=g.loc[chosen, "j_inner"],
                            **{f"j_inner_{m}": g.loc[m, "j_inner"] for m in MODELS}))
    return pd.DataFrame(out)


def comparison_pairs() -> list:
    """（左、右、区分）。主は Q1・Q2 の 2 つ。ほかは探索的。"""
    pairs = [("T128-both", "P128", "Q1 主"), ("Q2-chosen", "NL", "Q2 主"), ("P128", "S256", "探索的"), ("T128", "P128", "探索的"), ("NL", "DL", "探索的")]
    pairs += [(m, base, "探索的") for base in ("DL", "NL") for m in MODELS]
    pairs += [(m, "S128", "探索的") for m in MODELS if m != "S128"]
    pairs += [(m, ref, "参照") for ref in ("zero", "fixed_mean") for m in MODELS + DELAY_MODELS]
    return pairs


def seed_values(seed_rows: pd.DataFrame, references: pd.DataFrame, q2: pd.DataFrame, final: int, series: str, arm: str, model: str,
                fold: int) -> pd.Series:
    """モデル（Q2-chosen を含む）の、評価用 seed ごとの外側の N0（seed → 値）。参照は全 seed で同じ値。"""
    if model == "Q2-chosen":
        model = q2[(q2.series == series) & (q2.fold == fold)].chosen.iloc[0]
    if model in ("zero", "fixed_mean"):
        value = references[(references.series == series) & (references.arm == arm) & (references.model == model) & (references.fold == fold)].n0.iloc[0]
        return pd.Series(value, index=OUTER_SEEDS)
    g = seed_rows[(seed_rows.series == series) & (seed_rows.arm == arm) & (seed_rows.model == model) & (seed_rows.fold == fold)
                  & ((seed_rows.role == "delay") | ((seed_rows.role == "representative") & (seed_rows.budget == final)))]
    return g.set_index("seed").n0.reindex(OUTER_SEEDS)


def comparison_table(seed_rows: pd.DataFrame, references: pd.DataFrame, q2: pd.DataFrame, final: int, series_list: list) -> pd.DataFrame:
    """比較ごとの fold 別の差（seed 平均）、平均（全 fold・補間・外挿・10⁻⁹ を除く）、負の fold の数、seed ごとの差の範囲。"""
    out = []
    for series in series_list:
        for arm in ARMS:
            for left, right, kind in comparison_pairs():
                diffs = {f: seed_values(seed_rows, references, q2, final, series, arm, left, f) - seed_values(seed_rows, references, q2, final, series, arm, right, f)
                         for f in FOLDS}
                means = {f: float(d.mean()) for f, d in diffs.items()}
                if not np.isfinite(list(means.values())).all():
                    raise ValueError(f"比較に欠けた値がある: {series} {arm} {left} − {right}")
                row = dict(series=series, arm=arm, comparison=f"{left} − {right}", kind=kind,
                           mean_all=np.mean([means[f] for f in FOLDS]), mean_interpolation=np.mean([means[f] for f in INTERPOLATION_FOLDS]),
                           mean_extrapolation=np.mean([means[f] for f in EXTRAPOLATION_FOLDS]), mean_without_minus9=np.mean([means[f] for f in WITHOUT_MINUS9]),
                           n_fold_negative=sum(means[f] < 0 for f in FOLDS), n_fold_positive=sum(means[f] > 0 for f in FOLDS))
                for f in FOLDS:
                    row[f"diff_fold{f}"] = means[f]
                    row[f"seed_min_fold{f}"] = float(diffs[f].min())
                    row[f"seed_max_fold{f}"] = float(diffs[f].max())
                    row[f"n_seed_negative_fold{f}"] = int((diffs[f] < 0).sum())
                out.append(row)
    return pd.DataFrame(out)


def rep_variation(seed_rows: pd.DataFrame) -> pd.DataFrame:
    """探索の反復による変動：最終予算の反復ごとの最良候補の外側の N0（seed 平均）の最小〜最大。"""
    g = seed_rows[seed_rows.role == "rep_best"].groupby(["series", "arm", "model", "fold", "rep"], as_index=False).n0.mean()
    return g.groupby(["series", "arm", "model", "fold"], as_index=False).n0.agg(rep_min="min", rep_max="max")


def budget_table(seed_rows: pd.DataFrame) -> pd.DataFrame:
    """途中の予算の代表候補の外側の N0（補助の記述。この結果で予算・候補を選ばない）。"""
    g = seed_rows[seed_rows.role == "representative"]
    return g.groupby(["series", "arm", "model", "fold", "budget"], as_index=False).agg(j_inner=("j_inner", "first"), n0=("n0", "mean"))


def selected_parameters(folder: str, plan: dict) -> pd.DataFrame:
    """最終予算の代表候補の h・β、探索範囲の中の位置、端（5% 以内・β が格子の端）、内側の fold ごとの N0（seed 平均）。"""
    final = max(plan["budgets"])
    out = []
    for series in plan["series"]:
        for structure in MODELS:
            space = model_space(structure, series)
            for fold in FOLDS:
                choice = pick_representative(budget_selections(folder, series, structure, fold, final))
                record = selection_record(folder, choice)
                z = params_to_unit(choice["params"], space)
                row = dict(series=series, model=structure, fold=fold, held_out=TRAIN_C[fold], rep=choice["rep"], method=choice["method"],
                           trial=choice["trial"], j_inner=choice["j"], beta=choice["beta"], beta_at_edge=choice["beta_index"] in (0, len(plan["betas"]) - 1))
                for (name, _), position, value in zip(space.items(), z, [choice["params"][k] for k in space]):
                    row[name] = value
                    row[f"z_{name}"] = float(position)
                row["near_edge"] = ",".join(name for name, position in zip(space, z) if position < EDGE or position > 1 - EDGE)
                for c, v in zip(selection_concentrations(fold), np.mean(record["nrmse_at_beta"], axis=0)):
                    row[f"n0_inner_c{int(c)}"] = float(v)
                out.append(row)
    return pd.DataFrame(out)


def write_report(out: str, plan: dict, tables: dict) -> None:
    lines = ["# 並列構造とリザバーを使わないモデルを加えた V の比較（入れ子の LOCO、表だけ）", "",
             f"- 計画：{PLAN}（第 3 版）。規模：{plan['scale']}（範囲 {plan['series']}、予算 {plan['budgets']}、反復 {REPS}）。",
             f"- 外側 fold k は {TRAIN_C} の k 番目を外す。内側は選択用 3 濃度の LOCO（2 濃度で学習）。外側の評価用 seed {OUTER_SEEDS[0]}〜{OUTER_SEEDS[-1]}。",
             "- 主比較：Q1 は T128-both − P128、Q2 は「内側の J で 6 構造から選ぶ手順」− NL。ほかは探索的。差は左 − 右（負は左が小さい）。",
             "- 記述の分類（負の fold の数など）は、合否・有意性の規則ではない。評価用 seed の 2 組の差は閾値に使わない。",
             "- 観測データは過去に見て解析している。探索的な比較で、独立な確認ではない。10⁻⁷ は使っていない。", ""]
    for name, table in tables.items():
        lines += [f"## {name}", "", "```", table.to_string(index=False), "```", ""]
    open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines))


def main_outer(folder: str) -> None:
    plan = load_plan(folder)
    check_manifest(plan["manifest"], plan["manifest_sha256"])
    check_search(folder, plan)                       # 探索と選択がそろってから、外側の得点を計算する
    check_seed_sets()
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(plan["a_floor"], voltage, log10_c)
    result = evaluate_outer(folder, plan, voltage, log10_c)
    final = max(plan["budgets"])
    q2 = q2_table(result["seed_rows"], final, plan["series"])
    tables = {"q2_choice": q2,
              "comparisons": comparison_table(result["seed_rows"], result["references"], q2, final, plan["series"]),
              "model_fold": model_fold_table(result["seed_rows"], result["references"], final),
              "rep_variation": rep_variation(result["seed_rows"]),
              "budget_snapshots": budget_table(result["seed_rows"]),
              "selected_parameters": selected_parameters(folder, plan),
              "delay_choices": result["delay_choices"]}
    with output.run_folder("v_nested_outer", f"入れ子の LOCO の外側の評価と表（{folder}）") as out:
        np.savez_compressed(os.path.join(out, "outer_predictions.npz"), reservoir=result["predictions"], outer_seeds=np.array(OUTER_SEEDS),
                            arms=np.array(list(ARMS)), **{f"{m}_fold{f}": p for (m, f), p in result["delay_predictions"].items()})
        result["prediction_index"].to_csv(os.path.join(out, "prediction_index.csv"), index=False)
        result["seed_rows"].to_csv(os.path.join(out, "outer_seed_scores.csv"), index=False)
        result["references"].to_csv(os.path.join(out, "references.csv"), index=False)
        for name, table in tables.items():
            table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        json.dump(dict(search_folder=folder, plan_sha256=file_sha256(os.path.join(folder, "plan.json")), outer_seeds=OUTER_SEEDS, arms=ARMS,
                       floor_factors=FLOOR_FACTORS), open(os.path.join(out, "config.json"), "w"), indent=1)
        write_report(out, plan, {k: tables[k] for k in ("q2_choice", "comparisons", "model_fold", "rep_variation", "selected_parameters", "delay_choices")})
        print(out)


# ---------------------------------------------------------------- 件数と探索の完全性
def expected_counts(series: list, budgets: list, n_init: int = N_INIT) -> dict:
    """期待する件数。「Sobol の点」（状態を外側 4 fold で共有）と「fold 別の記録」を同じ単位で足さない。"""
    final, n = max(budgets), len(series) * len(MODELS) * len(REPS)
    sobol_points = n * final
    sobol_records = n * len(FOLDS) * final
    tpe_records = n * len(FOLDS) * (final - n_init)
    streams = n * len(FOLDS) * len(METHODS)
    candidates = len(series) * len(MODELS) * len(FOLDS) * (len(budgets) + len(REPS))
    seed_rows = (candidates + len(series) * len(DELAY_MODELS) * len(FOLDS)) * len(ARMS) * len(OUTER_SEEDS)
    return dict(sobol_points_shared_state=sobol_points, sobol_records_by_fold=sobol_records, tpe_added_evaluations=tpe_records,
                search_records=sobol_records + tpe_records, streams=streams, selections=streams * len(budgets),
                outer_candidates=candidates, outer_seed_rows=seed_rows, comparison_rows=len(series) * len(ARMS) * len(comparison_pairs()),
                q2_rows=len(series) * len(FOLDS),
                note="Sobol の点は状態を共有する単位で、fold 別の記録とは別の単位。探索の記録 = fold 別の Sobol の記録 ＋ TPE の追加評価"
                     "（TPE の共有の初期点は TPE の stream に重複して保存しない）")


def check_search(folder: str, plan: dict) -> dict:
    """探索の完全性：stream ごとの記録の数と番号の連続、β の格子・主指標の hash、各予算の選択が 1 行ずつ。外側の得点は計算しない。"""
    final, n_init = max(plan["budgets"]), plan["n_init"]
    counts = dict(sobol_records=0, tpe_records=0, selections=0)
    for series in plan["series"]:
        for structure in MODELS:
            for rep in REPS:
                for fold in FOLDS:
                    for method in METHODS:
                        directory = ss.stream_dir(folder, series, structure, rep, method, fold)
                        rows = ss.read_records(os.path.join(directory, "evaluations.jsonl"))
                        vs.check_rows(rows, plan)
                        first = 1 if method == "sobol" else n_init + 1
                        if [r["trial"] for r in rows] != list(range(first, final + 1)):
                            raise ValueError(f"{directory}: 記録の番号が {first}〜{final} の連続でない（{len(rows)} 行）")
                        if any(r["fold"] != fold or r["held_out"] != TRAIN_C[fold] for r in rows):
                            raise ValueError(f"{directory}: 外側 fold の記録が違う")
                        selections = ss.read_records(os.path.join(directory, "selections.jsonl"))
                        if sorted(s["budget"] for s in selections) != sorted(plan["budgets"]):
                            raise ValueError(f"{directory}: 予算ごとの選択がそろっていない: {[s['budget'] for s in selections]}")
                        counts[f"{method}_records"] += len(rows)
                        counts["selections"] += len(selections)
    expected = plan["expected_counts"]
    found = dict(sobol_records_by_fold=counts["sobol_records"], tpe_added_evaluations=counts["tpe_records"],
                 search_records=counts["sobol_records"] + counts["tpe_records"], selections=counts["selections"])
    wrong = {k: (v, expected[k]) for k, v in found.items() if v != expected[k]}
    if wrong:
        raise ValueError(f"探索の件数が期待と違う（見つかった数, 期待）: {wrong}")
    return found


def check_manifest(manifest: str, expected_sha256: str) -> None:
    """凍結の manifest の sha256 と、記載された全ファイルの sha256 を照合する（違えば止まる）。"""
    if file_sha256(manifest) != expected_sha256:
        raise ValueError(f"manifest の sha256 が指定と違う: {manifest}")
    table = pd.read_csv(manifest)
    changed = [f for f, h in zip(table.file, table.sha256) if not os.path.exists(f) or file_sha256(f) != h]
    if changed:
        raise ValueError(f"凍結の後に変わったファイルがある: {changed}")


def main_check_search(folder: str) -> None:
    plan = load_plan(folder)
    check_manifest(plan["manifest"], plan["manifest_sha256"])
    found = check_search(folder, plan)
    json.dump(dict(found, checked=datetime.now().isoformat(timespec="seconds")), open(os.path.join(folder, "search_checks.json"), "w"), indent=1)
    print(json.dumps(found))


# ---------------------------------------------------------------- 準備・ジョブ
def build_plan(scale: str, betas: list, beta_grid_sha256: str, a_floor: float, selection_seeds: list, n_init: int = N_INIT,
               budgets: list = None, series: list = None) -> dict:
    budgets = budgets or SCALES[scale]["budgets"]
    series = series or SCALES[scale]["series"]
    if not (n_init <= min(budgets) and max(budgets) <= MAX_TRIAL):
        raise ValueError(f"n_init ≤ min(budgets)、max(budgets) ≤ {MAX_TRIAL}")
    return dict(plan=PLAN, scale=scale, series=series, budgets=sorted(budgets), n_init=n_init, models=MODELS, delay_models=DELAY_MODELS,
                reps=REPS, methods=METHODS, train_concentrations=TRAIN_C, folds={str(f): TRAIN_C[f] for f in FOLDS},
                selection_seeds=selection_seeds, outer_seeds=OUTER_SEEDS, seed_halves=SEED_HALVES, betas=betas, beta_grid_sha256=beta_grid_sha256,
                primary_metric=vs.PRIMARY_METRIC, primary_metric_sha256=vs.PRIMARY_METRIC_SHA256, a_floor=a_floor, arms=ARMS,
                floor_factors=FLOOR_FACTORS, density=DENSITY, spectral_radius=SPECTRAL_RADIUS, delay_max_lag=delay_models.MAX_LAG,
                spaces={s: {m: model_space(m, s) for m in MODELS} for s in SERIES},
                scramble_seed="current：反復番号、wide：100 + 反復番号",
                tpe=dict(sampler=ss.sampler_settings(ss.make_sampler(0)), seed_scheme=ss.SEED_SCHEME,
                         base_seed_formula="300000000 + (((範囲の番号 × 6 + 構造の番号) × 10 + 反復) × 10 + fold) × 10000"),
                tie_rule="β：J_inner(h, β) 最小、同値は大きい β。h：J_inner(h) 最小、同値は論理評価番号の小さい方。"
                         "代表候補：J_inner → 反復 → Sobol を先 → 論理評価番号。Q2：J_inner 最小、同値は models の順",
                ten_minus_seven="読み込まない", expected_counts=expected_counts(series, budgets, n_init),
                order="全ての探索と、各予算の時点での内側の情報による選択を確定してから、実データの外側の評価へ進む（--outer は --check-search を通してから）",
                time_rule="36 時間の規則は開始前の規模の選択だけに使う。実行中に 36 時間を超えそうでも、縮小案へ変えない")


def prepare(folder: str, scale: str, manifest: str = None, manifest_sha256: str = None) -> None:
    check_seed_sets()
    betas, sha = load_beta_grid(BETA_GRID)
    spec = vs.load_primary_metric()
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(spec["a_floor"], voltage, log10_c)
    shutil.copyfile(BETA_GRID, os.path.join(folder, "beta_grid.json"))
    shutil.copyfile(vs.PRIMARY_METRIC, os.path.join(folder, "primary_metric.json"))
    recordings = data.load_recordings("data/recordings.csv")
    check_source_hashes(recordings[recordings.role == "train"]).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    plan = dict(build_plan(scale, betas, sha, spec["a_floor"], vs.SELECTION_SEEDS), manifest=manifest, manifest_sha256=manifest_sha256)
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(ss.environment(), open(os.path.join(folder, "environment.json"), "w"), indent=1)
    pd.DataFrame([dict(series=s, structure=m, rep=r, fold=f, base_seed=base_seed(s, m, r, f))
                  for s in plan["series"] for m in MODELS for r in REPS for f in FOLDS]).to_csv(os.path.join(folder, "tpe_seeds.csv"), index=False)
    os.makedirs(os.path.join(folder, "streams"), exist_ok=True)


def load_plan(folder: str) -> dict:
    """plan.json を読み、β の格子の hash・コードと設定の sha256・主指標の写しを照合する（何も書く前）。"""
    plan = json.load(open(os.path.join(folder, "plan.json")))
    verified_plan_betas(plan)
    saved = pd.read_csv(os.path.join(folder, "code_sha256.csv"))
    changed = [f for f, h in zip(saved.file, saved.sha256) if file_sha256(f) != h]
    if changed:
        raise ValueError(f"結果フォルダの作成の後にコード・設定が変わった: {changed}")
    if plan["primary_metric_sha256"] != file_sha256(os.path.join(folder, "primary_metric.json")):
        raise ValueError("結果フォルダの primary_metric.json の写しが plan と違う")
    return plan


def run_jobs(folder: str, args) -> None:
    plan = load_plan(folder)
    check_manifest(plan["manifest"], plan["manifest_sha256"])
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(plan["a_floor"], voltage, log10_c)
    ss.append_record(os.path.join(folder, "invocations.jsonl"), dict(argv=sys.argv, started=datetime.now().isoformat(timespec="seconds")))
    for series in args.series:
        if series not in plan["series"]:
            raise ValueError(f"この規模（{plan['scale']}）の範囲でない: {series}")
        for structure in args.structures:
            for rep in args.reps:
                print(f"{args.method} {series} {structure} rep{rep} 開始 {time.strftime('%H:%M:%S')}", flush=True)
                if args.method == "sobol":
                    run_sobol(folder, series, structure, rep, voltage, log10_c, plan)
                else:
                    for fold in args.folds:
                        run_tpe(folder, series, structure, rep, fold, voltage, log10_c, plan)


# ---------------------------------------------------------------- 時間の測定（実データの外側の評価はしない）
def makespan(durations: list, workers: int) -> float:
    """長い順に空いた作業者へ割り当てたときの終了時刻（LPT）。"""
    loads = [0.0] * workers
    for d in sorted(durations, reverse=True):
        heapq.heapreplace(loads, loads[0] + d)
    return max(loads)


def propose_seconds(search_folder: str = "results/2026-11-12/155550_v_search") -> float:
    """TPE の提案 1 回の秒数の目安：直近の探索の TPE の記録のうち、論理評価番号 897〜1,024 の sec_propose の平均（読むだけ）。"""
    values = []
    for series in SERIES:
        for structure in STRUCTURES:
            for r in ss.read_records(os.path.join(vs.stream_dir(search_folder, series, structure, 1, "tpe"), "evaluations.jsonl")):
                if r["trial"] > 896:
                    values.append(r["sec_propose"])
    return float(np.mean(values))


def estimate(per_point: dict, per_tpe: dict, propose: float, outer_per_candidate: dict, scale: str) -> dict:
    """規模ごとの見積り（秒）。Sobol の段階・TPE の段階はそれぞれ WORKERS 並列の LPT、外側の評価は 1 プロセス。"""
    series, budgets = SCALES[scale]["series"], SCALES[scale]["budgets"]
    final = max(budgets)
    sobol = [final * per_point[m] for _ in series for m in MODELS for _ in REPS]
    tpe = [(final - N_INIT) * (per_tpe[m] + propose) for _ in series for m in MODELS for _ in REPS for _ in FOLDS]
    n_candidates_per_model = len(series) * len(FOLDS) * (len(budgets) + len(REPS))
    outer = sum(n_candidates_per_model * outer_per_candidate[m] for m in MODELS)
    sobol_s, tpe_s = makespan(sobol, WORKERS), makespan(tpe, WORKERS)
    total = sobol_s + tpe_s + outer
    return dict(scale=scale, sobol_phase_s=sobol_s, tpe_phase_s=tpe_s, outer_s=outer, total_s=total, total_h=total / 3600,
                cpu_h=(sum(sobol) + sum(tpe) + outer) / 3600,
                n_sobol_points=len(series) * len(MODELS) * len(REPS) * final,                         # 状態は外側 4 fold で共有
                n_tpe_evaluations=len(series) * len(MODELS) * len(REPS) * len(FOLDS) * (final - N_INIT),
                n_records=len(series) * len(MODELS) * len(REPS) * len(FOLDS) * (2 * final - N_INIT))  # fold ごとの記録の行（Sobol ＋ TPE）


def main_timing() -> None:
    """各構造で Sobol 8 点（4 fold 共有）と TPE 4 評価（fold 0）を wide で実測し、規模ごとの所要時間を見積もる。
    外側の評価の時間は、外側の評価用 seed 10 個で 4 濃度の状態を作る時間（Sobol の点の sec_state と同じ計算量）で見積もる。
    実データの外側の濃度の得点は計算しない。"""
    with output.run_folder("v_nested_timing", "入れ子の比較の短い時間の測定（Sobol 8 点・TPE 4 評価、wide、外側の評価なし）") as folder:
        prepare(folder, "reduced")
        plan = load_plan(folder)
        plan = dict(plan, n_init=4, budgets=[4, 8])
        json.dump(plan, open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
        voltage, log10_c = vs.load_train()
        per_point, per_tpe, outer_per_candidate = {}, {}, {}
        for structure in MODELS:
            run_sobol(folder, "wide", structure, 1, voltage, log10_c, plan)
            run_tpe(folder, "wide", structure, 1, 0, voltage, log10_c, plan)
            sobol = [ss.read_records(os.path.join(ss.stream_dir(folder, "wide", structure, 1, "sobol", f), "evaluations.jsonl")) for f in FOLDS]
            per_point[structure] = float(np.mean([sobol[0][n]["sec_state"] + sum(sobol[f][n]["sec_solve"] for f in FOLDS) for n in range(8)]))
            tpe = ss.read_records(os.path.join(ss.stream_dir(folder, "wide", structure, 1, "tpe", 0), "evaluations.jsonl"))
            per_tpe[structure] = float(np.mean([r["sec_state"] + r["sec_solve"] for r in tpe]))
            outer_per_candidate[structure] = float(np.mean([r["sec_state"] for r in sobol[0]]))
        propose = propose_seconds()
        perf = time.perf_counter()
        for model in DELAY_MODELS:
            for fold in FOLDS:
                delay_selection(model, voltage, log10_c, fold, plan)
        delay_s = time.perf_counter() - perf
        estimates = [estimate(per_point, per_tpe, propose, outer_per_candidate, s) for s in SCALES]
        for e in estimates:
            e["total_s"] += delay_s
            e["total_h"] = e["total_s"] / 3600
        choice = "main" if estimates[0]["total_h"] <= TIME_LIMIT_HOURS else "reduced"
        result = dict(per_sobol_point_s=per_point, per_tpe_evaluation_s=per_tpe, tpe_propose_s=propose, outer_per_candidate_s=outer_per_candidate,
                      delay_selection_s=delay_s, workers=WORKERS, time_limit_hours=TIME_LIMIT_HOURS, estimates=estimates, rule_choice=choice,
                      note="規則は時間の見積りだけで決める（得点・順位は使わない）。見積りは LPT の理想の割り当てで、保存・集約の時間は外側の評価に含めた概算")
        json.dump(result, open(os.path.join(folder, "timing.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps(result, indent=1, ensure_ascii=False))


def parse_args(argv: list = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--series", nargs="+", choices=list(SERIES), default=list(SERIES))
    parser.add_argument("--structures", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--reps", type=int, nargs="+", default=REPS)
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS, help="TPE ジョブの外側 fold")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--scale", choices=list(SCALES))
    parser.add_argument("--name")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--outer")
    parser.add_argument("--check-search")
    parser.add_argument("--manifest")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--timing", action="store_true")
    return parser.parse_args(argv)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args()
    if args.timing:
        main_timing()
    elif args.outer:
        main_outer(args.outer)
    elif args.check_search:
        main_check_search(args.check_search)
    elif args.resume:
        if not args.method:
            raise ValueError("--resume には --method が必要")
        run_jobs(args.resume, args)
    elif args.prepare:
        if not (args.name and args.scale and args.manifest and args.manifest_sha256):
            raise ValueError("--prepare には --name、--scale、--manifest、--manifest-sha256 が必要")
        check_manifest(args.manifest, args.manifest_sha256)      # 結果フォルダを作る前に照合する
        purpose = f"入れ子の LOCO での V の比較の探索（規模 {args.scale}、凍結 {args.manifest_sha256[:8]}…）"
        with output.run_folder(args.name, purpose) as folder:
            prepare(folder, args.scale, args.manifest, args.manifest_sha256)
        day_folder, subfolder = os.path.split(folder)
        output.write_status(day_folder, dict(time=f"{subfolder[0:2]}:{subfolder[2:4]}:{subfolder[4:6]}", subfolder=subfolder, purpose=purpose), "実行中")
        print(folder)
    else:
        raise ValueError("--timing、--prepare、--resume、--check-search、--outer のどれかを指定する")


if __name__ == "__main__":
    main()
