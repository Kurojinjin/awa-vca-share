"""4 濃度 LOCO での V の探索（主指標 N0、docs/v_search_plan.md）。

使い方（リポジトリの根から、複製環境 /data/opt/conda_envs/awa_vca_tpe/bin/python で）:
    python v_search.py --prepare --name <名前> --beta-grid configs/beta_grid_search_35.json        # 結果フォルダと plan.json だけ作る
    python v_search.py --resume <結果フォルダ> --series wide --structures S128 --reps 1 --method sobol  # ジョブ（並列は run_v_search.sh）

得点（凍結した N0。results/2026-11-12/041642_v_metric_freeze/primary_metric.json）:
  候補 h・選択用の行列 seed s ごとに 4 濃度の状態を作る。検証の濃度 c ごとに、残る 3 濃度の基準補正した記録で読み出しを全 β について解き、
  NRMSE_csβ = sqrt(mean_{t∈200..599} (ŷ − y′_c)²) ÷ d_c、d_c = max(RMS_W(y′_c), a_floor)。J_N(h, β) = mean_{c,s} NRMSE_csβ。
  β*(h) = argmin_β（同値は大きい β）、J_N(h) = J_N(h, β*)。M0 と β* での濃度別の値・刺激中・刺激後の誤差も記録する（選択に使わない）。
stream ＝（範囲、構造、反復、方法）。外側の fold は無い。
  Sobol ジョブ：点 1..budget を順に評価。TPE ジョブ：Sobol の最初の n_init 点を完了した試行として登録し、n_init + 1..budget を提案。
  TPE の論理評価番号 n の seed = 基本 seed + n（基本 seed = 200,000,000 + ((範囲の番号 × 5 + 構造の番号) × 10 + 反復) × 10,000）。
  記録・排他・TPE の登録と再開は structure_search_128.py の関数（append_record・stream_lock・open_study など）をそのまま使う。
照合（ジョブの開始時、何も書く前）：plan.json の β の格子の hash、code_sha256.csv のコード・設定（作成の後に変わっていれば止まる）、primary_metric.json の sha256、a_floor（train 48 記録から計算し直して凍結値と ==）、
  元データの hash（load_train）。10⁻⁷ は読み込まない（load_train が test の行を除く）。
失敗の扱い：NRMSE に有限でない値があれば、その stream は止まる（例外。最小の選択から黙って除くことはしない）。書きかけの行（異常終了）は
  read_records の json の読み込みで例外になり、止まる。
保存（結果フォルダ）：plan.json、beta_grid.json、primary_metric.json の写し、environment.json、data_sha256.csv、code_sha256.csv、tpe_seeds.csv、invocations.jsonl、
  streams/<範囲>_<構造>_rep<反復>_<方法>/ evaluations.jsonl・selections.jsonl（snapshot、追記だけ）・journal.log・stream.json・events.jsonl・lock
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import contextlib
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
from awa_vca import data, output, train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import (DENSITY, SPECTRAL_RADIUS, STRUCTURES, best_index, load_beta_grid, params_to_unit, readout_states,
                                      search_space, sobol_unit, unit_to_params, verified_plan_betas)
from run import check_source_hashes

PLAN = "docs/v_search_plan.md"
PRIMARY_METRIC = "results/2026-11-12/041642_v_metric_freeze/primary_metric.json"
PRIMARY_METRIC_SHA256 = "bc7e536d2f9573d882a2df8a28348ce25e6cabe969f5d26b34267be5a54ad83b"
SELECTION_SEEDS = [20261109, 20261110, 20261111, 20261112, 20261113, 20261119, 20261120, 20261121, 20261122, 20261123]
RESCORE_SEEDS = list(range(20261124, 20261134))                 # 上位候補の行列 seed 依存の診断用（v_search_rescore.py）
FINAL_EVALUATION_SEEDS = [20261114, 20261115, 20261116, 20261117, 20261118]   # 後の 10⁻⁷ の評価用（この探索・再採点では使わない）
RANGES = {"current": dict(scramble_offset=0, code=0), "wide": dict(scramble_offset=100, code=1)}
N_INIT = 128
BUDGETS = [256, 512, 1024]
REPS = [1, 2, 3]
METHODS = ["sobol", "tpe"]
MAX_TRIAL = 9999
CODE_FILES = ["v_search.py", "v_search_collect.py", "v_search_rescore.py", "run_v_search.sh", "v_metrics.py", "structure_search_128.py", "awa_vca/nested_selection.py",
              "run.py", "awa_vca/train.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/data.py", "awa_vca/output.py",
              PLAN, PRIMARY_METRIC, "data/recordings.csv"]


# ---------------------------------------------------------------- 主指標の照合
def load_primary_metric(path: str = PRIMARY_METRIC, expected_sha256: str = PRIMARY_METRIC_SHA256) -> dict:
    """凍結した主指標の仕様を読む。sha256 が凍結値と違えば止まる。"""
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"{path} の sha256 が凍結値と違う")
    spec = json.load(open(path))
    if spec["name"] != "N0" or spec["smoothing"] != "なし":
        raise ValueError(f"{path}: 主指標が N0（平滑化なし）でない")
    return spec


def check_a_floor(a_floor: float, voltage: np.ndarray, log10_c: np.ndarray) -> None:
    """train の記録から a_floor を計算し直し、凍結値と == で照合する（違えば止まる）。"""
    recomputed = vm.a_floor_from(voltage, log10_c)
    if recomputed != a_floor:
        raise ValueError(f"a_floor の再計算 {recomputed} が凍結値 {a_floor} と違う")


def load_train() -> tuple:
    """train の 48 記録（10⁻⁷ は読み込み前に除く）。4 濃度・48 記録でなければ止まる。"""
    voltage, log10_c = ss.load_train()
    if sorted(set(log10_c.tolist())) != [-9.0, -8.0, -6.0, -5.0] or len(log10_c) != 48:
        raise ValueError(f"train の濃度・記録数が想定と違う: {sorted(set(log10_c.tolist()))}、{len(log10_c)}")
    return voltage, log10_c


# ---------------------------------------------------------------- 1 候補の得点
def held_targets(voltage: np.ndarray, log10_c: np.ndarray, a_floor: float) -> dict:
    """検証の濃度ごとの {c: (y′_c (600,), d_c)}。y′_c は基準補正した個体平均、d_c = max(RMS_W(y′_c), a_floor)。"""
    means = vm.concentration_means(voltage, log10_c)
    return {c: (y, float(vm.denominator(y, a_floor))) for c, y in means.items()}


def loco_n0(states: dict, corrected: np.ndarray, log10_c: np.ndarray, targets: dict, betas: list) -> dict:
    """1 つの行列 seed の 4 fold。corrected：基準補正した記録 (records, 600)。返り値：nrmse・e・e_stim・e_post (F, B)、F は濃度の昇順。"""
    concentrations = sorted(targets)
    out = {k: np.empty((len(concentrations), len(betas))) for k in ("nrmse", "e", "e_stim", "e_post")}
    for f, held in enumerate(concentrations):
        rest = [c for c in concentrations if c != held]
        z, y = train.design_matrix(states, corrected, log10_c, rest)
        target, d = targets[held]
        for b, w in enumerate(train.ridge_svd(z, y, betas)):
            vhat = states[held] @ w
            e = float(vm.squared_error(vhat, target, 0.0))
            out["e"][f, b] = e
            out["nrmse"][f, b] = np.sqrt(e) / d
            out["e_stim"][f, b] = float(vm.squared_error(vhat, target, 0.0, vm.STIM))
            out["e_post"][f, b] = float(vm.squared_error(vhat, target, 0.0, vm.POST))
    return out


def n0_scores(states_by_seed: list, voltage: np.ndarray, log10_c: np.ndarray, a_floor: float, betas: list) -> dict:
    """seed ごとの loco_n0 を束ねる：各 (S, F, B)。d (F,)。"""
    corrected = vm.baseline_correct(voltage)
    targets = held_targets(voltage, log10_c, a_floor)
    results = [loco_n0(states, corrected, log10_c, targets, betas) for states in states_by_seed]
    out = {k: np.stack([r[k] for r in results]) for k in ("nrmse", "e", "e_stim", "e_post")}
    out["d"] = np.array([targets[c][1] for c in sorted(targets)])
    return out


def objective_n0(nrmse: np.ndarray) -> tuple:
    """nrmse (S, F, B) → J_N(h, β) (B,)（集約 A：S × F の算術平均）、J_N(h)、β の番号（同値は大きい β）。"""
    if not np.isfinite(nrmse).all():
        raise ValueError("NRMSE に有限でない値がある")
    j_beta = nrmse.mean(axis=(0, 1))
    index = int(np.flatnonzero(j_beta == j_beta.min()).max())
    return j_beta, float(j_beta[index]), index


def evaluate(key: dict, trial: int, params: dict, z: np.ndarray, voltage: np.ndarray, log10_c: np.ndarray, plan: dict,
             optuna_info: dict = None, sec_propose: float = None) -> dict:
    """1 候補の状態を作って得点し、1 評価の記録にする。"""
    kind, n_nodes = STRUCTURES[key["structure"]]
    concentrations = sorted(set(log10_c.tolist()))
    perf = time.perf_counter()
    states_by_seed = [readout_states(kind, n_nodes, params, seed, concentrations) for seed in plan["selection_seeds"]]
    sec_state = time.perf_counter() - perf
    perf = time.perf_counter()
    scores = n0_scores(states_by_seed, voltage, log10_c, plan["a_floor"], plan["betas"])
    sec_solve = time.perf_counter() - perf
    j_beta, j, index = objective_n0(scores["nrmse"])
    optuna_info = optuna_info or dict(optuna_trial_number=None, complete_before_ask=None)
    return dict(**key, trial=trial, logical_evaluation=trial, **optuna_info, params=params, z=z,
                beta_grid_sha256=plan["beta_grid_sha256"], primary_metric_sha256=plan["primary_metric_sha256"],
                j_beta=j_beta, j=j, beta_index=index, beta=plan["betas"][index], m0_beta=scores["e"].mean(axis=(0, 1)),
                nrmse_at_beta=scores["nrmse"][:, :, index], e_at_beta=scores["e"][:, :, index],
                e_stim_at_beta=scores["e_stim"][:, :, index], e_post_at_beta=scores["e_post"][:, :, index], d=scores["d"],
                sec_state=sec_state, sec_solve=sec_solve, sec_propose=sec_propose)


# ---------------------------------------------------------------- stream・snapshot
def stream_dir(folder: str, series: str, structure: str, rep: int, method: str) -> str:
    return os.path.join(folder, "streams", f"{series}_{structure}_rep{rep}_{method}")


def method_rows(folder: str, series: str, structure: str, rep: int, method: str) -> list:
    """方法の論理評価の順の記録。TPE は Sobol の最初の n_init 点に自分の記録が続く。"""
    sobol = ss.read_records(os.path.join(stream_dir(folder, series, structure, rep, "sobol"), "evaluations.jsonl"))
    if method == "sobol":
        return sobol
    info = os.path.join(stream_dir(folder, series, structure, rep, "tpe"), "stream.json")
    if not os.path.exists(info):
        return []
    n_init = json.load(open(info))["n_init"]
    return sobol[:n_init] + ss.read_records(os.path.join(stream_dir(folder, series, structure, rep, "tpe"), "evaluations.jsonl"))


SELECTION_KEYS = ["series", "method", "structure", "rep", "trial", "logical_evaluation", "params", "z", "beta_index", "beta", "j", "j_beta"]


def select_at(rows: list, budget: int) -> dict:
    """最初の budget 論理評価からの選択：J_N(h) 最小（同値は番号の小さい方）。"""
    best = rows[best_index([r["j"] for r in rows[:budget]])]
    return dict(budget=budget, **{k: best[k] for k in SELECTION_KEYS})


def ensure_snapshots(folder: str, key: dict, budgets: list) -> None:
    """予算に達していて、まだ保存していない snapshot を書く。書いた snapshot は後で書き換えない。"""
    path = os.path.join(stream_dir(folder, key["series"], key["structure"], key["rep"], key["method"]), "selections.jsonl")
    rows = method_rows(folder, key["series"], key["structure"], key["rep"], key["method"])
    done = {r["budget"] for r in ss.read_records(path)}
    for budget in sorted(budgets):
        if budget not in done and len(rows) >= budget:
            ss.append_record(path, select_at(rows, budget))


def base_seed(series: str, structure: str, rep: int) -> int:
    index = (RANGES[series]["code"] * len(STRUCTURES) + list(STRUCTURES).index(structure)) * 10 + rep
    return 200_000_000 + index * 10_000


def scramble_seed(series: str, rep: int) -> int:
    return RANGES[series]["scramble_offset"] + rep


# ---------------------------------------------------------------- ジョブ
def load_plan(folder: str) -> dict:
    """plan.json を読み、β の格子の hash と主指標の sha256 を照合する（ジョブの開始時、何も書く前）。"""
    plan = json.load(open(os.path.join(folder, "plan.json")))
    verified_plan_betas(plan)
    saved = pd.read_csv(os.path.join(folder, "code_sha256.csv"))
    changed = [f for f, h in zip(saved.file, saved.sha256) if file_sha256(f) != h]
    if changed:
        raise ValueError(f"結果フォルダの作成の後にコード・設定が変わった（同じ stream に別の得点が混ざる）: {changed}")
    if plan["primary_metric_sha256"] != file_sha256(os.path.join(folder, "primary_metric.json")):
        raise ValueError("結果フォルダの primary_metric.json の写しが plan と違う")
    return plan


def check_rows(rows: list, plan: dict) -> None:
    """既存の記録の β の格子の hash・主指標の sha256 が plan と同じこと。"""
    for r in rows:
        if r.get("beta_grid_sha256") != plan["beta_grid_sha256"] or r.get("primary_metric_sha256") != plan["primary_metric_sha256"]:
            raise ValueError(f"既存の記録（試行 {r['trial']}）の hash が plan と違う")


def run_sobol(folder: str, series: str, structure: str, rep: int, voltage: np.ndarray, log10_c: np.ndarray, plan: dict) -> None:
    budgets = plan["budgets"]
    directory = stream_dir(folder, series, structure, rep, "sobol")
    with ss.stream_lock(directory):
        kind, _ = STRUCTURES[structure]
        space = search_space(kind, series)
        z_all = sobol_unit(len(space), scramble_seed(series, rep), max(budgets))
        path = os.path.join(directory, "evaluations.jsonl")
        rows = ss.read_records(path)
        check_rows(rows, plan)
        for i, r in enumerate(rows):
            if r["trial"] != i + 1 or not np.array_equal(r["z"], z_all[i]):
                raise ValueError(f"既存の記録が Sobol の点と合わない: 試行 {r['trial']}")
        key = dict(series=series, method="sobol", structure=structure, rep=rep)
        ensure_snapshots(folder, key, budgets)
        for n in range(len(rows) + 1, max(budgets) + 1):
            record = evaluate(key, n, unit_to_params(z_all[n - 1], space), z_all[n - 1], voltage, log10_c, plan)
            ss.append_record(path, record)
            if n in budgets:
                ensure_snapshots(folder, key, budgets)
            if n % 32 == 0:
                print(f"Sobol {series} {structure} rep{rep} 点 {n}/{max(budgets)} {time.strftime('%H:%M:%S')}", flush=True)


def run_tpe(folder: str, series: str, structure: str, rep: int, voltage: np.ndarray, log10_c: np.ndarray, plan: dict) -> None:
    budgets, n_init = plan["budgets"], plan["n_init"]
    sobol_rows = ss.read_records(os.path.join(stream_dir(folder, series, structure, rep, "sobol"), "evaluations.jsonl"))
    if len(sobol_rows) < n_init:
        raise ValueError(f"Sobol の最初の {n_init} 点が無い（{series} {structure} rep{rep}: {len(sobol_rows)} 点）")
    check_rows(sobol_rows[:n_init], plan)
    directory = stream_dir(folder, series, structure, rep, "tpe")
    with ss.stream_lock(directory):
        kind, _ = STRUCTURES[structure]
        space = search_space(kind, series)
        key = dict(series=series, method="tpe", structure=structure, rep=rep)
        path = os.path.join(directory, "evaluations.jsonl")
        rows = ss.read_records(path)
        check_rows(rows, plan)
        study, _ = ss.open_study(directory, f"{series}_{structure}_rep{rep}", space, sobol_rows[:n_init], n_init, rows, plan["beta_grid_sha256"])
        if ss.complete_count(study) != n_init + len(rows):
            raise ValueError(f"journal の完了数 {ss.complete_count(study)} ≠ n_init + 記録 {n_init + len(rows)}（{directory}）")
        ensure_snapshots(folder, key, budgets)
        seed0 = base_seed(series, structure, rep)
        for n in range(n_init + len(rows) + 1, max(budgets) + 1):
            seen = ss.complete_count(study)
            if seen != n - 1:
                raise ValueError(f"提案の直前の完了試行の数 {seen} ≠ n − 1 = {n - 1}（{directory}）")
            perf = time.perf_counter()
            study.sampler = ss.make_sampler(seed0 + n)
            trial = study.ask()
            params = {name: trial.suggest_float(name, lo, hi, log=True) for name, (lo, hi) in space.items()}
            sec_propose = time.perf_counter() - perf
            record = evaluate(key, n, params, params_to_unit(params, space), voltage, log10_c, plan,
                              dict(optuna_trial_number=trial.number, complete_before_ask=seen), sec_propose)
            record["tpe_seed"] = seed0 + n
            ss.append_record(path, record)                    # 記録（fsync）→ tell
            study.tell(trial, record["j"])
            if n in budgets:
                ensure_snapshots(folder, key, budgets)
            if n % 32 == 0:
                print(f"TPE {series} {structure} rep{rep} 点 {n}/{max(budgets)} {time.strftime('%H:%M:%S')}", flush=True)


# ---------------------------------------------------------------- 準備・実行
def prepare(folder: str, name: str, beta_grid_path: str, n_init: int, budgets: list, seeds: list) -> None:
    betas, beta_grid_sha256 = load_beta_grid(beta_grid_path)
    spec = load_primary_metric()
    voltage, log10_c = load_train()
    check_a_floor(spec["a_floor"], voltage, log10_c)
    shutil.copyfile(beta_grid_path, os.path.join(folder, "beta_grid.json"))
    shutil.copyfile(PRIMARY_METRIC, os.path.join(folder, "primary_metric.json"))
    recordings = data.load_recordings("data/recordings.csv")
    check_source_hashes(recordings[recordings.role == "train"]).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES if os.path.exists(f)]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    plan = dict(plan=PLAN, name=name, n_init=n_init, budgets=budgets, ranges=list(RANGES), structures=list(STRUCTURES), reps=REPS,
                methods=METHODS, selection_seeds=seeds, rescore_seeds=RESCORE_SEEDS, final_evaluation_seeds=FINAL_EVALUATION_SEEDS, betas=betas, beta_grid_sha256=beta_grid_sha256, beta_grid_source=beta_grid_path,
                primary_metric=PRIMARY_METRIC, primary_metric_sha256=PRIMARY_METRIC_SHA256, a_floor=spec["a_floor"],
                density=DENSITY, spectral_radius=SPECTRAL_RADIUS,
                spaces={s: {k: search_space(kind, s) for k, (kind, _) in STRUCTURES.items()} for s in RANGES},
                scramble_seed="current：反復番号、wide：100 + 反復番号",
                tpe=dict(sampler=ss.sampler_settings(ss.make_sampler(0)), seed_scheme=ss.SEED_SCHEME,
                         base_seed_formula="200000000 + ((範囲の番号 × 5 + 構造の番号) × 10 + 反復) × 10000"),
                tie_rule="β：J_N(h, β) 最小、同値は大きい β。h：J_N(h) 最小、同値は論理評価番号の小さい方",
                ten_minus_seven="読み込まない")
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(ss.environment(), open(os.path.join(folder, "environment.json"), "w"), indent=1)
    pd.DataFrame([dict(series=s, structure=t, rep=r, base_seed=base_seed(s, t, r)) for s in RANGES for t in STRUCTURES for r in REPS]).to_csv(
        os.path.join(folder, "tpe_seeds.csv"), index=False)
    os.makedirs(os.path.join(folder, "streams"), exist_ok=True)


def run_jobs(folder: str, args) -> None:
    plan = load_plan(folder)
    voltage, log10_c = load_train()
    check_a_floor(plan["a_floor"], voltage, log10_c)
    ss.append_record(os.path.join(folder, "invocations.jsonl"), dict(argv=sys.argv, started=datetime.now().isoformat(timespec="seconds")))
    for method in args.method:
        for series in args.series:
            for structure in args.structures:
                for rep in args.reps:
                    print(f"{method} {series} {structure} rep{rep} 開始 {time.strftime('%H:%M:%S')}", flush=True)
                    if method == "sobol":
                        run_sobol(folder, series, structure, rep, voltage, log10_c, plan)
                    else:
                        run_tpe(folder, series, structure, rep, voltage, log10_c, plan)


def parse_args(argv: list = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--series", nargs="+", choices=list(RANGES), default=list(RANGES))
    parser.add_argument("--structures", nargs="+", choices=list(STRUCTURES), default=list(STRUCTURES))
    parser.add_argument("--reps", type=int, nargs="+", default=REPS)
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--n-init", type=int, default=N_INIT, help="新規作成のときだけ：TPE に登録する Sobol の点数")
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS, help="新規作成のときだけ：snapshot の論理評価番号（最大が予算）")
    parser.add_argument("--n-seeds", type=int, default=len(SELECTION_SEEDS), help="新規作成のときだけ：選択用 seed の先頭からの個数（時間の確認用）")
    parser.add_argument("--beta-grid", help="新規作成のとき必須")
    parser.add_argument("--name", help="新規作成のときの名前")
    parser.add_argument("--resume", help="既存の結果フォルダでジョブを実行する")
    parser.add_argument("--prepare", action="store_true", help="結果フォルダと plan.json だけ作る")
    return parser.parse_args(argv)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args()
    if args.resume:
        run_jobs(args.resume, args)
        return
    if not (args.name and args.beta_grid):
        raise ValueError("新規作成には --name と --beta-grid が必要")
    if not (args.n_init < min(args.budgets) and max(args.budgets) <= MAX_TRIAL and 1 <= args.n_seeds <= len(SELECTION_SEEDS)):
        raise ValueError(f"n_init < min(budgets)、max(budgets) ≤ {MAX_TRIAL}、1 ≤ n_seeds ≤ {len(SELECTION_SEEDS)}")
    purpose = f"4 濃度 LOCO での V の探索（N0、n_init {args.n_init}、予算 {args.budgets}、選択用 seed {args.n_seeds} 個）"
    with output.run_folder(args.name, purpose) as folder:
        prepare(folder, args.name, args.beta_grid, args.n_init, sorted(args.budgets), SELECTION_SEEDS[:args.n_seeds])
        if not args.prepare:
            run_jobs(folder, args)
    if args.prepare:
        day_folder, subfolder = os.path.split(folder)
        output.write_status(day_folder, dict(time=f"{subfolder[0:2]}:{subfolder[2:4]}:{subfolder[4:6]}", subfolder=subfolder,
                                             purpose=purpose.replace("|", "／")), "実行中")
    print(folder)


if __name__ == "__main__":
    main()
