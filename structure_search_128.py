"""128 ノード基準での構造・探索範囲・最適化方法の探索（docs/structure_search_128_revision_plan.md）。

使い方（リポジトリの根から、複製環境 /data/opt/conda_envs/awa_vca_tpe/bin/python で）:
    python structure_search_128.py --series current --structures T128 S128 --reps 1 --folds 1 --n-init 8 --budgets 16 32 --beta-grid <格子の JSON> --name structure_search_smoke   # 短い確認
    BETA_GRID=<格子の JSON> bash run_structure_search_128.sh <名前> [並列数]                                                                                               # 本実行（並列）

外側 fold k（held = train 4 濃度の昇順で k 番目）ごとに、その train3 の観測だけで内側の得点 J(h) を作る（awa_vca/nested_selection.py）。
外側 held の観測は、得点の関数に渡さない。外側 held の得点は、計算も保存もしない（外側の評価は structure_search_128_outer.py、本実行の後）。

ジョブ（stream = 系列・構造・反復・方法・fold ごとの 1 本の記録）:
  Sobol ジョブ =（系列、構造、反復）：点ごとに状態を一度作り、指定した外側 fold の内側得点を fold ごとに計算する（状態の共有）。
  TPE ジョブ =（系列、構造、反復、外側 fold）：同じ系列の Sobol の最初の n_init 点を J とともに完了した試行として登録し、続きを TPE で提案する。
                Sobol ジョブの最初の n_init 点が無ければ止まる。
系列 current：現行の範囲、Sobol の scramble seed = 反復番号。予算 256・512（512 は 256 の続き）。
系列 wide   ：広域の範囲、新しい Sobol 系列（scramble seed = 100 + 反復番号）、新しい study。予算 256・512。current の試行は混ぜない。
β の格子：外部の設定ファイル（JSON、"grid" と "grid_sha256"）を --beta-grid で渡す（新規作成のときだけ）。load_beta_grid が検査して、plan.json に betas・beta_grid_sha256・
  beta_grid_source を書き、写しを beta_grid.json として結果フォルダに置く。全構造・両系列で共通。ジョブ（Sobol・TPE）は、開始時に plan.json の betas の hash を
  再計算して beta_grid_sha256 と照合し（違えば何も書く前に ValueError）、各評価の記録に beta_grid_sha256 を入れる。再開時は、既存の記録・TPE の stream.json の
  beta_grid_sha256 が plan のものと違えば ValueError で止まる。観測や得点を理由に格子を変える処理は無い。
TPE の seed 方式（plan.json の tpe.seed_scheme にも同じ内容を書く）：
  論理評価番号 n = その方法の系列での評価の位置 1..budget。1..n_init は Sobol の共有点（TPE の study には完了した試行として登録）、n_init + 1 以降が TPE の提案。
  論理評価番号 n の提案の直前に、seed = 基本 seed + n の新しい TPESampler を作って study.sampler に設定する。optuna 標準の「1 つの sampler を
  study の全期間で使い続ける方式（内部の乱数が試行ごとに進む）」とは違う。止めて再開しても、止めずに走らせた場合と同じ提案になることを優先した。
  optuna の trial.number との対応：登録した点は trial.number = n − 1。提案後・記録前に止まった試行（記録の無い RUNNING）は、再開のときに FAIL にする。
  記録の追記（fsync）の後・tell の前に止まった試行（記録のある RUNNING）は、再開のときに、journal の params が記録と一致することを確かめて、記録の J で tell して COMPLETE にする
  （FAIL にならず、trial.number も止めずに走らせた場合と同じ）。順序は 提案 → 評価 → 記録 → tell。
  FAIL の試行は sampler が見る履歴（COMPLETE・PRUNED）に入らず、論理評価番号・seed・予算・選択の snapshot（256・512）に数えない。
  そのため再試行は同じ論理評価番号・同じ seed・同じ履歴になり、同じ提案になる。FAIL があると trial.number は n − 1 より大きくなる。
  各記録に logical_evaluation（= trial）と optuna_trial_number を残す。各提案は、完了済みの全履歴（n − 1 件）に基づく。提案の直前に件数を確かめ、
  complete_before_ask として保存する。
排他：stream のフォルダごとに fcntl.flock（LOCK_EX | LOCK_NB、ファイル lock）を、その stream を扱う間ずっと保持する。同じ stream の 2 つ目のプロセスは、
  何も書く前に ValueError で止まる（ロックはプロセスの終了で解放される。強制終了の後は再開できる）。Sobol ジョブは扱う全 fold の stream のロックを、点のループの前にまとめて取る。

保存（結果フォルダ）:
  plan.json、beta_grid.json（格子の設定ファイルの写し）、environment.json、data_sha256.csv、code_sha256.csv、tpe_seeds.csv、invocations.jsonl（実行ごとの引数）
  streams/<系列>_<構造>_rep<反復>_<方法>_fold<fold>/
      evaluations.jsonl  1 評価 1 行（追記。再開の根拠）。J(h, β)（格子の点ごと）、内側 fold × seed × β の MSE、診断、時間、beta_grid_sha256
      selections.jsonl   予算（256・512 など）に達した時点の選択（h*・β*・J）。追記だけで、後の予算で書き換えない
      journal.log        TPE の study（JournalFileBackend）、stream.json  TPE の登録の記録（beta_grid_sha256 を含む）、events.jsonl  孤立した試行の FAIL 化、lock  排他ロック用
再開：同じコマンドに --resume <結果フォルダ> を付けて再実行する。済んだ評価（Sobol は点番号、TPE は journal の完了数）は飛ばす。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"                     # numpy を読む前に BLAS を 1 スレッドにする

import argparse
import contextlib
import fcntl
import importlib.metadata
import json
import platform
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import optuna
import pandas as pd
import scipy
from optuna.distributions import FloatDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState, create_trial

from awa_vca import data, output
from awa_vca.data import file_sha256
from awa_vca.nested_selection import (DENSITY, EDGE, EVALUATION_SEEDS, SELECTION_SEEDS, SPECTRAL_RADIUS, STRUCTURES, TOP_POINTS,
                                      best_index, fold_scores, load_beta_grid, params_to_unit, readout_states, readout_width,
                                      search_space, sobol_unit, summarize, unit_to_params, verified_plan_betas)
from run import check_source_hashes
from structure_search_128_collect import collect

PLAN = "docs/structure_search_128_revision_plan.md"
SERIES = {"current": dict(range="current", scramble_offset=0, budgets=[256, 512], code=0),
          "wide": dict(range="wide", scramble_offset=100, budgets=[256, 512], code=1)}
N_INIT = 128
REPS = [1, 2, 3]
METHODS = ["sobol", "tpe"]
MAX_TRIAL = 999                                # 基本 seed + 試行番号が衝突しない上限
TPE_CANDIDATES = 48
CODE_FILES = ["structure_search_128.py", "structure_search_128_collect.py", "structure_search_128_outer.py", "run_structure_search_128.sh",
              "awa_vca/nested_selection.py", "run.py", "awa_vca/train.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py",
              "awa_vca/data.py", "awa_vca/output.py", PLAN, "data/recordings.csv"]


# ---------------------------------------------------------------- 記録（JSONL）
def clean(value):
    """JSON に書ける形にする。NaN は null（読み戻すと NaN）、numpy は標準の型に。"""
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def append_record(path: str, record: dict) -> None:
    """1 行を 1 回の write で追記し、flush・fsync してから戻る。有限でない値（NaN 以外）があれば止まる。"""
    line = json.dumps(clean(record), allow_nan=False) + "\n"
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_records(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def stream_dir(folder: str, series: str, structure: str, rep: int, method: str, fold: int) -> str:
    return os.path.join(folder, "streams", f"{series}_{structure}_rep{rep}_{method}_fold{fold}")


@contextlib.contextmanager
def stream_lock(directory: str):
    """stream のフォルダの排他ロック（<directory>/lock への flock、LOCK_EX | LOCK_NB）。with の間ずっと保持する。
    取れなければ、何も書かずに ValueError（同じ stream を別のプロセスが扱っている）。ロックはプロセスの終了でも解放される。"""
    os.makedirs(directory, exist_ok=True)
    handle = open(os.path.join(directory, "lock"), "a")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{directory}: 別のプロセスがこの stream を扱っている（lock を取れない）") from None
        yield
    finally:
        handle.close()


def base_seed(series: str, structure: str, rep: int, fold: int) -> int:
    """TPE の基本 seed。（系列、構造、反復、fold）ごとに固定。試行 n の seed = 基本 seed + n（n ≤ 999）。"""
    index = ((SERIES[series]["code"] * len(STRUCTURES) + list(STRUCTURES).index(structure)) * 10 + rep) * 10 + fold
    return 100_000_000 + index * 1000


def scramble_seed(series: str, rep: int) -> int:
    return SERIES[series]["scramble_offset"] + rep


# ---------------------------------------------------------------- 1 点・1 fold の得点
def point_states(structure: str, params: dict, concentrations: list, seeds: list = SELECTION_SEEDS) -> list:
    """選択用 seed ごとの {c: (600, d)}。h と行列の seed だけで決まり、観測を含まない（fold の間で共有してよい）。"""
    kind, n_nodes = STRUCTURES[structure]
    return [readout_states(kind, n_nodes, params, seed, concentrations) for seed in seeds]


def fold_record(key: dict, trial: int, params: dict, z: np.ndarray, states_by_seed: list, voltage: np.ndarray,
                log10_c: np.ndarray, betas: list, beta_grid_sha256: str, seconds: dict, optuna_info: dict = None) -> dict:
    """外側 fold の train3 の観測だけから内側の得点を作り、1 評価の記録にする。

    voltage (recordings, 600)・log10_c は train 4 濃度。外側 held の記録は、ここで除いてから得点の関数に渡す。z は [0, 1) の位置（対数で正規化）。
    betas：β の格子（plan.json）、beta_grid_sha256：その hash（記録に残す）。
    """
    held = sorted(set(log10_c))[key["fold"]]
    train3 = log10_c != held
    kind, n_nodes = STRUCTURES[key["structure"]]
    perf = time.perf_counter()
    scores = fold_scores(states_by_seed, voltage[train3], log10_c[train3], betas)
    summary = summarize(scores, betas, readout_width(kind, n_nodes))
    seconds = dict(seconds, sec_solve=time.perf_counter() - perf)
    index = summary["beta_index"]
    optuna_info = optuna_info or dict(optuna_trial_number=None, complete_before_ask=None)
    return dict(**key, held_out=float(held), trial=trial, logical_evaluation=trial, **optuna_info, params=params, z=z,
                beta_grid_sha256=beta_grid_sha256, j_beta=summary["j_beta"], j=summary["j"], beta_index=index, beta=summary["beta"], **seconds,
                mse=scores["mse"], gram_trace=scores["gram_trace"], obs_sd=scores["obs_sd"],
                vhat_sd=scores["vhat_sd"][:, :, index], trace_ratio=summary["trace_ratio"], sd_ratio=summary["sd_ratio"],
                undefined_reason=summary["undefined_reason"])


# ---------------------------------------------------------------- 選択（予算に達した時点で独立に保存）
def method_rows(folder: str, series: str, structure: str, rep: int, method: str, fold: int) -> list:
    """方法の試行の記録を、試行番号の順に。TPE は、共通の最初の n_init 点（Sobol の記録）に自分の記録が続く。"""
    sobol = read_records(os.path.join(stream_dir(folder, series, structure, rep, "sobol", fold), "evaluations.jsonl"))
    if method == "sobol":
        return sobol
    info = os.path.join(stream_dir(folder, series, structure, rep, "tpe", fold), "stream.json")
    if not os.path.exists(info):
        return []
    n_init = json.load(open(info))["n_init"]
    own = read_records(os.path.join(stream_dir(folder, series, structure, rep, "tpe", fold), "evaluations.jsonl"))
    return sobol[:n_init] + own


def select_at(rows: list, budget: int) -> dict:
    """最初の budget 評価からの選択：J(h) 最小（同値は番号の小さい方）。β* は各評価の記録（同値は大きい β）。"""
    best = rows[best_index([r["j"] for r in rows[:budget]])]
    keys = ["series", "method", "structure", "rep", "fold", "held_out", "trial", "logical_evaluation", "params", "z", "beta_index", "beta", "j", "j_beta"]
    return dict(budget=budget, **{k: best[k] for k in keys})


def ensure_selections(folder: str, key: dict, budgets: list) -> None:
    """予算に達していて、まだ保存していない選択を、その予算の分だけ書く。書いた選択は後で書き換えない。"""
    path = os.path.join(stream_dir(folder, key["series"], key["structure"], key["rep"], key["method"], key["fold"]), "selections.jsonl")
    rows = method_rows(folder, key["series"], key["structure"], key["rep"], key["method"], key["fold"])
    done = {r["budget"] for r in read_records(path)}
    for budget in sorted(budgets):
        if budget not in done and len(rows) >= budget:
            append_record(path, select_at(rows, budget))


# ---------------------------------------------------------------- Sobol ジョブ
def plan_betas(folder: str) -> tuple:
    """plan.json の betas と beta_grid_sha256 を、hash を再計算して照合して返す（違えば ValueError。ジョブの開始時、何も書く前に呼ぶ）。"""
    with open(os.path.join(folder, "plan.json")) as f:
        return verified_plan_betas(json.load(f))


def run_sobol_job(folder: str, series: str, structure: str, rep: int, folds: list, budgets: list,
                  voltage: np.ndarray, log10_c: np.ndarray) -> None:
    """格子の hash を照合し、扱う全 fold の stream のロックを、何かを書く前にまとめて取り、保持したまま sobol_points を実行する。"""
    betas, sha = plan_betas(folder)
    with contextlib.ExitStack() as stack:
        for fold in folds:
            stack.enter_context(stream_lock(stream_dir(folder, series, structure, rep, "sobol", fold)))
        sobol_points(folder, series, structure, rep, folds, budgets, voltage, log10_c, betas, sha)


def sobol_points(folder: str, series: str, structure: str, rep: int, folds: list, budgets: list,
                 voltage: np.ndarray, log10_c: np.ndarray, betas: list, beta_grid_sha256: str) -> None:
    """Sobol の点 1〜max(budgets) を、点ごとに状態を一度作って指定 fold の分だけ評価する。済んだ点は飛ばす（ロックを取った後で呼ぶ）。"""
    kind, _ = STRUCTURES[structure]
    space = search_space(kind, SERIES[series]["range"])
    z_all = sobol_unit(len(space), scramble_seed(series, rep), max(budgets))
    concentrations = sorted(set(log10_c))
    paths, rows = {}, {}
    for fold in folds:
        directory = stream_dir(folder, series, structure, rep, "sobol", fold)
        os.makedirs(directory, exist_ok=True)
        paths[fold] = os.path.join(directory, "evaluations.jsonl")
        rows[fold] = read_records(paths[fold])
        check_sobol_rows(rows[fold], z_all, beta_grid_sha256)
    keys = {f: dict(series=series, method="sobol", structure=structure, rep=rep, fold=f) for f in folds}
    for f in folds:
        ensure_selections(folder, keys[f], budgets)
    for n in range(1, max(budgets) + 1):
        todo = [f for f in folds if len(rows[f]) < n]
        if not todo:
            continue
        params = unit_to_params(z_all[n - 1], space)
        perf = time.perf_counter()
        states_by_seed = point_states(structure, params, concentrations)
        sec_state = time.perf_counter() - perf
        for f in todo:
            seconds = dict(sec_state=sec_state, state_shared_folds=len(todo), sec_propose=None, sec_register=None)
            record = fold_record(keys[f], n, params, z_all[n - 1], states_by_seed, voltage, log10_c, betas, beta_grid_sha256, seconds)
            append_record(paths[f], record)
            rows[f].append(record)
            if n in budgets:
                ensure_selections(folder, keys[f], budgets)
        if n % 32 == 0:
            print(f"Sobol {series} {structure} rep{rep} 点 {n}/{max(budgets)} {time.strftime('%H:%M:%S')}", flush=True)


def check_grid_sha256(rows: list, beta_grid_sha256: str) -> None:
    """既存の記録の beta_grid_sha256 が plan のものと同じであること（違えば止まる）。"""
    for r in rows:
        if r.get("beta_grid_sha256") != beta_grid_sha256:
            raise ValueError(f"既存の記録（試行 {r['trial']}）の beta_grid_sha256 が plan と違う: {r.get('beta_grid_sha256')} ≠ {beta_grid_sha256}")


def check_sobol_rows(rows: list, z_all: np.ndarray, beta_grid_sha256: str) -> None:
    """既存の記録が、試行番号 1.. の連続で、同じ Sobol の点・同じ β の格子であること（違えば止まる）。"""
    if len(rows) > len(z_all):
        raise ValueError(f"記録（{len(rows)} 点）が予算（{len(z_all)} 点）より多い")
    check_grid_sha256(rows, beta_grid_sha256)
    for i, r in enumerate(rows):
        if r["trial"] != i + 1 or not np.array_equal(r["z"], z_all[i]):
            raise ValueError(f"既存の記録が Sobol の点と合わない: 試行 {r['trial']}")


# ---------------------------------------------------------------- TPE ジョブ
def tpe_gamma(n: int) -> int:
    """good の試行数 min(⌈0.2 n⌉, 50)。"""
    return int(min(np.ceil(0.2 * n), 50))


def make_sampler(seed: int) -> optuna.samplers.TPESampler:
    """計画書 6 節の設定。n_startup_trials = 0（Sobol の点を登録して代える）。その他は optuna 4.3.0 の既定。"""
    return optuna.samplers.TPESampler(n_startup_trials=0, n_ei_candidates=TPE_CANDIDATES, gamma=tpe_gamma, multivariate=True,
                                      group=False, constant_liar=False, warn_independent_sampling=True, seed=seed)


def sampler_settings(sampler: optuna.samplers.TPESampler) -> dict:
    """作った sampler から読み戻した実際の設定値（plan.json に保存）。"""
    p = sampler._parzen_estimator_parameters
    return dict(n_startup_trials=sampler._n_startup_trials, n_ei_candidates=sampler._n_ei_candidates, multivariate=sampler._multivariate,
                group=sampler._group, constant_liar=sampler._constant_liar, warn_independent_sampling=sampler._warn_independent_sampling,
                consider_prior=p.consider_prior, prior_weight=p.prior_weight, consider_magic_clip=p.consider_magic_clip,
                consider_endpoints=p.consider_endpoints, weights=getattr(p.weights, "__name__", str(p.weights)),
                gamma="min(ceil(0.2 n), 50)", gamma_values={n: sampler._gamma(n) for n in (1, 5, 10, 128, 129, 250, 256, 300, 512)},
                optuna=optuna.__version__)


def register_initial(study: optuna.Study, rows: list, space: dict) -> None:
    """Sobol の点を、J(h) を値として持つ完了した試行として登録する（分布は対数の FloatDistribution）。"""
    distributions = {key: FloatDistribution(lo, hi, log=True) for key, (lo, hi) in space.items()}
    for r in rows:
        study.add_trial(create_trial(params=r["params"], distributions=distributions, value=r["j"]))


def remove_stale_journal_lock(directory: str, journal: str) -> None:
    """KILL などで残った optuna の journal のロック（<journal>.lock、symlink）を消し、events.jsonl に残す。
    呼ぶのは stream の flock を保持している間だけなので、残っているロックは必ず止まったプロセスのもの。
    消さないと、optuna の JournalFileSymlinkLock が待ち続ける（相対パスの symlink だと stat が失敗し、grace_period も効かずに回り続ける）。
    journal の path は絶対パスで渡す（symlink の指す先が正しく解決されるように）。"""
    lock = journal + ".lock"
    if not os.path.lexists(lock):
        return
    target = os.readlink(lock)
    os.unlink(lock)
    append_record(os.path.join(directory, "events.jsonl"), dict(event="残っていた journal のロックを消した", lock_target=target))


def check_stream_info(info: str, n_init: int, beta_grid_sha256: str) -> None:
    """stream.json の n_init・beta_grid_sha256 が、今回のものと同じであること（違えば ValueError）。"""
    with open(info) as f:
        saved = json.load(f)
    if saved["n_init"] != n_init:
        raise ValueError(f"{info}: n_init が違う")
    if saved.get("beta_grid_sha256") != beta_grid_sha256:
        raise ValueError(f"{info}: beta_grid_sha256 が plan と違う: {saved.get('beta_grid_sha256')} ≠ {beta_grid_sha256}")


def open_study(directory: str, name: str, space: dict, sobol_rows: list, n_init: int, rows: list, beta_grid_sha256: str) -> tuple:
    """study を開く。新規なら Sobol の n_init 点を登録し、stream.json に記録する。再開なら journal を読み、実行中（RUNNING）のまま残った試行を片付ける。
    記録（rows）がある試行は、記録の J で tell して COMPLETE にする（記録の params と journal の params が違えば ValueError）。
    記録が無い試行は FAIL にする。どちらも events.jsonl に残す。返り値：study、registration の秒数（再開では None）。"""
    journal, info = os.path.abspath(os.path.join(directory, "journal.log")), os.path.join(directory, "stream.json")
    if os.path.exists(info):
        check_stream_info(info, n_init, beta_grid_sha256)             # 何かを書く前（journal のロックを消す前）に照合する
    journal_exists = os.path.exists(journal)                      # JournalFileBackend は作ると空のファイルを作るので、先に調べる
    remove_stale_journal_lock(directory, journal)
    storage = JournalStorage(JournalFileBackend(journal))
    if not os.path.exists(info):
        if journal_exists:
            raise ValueError(f"{journal} はあるが登録完了の記録（stream.json）が無い。登録の途中で止まった stream は、フォルダを移して作り直す")
        study = optuna.create_study(storage=storage, study_name=name, direction="minimize")
        perf = time.perf_counter()
        register_initial(study, sobol_rows, space)
        seconds = time.perf_counter() - perf
        json.dump(dict(n_init=n_init, beta_grid_sha256=beta_grid_sha256, study_name=name, sec_register_initial=seconds, sampler=sampler_settings(make_sampler(0)),
                       registered_j=[r["j"] for r in sobol_rows]), open(info, "w"), indent=1)
        return study, seconds
    study = optuna.load_study(study_name=name, storage=storage)
    by_number = {r["optuna_trial_number"]: r for r in rows}
    completed, failed = [], []
    for t in study.get_trials(deepcopy=False):
        if t.state != TrialState.RUNNING:
            continue
        if t.number in by_number:                                   # 記録を追記した後、tell の前に止まった試行
            if t.params != by_number[t.number]["params"]:
                raise ValueError(f"{directory}: 試行 {t.number} の journal の params が記録と違う")
            study.tell(t.number, by_number[t.number]["j"])
            completed.append(t.number)
        else:                                                       # 提案の後、記録の前に止まった試行
            study.tell(t.number, state=TrialState.FAIL)
            failed.append(t.number)
    if completed or failed:
        append_record(os.path.join(directory, "events.jsonl"),
                      dict(event="実行中のまま残った試行を片付けた", completed_from_record=completed, failed_without_record=failed))
    return study, None


def complete_count(study: optuna.Study) -> int:
    """sampler が履歴として見る完了（COMPLETE）の試行の数。FAIL・実行中は数えない。"""
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))


def run_tpe_job(folder: str, series: str, structure: str, rep: int, fold: int, n_init: int, budgets: list,
                voltage: np.ndarray, log10_c: np.ndarray) -> None:
    """Sobol の最初の n_init 点を登録し、n_init + 1 点目から max(budgets) 点目まで TPE で提案して評価する。
    格子の hash と Sobol の記録を読んで確かめた後、何かを書く前に stream のロックを取り、保持したまま tpe_points を実行する。"""
    betas, sha = plan_betas(folder)
    sobol_rows = read_records(os.path.join(stream_dir(folder, series, structure, rep, "sobol", fold), "evaluations.jsonl"))
    if len(sobol_rows) < n_init:
        raise ValueError(f"Sobol ジョブが未完了（{series} {structure} rep{rep} fold{fold}: {len(sobol_rows)} 点 < {n_init}）")
    check_grid_sha256(sobol_rows[:n_init], sha)
    with stream_lock(stream_dir(folder, series, structure, rep, "tpe", fold)):
        tpe_points(folder, series, structure, rep, fold, n_init, budgets, sobol_rows[:n_init], voltage, log10_c, betas, sha)


def tpe_points(folder: str, series: str, structure: str, rep: int, fold: int, n_init: int, budgets: list,
               sobol_rows: list, voltage: np.ndarray, log10_c: np.ndarray, betas: list, beta_grid_sha256: str) -> None:
    """論理評価番号 n = n_init + 1.. の提案・評価・記録・登録（tell）（ロックを取った後で呼ぶ）。予算・選択は COMPLETE の記録の数で数える。
    順序は 提案 → 評価 → 記録を追記（fsync）→ tell。記録の後・tell の前に止まっても、再開で記録の J を tell して戻す（open_study）。
    記録の sec_register は、直前の評価の tell の時間（再開後の最初の評価は None）。"""
    kind, _ = STRUCTURES[structure]
    space = search_space(kind, SERIES[series]["range"])
    key = dict(series=series, method="tpe", structure=structure, rep=rep, fold=fold)
    directory = stream_dir(folder, series, structure, rep, "tpe", fold)
    path = os.path.join(directory, "evaluations.jsonl")
    rows = read_records(path)
    check_grid_sha256(rows, beta_grid_sha256)
    study, _ = open_study(directory, f"{series}_{structure}_rep{rep}_fold{fold}", space, sobol_rows, n_init, rows, beta_grid_sha256)
    if complete_count(study) != n_init + len(rows):
        raise ValueError(f"journal の完了数 {complete_count(study)} ≠ n_init + 記録 {n_init + len(rows)}（{directory}）。停止の瞬間のずれ：stream を作り直す")
    ensure_selections(folder, key, budgets)
    held = sorted(set(log10_c))[fold]
    train3_concentrations = [c for c in sorted(set(log10_c)) if c != held]
    seed0 = base_seed(series, structure, rep, fold)
    sec_tell_previous = None
    for n in range(n_init + len(rows) + 1, max(budgets) + 1):
        seen = complete_count(study)
        if seen != n - 1:
            raise ValueError(f"提案の直前の完了試行の数 {seen} ≠ n − 1 = {n - 1}（{directory}）")
        perf = time.perf_counter()
        study.sampler = make_sampler(seed0 + n)
        trial = study.ask()
        params = {name: trial.suggest_float(name, lo, hi, log=True) for name, (lo, hi) in space.items()}
        sec_propose = time.perf_counter() - perf
        perf = time.perf_counter()
        states_by_seed = point_states(structure, params, train3_concentrations)
        sec_state = time.perf_counter() - perf
        record = fold_record(key, n, params, params_to_unit(params, space), states_by_seed, voltage, log10_c, betas, beta_grid_sha256,
                             dict(sec_state=sec_state, state_shared_folds=1, sec_propose=sec_propose, sec_register=sec_tell_previous),
                             dict(optuna_trial_number=trial.number, complete_before_ask=seen))
        record["tpe_seed"] = seed0 + n
        append_record(path, record)                                  # 先に記録（fsync）。その後で tell。止まっても再開で tell し直せる
        perf = time.perf_counter()
        study.tell(trial, record["j"])
        sec_tell_previous = time.perf_counter() - perf               # この tell の時間は次の評価の記録の sec_register に入る（最後の評価は記録されない）
        if n in budgets:
            ensure_selections(folder, key, budgets)
        if n % 32 == 0:
            print(f"TPE {series} {structure} rep{rep} fold{fold} 点 {n}/{max(budgets)} {time.strftime('%H:%M:%S')}", flush=True)


# ---------------------------------------------------------------- フォルダの準備・ジョブの実行
def environment() -> dict:
    versions = {name: importlib.metadata.version(name) for name in ("optuna", "SQLAlchemy", "alembic", "tensorflow", "typing_extensions")}
    return dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, packages=versions,
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                note="この複製環境の pip check は、tensorflow 2.13.1 と typing_extensions 4.16.0 の非互換を報告する"
                     "（tensorflow は typing_extensions < 4.6.0 を要求）。この解析は tensorflow を使わない。環境全体に問題が無いとは確認していない")


SEED_SCHEME = dict(
    formula="論理評価番号 n の提案の直前に、seed = 基本 seed + n の新しい TPESampler を作って study.sampler に設定する（基本 seed は tpe_seeds.csv）",
    logical_evaluation="その方法の系列での評価の位置 1..budget。1..n_init は Sobol の共有点（TPE の study には完了した試行として登録）、"
                       "n_init + 1 以降が TPE の提案。記録の trial = logical_evaluation。予算・選択の snapshot（256・512）は、COMPLETE の記録の数（論理評価番号）で数える",
    optuna_trial_number="登録した点は trial.number = n − 1。提案後・記録前に止まった試行（記録の無い RUNNING）は、再開のときに FAIL にする。"
                        "FAIL があると、その後の trial.number は n − 1 より大きくなる（記録の optuna_trial_number に残す）。"
                        "記録の後・tell の前に止まった試行（記録のある RUNNING）は、params の一致を確かめて記録の J で tell し、COMPLETE にする（trial.number はずれない）",
    order="提案 → 評価 → 記録を追記（fsync）→ tell。停止の位置に依らず、再開で止めずに走らせた場合と同じ結果に戻る",
    fail_handling="FAIL・実行中の試行は、sampler が見る履歴（COMPLETE・PRUNED）に入らず、論理評価番号・seed・予算・snapshot に数えない。"
                  "再試行は同じ論理評価番号・同じ seed・同じ履歴なので同じ提案になる",
    history="各提案は、完了済みの全履歴（登録した n_init 点と、それ以降の完了試行、計 n − 1 件）に基づく。提案の直前に件数を確かめ、complete_before_ask として保存する",
    difference="optuna 標準の、1 つの sampler を study の全期間で使い続ける方式（内部の乱数が試行ごとに進む）とは違う。"
               "止めて再開しても、止めずに走らせた場合と同じ提案になることを優先した")
CONFIGURATIONS = {"current_256": ("current", 0, 256), "current_512": ("current", 256, 512),
                  "wide_256": ("wide", 0, 256), "wide_512": ("wide", 256, 512)}      # 構成 → (系列、評価の位置の下限（含まない）、上限)。512 は 256 の続き


def record_manifest(n_init: int, n_folds: int = 4) -> dict:
    """構成（current_256・current_512・wide_256・wide_512）ごとの記録・ユニークな h・状態の生成の数。512 は 256 の続き（同じ stream・同じ study）。
    Sobol：1 点の状態を fold の間で共有（記録は fold ごとに 1 件、ユニークな h と状態の生成は 1 回）。
    TPE：fold ごとに別の点（記録・ユニークな h・状態の生成が 1 つずつ）。最初の n_init 点は TPE の共有の初期点で、記録は Sobol の stream にある。"""
    n_stream_groups = len(STRUCTURES) * len(REPS)
    out = {}
    for name, (series, low, high) in CONFIGURATIONS.items():
        sobol_points = high - low
        tpe_new = high - max(low, n_init)
        per = dict(series=series, evaluations=f"{low + 1}..{high}", sobol_points=sobol_points, tpe_new_points_per_fold=tpe_new,
                   shared_initial_points=n_init if low == 0 else 0,
                   sobol_records=sobol_points * n_folds, tpe_records=tpe_new * n_folds, records=(sobol_points + tpe_new) * n_folds,
                   unique_h=sobol_points + tpe_new * n_folds, state_generations=sobol_points + tpe_new * n_folds,
                   reservoir_runs=len(SELECTION_SEEDS) * (n_folds * sobol_points + (n_folds - 1) * tpe_new * n_folds))
        out[name] = dict(per_structure_rep=per, **{f"total_{k}": v * n_stream_groups for k, v in per.items() if isinstance(v, int)
                                                    and k not in ("sobol_points", "tpe_new_points_per_fold", "shared_initial_points")})
    out["total_records"] = sum(v["total_records"] for v in out.values())
    out["note"] = ("per_structure_rep は 1 構造 × 1 反復（外側 4 fold）あたり。total は 5 構造 × 3 反復。reservoir_runs は 1 評価の選択用 seed 5 つ × 濃度（Sobol は 4、TPE は train3 の 3）の状態の実行回数。"
                   "共有の初期点（n_init）は、各 fold の TPE の study に登録するが、記録は Sobol の stream にあり、TPE の記録には数えない。512 は 256 の続き。")
    return out


def prepare(folder: str, name: str, purpose: str, n_init: int, beta_grid_path: str) -> None:
    """plan.json・beta_grid.json（設定ファイルの写し）・manifest.json・environment.json・ハッシュ・TPE の seed の表を書く。
    β の格子は load_beta_grid で検査して読む（違えば ValueError）。"""
    betas, beta_grid_sha256 = load_beta_grid(beta_grid_path)
    shutil.copyfile(beta_grid_path, os.path.join(folder, "beta_grid.json"))
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES if os.path.exists(f)]).to_csv(
        os.path.join(folder, "code_sha256.csv"), index=False)
    spaces = {s: {name_: search_space(kind, v["range"]) for name_, (kind, _) in STRUCTURES.items()} for s, v in SERIES.items()}
    json.dump(dict(plan=PLAN, name=name, purpose=purpose, conditions="N2・Fig1D・train 4 濃度・密度 0.2・スペクトル半径 0.9・128 ノード基準・入れ子の濃度 LOCO",
                   n_init=n_init, series={s: dict(range=v["range"], scramble_seed=f"{v['scramble_offset']} + 反復番号", budgets=v["budgets"])
                                          for s, v in SERIES.items()},
                   structures={k: dict(kind=kind, n_nodes=n) for k, (kind, n) in STRUCTURES.items()}, spaces=spaces, reps=REPS,
                   betas=betas, beta_grid_sha256=beta_grid_sha256, beta_grid_source=beta_grid_path, selection_seeds=SELECTION_SEEDS, evaluation_seeds_not_used_here=EVALUATION_SEEDS, density=DENSITY,
                   spectral_radius=SPECTRAL_RADIUS, tie_rule="β：J(h, β) 最小、同値なら大きい β。h：J(h) 最小、同値なら試行番号の小さい方",
                   diagnostics_thresholds=dict(top_points=TOP_POINTS, edge=EDGE, last_evaluations=64, near_tied_log10=0.05, low_variance_ratio=0.01),
                   tpe=dict(sampler=sampler_settings(make_sampler(0)), proposal_rule=SEED_SCHEME["formula"], seed_scheme=SEED_SCHEME,
                            base_seed_formula="100000000 + (((系列 code × 5 + 構造の番号) × 10 + 反復) × 10 + fold) × 1000"),
                   run_order="Sobol ジョブ → TPE ジョブ（独立なジョブは別プロセスで並列にしてよい）"),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(environment(), open(os.path.join(folder, "environment.json"), "w"), indent=1)
    json.dump(record_manifest(n_init), open(os.path.join(folder, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    seeds = [dict(series=s, structure=t, rep=r, fold=f, base_seed=base_seed(s, t, r, f))
             for s in SERIES for t in STRUCTURES for r in REPS for f in range(4)]
    pd.DataFrame(seeds).to_csv(os.path.join(folder, "tpe_seeds.csv"), index=False)
    os.makedirs(os.path.join(folder, "streams"), exist_ok=True)


def load_train() -> tuple:
    """train の 48 記録だけを読む（test の行は読み込み前に除く）。hash を照合してから読む。返り値：voltage (48, 600)、log10_c (48,)"""
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings)
    voltage, _, log10_c = data.load_traces(recordings)
    return voltage, log10_c


def run_jobs(folder: str, args, voltage: np.ndarray, log10_c: np.ndarray) -> None:
    """選んだ Sobol ジョブ、続いて TPE ジョブを順に実行する。"""
    plan = json.load(open(os.path.join(folder, "plan.json")))
    if plan["n_init"] != args.n_init:
        raise ValueError(f"plan.json の n_init {plan['n_init']} ≠ 指定 {args.n_init}")
    n_folds = len(set(log10_c))
    if not set(args.folds) <= set(range(n_folds)):
        raise ValueError(f"folds は 0〜{n_folds - 1}")
    append_record(os.path.join(folder, "invocations.jsonl"), dict(argv=sys.argv, started=datetime.now().isoformat(timespec="seconds")))
    for method in METHODS:
        if method not in args.method:
            continue
        for series in args.series:
            budgets = args.budgets or SERIES[series]["budgets"]
            if min(budgets) <= args.n_init or max(budgets) > MAX_TRIAL:
                raise ValueError(f"budgets は n_init（{args.n_init}）より大きく {MAX_TRIAL} 以下: {budgets}")
            for structure in args.structures:
                for rep in args.reps:
                    print(f"{method} {series} {structure} rep{rep} 開始 {time.strftime('%H:%M:%S')}", flush=True)
                    if method == "sobol":
                        run_sobol_job(folder, series, structure, rep, args.folds, budgets, voltage, log10_c)
                    else:
                        for fold in args.folds:
                            run_tpe_job(folder, series, structure, rep, fold, args.n_init, budgets, voltage, log10_c)


def parse_args(argv: list = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--series", nargs="+", choices=list(SERIES), default=list(SERIES))
    parser.add_argument("--structures", nargs="+", choices=list(STRUCTURES), default=list(STRUCTURES))
    parser.add_argument("--reps", type=int, nargs="+", default=REPS)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3], help="外側 fold の番号（train 4 濃度の昇順、0 始まり）")
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--n-init", type=int, default=N_INIT, help="TPE に登録する Sobol の点数（最初の n_init 点）")
    parser.add_argument("--budgets", type=int, nargs="+", default=None, help="選択を保存する評価数（最大が評価数）。既定は系列ごとの計画どおり")
    parser.add_argument("--beta-grid", help="β の格子の JSON（grid と grid_sha256）。新しい結果フォルダを作るとき必須。--resume では使わない（plan.json のものを使う）")
    parser.add_argument("--name", help="新しい結果フォルダの名前（--resume が無いとき必須）")
    parser.add_argument("--resume", help="既存の結果フォルダに続けて書く（新しいフォルダを作らない）")
    parser.add_argument("--prepare", action="store_true", help="結果フォルダと plan.json だけを作って終える（並列の実行の準備。状態は実行中のまま）")
    return parser.parse_args(argv)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)       # 試行ごとの INFO をログに出さない
    args = parse_args()
    if args.resume:
        if args.beta_grid:
            raise ValueError("--resume では --beta-grid を渡さない（plan.json の格子を使う）")
        if not os.path.isdir(os.path.join(args.resume, "streams")):
            raise ValueError(f"{args.resume} は structure_search_128 の結果フォルダではない")
        voltage, log10_c = load_train()
        run_jobs(args.resume, args, voltage, log10_c)
        return
    if not args.name:
        raise ValueError("--name か --resume が必要")
    if not args.beta_grid:
        raise ValueError("--name で新しい結果フォルダを作るときは --beta-grid（β の格子の JSON）が必要")
    load_beta_grid(args.beta_grid)                             # 結果フォルダを作る前に、格子の設定ファイルを検査する（prepare でも読む）
    purpose = f"128 ノード基準の構造・探索の探索（系列 {args.series}、構造 {args.structures}、反復 {args.reps}、fold {args.folds}、n_init {args.n_init}）"
    with output.run_folder(args.name, purpose) as folder:
        prepare(folder, args.name, purpose, args.n_init, args.beta_grid)
        if not args.prepare:
            voltage, log10_c = load_train()
            run_jobs(folder, args, voltage, log10_c)
            collect(folder)
    if args.prepare:                           # 実行はこれから：状態を「実行中」に戻す（完了は structure_search_128_collect.py --status）
        day_folder, subfolder = os.path.split(folder)
        output.write_status(day_folder, dict(time=f"{subfolder[0:2]}:{subfolder[2:4]}:{subfolder[4:6]}", subfolder=subfolder,
                                             purpose=purpose.replace("|", "／")), "実行中")
    print(folder)


if __name__ == "__main__":
    main()
