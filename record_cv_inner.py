"""記録単位 CV の限定実験（分割セット 1・外側 fold 1 の内側 3 fold）：作業の一覧を作り、複数のプロセスで実行し、集計する。
docs/v_record_cv_inner_plan.md、docs/v_record_cv_design.md（第 5 版）。外側評価の 16 ペアの列は、どこでも読まない。

実行の前に、data/record_cv/ の manifest の sha256（config に記録した値）・各ファイルの sha256・候補集合の再生成との一致、照合済みのモデル本体のコード
（config の validated_code）を確かめ、code_sha256.csv・environment.json・plan.json を保存する。config の manifest_sha256 が未記入なら止まる。
準備（主のプロセス）：外側学習 48 ペアの V の列だけを読み、内側 fold ごとに学習集合 T_k だけから尺度（分母・ω・A_T・K_T）を作り、検証の平均と σ² を
prepared/ に保存する（sha256 つき）。作業のワーカーは prepared/ から読む。

作業（plan.json、tasks/<作業 ID>/ に結果を書く）：
    ac:h（A の β・C の τ_v × β、3 fold）、b:h（B）、e_ref（E と参照）、
    d_prep:k:h:b（C の初期解と D1 の S_C）→ d1_fit（3 開始点）→ d1_select（代表解）→ d2c_fit（D2-c）、d2ab_fit（D2-a・b。D1 の代表解が最適化解か特殊解のときだけ作る）→ d2_select。
    D1 → D2 の依存：D2-a・b は d1_select の代表解を使う。ラベルが最適化解・特殊解でなければ「作らない」と記録する。
上流の状態：固定（行列 seed・ハイパーパラメータ・濃度の入力だけから、x₋₁ = 0 で濃度ごとに独立に走らせる）。各作業が h の状態を決定的に計算し直し、
状態の sha256 を result.json に残す（A・C の作業と D の作業で同じ h の状態が同一かを後で照合できる）。学習するもの（ȳ^T・d^T・ω・A_T・K_T・w・C の初期解・D の当てはめ）は
全て内側の学習集合 T_k だけから、作業の中で作る。

並列：multiprocessing spawn のワーカー（processes 個、各 1 スレッド）。作業の依存は主が管理し、前提がそろった作業を渡す。
保存：作業は tasks/<ID>/ の中だけに書く（一時ファイル → os.replace、最後に done.json）。集計・進み具合（progress.csv）は主だけが書く。
状態：完了 / 失敗 / 非有限値で停止 / 前提の失敗で未着手 / 作らない / 時間上限で未完了 / 中断で未完了 / 異常終了で中断 / 未着手。
    これらは作業の状態で、当てはめのラベル（最適化解・特殊解・未達のみ・無効）とは別。ラベルは完了した作業の中にだけある。
停止：時間上限（累計の壁時計、limit_seconds）か SIGTERM で、実行中の作業を止める（時間上限で未完了／中断で未完了）。完了した作業は残り、--resume で続けられる。
    非有限値（voltage_fit.NonFiniteError）は、位置を failed.json に残し、新しい作業を渡さず、実行中の作業の終わりを待って止まる。
    共有状態の不一致（同じ h の上流の状態の sha256 が A・C・D の作業の間で違う）は整合性の誤り（共有状態の不一致で停止）：同じく新しい作業を渡さずに止まり、
    完了済みの結果は残し、最終の selection は作らない（shared_state_attempt<n>.json）。ワーカーの異常終了も同じく止まる。
    未完了・失敗・未着手の作業があれば、最終の selection は作らない。
再開：科学的な仕様（config から実行の設定 limit_seconds を除いた部分）・コード・入力・ライブラリの版が実行フォルダの記録と 1 つでも違えば止まる。
    全体の壁時計の予算（limit_seconds）だけは照合しない：別に承認された延長の config で再開すると、同じ作業の完了済みの計算を再利用する（自動の延長はしない）。done.json が記録と一致する作業だけを再利用し、done の無い作業の途中の結果は
    tasks/<ID>/aborted_<試行>/ へ移して（消さない）やり直す。

出力：meta.json、code_sha256.csv、environment.json、plan.json・plan.csv、prepared/、tasks/、attempts.jsonl、progress.csv、tasks_attempt<n>.csv。
    全作業が完了したときだけ：scores.csv、d_labels.csv、d_series.csv、selection.json、selection_sha256.txt、tasks.csv、REPORT.md（record_cv_aggregate.py）。
使い方：python record_cv_inner.py configs/record_cv_inner.json
        python record_cv_inner.py configs/record_cv_inner.json --resume results/YYYY-MM-DD/record_cv_inner/HHMMSS
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする（spawn のワーカーも、この主のファイルを先に読み込む）
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import multiprocessing
import platform
import resource
import signal
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime

import numpy as np
import pandas as pd
import scipy
import threadpoolctl

import record_cv_aggregate as agg
import record_cv_timing as rt
from awa_vca import check_folder, data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_tasks as rct
from awa_vca import voltage_fit as vf
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の内側 3 fold（分割セット 1・外側 fold 1）の候補の学習と選択"
CODE_FILES = ["record_cv_inner.py", "record_cv_aggregate.py", "record_cv_splits.py", "record_cv_timing.py",
              "awa_vca/record_cv_data.py", "awa_vca/record_cv_scoring.py", "awa_vca/record_cv_tasks.py",
              "awa_vca/passive_voltage.py", "awa_vca/voltage_amplification.py", "awa_vca/voltage_stability.py", "awa_vca/record_cv_objective.py",
              "awa_vca/voltage_fit.py", "awa_vca/single_reservoir.py", "awa_vca/reservoir.py", "awa_vca/delay_models.py", "awa_vca/data.py",
              "awa_vca/train.py", "awa_vca/check_folder.py", "v_metrics.py"]
DONE, FAILED, NONFINITE, BLOCKED, NOT_CREATED = agg.DONE, "失敗", "非有限値で停止", "前提の失敗で未着手", "作らない"
TIMED_OUT, INTERRUPTED, CRASHED, PENDING, RUNNING = "時間上限で未完了", "中断で未完了", "異常終了で中断", "未着手", "実行中"
INCONSISTENT = "共有状態の不一致で停止"        # 整合性の誤り（当てはめの未達・無効とは別）。作業の状態ではなく、試行の結果
SHARED_STATE_KINDS = ("ac", "d_prep", "d1_fit", "d1_select", "d2c_fit", "d2ab_fit", "d2_select")     # 同じ h の上流の状態（single_reservoir）を使う作業
EXECUTION_KEYS = ("limit_seconds",)            # 実行の設定（科学的な仕様ではない）。違っても再利用を拒否しない。延長は利用者の別の承認による
FAILED_STATES = (FAILED, NONFINITE, BLOCKED)
COMPLETE = "完了"


# ================================================================ 小さい入出力（一時ファイル → os.replace）
def jsonable(value):
    """numpy の値を JSON にできる形へ。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"JSON にできない型: {type(value)}")


def write_json(path: str, obj) -> None:
    """非有限値（NaN・inf）は書けない（allow_nan = False）。"""
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=jsonable, allow_nan=False)
    os.replace(path + ".tmp", path)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def write_npz(path: str, arrays: dict) -> None:
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)


def read_npz(path: str) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def digest(obj) -> str:
    """JSON にできる値の sha256（キーの順に依らない）。"""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=jsonable).encode()).hexdigest()


# ================================================================ config・入力・コードの検査
def load_config(path: str) -> dict:
    cfg = read_json(path)
    sha = cfg["record_cv"]["manifest_sha256"]
    if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
        raise ValueError(f"config の manifest_sha256 が未記入か不正: {sha!r}（record_cv_splits.py を実行して manifest.json の sha256 を記入する）")
    return cfg


def record_cv_paths(cfg: dict) -> dict:
    folder = cfg["record_cv"]["folder"]
    return dict(manifest=os.path.join(folder, "manifest.json"), splits=os.path.join(folder, "splits.csv"),
                points=os.path.join(folder, "upstream_points.csv"), points_two_stage=os.path.join(folder, "upstream_points_two_stage.csv"))


def check_record_cv(cfg: dict) -> dict:
    """manifest の sha256（config の値）、各ファイルの sha256、config と manifest の生成パラメータの一致、候補集合の再生成との完全一致を確かめる。返り値：manifest。"""
    paths = record_cv_paths(cfg)
    if data.file_sha256(paths["manifest"]) != cfg["record_cv"]["manifest_sha256"]:
        raise ValueError("manifest.json の sha256 が config の記録と違う")
    manifest = read_json(paths["manifest"])
    for name, sha in manifest["files"].items():
        if data.file_sha256(os.path.join(cfg["record_cv"]["folder"], name)) != sha:
            raise ValueError(f"{name} の sha256 が manifest の記録と違う")
    if data.file_sha256(cfg["recordings"]) != manifest["recordings_sha256"]:
        raise ValueError("data/recordings.csv の sha256 が manifest の記録と違う")
    p, s, split = manifest["parameters"], cfg["sobol"], cfg["split"]
    expected = dict(candidates=cfg["candidates"], m=s["m"], n_points=s["n_points"], bounds=s["bounds"], upstream_seed=s["upstream_seed"],
                    two_stage_seed=s["two_stage_seed"], n_d_points=s["n_d_points"], split_seed=split["split_seed"])
    found = dict(candidates=p["candidates"], m=p["sobol"]["m"], n_points=p["sobol"]["n_points"], bounds=p["sobol"]["bounds"],
                 upstream_seed=p["sobol"]["upstream"]["seed"], two_stage_seed=p["sobol"]["two_stage"]["seed"], n_d_points=p["sobol"]["n_d_points"],
                 split_seed=p["split"]["seeds"][str(split["split_set"])])
    if expected != found:
        raise ValueError(f"config と manifest の生成パラメータが違う: {[k for k in expected if expected[k] != found[k]]}")
    return manifest


def candidate_points(cfg: dict) -> tuple:
    """U (128, 2) と U_B (128, 4)（csv から読み、Sobol の再生成と完全に一致することを確かめる）。"""
    s, paths = cfg["sobol"], record_cv_paths(cfg)
    u = rd.load_points(paths["points"], ["alpha", "input_scale"])
    u_b = rd.load_points(paths["points_two_stage"], ["alpha_s", "alpha_v", "input_scale", "inter_scale"])
    if not np.array_equal(u, rd.upstream_points(2, s["upstream_seed"], s["m"])[1]) or not np.array_equal(u_b, rd.upstream_points(4, s["two_stage_seed"], s["m"])[1]):
        raise ValueError("候補集合の csv が Sobol の再生成と一致しない")
    return u, u_b


def scientific_config(cfg: dict) -> dict:
    """config から実行の設定（EXECUTION_KEYS：全体の壁時計の予算）を除いたもの。データ・分割・候補・seed・採点・系列あたりの推定予算（fit）・並列の数を含む。"""
    return {k: v for k, v in cfg.items() if k not in EXECUTION_KEYS}


def current_meta(config_path: str, cfg: dict) -> dict:
    """科学的な仕様（config から実行の設定を除いた部分）・コード・入力・ライブラリの版の記録（再開のときの照合に使う）。
    実行の設定（execution）は記録するが照合しない：全体の壁時計の予算を、別に承認された延長で変えても、同じ作業の完了済みの計算を再利用できる。"""
    paths = record_cv_paths(cfg)
    inputs = {k: data.file_sha256(v) for k, v in dict(recordings=cfg["recordings"], validated_code=cfg["validated_code"], **paths).items()}
    inputs["config_scientific"] = digest(scientific_config(cfg))
    return dict(config_path=config_path, execution={k: cfg[k] for k in EXECUTION_KEYS}, inputs=inputs, code={f: data.file_sha256(f) for f in CODE_FILES},
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                              threadpoolctl=threadpoolctl.__version__))


def differences(saved: dict, current: dict) -> list:
    """実行フォルダの記録と今の違い（入力・コード・版）。"""
    return [f"{group}:{name}" for group in ("inputs", "code", "versions") for name in sorted(set(saved[group]) | set(current[group]))
            if saved[group].get(name) != current[group].get(name)]


# ================================================================ 作業の一覧
def task(kind: str, key: str, depends_on=(), **params) -> dict:
    return dict(id=f"{kind}:{key}" if key else kind, kind=kind, depends_on=list(depends_on), **params)


def d_chain(cfg: dict, k: int, h: int, j: int, point: np.ndarray, beta: float) -> list:
    """D の 1 つの (k, h, β) の作業：d_prep → d1_fit × 3 → d1_select → d2c_fit → d2ab_fit × 2 → d2_select。"""
    key = f"k{k}:h{h}:b{j}"
    common = dict(k=k, h=h, j=j, alpha=float(point[0]), input_scale=float(point[1]), beta=float(beta))
    prep = task("d_prep", key, **common)
    d1_fits = [task("d1_fit", f"{key}:{s}", [prep["id"]], model="D1", start=s, prep=prep["id"], **common) for s in cfg["d1_starts"]]
    d1_select = task("d1_select", key, [prep["id"]] + [t["id"] for t in d1_fits], model="D1", prep=prep["id"], fits={t["start"]: t["id"] for t in d1_fits}, **common)
    d2c = task("d2c_fit", key, [prep["id"]], model="D2", start="D2-c", prep=prep["id"], **common)
    d2ab = [task("d2ab_fit", f"{key}:{s}", [prep["id"], d1_select["id"]], model="D2", start=s, prep=prep["id"], select=d1_select["id"],
                 requires=dict(task=d1_select["id"], key="passed_to_d2"), **common) for s in cfg["d2_starts"] if s in ("D2-a", "D2-b")]
    d2_fits = {t["start"]: t["id"] for t in d2ab + [d2c]}
    d2_select = task("d2_select", key, [prep["id"], d1_select["id"]] + [t["id"] for t in d2ab + [d2c]], model="D2", prep=prep["id"], d1_select=d1_select["id"],
                     fits={s: d2_fits[s] for s in cfg["d2_starts"]}, **common)
    return [prep] + d1_fits + [d1_select, d2c] + d2ab + [d2_select]


def build_plan(cfg: dict, u: np.ndarray, u_b: np.ndarray) -> list:
    """作業の一覧（依存の順。D の長い作業を先に、閉じた形の作業を後に並べる）。D は U の先頭 n_d_points 点 × B_D。ID の重複は止める。"""
    c = cfg["candidates"]
    n_d = cfg["sobol"]["n_d_points"]
    plan = []
    for k in range(1, cfg["n_inner"] + 1):
        for h in range(n_d):
            for j, beta in enumerate(c["beta_d"]):
                plan += d_chain(cfg, k, h, j, u[h], beta)
    plan.append(task("e_ref", "", betas=c["beta_main"]))
    for h, (alpha, input_scale) in enumerate(u):
        betas = c["beta_main"] + (c["beta_d"] if h < n_d else [])
        plan.append(task("ac", f"h{h:03d}", h=h, alpha=float(alpha), input_scale=float(input_scale), betas=betas, n_main=len(c["beta_main"])))
    for h, (alpha_s, alpha_v, input_scale, inter_scale) in enumerate(u_b):
        plan.append(task("b", f"h{h:03d}", h=h, alpha_s=float(alpha_s), alpha_v=float(alpha_v), input_scale=float(input_scale), inter_scale=float(inter_scale),
                         betas=c["beta_main"]))
    ids = [t["id"] for t in plan]
    if len(ids) != len(set(ids)):
        raise ValueError("作業の ID が重複している")
    position = {i: n for n, i in enumerate(ids)}
    if any(position[d] >= position[t["id"]] for t in plan for d in t["depends_on"]):
        raise ValueError("前提の作業が後ろにある")
    return plan


def plan_counts(plan: list) -> dict:
    counts = {}
    for t in plan:
        counts[t["kind"]] = counts.get(t["kind"], 0) + 1
    return counts


# ================================================================ 準備（主のプロセス）
def prepare(folder: str, cfg: dict) -> dict:
    """外側学習 48 ペアの V の列だけを読み、内側 fold ごとに T_k だけから尺度を作って prepared/ に保存する。返り値：{ファイル名: sha256}。"""
    out = os.path.join(folder, "prepared")
    os.makedirs(out)
    pairs = rd.pair_table(cfg["recordings"])
    split = rd.select_split(rd.load_splits(record_cv_paths(cfg)["splits"]), cfg["split"]["split_set"], cfg["split"]["outer_fold"])
    outer = rd.read_outer_train(pairs, split)
    inner = rd.inner_assignment(split)
    concentrations = cfg["log10_concentrations"]
    folds_meta, scale_rows = {}, []
    for k in range(1, cfg["n_inner"] + 1):
        fold = rct.prepare_fold(outer["records"], outer["log10_c"], outer["ids"], inner[k]["train"], inner[k]["val"], concentrations, cfg["objective"])
        write_npz(os.path.join(out, f"fold{k}.npz"), rct.fold_arrays(fold))
        folds_meta[str(k)] = dict(train_ids=inner[k]["train"], val_ids=inner[k]["val"], **rct.scale_meta(fold["scales"]))
        scale_rows += agg.normalization_rows(k, fold["scales"], concentrations)
    write_json(os.path.join(out, "folds.json"), folds_meta)
    write_json(os.path.join(out, "columns_read.json"), dict(columns=outer["columns"], ids=outer["ids"],
                                                          note="V の列だけを usecols で読んだ。Ca の列と外側評価のペアの列は読んでいない"))
    write_json(os.path.join(out, "data_separation.json"), data_separation(pairs, split, outer, inner))
    pd.DataFrame(scale_rows).to_csv(os.path.join(out, "normalization_scales.csv"), index=False)
    return {name: data.file_sha256(os.path.join(out, name)) for name in sorted(os.listdir(out))}


def data_separation(pairs: pd.DataFrame, split: pd.DataFrame, outer: dict, inner: dict) -> dict:
    """準備のデータ分離の記録と検査：読んだ pair_id と列（ファイル・列番号。CSV は見出し無しなので列名は列番号）、外側評価との非重複、
    各 fold の学習 32・検証 16 と、その非重複・和が外側学習 48 であること。1 つでも成り立たなければ止める。"""
    rows = pairs.set_index("recording_id")
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    read_ids = list(outer["ids"])
    read_columns = {(path, c) for path, cols in outer["columns"].items() for c in cols}
    eval_columns = {(rows.loc[i, "v_file"], int(rows.loc[i, "v_column"])) for i in evaluation}
    folds = {}
    for k, ids in inner.items():
        overlap = sorted(set(ids["train"]) & set(ids["val"]))
        folds[str(k)] = dict(n_train=len(ids["train"]), n_val=len(ids["val"]), train_val_overlap=overlap,
                             union_is_outer_train=sorted(set(ids["train"]) | set(ids["val"])) == sorted(read_ids),
                             eval_in_train_or_val=sorted((set(ids["train"]) | set(ids["val"])) & set(evaluation)))
    record = dict(read=[dict(pair_id=i, v_file=rows.loc[i, "v_file"], v_column=int(rows.loc[i, "v_column"])) for i in read_ids],
                  n_read=len(read_ids), n_outer_eval=len(evaluation), outer_eval_ids=evaluation,
                  read_eval_id_overlap=sorted(set(read_ids) & set(evaluation)), read_eval_column_overlap=sorted(read_columns & eval_columns),
                  folds=folds, note="外側評価の pair_id は分割表から ID だけを取り、その波形の列は読んでいない")
    problems = [name for name, bad in (("読んだペアが 48 でない", record["n_read"] != 48), ("外側評価が 16 でない", record["n_outer_eval"] != 16),
                                       ("読んだ ID が外側評価と重なる", bool(record["read_eval_id_overlap"])),
                                       ("読んだ列が外側評価の列と重なる", bool(record["read_eval_column_overlap"]))) if bad]
    problems += [f"fold {k}" for k, f in folds.items() if (f["n_train"], f["n_val"]) != (32, 16) or f["train_val_overlap"] or not f["union_is_outer_train"]
                 or f["eval_in_train_or_val"]]
    if problems:
        raise ValueError(f"準備のデータ分離の検査に通らない: {problems}")
    return dict(record, checks_passed=True)


# ================================================================ ワーカー側：作業の本体
def memory() -> dict:
    """VmRSS・VmHWM（/proc/self/status、kB）と ru_maxrss（kB）。"""
    fields = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                fields[key] = int(value.split()[0])
    return dict(vm_rss_kb=fields["VmRSS"], vm_hwm_kb=fields["VmHWM"], ru_maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def task_dir(folder: str, task_id: str) -> str:
    return os.path.join(folder, "tasks", task_id)


def read_task(folder: str, task_id: str) -> tuple:
    """完了した作業の (arrays, result)。"""
    directory = task_dir(folder, task_id)
    return read_npz(os.path.join(directory, "arrays.npz")), read_json(os.path.join(directory, "result.json"))


def load_fold(ctx: dict, k: int) -> dict:
    """prepared/fold<k>.npz を読む（sha256 が準備の記録と同じことを確かめる）。"""
    name = f"fold{k}.npz"
    path = os.path.join(ctx["folder"], "prepared", name)
    if data.file_sha256(path) != ctx["prepared_sha256"][name]:
        raise ValueError(f"{name} の sha256 が準備の記録と違う")
    return rct.fold_from_arrays(read_npz(path), ctx["cfg"]["log10_concentrations"])


def all_folds(ctx: dict) -> list:
    return [load_fold(ctx, k) for k in range(1, ctx["cfg"]["n_inner"] + 1)]


def upstream_states(task: dict, cfg: dict) -> np.ndarray:
    u = cfg["upstream"]
    return rct.single_states(u["matrix_seed"], u["n"], u["density"], u["spectral_radius"], task["alpha"], task["input_scale"], cfg["log10_concentrations"])


def body_ac(task: dict, ctx: dict) -> tuple:
    x = upstream_states(task, ctx["cfg"])
    return rct.ac_arrays(x, all_folds(ctx), task["betas"], ctx["cfg"]["candidates"]["g_v"]), dict(state_sha256=rct.state_sha256(x))


def body_b(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x_v = rct.two_stage_states(cfg["upstream"]["matrix_seed"], cfg["candidates"]["two_stage"], task["alpha_s"], task["alpha_v"], task["input_scale"],
                               task["inter_scale"], cfg["log10_concentrations"])
    return rct.b_arrays(x_v, all_folds(ctx), task["betas"]), dict(state_sha256=rct.state_sha256(x_v))


def body_e_ref(task: dict, ctx: dict) -> tuple:
    features = rct.delay_states(ctx["cfg"]["log10_concentrations"])
    return rct.e_ref_arrays(features, all_folds(ctx), task["betas"]), dict(state_sha256=rct.state_sha256(features))


def body_d_prep(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x = upstream_states(task, cfg)
    out = rct.d_initial(x, load_fold(ctx, task["k"]), task["beta"], cfg["candidates"]["g_v"], cfg["objective"])
    p, record = rct.special_storage(out["special"])
    init = out["init"]
    arrays = dict(w_c=init["w"], tau_v_init=np.array(init["tau_v"]), special_p=p, f_squared=init["f_squared"])
    return arrays, dict(grid_index=int(init["index"]), tau_v_init=float(init["tau_v"]), special=record, state_sha256=rct.state_sha256(x))


def prep_of(ctx: dict, task: dict) -> tuple:
    """d_prep の結果：C の初期解 init {w, tau_v, index} と D1 の S_C の記録。"""
    arrays, result = read_task(ctx["folder"], task["prep"])
    init = dict(w=arrays["w_c"], tau_v=float(arrays["tau_v_init"]), index=result["grid_index"])
    return init, rct.special_from_storage(arrays["special_p"], result["special"])


def representative_of(ctx: dict, select_id: str):
    """d1_select が D2 へ渡す代表解 {p, standard}。渡さない（ラベルが最適化解・特殊解でない）なら None。"""
    arrays, result = read_task(ctx["folder"], select_id)
    return dict(p=arrays["rep_p"], standard=result["rep_standard"]) if result["passed_to_d2"] else None


def body_d_fit(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x, fold = upstream_states(task, cfg), load_fold(ctx, task["k"])
    init, _ = prep_of(ctx, task)
    representative = None
    if task["kind"] == "d2ab_fit":
        representative = representative_of(ctx, task["select"])
        if representative is None:
            raise ValueError("D1 の代表解が無いのに D2-a・b が作られた")
    p0 = rct.start_point(task["model"], task["start"], init, fold["a_t"], representative)
    points = rct.d_fit(task["model"], x, fold, task["beta"], task["start"], p0, cfg["fit"])
    arrays, records = rct.point_storage(points)
    return arrays, dict(series=rct.series_summary(points), points=records, state_sha256=rct.state_sha256(x))


def fits_of(ctx: dict, fit_ids: dict, skip: tuple) -> dict:
    """{開始点: 系列の点のリスト}（config の開始点の順）。skip の開始点は作られていないので読まない。"""
    fits = {}
    for start, fit_id in fit_ids.items():
        if start not in skip:
            arrays, result = read_task(ctx["folder"], fit_id)
            fits[start] = rct.points_from_storage(arrays, result["points"])
    return fits


def body_d_select(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x, fold = upstream_states(task, cfg), load_fold(ctx, task["k"])
    init, special_c = prep_of(ctx, task)
    if task["kind"] == "d1_select":
        specials, skip = {"S_C": special_c}, ()
    else:
        representative = representative_of(ctx, task["d1_select"])
        _, d1_result = read_task(ctx["folder"], task["d1_select"])
        specials = rct.d2_special_records(x, fold, task["beta"], init, representative, dict(name=d1_result["name"], label=d1_result["label"]))
        skip = () if representative is not None else ("D2-a", "D2-b")
    selection = rct.d_select(task["model"], x, fold, specials, fits_of(ctx, task["fits"], skip), cfg["objective"])
    arrays, result = {}, {k: v for k, v in selection.items() if k not in ("representative", "m_main", "q_main", "m_sens", "q_sens")}
    for name in ("m_main", "q_main", "m_sens", "q_sens"):
        if selection[name] is not None:
            arrays[name] = selection[name]
    result.update(scored_main=selection["q_main"] is not None, scored_sens=selection["q_sens"] is not None, state_sha256=rct.state_sha256(x),
                  specials=[dict(name=n, cost=s["cost"], valid=s["valid"]) for n, s in specials.items()])
    if task["kind"] == "d1_select":
        result.update(passed_to_d2=selection["representative"] is not None, rep_standard=(list(selection["representative"]["standard"])
                                                                                          if selection["representative"] is not None else None))
        if selection["representative"] is not None:
            arrays["rep_p"] = selection["representative"]["p"]
    return arrays, result


BODIES = dict(ac=body_ac, b=body_b, e_ref=body_e_ref, d_prep=body_d_prep, d1_fit=body_d_fit, d2c_fit=body_d_fit, d2ab_fit=body_d_fit,
              d1_select=body_d_select, d2_select=body_d_select)
PREPARED_ALL_FOLDS = ("ac", "b", "e_ref")


def dependency_digest(folder: str, task_id: str) -> str:
    """前提の作業の出力の識別（done.json の outputs の sha256）。作られなかった作業は "作らない"。"""
    path = os.path.join(task_dir(folder, task_id), "done.json")
    return digest(read_json(path)["outputs"]) if os.path.exists(path) else NOT_CREATED


def input_digests(task: dict, folder: str, prepared_sha256: dict) -> dict:
    """作業の入力の sha256：使う prepared のファイルと、前提の作業の出力。"""
    names = sorted(n for n in prepared_sha256 if n.endswith(".npz")) if task["kind"] in PREPARED_ALL_FOLDS else [f"fold{task['k']}.npz"]
    inputs = {f"prepared/{name}": prepared_sha256[name] for name in names}
    inputs.update({f"task/{d}": dependency_digest(folder, d) for d in task["depends_on"]})
    return inputs


def claim(directory: str) -> None:
    """作業のフォルダを作る。aborted_* 以外の中身が既にあれば止まる（保存の衝突）。"""
    os.makedirs(directory, exist_ok=True)
    leftover = [e for e in os.listdir(directory) if not e.startswith("aborted_")]
    if leftover:
        raise FileExistsError(f"{directory} に既に中身がある: {leftover}")


def failure_record(error: BaseException, kind: str) -> dict:
    record = dict(kind=kind, type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    if isinstance(error, vf.NonFiniteError):
        record.update(start=error.start, evaluation=error.evaluation, concentration=error.concentration, frame=error.frame, quantity=error.quantity)
    return record


def worker_init() -> None:
    global _LIMITS
    _LIMITS = threadpoolctl.threadpool_limits(limits=1)


def run_task(task: dict, ctx: dict) -> dict:
    """ワーカー：1 つの作業を実行し、tasks/<ID>/ にだけ書く。例外は failed.json に記録して状態を返す（続きの作業を決めるのは主）。"""
    directory = task_dir(ctx["folder"], task["id"])
    claim(directory)
    started, clock = time.time(), time.perf_counter()
    try:
        inputs = input_digests(task, ctx["folder"], ctx["prepared_sha256"])
        arrays, result = BODIES[task["kind"]](task, ctx)
        write_npz(os.path.join(directory, "arrays.npz"), arrays)
        write_json(os.path.join(directory, "result.json"), result)
        outputs = {name: data.file_sha256(os.path.join(directory, name)) for name in ("arrays.npz", "result.json")}
        info = [dict(user_api=i["user_api"], internal_api=i["internal_api"], num_threads=i["num_threads"]) for i in threadpoolctl.threadpool_info()]
        write_json(os.path.join(directory, "done.json"),
                   dict(task_id=task["id"], task_sha256=digest(task), inputs=inputs, outputs=outputs, code_sha256=ctx["meta"]["code"], versions=ctx["meta"]["versions"],
                        state_sha256=result.get("state_sha256"), pid=os.getpid(), started_unix=started, ended_unix=time.time(),
                        seconds=time.perf_counter() - clock, threads=info, **memory()))
        return dict(id=task["id"], status="done")
    except vf.NonFiniteError as error:
        write_json(os.path.join(directory, "failed.json"), failure_record(error, "nonfinite"))
        return dict(id=task["id"], status="nonfinite")
    except Exception as error:
        write_json(os.path.join(directory, "failed.json"), failure_record(error, "exception"))
        return dict(id=task["id"], status="failed")


# ================================================================ 主：状態・再開・進み具合
def verify_done(task: dict, folder: str, meta: dict, prepared_sha256: dict) -> None:
    """done.json が今の作業の定義・入力・コード・版・出力ファイルと一致することを確かめる。違えば止まる（再利用しない、記録を直す手段も無い）。"""
    directory = task_dir(folder, task["id"])
    done = read_json(os.path.join(directory, "done.json"))
    problems = []
    if done["task_sha256"] != digest(task):
        problems.append("作業の定義")
    if done["inputs"] != input_digests(task, folder, prepared_sha256):
        problems.append("入力")
    if done["code_sha256"] != meta["code"] or done["versions"] != meta["versions"]:
        problems.append("コードか版")
    if any(data.file_sha256(os.path.join(directory, name)) != sha for name, sha in done["outputs"].items()):
        problems.append("出力ファイル")
    if problems:
        raise ValueError(f"{task['id']} の done.json が記録と一致しない: {problems}")


def move_aside(folder: str, task_id: str, attempt: int) -> bool:
    """done の無い作業の途中の結果（failed.json も）を tasks/<ID>/aborted_<試行>/ へ移す。移したら True。"""
    directory = task_dir(folder, task_id)
    if not os.path.isdir(directory):
        return False
    entries = [e for e in os.listdir(directory) if not e.startswith("aborted_")]
    if not entries:
        return False
    target = os.path.join(directory, f"aborted_{attempt}")
    os.makedirs(target)
    for entry in entries:
        os.replace(os.path.join(directory, entry), os.path.join(target, entry))
    return True


def check_shared_state(registry: dict, task: dict, folder: str) -> str:
    """必須の整合性の検査：同じ h（同じ入力・行列 seed・ハイパーパラメータ・初期状態 x₋₁ = 0）の上流の状態の sha256 が、A・C・D の全ての作業で同じか。
    registry {h: dict(sha256, first_task, n_tasks, mismatches)} を更新する。返り値：不一致・記録の欠けの説明（無ければ ""）。対象外の作業は何もしない。"""
    if task["kind"] not in SHARED_STATE_KINDS:
        return ""
    sha = read_json(os.path.join(task_dir(folder, task["id"]), "done.json")).get("state_sha256")
    entry = registry.setdefault(str(task["h"]), dict(sha256=sha, first_task=task["id"], n_tasks=0, mismatches=[]))
    entry["n_tasks"] += 1
    if sha is None:
        problem = f"{task['id']} に上流の状態の sha256 が無い"
    elif sha != entry["sha256"]:
        problem = f"h {task['h']} の上流の状態が {entry['first_task']} と {task['id']} で違う"
    else:
        return ""
    entry["mismatches"].append(dict(task=task["id"], sha256=sha, problem=problem))
    return problem


def shared_state_registry(plan: list, states: dict, folder: str) -> tuple:
    """完了済みの作業から registry を作る（再開の始め）。返り値：(registry, 問題のリスト)。"""
    registry, problems = {}, []
    for t in plan:
        if states[t["id"]] == DONE:
            problem = check_shared_state(registry, t, folder)
            if problem:
                problems.append(problem)
    return registry, problems


def initial_states(plan: list, folder: str, meta: dict, prepared_sha256: dict, attempt: int) -> tuple:
    """作業の状態と注記。done.json があって記録と一致する作業は完了（再利用）、done の無い作業は途中の結果を移して未着手。"""
    states, notes = {}, {}
    for t in plan:
        if os.path.exists(os.path.join(task_dir(folder, t["id"]), "done.json")):
            verify_done(t, folder, meta, prepared_sha256)
            states[t["id"]] = DONE
        else:
            states[t["id"]] = PENDING
            if move_aside(folder, t["id"], attempt):
                notes[t["id"]] = f"前の試行の途中の結果を aborted_{attempt}/ へ移した"
    return states, notes


def settle(plan: list, states: dict, notes: dict, folder: str) -> None:
    """条件つきの作業（D2-a・b）の「作らない」と、前提の失敗による「前提の失敗で未着手」を決める（plan は依存の順）。"""
    for t in plan:
        if states[t["id"]] != PENDING:
            continue
        if any(states[d] in FAILED_STATES for d in t["depends_on"]):
            states[t["id"]] = BLOCKED
        elif "requires" in t and states[t["requires"]["task"]] == DONE:
            _, result = read_task(folder, t["requires"]["task"])
            if not result[t["requires"]["key"]]:
                states[t["id"]] = NOT_CREATED
                notes[t["id"]] = f"D1 の代表解のラベルが {result['label']}（最適化解・特殊解でない）ので作らない"


def ready_tasks(plan: list, states: dict) -> list:
    return [t for t in plan if states[t["id"]] == PENDING and all(states[d] in (DONE, NOT_CREATED) for d in t["depends_on"])]


def read_attempts(folder: str) -> list:
    """attempts.jsonl の行（試行の開始・終了の記録）。"""
    path = os.path.join(folder, "attempts.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def previous_elapsed(folder: str) -> float:
    """前の試行までの壁時計の合計（終了の記録が無い試行は、progress.csv の最後の時刻まで）。"""
    events = read_attempts(folder)
    progress_path = os.path.join(folder, "progress.csv")
    progress = pd.read_csv(progress_path) if os.path.exists(progress_path) else None
    total = 0.0
    for start in (e for e in events if e["event"] == "start"):
        end = next((e for e in events if e["event"] == "end" and e["attempt"] == start["attempt"]), None)
        if end is not None:
            total += end["elapsed"]
        elif progress is not None and (progress.attempt == start["attempt"]).any():
            total += float(progress[progress.attempt == start["attempt"]].unix.max()) - start["unix"]
    return total


def append_line(path: str, text: str) -> None:
    with open(path, "a") as f:
        f.write(text + "\n")
        f.flush()


class Progress:
    """progress.csv：作業の開始・終了のたびに 1 行（同時に動いているプロセスの数を含む）。主だけが書く。"""

    def __init__(self, folder: str, attempt: int, states: dict):
        self.path, self.attempt, self.states, self.start = os.path.join(folder, "progress.csv"), attempt, states, time.time()
        if not os.path.exists(self.path):
            append_line(self.path, "attempt,unix,elapsed_s,event,task,n_running,n_done,n_total")

    def log(self, event: str, task_id: str, n_running: int) -> None:
        now = time.time()
        n_done = sum(s == DONE for s in self.states.values())
        append_line(self.path, f"{self.attempt},{now:.3f},{now - self.start:.3f},{event},{task_id},{n_running},{n_done},{len(self.states)}")


# ================================================================ 主：実行
def stop_reason(stop: dict, started: float, before: float, limit: float):
    """止める理由（無ければ None）：SIGTERM、累計の壁時計の上限。"""
    if stop["sigterm"]:
        return INTERRUPTED
    if before + time.time() - started >= limit:
        return TIMED_OUT
    return None


def kill_children() -> None:
    for process in multiprocessing.active_children():
        process.kill()


def collect(done_futures: set, inflight: dict, states: dict, notes: dict, progress: Progress, folder: str, plan_by_id: dict, registry: dict) -> str:
    """終わった作業の結果を状態に反映し、完了した作業の共有状態を検査する。返り値：異常終了なら CRASHED、非有限値なら NONFINITE、共有状態の不一致なら INCONSISTENT、他は ""。"""
    flag = ""
    for future in done_futures:
        task_id = inflight.pop(future)
        try:
            outcome = future.result()
        except BrokenProcessPool:
            states[task_id] = CRASHED
            flag = CRASHED
            progress.log("crashed", task_id, len(inflight))
            continue
        states[task_id] = dict(done=DONE, failed=FAILED, nonfinite=NONFINITE)[outcome["status"]]
        if outcome["status"] == "nonfinite":
            flag = flag or NONFINITE
        if outcome["status"] == "done" and check_shared_state(registry, plan_by_id[task_id], folder):
            notes[task_id] = registry[str(plan_by_id[task_id]["h"])]["mismatches"][-1]["problem"]
            flag = flag or INCONSISTENT
        if outcome["status"] != "done":
            notes[task_id] = read_json(os.path.join(task_dir(folder, task_id), "failed.json"))["message"]
        progress.log(outcome["status"], task_id, len(inflight))
    return flag


def run_attempt(folder: str, cfg: dict, plan: list, states: dict, notes: dict, ctx: dict, attempt: int, stop: dict, before: float,
                registry: dict, flag: str) -> str:
    """1 回の試行。作業の依存を管理しながら、ワーカーへ前提のそろった作業を渡す（実行中は最大 processes 個）。返り値：試行の結果。
    非有限値・共有状態の不一致・ワーカーの異常終了では、新しい作業を渡さない（flag。始めから INCONSISTENT なら何も渡さない）。"""
    progress = Progress(folder, attempt, states)
    started = time.time()
    plan_by_id = {t["id"]: t for t in plan}
    executor = ProcessPoolExecutor(max_workers=cfg["processes"], mp_context=multiprocessing.get_context("spawn"), initializer=worker_init)
    inflight, reason = {}, None
    while True:
        settle(plan, states, notes, folder)
        reason = stop_reason(stop, started, before, cfg["limit_seconds"])
        if reason or flag in (CRASHED, NONFINITE, INCONSISTENT) and not inflight:
            break
        for t in ([] if flag else ready_tasks(plan, states)):
            if len(inflight) >= cfg["processes"]:
                break
            states[t["id"]] = RUNNING
            inflight[executor.submit(run_task, t, ctx)] = t["id"]
            progress.log("start", t["id"], len(inflight))
        if not inflight:
            break
        finished, _ = wait(list(inflight), timeout=0.2, return_when=FIRST_COMPLETED)
        flag = collect(finished, inflight, states, notes, progress, folder, plan_by_id, registry) or flag
        if flag == CRASHED:
            reason = CRASHED
            break
    if reason:
        kill_children()
    executor.shutdown(wait=True, cancel_futures=True)
    for task_id in inflight.values():
        finished_before_stop = os.path.exists(os.path.join(task_dir(folder, task_id), "done.json"))     # 止める直前に完了していた作業は完了として数える
        states[task_id] = DONE if finished_before_stop else reason     # 実行中の作業が残るのは reason があるときだけ
    settle(plan, states, notes, folder)
    return reason or flag or ("失敗の作業あり" if any(s in FAILED_STATES for s in states.values()) else COMPLETE)


def execute(folder: str, config_path: str, cfg: dict, plan: list, meta: dict, prepared_sha256: dict) -> str:
    """試行を 1 回行い、記録（attempts.jsonl・tasks_attempt<n>.csv）を残す。全作業が完了したときだけ最終の集計を書く。返り値：試行の結果。"""
    path = os.path.join(folder, "attempts.jsonl")
    attempt = len([e for e in read_attempts(folder) if e["event"] == "start"]) + 1
    before = previous_elapsed(folder)
    states, notes = initial_states(plan, folder, meta, prepared_sha256, attempt)
    registry, problems = shared_state_registry(plan, states, folder)
    started = time.time()
    append_line(path, json.dumps(dict(attempt=attempt, event="start", unix=started, iso=datetime.now(check_folder.JST).isoformat(timespec="seconds"),
                                      reused=sum(s == DONE for s in states.values()), limit_seconds=cfg["limit_seconds"], elapsed_before=before,
                                      config_path=config_path, config_sha256=data.file_sha256(config_path), shared_state_problems=problems), ensure_ascii=False))
    stop = dict(sigterm=False)
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.update(sigterm=True))
    ctx = dict(folder=folder, cfg=cfg, meta=meta, prepared_sha256=prepared_sha256)
    try:
        outcome = run_attempt(folder, cfg, plan, states, notes, ctx, attempt, stop, before, registry, INCONSISTENT if problems else "")
    finally:
        signal.signal(signal.SIGTERM, previous)
    append_line(path, json.dumps(dict(attempt=attempt, event="end", unix=time.time(), elapsed=time.time() - started, outcome=outcome,
                                      counts=pd.Series(list(states.values())).value_counts().to_dict()), ensure_ascii=False))
    agg.tasks_table(folder, plan, states, notes).to_csv(os.path.join(folder, f"tasks_attempt{attempt}.csv"), index=False)
    write_json(os.path.join(folder, f"shared_state_attempt{attempt}.json"),
               dict(outcome=outcome, consistent=not any(e["mismatches"] for e in registry.values()), by_h=registry,
                    note="同じ h の上流の状態（float64、(濃度, 時間 600, 特徴)、C の順）の sha256 が A・C・D の作業で同じか。不一致は整合性の誤りで、最終の selection は作らない"))
    if outcome == COMPLETE:
        u, u_b = candidate_points(cfg)
        agg.write_final(folder, cfg, plan, states, notes, u, u_b, meta)
    return outcome


# ================================================================ 入口
def set_status(folder: str, status: str) -> None:
    """日付フォルダ・検証フォルダの README の状態を書き換える（実行フォルダのパスから日付・検証名・時刻を取る）。"""
    run_folder_path = os.path.normpath(folder)
    group_folder = os.path.dirname(run_folder_path)
    day_folder = os.path.dirname(group_folder)
    run = os.path.basename(run_folder_path)
    row = dict(time=f"{run[0:2]}:{run[2:4]}:{run[4:6]}", purpose=PURPOSE)
    check_folder.record(day_folder, group_folder, os.path.basename(group_folder), run, row, status)


def start_run(folder: str, config_path: str, cfg: dict, plan: list, meta: dict) -> dict:
    """新しい実行フォルダに、config の写し・コードの sha256・環境・作業の一覧を保存し、準備を行う。返り値：prepared の sha256。"""
    write_json(os.path.join(folder, "config.json"), cfg)
    write_json(os.path.join(folder, "meta.json"), meta)
    pd.DataFrame(dict(file=list(meta["code"]) + list(meta["inputs"]), sha256=list(meta["code"].values()) + list(meta["inputs"].values()))).to_csv(
        os.path.join(folder, "code_sha256.csv"), index=False)
    write_json(os.path.join(folder, "environment.json"), dict(meta["versions"], executable=sys.executable, cpu_count=os.cpu_count(), processes=cfg["processes"],
                                                            worker_threads="OMP・OPENBLAS・MKL = 1、threadpool_limits(1)", plan_counts=plan_counts(plan),
                                                            n_tasks=len(plan)))
    write_json(os.path.join(folder, "plan.json"), plan)
    pd.DataFrame(plan).assign(depends_on=lambda t: t["depends_on"].map(";".join)).to_csv(os.path.join(folder, "plan.csv"), index=False)
    prepared = prepare(folder, cfg)
    write_json(os.path.join(folder, "prepared_sha256.json"), prepared)
    return prepared


def resume_run(folder: str, meta: dict, plan: list) -> dict:
    """再開：実行フォルダの記録（入力・コード・版・作業の一覧）が今と 1 つでも違えば止まる。返り値：prepared の sha256。"""
    saved = read_json(os.path.join(folder, "meta.json"))
    changed = differences(saved, meta)
    if changed:
        raise ValueError(f"実行フォルダの記録と違うので再開しない: {changed}")
    if digest(read_json(os.path.join(folder, "plan.json"))) != digest(plan):
        raise ValueError("作業の一覧が実行フォルダの記録と違うので再開しない")
    prepared = read_json(os.path.join(folder, "prepared_sha256.json"))
    if {name: data.file_sha256(os.path.join(folder, "prepared", name)) for name in prepared} != prepared:
        raise ValueError("prepared/ のファイルが記録と違うので再開しない")
    return prepared


def main(config_path: str, resume=None) -> int:
    cfg = load_config(config_path)
    check_record_cv(cfg)
    rt.check_validated_code(cfg["validated_code"])
    u, u_b = candidate_points(cfg)
    plan = build_plan(cfg, u, u_b)
    meta = current_meta(config_path, cfg)
    if resume is None:
        with run_folder("record_cv_inner", PURPOSE) as folder:
            print("結果フォルダ:", folder, flush=True)
            prepared = start_run(folder, config_path, cfg, plan, meta)
            outcome = execute(folder, config_path, cfg, plan, meta, prepared)
    else:
        folder = resume
        print("再開:", folder, flush=True)
        prepared = resume_run(folder, meta, plan)
        set_status(folder, "実行中（再開）")
        try:
            outcome = execute(folder, config_path, cfg, plan, meta, prepared)
        except BaseException:
            set_status(folder, "失敗")
            raise
    set_status(folder, "完了" if outcome == COMPLETE else outcome)
    print(folder, outcome)
    return 0 if outcome == COMPLETE else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1:
        sys.exit(main(args[0]))
    if len(args) == 3 and args[1] == "--resume":
        sys.exit(main(args[0], args[2]))
    raise SystemExit("使い方: python record_cv_inner.py <config> [--resume <結果フォルダ>]")
