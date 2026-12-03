"""記録単位 CV の展開：残りの外側 fold（5 分割セット × 4 fold から既存の (1,1) を除いた 19 fold）の内側選択・外側の再学習・凍結を、fold を 1 つずつ順に実行する。
docs/v_record_cv_expansion_plan.md（0 節の決定、10 節の実行の仕様、11 節の critic の指摘と対応）。

fold ごと：record_cv_inner.py → selection.json の sha256 を記録 → record_cv_outer_refit.py → 凍結の manifest（freeze_manifest.json）の sha256 を記録。採点はしない。
各段は別のプロセス（サブプロセス）で起動し、その段の終了コードと結果フォルダの状態（attempts.jsonl の最後の試行の結果、selection.json・freeze_manifest.json とその sha256）を読む。
各段の結果フォルダは、各スクリプトが自分の run_folder で作る（既存の形のまま）。この展開の結果フォルダには、台帳・manifest・fold ごとの config・各段の標準出力のログを置く。

fold ごとの config は、configs/record_cv_inner.json・configs/record_cv_outer.json（sha256 を config に書いて照合する）から、split（分割セット・外側 fold・分割 seed = 2026112310 + 分割セット）と、
外側用の selection・inner_run、各段の limit_seconds だけを変えて決定的に作る。科学的な仕様（データ・候補・seed・採点・当てはめ・並列の数）は既存の config と同じ値で、manifest に digest を記録する。

予算（壁時計）：fold の予算（内側と再学習の累計）と全体の予算（追加 19 fold の稼働中の累計。停止中は数えず、再開で引き継ぐ）。
累計は、この管理処理の壁時計（wall_clock）で数える。準備・照合・段の起動・待機・検査・凍結の記録を含む（2026-11-24、利用者の指示）。
  全体：main の開始から終了まで（各実行の稼働中の和。台帳の wall_seconds_total）。fold：その fold を進めている間（台帳の folds.<fold>.wall_seconds）。
  台帳は段の待機中にも HEARTBEAT_SECONDS ごとに保存する（管理処理が SIGKILL などで落ちたときに失う時間は、最後の保存からの分だけ）。
  各段の試行の記録（attempts.jsonl）の累計は内訳（attempt_seconds）で、予算の判定には使わない。
各段の limit_seconds = その段の試行の累計 + min(fold の残り, 全体の残り)（段の中の上限は予備）。段の実行中に管理処理の残りが 0 未満になれば、管理処理が段に SIGTERM を送って止める。
上限は実行の設定で、再利用の照合から外れている（延長は config の値を変えて --resume。自動では延長しない）。
停止：fold の予算・全体の予算の上限、非有限値、共有状態の不一致、ハッシュの不一致、ワーカーの異常終了、各段の異常終了のどれでも、台帳を保存して全体を止める（次の fold へ進まない）。
止めた fold は「未完了」（推定の未達とは別）。SIGTERM は子のプロセスへ送り、未完了を記録する。止めるかどうかは台帳の実行状態だけで決め、得点には触れない。

台帳（freeze_ledger.json と freeze_ledger_sha256.txt）：fold ごとに状態・理由・内側と再学習の結果フォルダ・selection と凍結の manifest の sha256・モデルごとの選択失敗・開封の状況、
使ったコードの sha256 と、既存の (1,1) のコード版との違い。(1,1) は既存のフォルダとハッシュを照合して「開封済み」で載せ、やり直さない。

採点（別の承認の後）：台帳の sha256 を引数に取り、台帳が最終（全 fold が完了か未完了）で sha256 が一致するときだけ、完了した追加 fold を record_cv_outer_score.py で採点する。
(1,1) は採点し直さず、既存の採点を使う。それより前に、追加 fold の外側評価を読む経路は無い。

出力：config.json、expansion_manifest.json、freeze_ledger.json・freeze_ledger_sha256.txt、configs/（各段に渡した config）、logs/（各段の標準出力）、attempts.jsonl、REPORT.md。
使い方：python record_cv_expansion.py configs/record_cv_expansion.json
        python record_cv_expansion.py configs/record_cv_expansion.json --resume results/YYYY-MM-DD/record_cv_expansion/HHMMSS
        python record_cv_expansion.py score results/YYYY-MM-DD/record_cv_expansion/HHMMSS <台帳の sha256>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import scipy

import record_cv_inner as ri
import record_cv_outer_refit as refit
import record_cv_outer_score as score_script
import record_cv_timing as rt
from awa_vca import check_folder, data
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の展開（残りの外側 fold の内側選択・外側の再学習・凍結。採点はしない）"
SCORE_PURPOSE = "記録単位 CV の展開の採点（台帳が最終のときだけ、完了した追加 fold の凍結を採点する）"
REPO = os.path.dirname(os.path.abspath(__file__))
STAGES = dict(inner="record_cv_inner.py", refit="record_cv_outer_refit.py")
# 集計（record_cv_expansion_aggregate.py）は含めない：学習の実行中に固定するコードと、採点後の集計のコードの版を分ける（集計は自分の sha256 を出力に記録する）
CODE_FILES = list(dict.fromkeys(["record_cv_expansion.py"] + ri.CODE_FILES + refit.CODE_FILES + score_script.CODE_FILES))
SHARED_KEYS = tuple(k for k in refit.SAME_AS_INNER if k != "split") + ("processes",)    # 内側・外側・展開の config で同じ値のキー（split は fold ごとに違う）
NOT_STARTED, RUNNING, COMPLETE, UNFINISHED = "未着手", "実行中", "完了", "未完了"
FINAL_STATES = (COMPLETE, UNFINISHED)
OPENED, UNOPENED = "開封済み", "未開封"
LEDGER, LEDGER_SHA = "freeze_ledger.json", "freeze_ledger_sha256.txt"
HEARTBEAT_SECONDS = 30.0          # 段の待機中に台帳（壁時計の累計）を保存する間隔
TERM_GRACE_SECONDS = 600.0        # 段に SIGTERM を送ってから、終わらなければ SIGKILL するまでの猶予


# ================================================================ config・manifest
def load_config(path: str) -> dict:
    """展開の config を読み、内側・外側の既存の config の sha256、fold の一覧、予算を確かめる。違えば止める。"""
    cfg = ri.read_json(path)
    for name in ("inner_config", "outer_config"):
        if data.file_sha256(cfg[name]["path"]) != cfg[name]["sha256"]:
            raise ValueError(f"config の {name} の sha256 が、{cfg[name]['path']} と違う")
    folds = fold_list(cfg)
    if len(set(folds)) != len(folds) or tuple(cfg["existing"]["fold"]) in folds:
        raise ValueError("fold の一覧が重複しているか、既存の fold を含む")
    if any(not cfg[k] > 0 for k in ("fold_limit_seconds", "total_limit_seconds", "processes")):
        raise ValueError("予算とプロセス数は正の値")
    return cfg


def fold_list(cfg: dict) -> list:
    """追加の fold [(分割セット, 外側 fold)]（実行の順）。"""
    return [tuple(f) for f in cfg["folds"]]


def fold_key(fold: tuple) -> str:
    return f"{fold[0]}-{fold[1]}"


def read_bases(cfg: dict) -> dict:
    """内側・外側の既存の config。SHARED_KEYS の値が内側・外側・展開の config で同じことを確かめる。"""
    bases = dict(inner=ri.read_json(cfg["inner_config"]["path"]), outer=ri.read_json(cfg["outer_config"]["path"]))
    different = [k for k in SHARED_KEYS if bases["inner"][k] != bases["outer"][k]]
    if different or bases["inner"]["processes"] != cfg["processes"]:
        raise ValueError(f"内側・外側・展開の config の科学的な仕様が違う: {different}、processes {cfg['processes']}")
    return bases


def split_of(cfg: dict, fold: tuple) -> dict:
    return dict(split_set=fold[0], outer_fold=fold[1], split_seed=cfg["split_seed_base"] + fold[0])


def design_text(fold: tuple, stage: str) -> str:
    return (f"記録単位 CV の展開（分割セット {fold[0]}・外側 fold {fold[1]} の{stage}）。docs/v_record_cv_expansion_plan.md。"
            "科学的な仕様は configs/record_cv_inner.json・configs/record_cv_outer.json と同じ値で、split だけが違う。")


def inner_config(cfg: dict, bases: dict, fold: tuple, limit_seconds) -> dict:
    return dict(bases["inner"], design=design_text(fold, "内側"), split=split_of(cfg, fold), limit_seconds=limit_seconds)


def outer_config(cfg: dict, bases: dict, fold: tuple, inner_folder: str, selection_sha256: str, limit_seconds) -> dict:
    selection = dict(path=os.path.join(inner_folder, "selection.json"), sha256=selection_sha256)
    return dict(bases["outer"], design=design_text(fold, "外側の再学習"), split=split_of(cfg, fold), selection=selection, inner_run=inner_folder,
                limit_seconds=limit_seconds)


def current_code() -> dict:
    return {f: data.file_sha256(f) for f in CODE_FILES}


def build_manifest(cfg: dict, bases: dict) -> dict:
    """展開の manifest（決定的。予算は入れない）：既存 config の sha256、共通の科学的な仕様の digest、fold ごとの split と内側 config の digest、既存 fold の参照、コード、版。"""
    folds = [dict(fold=fold_key(f), **split_of(cfg, f), inner_science_digest=ri.digest(ri.scientific_config(inner_config(cfg, bases, f, None)))) for f in fold_list(cfg)]
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    return dict(inner_config=cfg["inner_config"], outer_config=cfg["outer_config"], shared_keys=list(SHARED_KEYS),
                shared_science_digest=ri.digest({k: bases["inner"][k] for k in SHARED_KEYS}), split_seed_base=cfg["split_seed_base"], processes=cfg["processes"],
                folds=folds, existing=cfg["existing"], allowed_code_changes=cfg["allowed_code_changes"], science_unchanged_tests=cfg["science_unchanged_tests"],
                code=current_code(), versions=versions)


def manifest_differences(saved: dict, current: dict) -> list:
    return [k for k in sorted(set(saved) | set(current)) if saved.get(k) != current.get(k)]


# ================================================================ 既存の fold (1,1)
def read_sha(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def check_existing(cfg: dict) -> dict:
    """既存の (1,1) の結果フォルダを config のハッシュと照合する（やり直さない）。返り値：台帳の (1,1) の記録とコード版（3 段の meta から）。"""
    e = cfg["existing"]
    selection, freeze = os.path.join(e["inner_run"], "selection.json"), os.path.join(e["refit_run"], "freeze_manifest.json")
    if data.file_sha256(selection) != e["selection_sha256"] or read_sha(os.path.join(e["inner_run"], "selection_sha256.txt")) != e["selection_sha256"]:
        raise ValueError("既存の (1,1) の selection.json の sha256 が config の記録と違う")
    if data.file_sha256(freeze) != e["freeze_manifest_sha256"] or read_sha(os.path.join(e["refit_run"], "freeze_sha256.txt")) != e["freeze_manifest_sha256"]:
        raise ValueError("既存の (1,1) の freeze_manifest.json の sha256 が config の記録と違う")
    manifest = ri.read_json(freeze)
    changed = [n for n, sha in manifest["files"].items() if data.file_sha256(os.path.join(e["refit_run"], n)) != sha]
    score_meta = ri.read_json(os.path.join(e["score_run"], "meta.json"))
    if changed or manifest["selection"]["sha256"] != e["selection_sha256"] or score_meta["manifest_sha256"] != e["freeze_manifest_sha256"]:
        raise ValueError(f"既存の (1,1) の凍結・採点の記録が config と合わない: {changed}")
    if not os.path.exists(os.path.join(e["score_run"], "summary.csv")):
        raise ValueError("既存の (1,1) の採点の summary.csv が無い")
    inner_meta = ri.read_json(os.path.join(e["inner_run"], "meta.json"))
    return dict(code=merged_code([inner_meta["code"], manifest["code"], score_meta["code"]]), failures=refit.selection_failures(ri.read_json(selection)),
                states=state_hashes(e["inner_run"]))


def merged_code(codes: list) -> dict:
    """段ごとのコードの sha256 を 1 つにまとめる。同じファイルで段の間に違う値があれば止める。"""
    merged = {}
    for code in codes:
        for name, sha in code.items():
            if merged.setdefault(name, sha) != sha:
                raise ValueError(f"(1,1) の段の間で {name} の sha256 が違う")
    return merged


def state_hashes(folder: str) -> dict:
    """段の結果フォルダの最後の試行の shared_state_attempt<n>.json から {h: 上流の状態の sha256}（同じ h の状態は学習集合に依らず決定的）。"""
    n = len([e for e in ri.read_attempts(folder) if e["event"] == "start"])
    return {h: entry["sha256"] for h, entry in ri.read_json(os.path.join(folder, f"shared_state_attempt{n}.json"))["by_h"].items()}


def compare_code(old: dict, new: dict, allowed: list) -> dict:
    """{ファイル: (1,1) の sha256・今の sha256・変わったか}。許可したファイル以外が (1,1) から変わっていれば止める。"""
    table = {f: dict(fold_1_1=old.get(f), current=new.get(f), changed=f in old and old[f] != new.get(f)) for f in sorted(set(old) | set(new))}
    unexpected = [f for f, row in table.items() if row["changed"] and f not in allowed]
    if unexpected:
        raise ValueError(f"(1,1) のコード版から、許可していないファイルが変わっている: {unexpected}")
    return table


# ================================================================ 台帳
def new_stage() -> dict:
    return dict(folder=None, config=None, launches=[], result_sha256=None, attempt_seconds=0.0)


def new_entry(cfg: dict, fold: tuple) -> dict:
    return dict(**split_of(cfg, fold), state=NOT_STARTED, reason=None, reused=False, opened=UNOPENED, inner=new_stage(), refit=new_stage(), selection_failures={},
                score_folder=None, wall_seconds=0.0, attempt_seconds=0.0)


def existing_entry(cfg: dict, existing: dict) -> dict:
    e = cfg["existing"]
    inner = dict(new_stage(), folder=e["inner_run"], result_sha256=e["selection_sha256"])
    refit_stage = dict(new_stage(), folder=e["refit_run"], result_sha256=e["freeze_manifest_sha256"])
    return dict(new_entry(cfg, tuple(e["fold"])), state=COMPLETE, reused=True, opened=OPENED, inner=inner, refit=refit_stage, selection_failures=existing["failures"],
                score_folder=e["score_run"], note="既存の結果（やり直さない）。ハッシュは config と照合済み。採点は既存の結果を使い、見た後なので開封済み")


def new_ledger(cfg: dict, manifest: dict, existing: dict) -> dict:
    code_table = compare_code(existing["code"], manifest["code"], cfg["allowed_code_changes"])
    entries = {fold_key(tuple(cfg["existing"]["fold"])): existing_entry(cfg, existing)}
    entries.update({fold_key(f): new_entry(cfg, f) for f in fold_list(cfg)})
    return dict(fold_order=list(entries), folds=entries, code=manifest["code"], code_vs_fold_1_1=code_table, state_sha256_by_h=existing["states"], allowed_code_changes=cfg["allowed_code_changes"],
                science_unchanged_tests=cfg["science_unchanged_tests"], budgets=dict(fold_limit_seconds=cfg["fold_limit_seconds"], total_limit_seconds=cfg["total_limit_seconds"]),
                wall_seconds_total=0.0, attempt_seconds_total=0.0,
                budget_basis="管理処理の壁時計（準備・起動・待機・検査・凍結を含む稼働中の累計。停止中は含まない）。attempt_seconds は各段の試行の記録からの内訳")


def stage_seconds(stage: dict) -> float:
    """段の試行の累計（attempts.jsonl から。止めた試行は progress.csv の最後の時刻まで）。内訳と、段に渡す limit_seconds に使う。予算の判定には使わない。"""
    return ri.previous_elapsed(stage["folder"]) if stage["folder"] else 0.0


def fold_attempt_seconds(entry: dict) -> float:
    return sum(stage_seconds(entry[s]) for s in STAGES)


# ---------------------------------------------------------------- 管理処理の壁時計（予算の判定）
def wall_clock() -> float:
    """管理処理の壁時計（秒、単調）。テストでは差し替える。"""
    return time.monotonic()


def new_clock(total_before: float) -> dict:
    """この実行の時計：started（この実行の開始）、total_before（前の実行までの全体の累計）、稼働中の fold とその開始・それまでの累計。"""
    return dict(started=wall_clock(), total_before=total_before, fold=None, fold_started=None, fold_before=0.0)


def total_wall(run: dict) -> float:
    """全体の累計 = 前の実行までの累計 + この実行の開始からの経過（準備・照合を含む）。"""
    return run["clock"]["total_before"] + wall_clock() - run["clock"]["started"]


def fold_wall(run: dict, key: str) -> float:
    """fold の累計 = その fold を進めていた時間の和（稼働中なら今の分を足す）。"""
    clock = run["clock"]
    if clock["fold"] == key:
        return clock["fold_before"] + wall_clock() - clock["fold_started"]
    return run["ledger"]["folds"][key]["wall_seconds"]


def save_ledger(run: dict) -> None:
    """台帳と、その sha256（freeze_ledger_sha256.txt）を保存する（一時ファイル → os.replace）。壁時計の累計と、試行の累計（内訳）を数え直す。"""
    ledger = run["ledger"]
    for key, entry in ledger["folds"].items():
        if not entry["reused"]:
            for s in STAGES:
                entry[s]["attempt_seconds"] = stage_seconds(entry[s])
            entry["attempt_seconds"] = fold_attempt_seconds(entry)
            entry["wall_seconds"] = fold_wall(run, key)
    ledger["attempt_seconds_total"] = sum(e["attempt_seconds"] for e in ledger["folds"].values() if not e["reused"])
    ledger["wall_seconds_total"] = total_wall(run)
    ledger["budgets"] = dict(fold_limit_seconds=run["cfg"]["fold_limit_seconds"], total_limit_seconds=run["cfg"]["total_limit_seconds"])
    path = os.path.join(run["folder"], LEDGER)
    ri.write_json(path, ledger)
    with open(os.path.join(run["folder"], LEDGER_SHA + ".tmp"), "w") as f:
        f.write(data.file_sha256(path) + "\n")
    os.replace(os.path.join(run["folder"], LEDGER_SHA + ".tmp"), os.path.join(run["folder"], LEDGER_SHA))


def read_ledger(folder: str, sha256=None) -> dict:
    """台帳を読む。freeze_ledger_sha256.txt と、sha256（引数があれば）に一致しなければ止める。"""
    path = os.path.join(folder, LEDGER)
    actual = data.file_sha256(path)
    if read_sha(os.path.join(folder, LEDGER_SHA)) != actual or (sha256 is not None and sha256 != actual):
        raise ValueError("台帳の sha256 が、freeze_ledger_sha256.txt か引数と違う")
    return ri.read_json(path)


def verify_ledger_files(ledger: dict) -> None:
    """台帳に記録した selection.json・freeze_manifest.json の sha256 が、今のファイルと同じことを確かめる。違えば止める。"""
    names = dict(inner="selection.json", refit="freeze_manifest.json")
    bad = [f"{key}:{s}" for key, e in ledger["folds"].items() for s in STAGES
           if e[s]["result_sha256"] is not None and data.file_sha256(os.path.join(e[s]["folder"], names[s])) != e[s]["result_sha256"]]
    if bad:
        raise ValueError(f"台帳のハッシュと今のファイルが違う（ハッシュの不一致）: {bad}")


# ================================================================ 段の実行（サブプロセス）
def stage_command(script: str, config_path: str, resume) -> list:
    return [sys.executable, os.path.join(REPO, script), config_path] + (["--resume", resume] if resume else [])


def folder_from_log(log: str):
    """段の標準出力の「結果フォルダ: <パス>」の行。まだ無ければ None。"""
    with open(log) as f:
        for line in f:
            if line.startswith("結果フォルダ: "):
                return line[len("結果フォルダ: "):].strip()
    return None


def wait_child(run: dict, process: subprocess.Popen, log: str, key: str, stage: dict) -> int:
    """子のプロセスの終了を待つ。結果フォルダが分かったら台帳に記録する。台帳（壁時計の累計）を HEARTBEAT_SECONDS ごとに保存する。
    管理処理が SIGTERM を受けたか、管理処理の壁時計で予算の残りが 0 未満になったら、子へ SIGTERM を送る（1 回。予算なら run["stop"]["budget"] にどちらの予算かを記録）。
    送ってから TERM_GRACE_SECONDS たっても終わらなければ SIGKILL する。"""
    sent_at, saved_at = None, wall_clock()
    while process.poll() is None:
        left, which = budget_left(run, key)
        if sent_at is None and (run["stop"]["sigterm"] or left < 0):
            if not run["stop"]["sigterm"]:
                run["stop"]["budget"] = which
            process.send_signal(signal.SIGTERM)
            sent_at = wall_clock()
        if sent_at is not None and wall_clock() - sent_at > TERM_GRACE_SECONDS:
            process.kill()
        if stage["folder"] is None and folder_from_log(log):
            stage["folder"] = folder_from_log(log)
            save_ledger(run)
        if wall_clock() - saved_at >= HEARTBEAT_SECONDS:
            save_ledger(run)
            saved_at = wall_clock()
        time.sleep(0.2)
    stage["folder"] = stage["folder"] or folder_from_log(log)
    return process.returncode


def launch(run: dict, fold: tuple, stage_name: str, config_path: str) -> int:
    """段のスクリプトを起動して終わりを待つ。結果フォルダが台帳に記録済みなら --resume で続ける。返り値：終了コード。"""
    stage = run["ledger"]["folds"][fold_key(fold)][stage_name]
    resume = stage["folder"]
    log = os.path.join(run["folder"], "logs", f"{fold_key(fold)}_{stage_name}_{len(stage['launches']) + 1}.log")
    started, record = time.time(), dict(start_jst=now_jst(), config=config_path, resume=resume, log=log)
    process = None
    try:
        with open(log, "x") as f:
            process = subprocess.Popen(stage_command(STAGES[stage_name], config_path, resume), stdout=f, stderr=subprocess.STDOUT)
            code = wait_child(run, process, log, fold_key(fold), stage)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
    stage["launches"].append(dict(record, end_jst=now_jst(), seconds=time.time() - started, returncode=code))
    return code


def now_jst() -> str:
    return datetime.now(check_folder.JST).isoformat(timespec="seconds")


def stage_outcome(folder: str):
    """最後の試行の終了の記録の結果（record_cv_inner.COMPLETE など）。終了の記録が無ければ None。"""
    events = ri.read_attempts(folder)
    starts, ends = [e for e in events if e["event"] == "start"], [e for e in events if e["event"] == "end"]
    return ends[-1]["outcome"] if starts and ends and ends[-1]["attempt"] == starts[-1]["attempt"] else None


def budget_left(run: dict, key: str) -> tuple:
    """(残りの秒数, どちらの予算か)：管理処理の壁時計での fold の残りと全体の残りの小さい方。"""
    fold_left = run["cfg"]["fold_limit_seconds"] - fold_wall(run, key)
    total_left = run["cfg"]["total_limit_seconds"] - total_wall(run)
    return (fold_left, "fold の予算") if fold_left <= total_left else (total_left, "全体の予算")


def stop_fold(run: dict, entry: dict, reason: str) -> str:
    """fold を「未完了」にして台帳を保存し、止める理由を返す。"""
    entry.update(state=UNFINISHED, reason=reason)
    save_ledger(run)
    return reason


def write_stage_config(run: dict, fold: tuple, stage_name: str, limit_seconds: float) -> str:
    """段に渡す config（決定的に作った config に、この起動の limit_seconds だけを入れる）を展開の結果フォルダに書く。"""
    entry = run["ledger"]["folds"][fold_key(fold)]
    if stage_name == "inner":
        cfg = inner_config(run["cfg"], run["bases"], fold, limit_seconds)
    else:
        cfg = outer_config(run["cfg"], run["bases"], fold, entry["inner"]["folder"], entry["inner"]["result_sha256"], limit_seconds)
    path = os.path.join(run["folder"], "configs", f"{fold_key(fold)}_{stage_name}_{len(entry[stage_name]['launches']) + 1}.json")
    ri.write_json(path, cfg)
    entry[stage_name]["config"] = path
    return path


def finish_stage(ledger: dict, entry: dict, stage_name: str) -> str:
    """段の完了後：同じ h の上流の状態の sha256 が (1,1) の内側と同じことと、selection.json か freeze_manifest.json の sha256 が段の書いた sha256 のファイルと同じことを確かめて、
    台帳に記録する。返り値：止める理由（無ければ ""）。"""
    stage = entry[stage_name]
    differing = [h for h, sha in state_hashes(stage["folder"]).items() if ledger["state_sha256_by_h"].get(h) != sha]
    if differing:
        return f"共有状態の不一致（fold 間。{stage_name}：h {differing[:5]} の上流の状態の sha256 が (1,1) と違う）"
    name, txt = dict(inner=("selection.json", "selection_sha256.txt"), refit=("freeze_manifest.json", "freeze_sha256.txt"))[stage_name]
    sha = data.file_sha256(os.path.join(stage["folder"], name))
    if read_sha(os.path.join(stage["folder"], txt)) != sha:
        return f"ハッシュの不一致（{stage_name}：{txt} と {name}）"
    stage["result_sha256"] = sha
    if stage_name == "inner":
        entry["selection_failures"] = refit.selection_failures(ri.read_json(os.path.join(stage["folder"], name)))
    return ""


def judge_stage(run: dict, fold: tuple, stage_name: str, code: int, which: str) -> str:
    """段の終了コードと結果フォルダの状態から、続けるか止めるかを決める。返り値：止める理由（続けるなら ""）。"""
    entry = run["ledger"]["folds"][fold_key(fold)]
    folder = entry[stage_name]["folder"]
    if folder is None and run["stop"]["budget"]:
        return stop_fold(run, entry, f"{run['stop']['budget']}の上限（管理処理の壁時計。{stage_name} に SIGTERM を送って止めた。結果フォルダを作る前、終了コード {code}）")
    if folder is None:
        return stop_fold(run, entry, f"{stage_name} が結果フォルダを作る前に終了（終了コード {code}）")
    outcome = stage_outcome(folder)
    if code == 0 and outcome == ri.COMPLETE:
        reason = finish_stage(run["ledger"], entry, stage_name)
        return stop_fold(run, entry, reason) if reason else ""
    if run["stop"]["budget"]:
        return stop_fold(run, entry, f"{run['stop']['budget']}の上限（管理処理の壁時計。{stage_name} に SIGTERM を送って止めた。段の結果：{outcome}、終了コード {code}）")
    if outcome is None:
        return stop_fold(run, entry, f"{stage_name} が終了の記録を残さずに終了（終了コード {code}。ログ {entry[stage_name]['launches'][-1]['log']}）")
    if outcome == ri.TIMED_OUT:
        return stop_fold(run, entry, f"{which}の上限（{stage_name}：{outcome}）")
    return stop_fold(run, entry, f"{stage_name}：{outcome}（終了コード {code}）")


def run_stage(run: dict, fold: tuple, stage_name: str) -> str:
    """fold の 1 つの段を、残りの予算で実行する。返り値：止める理由（段が完了したなら ""）。"""
    entry = run["ledger"]["folds"][fold_key(fold)]
    stage = entry[stage_name]
    left, which = budget_left(run, fold_key(fold))
    if run["stop"]["sigterm"]:
        return stop_fold(run, entry, f"{stage_name} の前に {ri.INTERRUPTED}（SIGTERM）")
    if left <= 0:
        return stop_fold(run, entry, f"{which}の上限（残り {left:.0f} 秒）。{stage_name} は始めない")
    if stage["folder"] and not os.path.exists(os.path.join(stage["folder"], "attempts.jsonl")):
        return stop_fold(run, entry, f"{stage_name} の結果フォルダに試行の記録が無く、再開できない（{stage['folder']}）")
    config_path = write_stage_config(run, fold, stage_name, stage_seconds(stage) + left)
    code = launch(run, fold, stage_name, config_path)
    return judge_stage(run, fold, stage_name, code, which)


def run_fold(run: dict, fold: tuple) -> str:
    """fold を 1 つ進める：内側 → selection の記録 → 外側の再学習 → 凍結の記録。その間を fold の壁時計に数える。返り値：止める理由（fold が完了したなら ""）。"""
    key = fold_key(fold)
    entry = run["ledger"]["folds"][key]
    run["clock"].update(fold=key, fold_started=wall_clock(), fold_before=entry["wall_seconds"])
    try:
        entry.update(state=RUNNING, reason=None)
        save_ledger(run)
        for stage_name in STAGES:
            if entry[stage_name]["result_sha256"] is None:
                reason = run_stage(run, fold, stage_name)
                if reason:
                    return reason
        entry.update(state=COMPLETE)
        save_ledger(run)
        return ""
    finally:
        entry["wall_seconds"] = fold_wall(run, key)
        run["clock"].update(fold=None, fold_started=None, fold_before=0.0)


# ================================================================ 実行・再開
def execute(folder: str, cfg: dict, bases: dict, ledger: dict, config_path: str, clock: dict) -> str:
    """未完了の fold を順に実行する（完了した fold は飛ばす）。止める理由があれば、そこで全体を止める。返り値：COMPLETE か止めた理由。"""
    run = dict(folder=folder, cfg=cfg, bases=bases, ledger=ledger, clock=clock, stop=dict(sigterm=False, budget=None))
    attempts = os.path.join(folder, "attempts.jsonl")
    started = time.time()
    ri.append_line(attempts, json.dumps(dict(event="start", iso=now_jst(), config_path=config_path, config_sha256=data.file_sha256(config_path),
                                               wall_seconds_before=clock["total_before"], wall_seconds_at_start=total_wall(run)), ensure_ascii=False))
    previous = signal.signal(signal.SIGTERM, lambda *_: run["stop"].update(sigterm=True))
    save_ledger(run)
    outcome = COMPLETE
    try:
        for fold in fold_list(cfg):
            if ledger["folds"][fold_key(fold)]["state"] != COMPLETE:
                outcome = run_fold(run, fold) or COMPLETE
            if outcome != COMPLETE:
                break
    finally:
        signal.signal(signal.SIGTERM, previous)
    save_ledger(run)
    ri.append_line(attempts, json.dumps(dict(event="end", iso=now_jst(), elapsed=time.time() - started, outcome=outcome, wall_seconds_total=ledger["wall_seconds_total"],
                                             attempt_seconds_total=ledger["attempt_seconds_total"]), ensure_ascii=False))
    write_report(folder, cfg, ledger, outcome)
    return outcome


def report_text(cfg: dict, ledger: dict, outcome: str) -> str:
    rows = [dict(fold=k, state=e["state"], reason=e["reason"], opened=e["opened"], wall_seconds=e["wall_seconds"], attempt_seconds=e["attempt_seconds"],
                 inner=e["inner"]["folder"], refit=e["refit"]["folder"],
                 selection_sha256=e["inner"]["result_sha256"], freeze_manifest_sha256=e["refit"]["result_sha256"],
                 selection_failures=",".join(e["selection_failures"])) for k, e in ledger["folds"].items()]
    changed = [f for f, row in ledger["code_vs_fold_1_1"].items() if row["changed"]]
    counts = pd.Series([e["state"] for e in ledger["folds"].values()]).value_counts().to_dict()
    return "\n".join([
        "# 記録単位 CV の展開（内側選択・外側の再学習・凍結）", "",
        f"結果：{outcome}。fold の状態：{counts}。この実行は採点していない（外側評価の列を読む経路は、採点のサブコマンドだけにある）。", "",
        "## 条件",
        f"- 追加 {len(cfg['folds'])} fold を順に実行。分割 seed = {cfg['split_seed_base']} + 分割セット。プロセス {cfg['processes']}（各 1 スレッド）。",
        f"- 予算（管理処理の壁時計。準備・起動・待機・検査・凍結を含む稼働中の累計。停止中は含まず、再開で引き継ぐ）：fold ごと {cfg['fold_limit_seconds']} 秒（内側＋再学習）、"
        f"全体 {cfg['total_limit_seconds']} 秒。これまでの累計：全体 {ledger['wall_seconds_total']:.0f} 秒（うち各段の試行の累計 {ledger['attempt_seconds_total']:.0f} 秒）。"
        f"残り {cfg['total_limit_seconds'] - ledger['wall_seconds_total']:.0f} 秒。自動では延長しない。",
        f"- (1,1) のコード版から変わったファイル：{changed or '無し'}（許可：{ledger['allowed_code_changes']}）。科学的な処理を変えていないことを確かめたテスト：{ledger['science_unchanged_tests']}。", "",
        "## fold ごとの状態（freeze_ledger.json）", "", rt.markdown_table(pd.DataFrame(rows)), "",
        "## 何を支持し、何を支持しないか",
        "- 内側の選択・外側の再学習・凍結が、順に実行されたことと、そのハッシュ。得点には触れていない。",
        "- 止めた fold は「未完了」で、推定の未達とは別。選択失敗（内側の選択が選択不能のモデル）は models.json に記録され、他のモデルは進む。",
        "- 採点は、台帳が最終のときに、台帳の sha256 を引数にして別に行う（別の承認）。", ""])


def write_report(folder: str, cfg: dict, ledger: dict, outcome: str) -> None:
    with open(os.path.join(folder, "REPORT.md.tmp"), "w") as f:
        f.write(report_text(cfg, ledger, outcome))
    os.replace(os.path.join(folder, "REPORT.md.tmp"), os.path.join(folder, "REPORT.md"))


def set_status(folder: str, status: str) -> None:
    run_folder_path = os.path.normpath(folder)
    group_folder = os.path.dirname(run_folder_path)
    run = os.path.basename(run_folder_path)
    check_folder.record(os.path.dirname(group_folder), group_folder, os.path.basename(group_folder), run,
                        dict(time=f"{run[0:2]}:{run[2:4]}:{run[4:6]}", purpose=PURPOSE), status)


def start_run(folder: str, config_path: str, cfg: dict, manifest: dict, ledger: dict, clock: dict) -> None:
    """新しい展開フォルダに、config の写し・manifest・最初の台帳を保存する。"""
    for name in ("configs", "logs"):
        os.makedirs(os.path.join(folder, name))
    ri.write_json(os.path.join(folder, "config.json"), cfg)
    ri.write_json(os.path.join(folder, "expansion_manifest.json"), manifest)
    ledger["manifest_sha256"] = data.file_sha256(os.path.join(folder, "expansion_manifest.json"))
    run = dict(folder=folder, cfg=cfg, ledger=ledger, clock=clock)
    save_ledger(run)


def resume_check(folder: str, manifest: dict) -> dict:
    """再開：manifest（科学的な仕様・コード・版）が展開フォルダの記録と違えば止める。台帳を読み、ハッシュを照合する。返り値：台帳。"""
    saved = ri.read_json(os.path.join(folder, "expansion_manifest.json"))
    changed = manifest_differences(saved, manifest)
    if changed:
        raise ValueError(f"展開フォルダの記録と違うので再開しない: {changed}")
    ledger = read_ledger(folder)
    if ledger["manifest_sha256"] != data.file_sha256(os.path.join(folder, "expansion_manifest.json")):
        raise ValueError("台帳の manifest_sha256 が expansion_manifest.json と違う")
    verify_ledger_files(ledger)
    return ledger


def main(config_path: str, resume=None) -> int:
    clock = new_clock(0.0)                       # 準備・照合の時間も全体の予算に数える（再開なら、台帳を読んだ後に前の累計を入れる）
    cfg = load_config(config_path)
    bases = read_bases(cfg)
    existing = check_existing(cfg)
    manifest = build_manifest(cfg, bases)
    if resume is None:
        with run_folder("record_cv_expansion", PURPOSE) as folder:
            print("結果フォルダ:", folder, flush=True)
            ledger = new_ledger(cfg, manifest, existing)
            start_run(folder, config_path, cfg, manifest, ledger, clock)
            outcome = execute(folder, cfg, bases, ledger, config_path, clock)
    else:
        folder = resume
        print("再開:", folder, flush=True)
        ledger = resume_check(folder, manifest)
        clock["total_before"] = ledger["wall_seconds_total"]
        set_status(folder, "実行中（再開）")
        try:
            outcome = execute(folder, cfg, bases, ledger, config_path, clock)
        except BaseException:
            set_status(folder, "失敗")
            raise
    set_status(folder, "完了" if outcome == COMPLETE else outcome)
    print(folder, outcome)
    return 0 if outcome == COMPLETE else 1


# ================================================================ 採点（台帳が最終のときだけ）
def check_final(ledger: dict) -> None:
    """台帳の全 fold が最終の状態（完了か未完了）であることを確かめる。実行中・未着手が残っていれば止める。"""
    open_folds = {k: e["state"] for k, e in ledger["folds"].items() if e["state"] not in FINAL_STATES}
    if open_folds:
        raise ValueError(f"台帳が最終でない（採点しない）: {open_folds}")


def scoring_targets(ledger: dict) -> list:
    """採点する fold（完了した追加 fold。(1,1) は既存の採点を使うので含めない）。"""
    return [k for k in ledger["fold_order"] if ledger["folds"][k]["state"] == COMPLETE and not ledger["folds"][k]["reused"]]


def score_command(entry: dict) -> list:
    return [sys.executable, os.path.join(REPO, "record_cv_outer_score.py"), entry["refit"]["config"], entry["refit"]["folder"], entry["refit"]["result_sha256"]]


def score(folder: str, ledger_sha256: str) -> int:
    """台帳の sha256（引数）と最終の状態・ハッシュ・コードを確かめてから、完了した追加 fold を 1 つずつ採点する（record_cv_outer_score.py をサブプロセスで）。
    採点の結果フォルダの一覧は、新しい結果フォルダの score_index.json に書く（台帳は変えない）。"""
    ledger = read_ledger(folder, ledger_sha256)
    check_final(ledger)
    verify_ledger_files(ledger)
    saved = ri.read_json(os.path.join(folder, "expansion_manifest.json"))
    if ledger["manifest_sha256"] != data.file_sha256(os.path.join(folder, "expansion_manifest.json")) or saved["code"] != current_code():
        raise ValueError("expansion_manifest.json かコードが、台帳を作ったときと違う（採点しない）")
    index = dict(expansion_folder=folder, ledger_sha256=ledger_sha256, folds={})
    with run_folder("record_cv_expansion_score", SCORE_PURPOSE) as out:
        print("結果フォルダ:", out, flush=True)
        os.makedirs(os.path.join(out, "logs"))
        for key in scoring_targets(ledger):
            log = os.path.join(out, "logs", f"{key}.log")
            with open(log, "x") as f:
                code = subprocess.run(score_command(ledger["folds"][key]), stdout=f, stderr=subprocess.STDOUT).returncode
            index["folds"][key] = dict(score_folder=folder_from_log(log), returncode=code, log=log)
            ri.write_json(os.path.join(out, "score_index.json"), index)
            if code != 0:
                raise ValueError(f"fold {key} の採点が失敗（終了コード {code}。ログ {log}）")
    print(out)
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1:
        sys.exit(main(args[0]))
    if len(args) == 3 and args[1] == "--resume":
        sys.exit(main(args[0], args[2]))
    if len(args) == 3 and args[0] == "score":
        sys.exit(score(args[1], args[2]))
    raise SystemExit("使い方: python record_cv_expansion.py <config> [--resume <展開の結果フォルダ>]、または python record_cv_expansion.py score <展開の結果フォルダ> <台帳の sha256>")
