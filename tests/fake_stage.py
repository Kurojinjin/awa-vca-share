"""record_cv_expansion のテスト用の偽の段（record_cv_inner.py・record_cv_outer_refit.py の代わりに起動する）。実データも推定も読まない。軽くするため numpy などを読み込まない。

引数：<本物のスクリプト名> <config> [--resume <結果フォルダ>]。環境変数 FAKE_STAGE_SPEC に JSON のファイルを渡す。形：{"inner": 動作、"refit": 動作}。
動作（段ごと）：outcome（既定は完了）、returncode（既定は outcome が完了なら 0、他は 1）、seconds（この試行の壁時計の秒数。config の limit_seconds に達したら時間上限で未完了にして、
累計を limit_seconds に合わせる）、failures（{モデル: 理由}、selection.json で選択不能にする）、bad_sha（True なら sha256 のファイルに間違った値を書く）、
no_attempt_record（True なら試行の終了の記録を書かない）、no_folder（True なら結果フォルダを作らずに終了する）、
bad_state（True なら h = 1 の上流の状態の sha256 を (1,1) と違う値にする）、
wait_for_sigterm（True なら SIGTERM が来るまで待ち、来たら「中断で未完了」で終わる）、
overhead（試行の記録に入らない秒数。段の準備・起動の時間の代わり）、advance_then_wait（その秒数だけ偽の壁時計を進めてから SIGTERM を待つ。管理処理の予算の打ち切りの確認用）。
偽の壁時計：環境変数 FAKE_CLOCK のファイル（秒数の文字列）。試行の秒数 + overhead だけ、終わる直前に進める（テストは record_cv_expansion.wall_clock をこのファイルの値に差し替える）。
結果フォルダは results/fake/<段>/<連番>。「結果フォルダ: <パス>」を標準出力の最初に出す（本物と同じ）。
"""
import hashlib
import json
import os
import signal
import sys
import time

COMPLETE, TIMED_OUT = "完了", "時間上限で未完了"
STAGE_OF = {"record_cv_inner.py": "inner", "record_cv_outer_refit.py": "refit"}
SELECTING = ("A", "A_aux", "B", "C", "C_aux", "E", "D1", "D1_sens", "D2", "D2_sens")


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def append(path: str, obj: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def elapsed_before(folder: str) -> float:
    path = os.path.join(folder, "attempts.jsonl")
    if not os.path.exists(path):
        return 0.0
    events = [json.loads(line) for line in open(path) if line.strip()]
    return sum(e["elapsed"] for e in events if e["event"] == "end")


def attempt_count(folder: str) -> int:
    path = os.path.join(folder, "attempts.jsonl")
    return sum(1 for line in open(path) if json.loads(line)["event"] == "start") if os.path.exists(path) else 0


def write_results(folder: str, stage: str, behavior: dict) -> None:
    attempt = attempt_count(folder)
    by_h = {"0": dict(sha256="state-0"), "1": dict(sha256="other" if behavior.get("bad_state") else "state-1")}
    with open(os.path.join(folder, f"shared_state_attempt{attempt}.json"), "w") as f:
        json.dump(dict(outcome=COMPLETE, by_h=by_h), f)
    if stage == "inner":
        path, txt = os.path.join(folder, "selection.json"), "selection_sha256.txt"
        models = {m: dict(status="選択", model=m) for m in SELECTING}
        for model, reason in behavior.get("failures", {}).items():
            models[model] = dict(status="選択不能", model=model, n_candidates=1, n_eligible=0, reasons={reason: 1})
        content = dict(models=models, references={})
    else:
        path, txt, content = os.path.join(folder, "freeze_manifest.json"), "freeze_sha256.txt", dict(stage=stage)
    with open(path, "w") as f:
        json.dump(content, f)
    with open(os.path.join(folder, txt), "w") as f:
        f.write(("0" * 64 if behavior.get("bad_sha") else sha256(path)) + "\n")


def advance_clock(seconds: float) -> None:
    path = os.environ["FAKE_CLOCK"]
    now = float(open(path).read()) if os.path.exists(path) else 0.0
    with open(path + ".tmp", "w") as f:
        f.write(repr(now + seconds))
    os.replace(path + ".tmp", path)


def wait_for_sigterm() -> tuple:
    """SIGTERM（最大 30 秒待つ）を受けるまで待つ。返り値：(待った秒数, 中断で未完了)。"""
    received, started = [], time.time()
    signal.signal(signal.SIGTERM, lambda *_: received.append(1))
    while not received and time.time() - started < 30:
        time.sleep(0.05)
    return time.time() - started, "中断で未完了"


def act(folder: str, stage: str, behavior: dict, limit: float) -> int:
    before, attempt = elapsed_before(folder), attempt_count(folder) + 1
    seconds, outcome = behavior.get("seconds", 1.0), behavior.get("outcome", COMPLETE)
    if behavior.get("advance_then_wait"):
        signal.signal(signal.SIGTERM, lambda *_: None)
        advance_clock(behavior["advance_then_wait"])
    if behavior.get("wait_for_sigterm") or behavior.get("advance_then_wait"):
        seconds, outcome = wait_for_sigterm()
    if before + seconds >= limit:
        seconds, outcome = max(limit - before, 0.0), TIMED_OUT
    append(os.path.join(folder, "attempts.jsonl"), dict(attempt=attempt, event="start", unix=0.0))
    if not behavior.get("no_attempt_record"):
        append(os.path.join(folder, "attempts.jsonl"), dict(attempt=attempt, event="end", unix=seconds, elapsed=seconds, outcome=outcome))
    if outcome == COMPLETE:
        write_results(folder, stage, behavior)
    if not behavior.get("advance_then_wait"):
        advance_clock(seconds + behavior.get("overhead", 0.0))
    return behavior.get("returncode", 0 if outcome == COMPLETE else 1)


def main(args: list) -> int:
    stage = STAGE_OF[os.path.basename(args[0])]
    with open(args[1]) as f:
        limit = json.load(f)["limit_seconds"]
    with open(os.environ["FAKE_STAGE_SPEC"]) as f:
        behavior = json.load(f)[stage]
    if behavior.get("no_folder"):
        return 2
    if len(args) == 4:
        return act(args[3], stage, behavior, limit)
    base = os.path.join("results", "fake", stage)
    os.makedirs(base, exist_ok=True)
    folder = os.path.join(base, f"{len(os.listdir(base)) + 1:06d}")
    os.makedirs(folder)
    print("結果フォルダ:", folder, flush=True)
    return act(folder, stage, behavior, limit)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
