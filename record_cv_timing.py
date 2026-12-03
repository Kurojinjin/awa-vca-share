"""記録単位 CV の本実験の計算予算を決めるための時間測定（監視側）。性能の比較・選択・採点はしない。

手順：
    1. 作業の一覧（plan.json・plan.csv）を config の combo_order から作り、測定の前に保存する。先頭は代表設定の
       上流の状態 → C → D1 → D2 の一通り。上流の状態と C の格子は上流の点ごとに 1 回だけ作る。
    2. ワーカー（record_cv_timing_worker.py）の起動の直前に壁時計 t0 を取り、t0 から limit_seconds で、実行中の作業も含めて外から止める（SIGKILL）。
    3. 止まった後（終了処理）：events.jsonl から作業ごとの状態を決める。
       完了 ／ 時間上限で未完了（start の行があり end が無い、時間上限で止めた）／ 未着手 ／ 非有限値で停止 ／ 異常終了で中断（時間上限の前にワーカーが 0 以外で終了）。
       時間上限による打ち切りは、当てはめの無効・発散・非収束（各作業の結果の status・converged・valid）と別の列で記録する。
    終了処理と報告の保存の時間は、measurement.json に測定時間と分けて記録する。
各作業の時間は、その作業だけの時間（前提の作業の時間を含まない）。前提は depends_on に書く。

出力（新しい結果フォルダ）：plan.json、plan.csv、events.jsonl、worker_stderr.txt、tasks.csv、summary.csv、measurement.json、REPORT.md、code_sha256.csv、environment.json。
使い方：python record_cv_timing.py configs/record_cv_timing.json
"""
import json
import os
import platform
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy

from awa_vca import data
from awa_vca.check_folder import run_folder

WORKER = "record_cv_timing_worker.py"
CODE_FILES = ["record_cv_timing.py", WORKER, "awa_vca/passive_voltage.py", "awa_vca/voltage_amplification.py", "awa_vca/voltage_stability.py",
              "awa_vca/record_cv_objective.py", "awa_vca/voltage_fit.py", "awa_vca/single_reservoir.py", "awa_vca/data.py", "v_metrics.py", "awa_vca/train.py"]
DONE, TIMED_OUT, NOT_STARTED, NONFINITE, CRASHED = "完了", "時間上限で未完了", "未着手", "非有限値で停止", "異常終了で中断"


# ---------------------------------------------------------------- 作業の一覧
def task(kind: str, point=None, beta=None, start=None, depends_on=()) -> dict:
    parts = [kind] + ([f"h{point}"] if point is not None else []) + ([f"b{beta:g}"] if beta is not None else []) + ([start] if start else [])
    return dict(id=":".join(parts), kind=kind, point=point, beta=beta, start=start, depends_on=list(depends_on))


def build_plan(cfg: dict) -> list:
    """config の combo_order の順の作業の一覧。"""
    plan = [task("load_data")]
    seen = set()
    for point, beta in cfg["combo_order"]:
        upstream = task("upstream", point, depends_on=["load_data"])
        if point not in seen:
            plan += [upstream, task("c_grid", point, depends_on=[upstream["id"], "load_data"])]
            seen.add(point)
        c_init = task("c_init", point, beta, depends_on=[upstream["id"], "load_data"])
        d1_special = task("d1_special", point, beta, depends_on=[c_init["id"]])
        d1_fits = [task("d1_fit", point, beta, start, depends_on=[c_init["id"]]) for start in cfg["d1_starts"]]
        d1_select = task("d1_select", point, beta, depends_on=[d1_special["id"]] + [t["id"] for t in d1_fits])
        d2_special = task("d2_special", point, beta, depends_on=[d1_select["id"]])
        d2_fits = [task("d2_fit", point, beta, start, depends_on=[d1_select["id"]] if start in ("D2-a", "D2-b") else [c_init["id"]])
                   for start in cfg["d2_starts"]]
        d2_select = task("d2_select", point, beta, depends_on=[d2_special["id"]] + [t["id"] for t in d2_fits])
        plan += [c_init, d1_special] + d1_fits + [d1_select, d2_special] + d2_fits + [d2_select]
    ids = [t["id"] for t in plan]
    if len(ids) != len(set(ids)):
        raise ValueError("作業の ID が重複している")
    return plan


# ---------------------------------------------------------------- 監視
def supervise(command: list, limit: float, stderr_path: str) -> dict:
    """t0（起動の直前の壁時計）から limit 秒でワーカーを外から止める（SIGKILL）。返り値：t0、timed_out、returncode、elapsed（t0 から止まるまで）。
    command の最後の引数に t0 を足して渡す。"""
    with open(stderr_path, "w") as stderr:
        t0 = time.time()
        process = subprocess.Popen(command + [repr(t0)], stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            returncode = process.wait(timeout=max(0.0, limit - (time.time() - t0)))
            timed_out = False
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGKILL)
            returncode = process.wait()
            timed_out = True
        elapsed = time.time() - t0
    return dict(t0=t0, timed_out=timed_out, returncode=returncode, elapsed=elapsed)


# ---------------------------------------------------------------- 終了処理
def read_events(path: str) -> tuple:
    """events.jsonl の行。止めたときに最後の行が途中で切れていたら（改行で終わらない）、その行は読まず、切れた行があったことを返す。"""
    with open(path) as f:
        text = f.read()
    truncated = bool(text) and not text.endswith("\n")
    lines = text.split("\n")
    complete = lines[:-1]
    return [json.loads(line) for line in complete if line], truncated


def task_statuses(plan: list, events: list, outcome: dict) -> pd.DataFrame:
    """作業ごとの状態・時間・結果。"""
    starts = {e["task"]: e for e in events if e["event"] == "start"}
    ends = {e["task"]: e for e in events if e["event"] == "end"}
    nonfinite = {e["task"]: e for e in events if e["event"] == "nonfinite"}
    rows = []
    for t in plan:
        row = dict(id=t["id"], kind=t["kind"], point=t["point"], beta=t["beta"], start=t["start"], depends_on=";".join(t["depends_on"]))
        if t["id"] in ends:
            e = ends[t["id"]]
            row.update(state=DONE, seconds=e["seconds"], started_since_t0=starts[t["id"]]["since_t0"], ended_since_t0=e["since_t0"],
                       vm_rss_kb=e["vm_rss_kb"], vm_hwm_kb=e["vm_hwm_kb"], ru_maxrss_kb=e["ru_maxrss_kb"], result=json.dumps(e["result"], ensure_ascii=False))
            row.update(fit_columns(e["result"]))
        elif t["id"] in nonfinite:
            row.update(state=NONFINITE, started_since_t0=starts[t["id"]]["since_t0"], result=json.dumps(nonfinite[t["id"]], ensure_ascii=False))
        elif t["id"] in starts:
            row.update(state=TIMED_OUT if outcome["timed_out"] else CRASHED, started_since_t0=starts[t["id"]]["since_t0"],
                       seconds_until_stop=outcome["elapsed"] - starts[t["id"]]["since_t0"])
        else:
            row.update(state=NOT_STARTED)
        rows.append(row)
    return pd.DataFrame(rows)


FIT_COLUMNS = ("status_first", "nfev_first", "njev_first", "seconds_first", "q_opt_first", "met_first_order_first", "solver_success_first", "valid_first",
               "solver_warning_count_first", "continued", "status_cont", "nfev_cont", "njev_cont", "seconds_cont", "q_opt_cont", "met_first_order_cont",
               "solver_success_cont", "valid_cont", "solver_warning_count_cont", "adopted_stage", "omitted", "label", "name", "sensitivity_name")


def fit_columns(result: dict) -> dict:
    """当てはめの系列（第 1 段 *_first と継続 *_cont）と選択の結果の列。当てはめ以外の作業では空。打ち切りの状態とは別の列。
    系列の合計 seconds_series・nfev_series・njev_series（第 1 段 ＋ 継続。least_squares の時間の和で、最終検査の時間は作業の seconds に入る）。"""
    columns = {k: result[k] for k in FIT_COLUMNS if k in result}
    if "nfev_first" in result:
        for k in ("seconds", "nfev", "njev"):
            columns[f"{k}_series"] = result[f"{k}_first"] + result.get(f"{k}_cont", 0)
    return columns


def median_of(t: pd.DataFrame, column: str):
    return float(t[column].median()) if column in t and t[column].notna().any() else None


def summary(tasks: pd.DataFrame) -> pd.DataFrame:
    """作業の種類ごと：状態の数、完了した作業の時間（合計・中央値・最小・最大）、メモリの最大。当てはめは第 1 段と継続を分けて
    nfev・njev・実時間の中央値、継続の数、一次最適性の基準の達成の数（段ごと）、SciPy の成功終了の数、内部の警告の数。"""
    rows = []
    for kind, t in tasks.groupby("kind", sort=False):
        done = t[t["state"] == DONE]
        row = dict(kind=kind, n_tasks=len(t), **{state: int((t["state"] == state).sum()) for state in (DONE, TIMED_OUT, NOT_STARTED, NONFINITE, CRASHED)},
                   seconds_total=float(done["seconds"].sum()) if len(done) else None, seconds_median=median_of(done, "seconds"),
                   seconds_min=float(done["seconds"].min()) if len(done) else None, seconds_max=float(done["seconds"].max()) if len(done) else None,
                   vm_hwm_kb_max=int(done["vm_hwm_kb"].max()) if len(done) else None)
        fitted = done[done["nfev_first"].notna()] if "nfev_first" in done else done.iloc[0:0]
        if len(fitted):
            continued = fitted[fitted["continued"].astype(bool)]
            row.update(nfev_first_median=median_of(fitted, "nfev_first"), njev_first_median=median_of(fitted, "njev_first"),
                       seconds_first_median=median_of(fitted, "seconds_first"),
                       status_first_counts=json.dumps({str(int(k)): int(v) for k, v in fitted["status_first"].value_counts().items()}),
                       met_first=int(fitted["met_first_order_first"].astype(bool).sum()), solver_success_first=int(fitted["solver_success_first"].astype(bool).sum()),
                       continued=len(continued), nfev_cont_median=median_of(continued, "nfev_cont"), njev_cont_median=median_of(continued, "njev_cont"),
                       seconds_cont_median=median_of(continued, "seconds_cont"),
                       met_cont=int(continued["met_first_order_cont"].astype(bool).sum()) if len(continued) else 0,
                       adopted=int(fitted["adopted_stage"].notna().sum()),
                       solver_warnings=int(fitted["solver_warning_count_first"].sum() + (continued["solver_warning_count_cont"].sum() if len(continued) else 0)))
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(table: pd.DataFrame) -> str:
    """DataFrame → Markdown の表（空欄は空の文字列）。"""
    header = "| " + " | ".join(map(str, table.columns)) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join("" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, float) else str(v)) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, rule] + body)


def report_text(cfg: dict, outcome: dict, tasks: pd.DataFrame, table: pd.DataFrame, truncated: bool, ready: dict) -> str:
    counts = tasks["state"].value_counts().to_dict()
    lines = ["# 記録単位 CV の時間測定（測定専用の設定、1 回）", "",
             "本実験の計算予算を決めるための測定。性能の比較・設定の優劣の判断・検証や外側評価の採点はしていない。設定は測定専用で、本実験の設定として確定しない。", "",
             "## 条件",
             f"- データ：`{cfg['recordings']}` の pair_ids の 32 ペアの V の列だけ（選び方は config の pairs.method、seed {cfg['pairs']['seed']}、濃度ごとの本数 {cfg['pairs']['counts']}）。Ca の列と他の記録の列は読んでいない。",
             f"- 上流：single_reservoir、行列 seed {cfg['upstream']['matrix_seed']}、{cfg['upstream']['n']} ノード。点 (α, input_scale)：{[(p['alpha'], p['input_scale']) for p in cfg['upstream']['points']]}。",
             f"- β：{cfg['betas']}。開始点：{cfg['d1_starts']}、{cfg['d2_starts']}。当てはめの設定：{json.dumps(cfg['fit'], ensure_ascii=False)}（continuation があれば、第 1 段が有効・未達のときだけ 1 回継続）。",
             f"- 実行順：combo_order {cfg['combo_order']}（先頭が代表設定）。",
             f"- 上限：ワーカーの起動の直前から壁時計で {cfg['limit_seconds']} 秒。実行中の作業も含めて外から止める（SIGKILL）。",
             "- メモリ：各作業の終了時の /proc/self/status の VmRSS（その時点）と VmHWM（それまでの最大）、getrusage の ru_maxrss（kB）。スレッドは 1。", "",
             "## 打ち切り",
             f"- 時間上限で止めた：{outcome['timed_out']}。t0 から止まるまで {outcome['elapsed']:.1f} 秒、ワーカーの終了コード {outcome['returncode']}。"
             f"ワーカーの準備（import と読み込みの前）まで {ready.get('since_t0', float('nan')):.2f} 秒。最後の行が途中で切れていた：{truncated}。",
             f"- 作業の状態：{counts}。", "",
             "## 作業の種類ごとの集計（完了した作業だけ）", "",
             markdown_table(table), "",
             "## 何を支持し、何を支持しないか",
             "- 測定用の 1 つの学習集合・1 つの行列 seed・4 つの上流の点での、時間・評価回数・メモリの記録。本実験の全条件での時間の上限を保証しない。",
             "- 当てはめの status・converged・valid は数値の診断で、モデルや設定の優劣の判断には使わない。",
             "- 時間上限で未完了・未着手の作業は、モデルの無効・発散・非収束とは別の状態。"]
    return "\n".join(lines) + "\n"


def environment() -> dict:
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                executable=sys.executable, cpu_count=os.cpu_count(), worker_threads="OMP・OPENBLAS・MKL = 1（ワーカーで設定）")


def save_hashes(folder: str, config_path: str, cfg: dict) -> None:
    files = CODE_FILES + [config_path, cfg["recordings"]]
    pd.DataFrame(dict(file=files, sha256=[data.file_sha256(path) for path in files])).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)


def check_validated_code(path: str) -> list:
    """照合済みの実行の code_sha256.csv にあるモデル本体（awa_vca/ の 5 モジュール）が、いまのファイルと一致するか。一致しなければ止める。"""
    validated = pd.read_csv(path)
    model = validated[validated["file"].str.startswith("awa_vca/")]
    changed = [f for f, h in zip(model["file"], model["sha256"]) if data.file_sha256(f) != h]
    if changed:
        raise ValueError(f"照合の後にモデル本体が変わっている: {changed}")
    return model["file"].tolist()


def main(config_path: str) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    check_validated_code(cfg["validated_code"])
    with run_folder("record_cv_timing", "記録単位 CV の時間測定（測定専用、1 回）") as folder:
        plan = build_plan(cfg)
        plan_path, events_path = os.path.join(folder, "plan.json"), os.path.join(folder, "events.jsonl")
        with open(plan_path, "w") as f:
            json.dump(plan, f, indent=1, ensure_ascii=False)
        pd.DataFrame(plan).assign(depends_on=lambda t: t["depends_on"].map(";".join)).to_csv(os.path.join(folder, "plan.csv"), index=False)
        save_hashes(folder, config_path, cfg)
        with open(os.path.join(folder, "environment.json"), "w") as f:
            json.dump(environment(), f, indent=1, ensure_ascii=False)
        open(events_path, "w").close()
        outcome = supervise([sys.executable, WORKER, config_path, plan_path, events_path], cfg["limit_seconds"], os.path.join(folder, "worker_stderr.txt"))
        finishing = time.perf_counter()
        events, truncated = read_events(events_path)
        tasks = task_statuses(plan, events, outcome)
        table = summary(tasks)
        tasks.to_csv(os.path.join(folder, "tasks.csv"), index=False)
        table.to_csv(os.path.join(folder, "summary.csv"), index=False)
        ready = next((e for e in events if e["event"] == "worker_ready"), {})
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report_text(cfg, outcome, tasks, table, truncated, ready))
        measurement = dict(outcome, limit_seconds=cfg["limit_seconds"], truncated_last_line=truncated, finishing_seconds=time.perf_counter() - finishing,
                           note="finishing_seconds は終了処理（読み込み・集計・REPORT の保存）の時間で、測定時間 elapsed に含めない")
        with open(os.path.join(folder, "measurement.json"), "w") as f:
            json.dump(measurement, f, indent=1, ensure_ascii=False)
        print(folder)
    stopped_abnormally = (tasks["state"].isin([NONFINITE, CRASHED])).any()
    return 1 if stopped_abnormally else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
