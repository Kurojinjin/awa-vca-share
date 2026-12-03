"""収束条件を満たさなかった原因の診断（監視側）。ワーカー（convergence_diagnostic_worker.py）を起動の直前から壁時計 300 秒で、実行中の処理も含めて外から止める。

作業の順（測定の前に plan.json に固定）：記録の読み込み → 上流の点 0 の状態 → C の初期解（β）→ D1 の S_C → D1-a の再現 → D1-a の継続 → D2-a の再現 → D2-a の継続。
状態：完了 ／ 時間上限で未完了 ／ 未着手 ／ 非有限値で停止 ／ 異常終了で中断（再現が記録と違う場合もここ。worker_stderr.txt に理由）。
出力（新しい結果フォルダ）：plan.json、events.jsonl、worker_stderr.txt、tasks.csv、trajectory.csv（継続の評価ごとの cost と、ヤコビ行列の評価ごとの列ノルム・スカラー座標）、
endpoint_*.npy（再現と継続の完全な終点）、measurement.json、REPORT.md、code_sha256.csv、environment.json。
使い方：python convergence_diagnostic.py configs/convergence_diagnostic.json
"""
import json
import os
import sys
import time

import pandas as pd

import record_cv_timing as rt
from awa_vca import data
from awa_vca.check_folder import run_folder

WORKER = "convergence_diagnostic_worker.py"
CODE_FILES = ["convergence_diagnostic.py", WORKER] + rt.CODE_FILES


def build_plan() -> list:
    def task(id_, kind, model=None, start=None, depends_on=()):
        return dict(id=id_, kind=kind, model=model, start=start, point=0, beta=None, depends_on=list(depends_on))
    return [task("load_data", "load_data"), task("upstream:h0", "upstream", depends_on=["load_data"]),
            task("c_init:h0", "c_init", depends_on=["upstream:h0"]), task("d1_special:h0", "d1_special", depends_on=["c_init:h0"]),
            task("reproduce:D1-a", "reproduce", "D1", "D1-a", ["c_init:h0"]), task("continue:D1-a", "continue", "D1", "D1-a", ["reproduce:D1-a"]),
            task("reproduce:D2-a", "reproduce", "D2", "D2-a", ["d1_special:h0"]), task("continue:D2-a", "continue", "D2", "D2-a", ["reproduce:D2-a"])]


def trajectory(events: list) -> pd.DataFrame:
    rows = []
    for e in events:
        if e["event"] == "eval":
            rows.append(dict(task=e["task"], kind="residual", evaluation=e["evaluation"], cost=e["cost"], since_t0=e["since_t0"]))
        elif e["event"] == "jac":
            rows.append(dict(task=e["task"], kind="jacobian", evaluation=e["evaluation"], column_norm_min=e["column_norm_min"],
                             column_norm_max=e["column_norm_max"], since_t0=e["since_t0"], **{f"scalar_{k}": v for k, v in e["scalars"].items()}))
    return pd.DataFrame(rows)


def report_text(cfg: dict, outcome: dict, tasks: pd.DataFrame, path: pd.DataFrame) -> str:
    lines = ["# 収束条件を満たさなかった原因の診断（D1-a・D2-a、上流の点 0、β = 1e-2）", "",
             "診断用の継続の設定（ftol = None、xtol = None、gtol = 1e-8、x_scale = \"jac\"、max_nfev = 400）。正式の推定・収束の規則は変えない。"
             "学習側の値は最適化の数値の診断だけに使い、検証・外側評価は読まず、採点しない。", "",
             "## 条件",
             f"- 元の実行：`{cfg['source_run']}`（完全な終点を保存していないので、2 件を元の条件で再現し、記録した cost・nfev・njev・status と比べた）。",
             "- D2-a の開始点：191127 の D1 の代表解（収束した終点が無く R = {S_C} のため、規則上 S_C）から作る。D1-b・D1-c は再計算していない。",
             f"- 上限：ワーカーの起動の直前から壁時計で {cfg['limit_seconds']} 秒。実行中の処理も含めて外から止める。", "",
             "## 作業", f"時間上限で止めた：{outcome['timed_out']}、t0 から {outcome['elapsed']:.1f} 秒、終了コード {outcome['returncode']}。", "",
             "| 作業 | 状態 | 時間（秒） | 結果の要約 |", "|---|---|---|---|"]
    for r in tasks.itertuples():
        result = json.loads(r.result) if isinstance(r.result, str) and r.result.startswith("{") else {}
        brief = {k: result[k] for k in ("status", "nfev", "njev", "cost", "cost_start", "cost_end", "optimality", "optimality_end", "ratio", "ratio_end",
                                         "converged", "converged_by_formal_rule", "reproduced", "message") if k in result}
        seconds = "" if pd.isna(getattr(r, "seconds", float("nan"))) else f"{r.seconds:.1f}"
        lines.append(f"| {r.id} | {r.state} | {seconds} | {json.dumps(brief, ensure_ascii=False)} |")
    lines += ["", f"途中の推移は trajectory.csv（{len(path)} 行）。点ごとの勾配・列ノルム・範囲の中の位置・予測の変化は tasks.csv の result（before・after）。", "",
              "## 何を支持し、何を支持しないか",
              "- 1 つの学習集合・1 つの上流の点・1 つの β の 2 件での、最適化の数値の診断。他の条件での収束の様子は示さない。",
              "- 継続の設定は診断用で、正式の規則の変更を意味しない。継続で比が基準に届いても、正式の判定は元の終点のまま。"]
    return "\n".join(lines) + "\n"


def main(config_path: str) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    rt.check_validated_code(cfg["validated_code"])
    with run_folder("convergence_diagnostic", "収束条件を満たさなかった原因の診断（D1-a・D2-a）") as folder:
        plan = build_plan()
        plan_path, events_path = os.path.join(folder, "plan.json"), os.path.join(folder, "events.jsonl")
        with open(plan_path, "w") as f:
            json.dump(plan, f, indent=1, ensure_ascii=False)
        files = CODE_FILES + [config_path, cfg["base_config"], "data/recordings.csv"]
        pd.DataFrame(dict(file=files, sha256=[data.file_sha256(p) for p in files])).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
        with open(os.path.join(folder, "environment.json"), "w") as f:
            json.dump(rt.environment(), f, indent=1, ensure_ascii=False)
        open(events_path, "w").close()
        outcome = rt.supervise([sys.executable, WORKER, config_path, plan_path, events_path, folder], cfg["limit_seconds"], os.path.join(folder, "worker_stderr.txt"))
        finishing = time.perf_counter()
        events, truncated = rt.read_events(events_path)
        tasks = rt.task_statuses(plan, events, outcome)
        path = trajectory(events)
        tasks.to_csv(os.path.join(folder, "tasks.csv"), index=False)
        path.to_csv(os.path.join(folder, "trajectory.csv"), index=False)
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report_text(cfg, outcome, tasks, path))
        with open(os.path.join(folder, "measurement.json"), "w") as f:
            json.dump(dict(outcome, limit_seconds=cfg["limit_seconds"], truncated_last_line=truncated, finishing_seconds=time.perf_counter() - finishing), f, indent=1)
        print(folder)
    return 1 if tasks["state"].isin([rt.NONFINITE, rt.CRASHED]).any() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
