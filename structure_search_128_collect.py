"""structure_search_128.py の結果フォルダの集約：stream ごとの記録を表にまとめ、診断と REPORT.md を書く。

使い方（リポジトリの根から）:
    python structure_search_128_collect.py results/YYYY-MM-DD/HHMMSS_<名前> [--status 完了]

読むのは streams/*/evaluations.jsonl・selections.jsonl・stream.json だけ。外側 held の得点は、探索の記録に無いので扱わない。
書くもの：evaluations.csv（評価ごとの要約）、selections.csv（予算に達した時点の選択）、diagnostics_budget.csv（延長の目安・境界の指標）、
diagnostics_near_tied.csv（T128 のほぼ tied の点）、stream_states.csv（COMPLETE・FAIL・中断の再試行）、REPORT.md。
J(h, β) は β の格子の点ごと（格子は plan.json の betas。j_b0, j_b1, … の列は格子の昇順）。
REPORT の見出しは、既定の全探索なら「全探索の集約」、既定と違う予算・範囲なら「短い確認（既定と違う予算・範囲）」。何度実行してもよい（同じ記録から同じ表ができる。上書きするのは集約の表だけ）。
診断は保存だけで、予算・範囲・選択を変えない。
"""
import argparse
import glob
import json
import os

import numpy as np
import optuna
import pandas as pd
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from awa_vca import output
from awa_vca.nested_selection import LAST_EVALUATIONS, boundary_count, extension_gain, near_tied

SCALAR_KEYS = ["series", "method", "structure", "rep", "fold", "held_out", "trial", "j", "beta_index", "beta", "sec_state",
               "state_shared_folds", "sec_solve", "sec_propose", "sec_register", "undefined_reason"]
LOW_VARIANCE = 0.01
DEFAULT_BUDGETS = {"current": [256, 512], "wide": [256, 512]}  # 計画の既定（全探索）の予算
DEFAULT_N_INIT = 128
N_FOLDS = 4
FULL_RUN_ROWS = 107_520                          # 計画の全評価（2 系列 × (Sobol 512 + TPE 384)）× 5 構造 × 3 反復 × 4 fold


def read_records(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def finite_stat(values, function) -> float:
    """有限な値だけの統計量。有限な値が無ければ NaN（未定義）。"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(function(values)) if len(values) else np.nan


def flatten(record: dict) -> dict:
    """評価の記録 → 1 行の要約（内側 fold × seed × β の詳細は jsonl に残す）。"""
    row = {k: record[k] for k in SCALAR_KEYS}
    row.update(params=json.dumps(record["params"]), z=json.dumps(record["z"]))
    row.update({f"j_b{b}": v for b, v in enumerate(record["j_beta"])})
    trace, sd = np.array(record["trace_ratio"], dtype=float), np.array(record["sd_ratio"], dtype=float)
    for name, values in (("trace_ratio", trace), ("sd_ratio", sd)):
        row.update({f"{name}_min": finite_stat(values, np.min), f"{name}_median": finite_stat(values, np.median),
                    f"{name}_max": finite_stat(values, np.max)})
    row["n_low_variance"] = int((sd[np.isfinite(sd)] < LOW_VARIANCE).sum())
    row["n_inner"] = int(sd.size)
    return row


def load_streams(folder: str) -> dict:
    """{(series, structure, rep, method, fold): 評価の記録（TPE は共通の最初の n_init 点を先頭に付ける）}。"""
    streams = {}
    for directory in sorted(glob.glob(os.path.join(folder, "streams", "*"))):
        rows = read_records(os.path.join(directory, "evaluations.jsonl"))
        if rows:
            first = rows[0]
            streams[(first["series"], first["structure"], first["rep"], first["method"], first["fold"])] = rows
    combined = {}
    for key, rows in streams.items():
        series, structure, rep, method, fold = key
        if method == "tpe":
            n_init = json.load(open(os.path.join(folder, "streams", f"{series}_{structure}_rep{rep}_tpe_fold{fold}", "stream.json")))["n_init"]
            rows = streams[(series, structure, rep, "sobol", fold)][:n_init] + rows
        combined[key] = rows
    return combined


def budget_rows(streams: dict, selections: pd.DataFrame, structures_space: dict) -> pd.DataFrame:
    """stream × 予算ごとの診断：最良の J、延長の目安 (e)、境界の指標 (d)（Sobol の点だけ）。"""
    out = []
    for key, rows in streams.items():
        series, structure, rep, method, fold = key
        budgets = sorted(selections[(selections.series == series) & (selections.structure == structure) & (selections.rep == rep)
                                    & (selections.method == method) & (selections.fold == fold)].budget)
        for budget in budgets:
            j = np.array([r["j"] for r in rows[:budget]])
            row = dict(series=series, structure=structure, rep=rep, method=method, fold=fold, budget=budget, best_j=float(j.min()))
            if budget > LAST_EVALUATIONS:
                gain = extension_gain(j)
                row.update(extension_gain=gain, extension_gain_below_1pct=gain < 0.01, extension_note="")
            else:
                row.update(extension_gain=np.nan, extension_gain_below_1pct=None, extension_note=f"予算が {LAST_EVALUATIONS} 以下で未定義")
            if method == "sobol":
                counts = boundary_count(np.array([r["z"] for r in rows[:budget]]), j)
                names = list(structures_space[series][structure])
                row.update(boundary_any_upper=counts["any_variable"], boundary_any_lower=counts["any_variable_lower"],
                           boundary_n_top=counts["n_top"],
                           **{f"boundary_upper_{n}": int(v) for n, v in zip(names, counts["per_variable"])},
                           **{f"boundary_lower_{n}": int(v) for n, v in zip(names, counts["per_variable_lower"])})
            out.append(row)
    return pd.DataFrame(out)


def near_tied_rows(streams: dict, selections: pd.DataFrame) -> pd.DataFrame:
    """T128 の試行のうち、ほぼ tied（|log10 αS − log10 αV| < 0.05）の点の数と J を、T128-tied の最良の J と並べる。記述だけ。"""
    out = []
    for key, rows in streams.items():
        series, structure, rep, method, fold = key
        if structure != "T128":
            continue
        budgets = sorted(selections[(selections.series == series) & (selections.structure == structure) & (selections.rep == rep)
                                    & (selections.method == method) & (selections.fold == fold)].budget)
        tied_rows = streams.get((series, "T128-tied", rep, method, fold))
        for budget in budgets:
            used = rows[:budget]
            near = [r["j"] for r in used if near_tied(r["params"]["alpha_s"], r["params"]["alpha_v"])]
            tied_j = np.nan if tied_rows is None or len(tied_rows) < budget else min(r["j"] for r in tied_rows[:budget])
            out.append(dict(series=series, rep=rep, method=method, fold=fold, budget=budget, n_near_tied=len(near),
                            best_j_near_tied=min(near) if near else np.nan, best_j_t128=min(r["j"] for r in used),
                            best_j_t128_tied=tied_j,
                            note="ほぼ tied の点が無い" if not near else ""))
    return pd.DataFrame(out)


def stream_states(folder: str) -> pd.DataFrame:
    """stream ごとの記録の数と、TPE の journal の試行の状態（COMPLETE・FAIL・実行中）、中断で孤立した試行を FAIL にした数。
    Sobol の stream には journal が無く、中断の再試行は記録されない（NaN）。"""
    rows = []
    for directory in sorted(glob.glob(os.path.join(folder, "streams", "*"))):
        row = dict(stream=os.path.basename(directory), n_records=len(read_records(os.path.join(directory, "evaluations.jsonl"))),
                   journal_complete=np.nan, journal_fail=np.nan, journal_running=np.nan, orphan_retries=np.nan, completed_from_record=np.nan)
        info = os.path.join(directory, "stream.json")
        if os.path.exists(info):
            study = optuna.load_study(study_name=json.load(open(info))["study_name"],
                                      storage=JournalStorage(JournalFileBackend(os.path.join(directory, "journal.log"))))
            states = [t.state for t in study.get_trials(deepcopy=False)]
            events = read_records(os.path.join(directory, "events.jsonl"))
            row.update(journal_complete=states.count(TrialState.COMPLETE), journal_fail=states.count(TrialState.FAIL),
                       journal_running=states.count(TrialState.RUNNING), orphan_retries=sum(len(e["failed_without_record"]) for e in events),
                       completed_from_record=sum(len(e["completed_from_record"]) for e in events))
        rows.append(row)
    return pd.DataFrame(rows)


def run_kind(plan: dict, streams: dict, selections: pd.DataFrame) -> tuple:
    """全探索の集約か、短い確認・一部の集約か。既定（n_init 128、予算 current・wide とも 256・512、全構造・反復・fold・方法）と違う点を挙げる。"""
    reasons = []
    if plan["n_init"] != DEFAULT_N_INIT:
        reasons.append(f"n_init = {plan['n_init']}（既定 {DEFAULT_N_INIT}）")
    for series, expected in DEFAULT_BUDGETS.items():
        got = sorted(selections[selections.series == series].budget.unique()) if len(selections) else []
        if got != expected:
            reasons.append(f"系列 {series} の選択の予算 {got}（既定 {expected}）")
    n_expected = len(DEFAULT_BUDGETS) * len(plan["structures"]) * len(plan["reps"]) * N_FOLDS * 2
    if len(streams) != n_expected:
        reasons.append(f"stream の数 {len(streams)}（既定 {n_expected}）")
    return ("全探索の集約" if not reasons else "短い確認（既定と違う予算・範囲）"), reasons


def manifest_table(manifest: dict) -> pd.DataFrame:
    rows = []
    for name in [k for k in manifest if k not in ("total_records", "note")]:
        per, v = manifest[name]["per_structure_rep"], manifest[name]
        rows.append(dict(構成=name, 系列=per["series"], 評価の位置=per["evaluations"], 記録の予定=v["total_records"],
                         ユニークなh=v["total_unique_h"], 状態の生成=v["total_state_generations"], 状態の実行回数=v["total_reservoir_runs"]))
    return pd.DataFrame(rows)


def states_summary(states: pd.DataFrame) -> pd.DataFrame:
    """stream の種類（系列・方法・構造）ごとの記録・COMPLETE・FAIL・実行中・中断の再試行の合計。"""
    table = states.assign(series=states.stream.str.split("_").str[0], method=states.stream.str.extract(r"_(sobol|tpe)_")[0],
                          structure=states.stream.str.split("_").str[1])
    return table.groupby(["series", "method", "structure"])[["n_records", "journal_complete", "journal_fail", "journal_running", "orphan_retries", "completed_from_record"]].sum(min_count=1).reset_index()


def file_sizes(folder: str) -> pd.DataFrame:
    rows = []
    for name in ("evaluations.jsonl", "selections.jsonl", "journal.log", "stream.json"):
        paths = glob.glob(os.path.join(folder, "streams", "*", name))
        rows.append(dict(file=name, n_files=len(paths), megabytes=sum(os.path.getsize(p) for p in paths) / 1e6))
    return pd.DataFrame(rows)


def write_report(folder: str, plan: dict, evaluations: pd.DataFrame, selections: pd.DataFrame, budgets: pd.DataFrame,
                 near: pd.DataFrame, states: pd.DataFrame, heading: tuple, manifest: dict) -> None:
    sizes = file_sizes(folder)
    n_rows = len(evaluations)
    per_row = sizes.set_index("file").loc["evaluations.jsonl", "megabytes"] * 1e6 / n_rows if n_rows else np.nan
    counts = evaluations.groupby(["series", "method", "structure"]).size().rename("n_evaluations").reset_index()
    best = (selections.groupby(["series", "method", "structure", "budget"]).j.agg(["median", "min", "max", "count"]).reset_index())
    seconds = evaluations.groupby(["method", "structure"])[["sec_state", "sec_solve", "sec_propose", "sec_register"]].mean().reset_index()
    lines = [
        f"# {heading[0]}：{plan['name']}：128 ノード基準の構造・探索範囲・最適化方法の探索（内側の得点だけ）",
        "",
        "- この REPORT は " + ("計画の既定の全探索（現行・広域）の集約。" if not heading[1] else "**短い確認、または既定と違う実行の集約**。既定との違い：" + "；".join(heading[1]) + "。"),

        f"- 条件：{plan['conditions']}",
        f"- 計画：{plan['plan']}。目的：{plan['purpose']}",
        f"- β の格子：{len(plan['betas'])} 点（{plan['betas'][0]:.3g}〜{plan['betas'][-1]:.3g}）、sha256 {plan['beta_grid_sha256']}、設定ファイル {plan['beta_grid_source']}（写しは beta_grid.json）。"
        "全構造・両系列で共通。観測や得点を理由に格子を変えていない。",
        "- この結果は、内側の得点 J(h)（外側 fold の train3 だけから作る）だけを含む。**外側 held の得点は計算も保存もしていない**。"
        "J は選択に使った得点であり、選択後の性能ではない。構造の優劣・採用は、外側の評価（structure_search_128_outer.py、本実行の後）まで判断しない。",
        "- 内側の各 fold は 2 濃度で学習し、端の濃度を外す内側 fold は外挿になる。外側（3 濃度で学習）とは問題が違い、選ぶ h がその違いに影響されうる（限界）。",
        f"- J(h, β) = 内側 3 fold × 選択用 seed {len(plan['selection_seeds'])} 個の MSE の平均、J(h) = min_β。同点：{plan['tie_rule']}",
        f"- TPE：optuna {plan['tpe']['sampler']['optuna']}、{plan['tpe']['proposal_rule']}。設定は plan.json（読み戻した実際の値）。",
        "- 環境：複製環境 awa_vca_tpe。pip check は tensorflow 2.13.1 と typing_extensions 4.16.0 の非互換を報告する。"
        "この解析は tensorflow を使わない。環境全体に問題が無いとは確認していない（environment.json）。",
        "",
        "## 評価の数",
        "```", counts.to_string(index=False), "```",
        "",
        "## 記録・ユニークな h・状態の生成の数（manifest.json。計画どおりの全探索の予定）",
        "- Sobol は 1 点の状態を 4 fold で共有する（記録は fold ごとに 1 件、ユニークな h と状態の生成は 1 回）。TPE は fold ごとに別の点（記録・h・状態の生成が 1 つずつ）。"
        "最初の n_init 点は TPE の共有の初期点で、記録は Sobol の stream にあり TPE の記録には数えない。512 は 256 の続き（同じ stream・同じ study）。",
        "```", manifest_table(manifest).to_string(index=False), "```",
        f"- 全探索の記録の合計の予定：{manifest['total_records']:,}。この実行の記録：{n_rows:,}。",
        "",
        "## 試行の状態（stream ごとの表は stream_states.csv。COMPLETE・FAIL・中断の再試行を区別する）",
        "- COMPLETE：評価が済み、記録がある試行（予算・選択の数え方の基準）。FAIL：中断で孤立した試行を再開のときに FAIL にしたもの（記録なし、同じ論理評価番号で再試行）。"
        "中断の再試行：events.jsonl の、記録の無いまま残って FAIL にした試行の数（orphan_retries）。completed_from_record：記録の後・tell の前に止まり、記録の J で COMPLETE に戻した試行の数。Sobol の stream は journal が無いので該当なし（NaN）。",
        "```", states_summary(states).to_string(index=False), "```",
        "",
        "## 予算に達した時点の選択の J（stream をまたいだ中央値・最小・最大。選択は selections.csv）",
        "```", best.to_string(index=False, float_format=lambda x: f"{x:.5g}"), "```",
        "",
        "## 保存の形式と容量",
        "- streams/<系列>_<構造>_rep<反復>_<方法>_fold<fold>/evaluations.jsonl：1 評価 1 行。"
        "格子の点ごとの J(h, β)（j_beta）、内側 fold × seed × β の MSE（mse、(選択用 seed, 内側 fold 3, 格子の点数)）、tr(G)・観測 SD・予測 SD・診断 (a)(b)、時間の列。",
        "- selections.jsonl：予算に達した時点の選択（h*・β*・J）。journal.log：TPE の study。stream.json：登録の記録。",
        "- 集約の表（このスクリプト）：evaluations.csv（要約の列）、selections.csv、diagnostics_budget.csv、diagnostics_near_tied.csv。",
        "```", sizes.to_string(index=False, float_format=lambda x: f"{x:.2f}"), "```",
        f"- evaluations.jsonl は 1 評価あたり約 {per_row:.0f} バイト。計画の全評価（{FULL_RUN_ROWS:,} 行）の見積もりは約 {per_row * FULL_RUN_ROWS / 1e6:.0f} MB"
        "（JSONL を実測の比で外挿。CSV の要約・journal は別に数十 MB 以下の見込み）。",
        "",
        "## 1 評価あたりの時間の平均 [s]（sec_state は状態の生成、sec_solve は読み出しの求解、sec_propose は TPE の提案、sec_register は TPE の登録）",
        "```", seconds.to_string(index=False, float_format=lambda x: f"{x:.3f}"), "```",
        "",
        "## 診断（保存だけ。予算・範囲・選択を変えない）",
        f"- 評価ごとの診断（evaluations.csv）：trace_ratio（β·d/tr G）、sd_ratio（低分散の比、{LOW_VARIANCE:g} 未満を印）、n_low_variance（内側 {int(evaluations.n_inner.iloc[0]) if n_rows else 0} 個のうち印の数）。"
        f"印の付いた評価：{int((evaluations.n_low_variance > 0).sum())} / {n_rows}。未定義の理由が付いた評価：{int((evaluations.undefined_reason != '').sum())}。",
        f"- 延長の目安・境界の指標：diagnostics_budget.csv（{len(budgets)} 行）。ほぼ tied の点：diagnostics_near_tied.csv（{len(near)} 行）。",
        "- 状態の大きさ（xS・xV の SD）は、選んだ h* での評価用 seed ごとの診断で、外側の評価のスクリプトで計算する。",
        "",
        "## 未了",
        "- 外側 held の評価・Ca の副評価・非入れ子の S1：structure_search_128_outer.py（探索をすべて確定した後。今回の承認の範囲外）。",
    ]
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def collect(folder: str, status: str = None) -> None:
    plan = json.load(open(os.path.join(folder, "plan.json")))
    streams = load_streams(folder)
    own = [r for directory in sorted(glob.glob(os.path.join(folder, "streams", "*")))
           for r in read_records(os.path.join(directory, "evaluations.jsonl"))]
    evaluations = pd.DataFrame([flatten(r) for r in own])
    evaluations.to_csv(os.path.join(folder, "evaluations.csv"), index=False)
    chosen = [r for directory in sorted(glob.glob(os.path.join(folder, "streams", "*")))
              for r in read_records(os.path.join(directory, "selections.jsonl"))]
    selections = pd.DataFrame([dict({k: v for k, v in r.items() if k not in ("params", "z", "j_beta")},
                                    params=json.dumps(r["params"]), z=json.dumps(r["z"]),
                                    **{f"j_b{b}": v for b, v in enumerate(r["j_beta"])}) for r in chosen])
    selections.to_csv(os.path.join(folder, "selections.csv"), index=False)
    budgets = budget_rows(streams, selections, plan["spaces"])
    budgets.to_csv(os.path.join(folder, "diagnostics_budget.csv"), index=False)
    near = near_tied_rows(streams, selections)
    near.to_csv(os.path.join(folder, "diagnostics_near_tied.csv"), index=False)
    states = stream_states(folder)
    states.to_csv(os.path.join(folder, "stream_states.csv"), index=False)
    manifest = json.load(open(os.path.join(folder, "manifest.json")))
    write_report(folder, plan, evaluations, selections, budgets, near, states, run_kind(plan, streams, selections), manifest)
    if status:
        day_folder, subfolder = os.path.split(os.path.normpath(folder))
        output.write_status(day_folder, dict(time=f"{subfolder[0:2]}:{subfolder[2:4]}:{subfolder[4:6]}", subfolder=subfolder,
                                             purpose=plan["purpose"].replace("|", "／")), status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--status", choices=["完了", "失敗"], help="日付フォルダの README.md の状態を書き換える")
    args = parser.parse_args()
    collect(args.folder, args.status)
    print(args.folder)


if __name__ == "__main__":
    main()
