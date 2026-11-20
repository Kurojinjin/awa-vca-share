"""範囲と予算の診断（docs/structure_search_128_revision_plan.md 7 節、第 3 層のうち、記録から再集計する部分）。

使い方（リポジトリの根から、複製環境 /data/opt/conda_envs/awa_vca_tpe/bin/python で）:
    python range_budget_diagnostics.py results/YYYY-MM-DD/HHMMSS_<探索>                                               # 本探索の結果フォルダ
    python range_budget_diagnostics.py <短い確認のフォルダ> --structures T128 S256 --reps 1 --budgets 12 16          # 短い確認

探索の結果フォルダ（streams/<系列>_<構造>_rep<反復>_<方法>_fold<fold>/ の evaluations.jsonl・selections.jsonl・events.jsonl）を読むだけで、そこには書かない。
計算は記録の値だけ。状態・読み出し・得点は再計算しない。外側 held の性能は記録に無いので扱わない。
出力は新しい結果フォルダ（awa_vca/output.run_folder）：config.json、completeness.csv、events.csv、selections.csv、current_vs_wide.csv、budget_improvement.csv、
boundary.csv、wide_regions.csv、posthoc_subset.csv、beta_edges.csv、structure_pairs.csv、structure_pair_signs.csv、REPORT.md（数値と定義だけ）。

期待する stream は plan.json の構成（系列・構造・反復・予算・n_init）と --structures・--reps・--folds・--budgets から決める。
完全性の照合（completeness.csv）は、期待と違っても止めずに表に記録する。完全でない stream があれば、completeness.csv・events.csv・REPORT.md を書いた後で、以降の表を作らずに止まる。
TPE の方法の系列は、structure_search_128.method_rows と同じ並び（Sobol の最初の n_init 点 ＋ 自分の記録）。
"""
import argparse
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

from awa_vca import output
from awa_vca.data import file_sha256
from awa_vca.nested_selection import RANGES, STRUCTURES, TOP_POINTS, best_index, boundary_count, verified_plan_betas
from structure_search_128 import read_records, stream_dir

METHODS = ["sobol", "tpe"]
FOLDS = [0, 1, 2, 3]
KEY_NAMES = ["series", "structure", "rep", "method", "fold"]
LEAK_NAMES = ("alpha", "alpha_s", "alpha_v")
SLIM_NAMES = ["logical_evaluation", "optuna_trial_number", "beta_grid_sha256", "j", "z", "params", "beta_index"]


# ---------------------------------------------------------------- 読み込み
def slim(record: dict) -> dict:
    """評価の記録 → 集計に使う値だけ（j_beta は長さだけ残す）。必要な項目が無ければ KeyError で止まる。"""
    return dict({name: record[name] for name in SLIM_NAMES}, n_j_beta=len(record["j_beta"]))


def read_slim(path: str) -> list:
    """evaluations.jsonl を 1 行ずつ読み、slim にする。無いファイルは []（記録 0 件）。読めない行（壊れた JSON）は止まる。"""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(slim(json.loads(line)))
    return rows


def load_stream(folder: str, key: tuple) -> dict:
    """1 本の stream の、評価（slim）・選択の snapshot・イベント。key = (系列, 構造, 反復, 方法, fold)。"""
    series, structure, rep, method, fold = key
    directory = stream_dir(folder, series, structure, rep, method, fold)
    return dict(rows=read_slim(os.path.join(directory, "evaluations.jsonl")),
                selections=read_records(os.path.join(directory, "selections.jsonl")),
                events=read_records(os.path.join(directory, "events.jsonl")))


def expected_keys(plan: dict, structures: list, reps: list, folds: list) -> list:
    """期待する stream：系列 × 構造 × 反復 × 方法 × fold。"""
    return list(itertools.product(plan["series"], structures, reps, METHODS, folds))


def key_columns(key: tuple) -> dict:
    return dict(zip(KEY_NAMES, key))


def method_series(streams: dict, key: tuple, n_init: int) -> list:
    """key の方法の系列の評価（試行番号の順）。TPE は Sobol の最初の n_init 点に自分の記録が続く。"""
    series, structure, rep, method, fold = key
    own = streams[key]["rows"]
    if method == "sobol":
        return own
    return streams[(series, structure, rep, "sobol", fold)]["rows"][:n_init] + own


# ---------------------------------------------------------------- 1. 完全性
def completeness_row(key: tuple, streams: dict, plan_sha: str, n_beta: int, n_init: int, budgets: list) -> dict:
    """1 本の stream の照合。期待：記録数（Sobol は max(budgets)、TPE は max(budgets) − n_init）、論理評価番号の連続（Sobol は 1..、TPE は n_init + 1..）、
    beta_grid_sha256 の一致、j_beta の長さ、snapshot（各予算にちょうど 1 つ）、snapshot が記録の最小の J の点と同じ。"""
    stream = streams[key]
    rows, method = stream["rows"], key[3]
    first = 1 if method == "sobol" else n_init + 1
    expected = max(budgets) - first + 1
    evaluations = [r["logical_evaluation"] for r in rows]
    wanted = set(range(first, first + expected))
    snapshots = Counter(s["budget"] for s in stream["selections"])
    series = method_series(streams, key, n_init)
    mismatch = sum(1 for s in stream["selections"] if s["budget"] <= len(series) and not same_selection(s, series))
    row = dict(key_columns(key), expected_records=expected, n_records=len(rows),
               n_missing=len(wanted - set(evaluations)), n_duplicate=len(evaluations) - len(set(evaluations)),
               n_unexpected_evaluation=len(set(evaluations) - wanted),
               sequence_ok=evaluations == list(range(first, first + len(rows))),
               n_hash_mismatch=sum(1 for r in rows if r["beta_grid_sha256"] != plan_sha),
               n_j_beta_wrong_length=sum(1 for r in rows if r["n_j_beta"] != n_beta),
               n_snapshot_low=snapshots[budgets[0]], n_snapshot_high=snapshots[budgets[1]],
               n_snapshot_other=sum(v for b, v in snapshots.items() if b not in budgets),
               n_selection_mismatch=mismatch)
    row["state"] = stream_state(row)
    return row


def same_selection(snapshot: dict, series: list) -> bool:
    """snapshot の試行・J が、方法の系列の最初の budget 評価の最小の J の点（同値は先の点）と同じ。"""
    budget = snapshot["budget"]
    best = series[best_index([r["j"] for r in series[:budget]])]
    return snapshot["logical_evaluation"] == best["logical_evaluation"] and snapshot["j"] == best["j"]


def stream_state(row: dict) -> str:
    """完全・不足・余剰・不整合。hash・j_beta の長さの違いは、記録数に関わらず不整合。"""
    if row["n_hash_mismatch"] or row["n_j_beta_wrong_length"]:
        return "不整合"
    if row["n_records"] < row["expected_records"]:
        return "不足"
    if row["n_records"] > row["expected_records"]:
        return "余剰"
    snapshots_ok = row["n_snapshot_low"] == 1 and row["n_snapshot_high"] == 1 and row["n_snapshot_other"] == 0
    return "完全" if row["sequence_ok"] and snapshots_ok and row["n_selection_mismatch"] == 0 else "不整合"


def unexpected_stream_folders(folder: str, keys: list) -> list:
    """streams/ にあるが、期待する stream に無いフォルダの名前（件数を REPORT に書く）。"""
    expected = {os.path.basename(stream_dir(folder, *k)) for k in keys}
    return sorted(set(os.listdir(os.path.join(folder, "streams"))) - expected)


# ---------------------------------------------------------------- 2. イベント
def event_row(key: tuple, stream: dict) -> dict:
    """events.jsonl の件数。FAIL にした試行、記録から完了させた試行、除去した journal のロック。
    TPE は optuna_trial_number − (logical_evaluation − 1)（FAIL による再試行で生じるずれ）の最大と、ずれた記録の数。Sobol は該当なし（空欄）。"""
    failed = completed = locks = 0
    for event in stream["events"]:
        if "lock_target" in event:
            locks += 1
        else:
            failed += len(event["failed_without_record"])
            completed += len(event["completed_from_record"])
    row = dict(key_columns(key), n_events=len(stream["events"]), failed_without_record=failed, completed_from_record=completed,
               journal_lock_removed=locks, max_trial_shift=None, n_shifted_records=None)
    if key[3] == "tpe" and stream["rows"]:
        shifts = [r["optuna_trial_number"] - (r["logical_evaluation"] - 1) for r in stream["rows"]]
        row.update(max_trial_shift=max(shifts), n_shifted_records=sum(1 for s in shifts if s != 0))
    return row


# ---------------------------------------------------------------- 3. 選択
def selection_table(streams: dict, keys: list, budgets: list, n_beta: int) -> pd.DataFrame:
    """選択の snapshot（selections.jsonl の h*・β*・J）。beta_at_edge：β* の番号が 0 か最後。"""
    rows = []
    for key in keys:
        by_budget = {s["budget"]: s for s in streams[key]["selections"]}
        for budget in budgets:
            s = by_budget[budget]
            rows.append(dict(key_columns(key), budget=budget, logical_evaluation=s["logical_evaluation"], params=json.dumps(s["params"]),
                             z=json.dumps(s["z"]), j=s["j"], beta=s["beta"], beta_index=s["beta_index"], n_beta=n_beta,
                             beta_at_edge=s["beta_index"] in (0, n_beta - 1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. 同じ予算の直接の比較
def current_vs_wide_table(selections: pd.DataFrame) -> pd.DataFrame:
    """同じ（方法・構造・反復・fold・予算）での J(h*)_wide − J(h*)_current。"""
    index = ["method", "structure", "rep", "fold", "budget"]
    current = selections[selections.series == "current"][index + ["j"]].rename(columns={"j": "j_current"})
    wide = selections[selections.series == "wide"][index + ["j"]].rename(columns={"j": "j_wide"})
    table = current.merge(wide, on=index, validate="one_to_one")
    table["wide_minus_current"] = table.j_wide - table.j_current
    return table


# ---------------------------------------------------------------- 5. 予算による改善
def budget_improvement_table(streams: dict, keys: list, n_init: int, budgets: list) -> pd.DataFrame:
    """方法の系列の best-so-far の J を、n_init・budgets[0]・budgets[1] の時点で。relative_improvement = (J_low − J_high) / J_low。"""
    low, high = budgets
    rows = []
    for key in keys:
        best = np.minimum.accumulate([r["j"] for r in method_series(streams, key, n_init)])
        rows.append(dict(key_columns(key), n_start=n_init, best_j_start=best[n_init - 1], budget_low=low, best_j_low=best[low - 1],
                         budget_high=high, best_j_high=best[high - 1], relative_improvement=(best[low - 1] - best[high - 1]) / best[low - 1]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. 境界
def top_points(j: list) -> np.ndarray:
    """J の小さい上位 TOP_POINTS 点の位置（同値は先の点）。nested_selection.boundary_count と同じ規則。"""
    return np.argsort(np.asarray(j), kind="stable")[:TOP_POINTS]


def boundary_table(streams: dict, keys: list, n_init: int, budgets: list, space_names: dict) -> pd.DataFrame:
    """方法の系列の最初の budget 点のうち上位 10 点の、変数ごとの z > 0.95（上端）と z < 0.05（下端）の数。space_names：{(系列, 構造): [変数名]}（z の列の順）。"""
    rows = []
    for key in keys:
        series = method_series(streams, key, n_init)
        names = space_names[(key[0], key[1])]
        for budget in budgets:
            used = series[:budget]
            counts = boundary_count(np.array([r["z"] for r in used]), np.array([r["j"] for r in used]))
            for i, name in enumerate(names):
                rows.append(dict(key_columns(key), budget=budget, variable=name, n_upper=int(counts["per_variable"][i]),
                                 n_lower=int(counts["per_variable_lower"][i]), n_top=counts["n_top"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 7. 広域の上位の点の領域
def region_flags(params: dict) -> dict:
    """点がどの領域にあるか。α：漏れ率のどれかが < 0.01。input_scale：< 0.01・> 1・> 3。inter_scale（二段だけ）：< 0.03・> 1・> 3。"""
    flags = dict(alpha_below_0p01=any(v < 0.01 for k, v in params.items() if k in LEAK_NAMES),
                 input_below_0p01=params["input_scale"] < 0.01, input_above_1=params["input_scale"] > 1, input_above_3=params["input_scale"] > 3)
    if "inter_scale" in params:
        flags.update(inter_below_0p03=params["inter_scale"] < 0.03, inter_above_1=params["inter_scale"] > 1, inter_above_3=params["inter_scale"] > 3)
    return flags


def region_table(streams: dict, keys: list, n_init: int, budgets: list, selections: pd.DataFrame) -> pd.DataFrame:
    """wide の方法の系列の、最初の budget 点のうち上位 10 点（group = top10）と h*（group = h_star）が各領域にある数。S 構造は inter_scale が無いので、その列は空欄。"""
    rows = []
    for key in keys:
        series = method_series(streams, key, n_init)
        for budget in budgets:
            used = series[:budget]
            top = [used[i]["params"] for i in top_points([r["j"] for r in used])]
            chosen = selections[(selections.series == key[0]) & (selections.structure == key[1]) & (selections.rep == key[2])
                                & (selections.method == key[3]) & (selections.fold == key[4]) & (selections.budget == budget)]
            h_star = [json.loads(p) for p in chosen.params]
            for group, points in (("top10", top), ("h_star", h_star)):
                counts = Counter()
                for p in points:
                    counts.update({name: int(flag) for name, flag in region_flags(p).items()})
                rows.append(dict(key_columns(key), budget=budget, group=group, n_points=len(points), **counts))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 8. 事後の部分集合
def range_name(variable: str) -> str:
    """変数名 → RANGES の項目名（漏れ率 3 種は leak）。"""
    return "leak" if variable in LEAK_NAMES else variable


def in_current_box(params: dict) -> bool:
    """現行の範囲（RANGES["current"]）の箱に、全変数が入る（端を含む）。"""
    box = RANGES["current"]
    return all(box[range_name(k)][0] <= v <= box[range_name(k)][1] for k, v in params.items())


def posthoc_table(streams: dict, keys: list, n_init: int, budgets: list) -> pd.DataFrame:
    """wide の方法の系列の最初の budget 点のうち、現行の箱に入る点の数とその中の最良の J（無ければ空欄）。同じ予算の直接の比較ではない。"""
    rows = []
    for key in keys:
        series = method_series(streams, key, n_init)
        for budget in budgets:
            inside = [r["j"] for r in series[:budget] if in_current_box(r["params"])]
            rows.append(dict(key_columns(key), budget=budget, n_points=budget, n_in_current_box=len(inside),
                             best_j_in_current_box=min(inside) if inside else None,
                             note="同じ予算の直接の比較ではない（wide の保存した点のうち、現行の箱に入る点）"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 9. β の端
def beta_edge_table(streams: dict, keys: list, selections: pd.DataFrame, n_beta: int) -> pd.DataFrame:
    """系列・方法・構造ごとの β の端（番号 0 と最後）の数。target = evaluations：各 stream の自分の評価記録（TPE は共有の最初の n_init 点を含まない）、
    target = selection：h* の選択（予算ごと）。"""
    rows = []
    for key in keys:
        indices = np.array([r["beta_index"] for r in streams[key]["rows"]], dtype=int)
        rows.append(dict(key_columns(key), target="evaluations", budget=None, n=len(indices),
                         n_first=int((indices == 0).sum()), n_last=int((indices == n_beta - 1).sum())))
    for _, s in selections.iterrows():
        rows.append(dict(series=s.series, structure=s.structure, rep=s.rep, method=s.method, fold=s.fold, target="selection", budget=s.budget, n=1,
                         n_first=int(s.beta_index == 0), n_last=int(s.beta_index == n_beta - 1)))
    table = pd.DataFrame(rows)
    table["budget"] = table.budget.astype("Int64")
    return table.groupby(["series", "method", "structure", "target", "budget"], dropna=False)[["n", "n_first", "n_last"]].sum().reset_index()


# ---------------------------------------------------------------- 10. 構造の対の差
def structure_pair_table(selections: pd.DataFrame, structures: list) -> pd.DataFrame:
    """同じ（系列・方法・予算・反復・fold）での、構造の対（a が簡潔な方。STRUCTURES の順）ごとの J(h*)_b − J(h*)_a と符号。"""
    index = ["series", "method", "budget", "rep", "fold"]
    wide = selections.pivot(index=index, columns="structure", values="j")
    rows = []
    for a, b in itertools.combinations([t for t in STRUCTURES if t in structures], 2):
        table = wide[[a, b]].reset_index()
        table["structure_a"], table["structure_b"] = a, b
        table["j_a"], table["j_b"] = table[a], table[b]
        table["b_minus_a"] = table.j_b - table.j_a
        table["sign"] = np.sign(table.b_minus_a).astype(int)
        rows.append(table[index + ["structure_a", "structure_b", "j_a", "j_b", "b_minus_a", "sign"]])
    return pd.concat(rows, ignore_index=True)


def structure_pair_signs(pairs: pd.DataFrame) -> pd.DataFrame:
    """（系列・方法・予算・構造の対）ごとに、反復 × fold のセルの符号の数。n_sign_agree = max(正の数, 負の数)（同じ符号のセルの最大数）。統計的な検定はしない。"""
    grouped = pairs.groupby(["series", "method", "budget", "structure_a", "structure_b"])
    table = grouped.agg(n_cells=("sign", "size"), n_positive=("sign", lambda s: int((s > 0).sum())),
                        n_negative=("sign", lambda s: int((s < 0).sum())), n_zero=("sign", lambda s: int((s == 0).sum()))).reset_index()
    table["n_sign_agree"] = table[["n_positive", "n_negative"]].max(axis=1)
    return table


# ---------------------------------------------------------------- 実行・REPORT
def load_plan(folder: str) -> tuple:
    """plan.json と、照合した β の格子。系列は current・wide の 2 つであること。"""
    with open(os.path.join(folder, "plan.json")) as f:
        plan = json.load(f)
    if list(plan["series"]) != ["current", "wide"]:
        raise ValueError(f"plan.json の系列が current・wide ではない: {list(plan['series'])}")
    betas, sha = verified_plan_betas(plan)
    return plan, betas, sha


def check_arguments(plan: dict, structures: list, reps: list, folds: list, budgets: list) -> None:
    """入力の境界の検査。budgets は昇順の 2 つ（snapshot の予算）で、n_init より大きい。"""
    if len(budgets) != 2 or budgets[0] >= budgets[1] or budgets[0] <= plan["n_init"]:
        raise ValueError(f"budgets は n_init（{plan['n_init']}）より大きい昇順の 2 つ: {budgets}")
    if not set(structures) <= set(STRUCTURES) or not set(reps) <= set(plan["reps"]) or not set(folds) <= set(FOLDS):
        raise ValueError(f"構造・反復・fold が plan.json の範囲に無い: {structures} {reps} {folds}")


def diagnose(folder: str, out: str, structures: list, reps: list, folds: list, budgets: list) -> None:
    """探索の結果フォルダ folder を読み、out に表と REPORT.md を書く。完全でない stream があれば、完全性・イベントの表と REPORT を書いて ValueError。"""
    plan, betas, sha = load_plan(folder)
    check_arguments(plan, structures, reps, folds, budgets)
    n_init, n_beta = plan["n_init"], len(betas)
    keys = expected_keys(plan, structures, reps, folds)
    streams = {key: load_stream(folder, key) for key in keys}
    completeness = pd.DataFrame([completeness_row(k, streams, sha, n_beta, n_init, budgets) for k in keys])
    events = pd.DataFrame([event_row(k, streams[k]) for k in keys])
    completeness.to_csv(os.path.join(out, "completeness.csv"), index=False)
    events.to_csv(os.path.join(out, "events.csv"), index=False)
    unexpected = unexpected_stream_folders(folder, keys)
    lines = report_head(folder, plan, structures, reps, folds, budgets, completeness, events, unexpected)
    incomplete = int((completeness.state != "完全").sum())
    if incomplete:
        lines += ["", f"- 完全でない stream が {incomplete} 本あるため、以降の表は作っていない（completeness.csv を見て、探索の記録を確かめてから再実行する）。"]
        write_report(out, lines)
        raise ValueError(f"完全でない stream が {incomplete} 本: {out}/completeness.csv")
    tables = analysis_tables(streams, keys, plan, n_beta, budgets, structures)
    for name, table in tables.items():
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    write_report(out, lines + report_tables(tables, n_beta))


def analysis_tables(streams: dict, keys: list, plan: dict, n_beta: int, budgets: list, structures: list) -> dict:
    """完全な記録から表 3〜10 を作る。"""
    n_init = plan["n_init"]
    selections = selection_table(streams, keys, budgets, n_beta)
    wide_keys = [k for k in keys if k[0] == "wide"]
    names = {(s, t): list(plan["spaces"][s][t]) for s in plan["series"] for t in structures}
    pairs = structure_pair_table(selections, structures)
    return dict(selections=selections, current_vs_wide=current_vs_wide_table(selections),
                budget_improvement=budget_improvement_table(streams, keys, n_init, budgets),
                boundary=boundary_table(streams, keys, n_init, budgets, names),
                wide_regions=region_table(streams, wide_keys, n_init, budgets, selections),
                posthoc_subset=posthoc_table(streams, wide_keys, n_init, budgets),
                beta_edges=beta_edge_table(streams, keys, selections, n_beta),
                structure_pairs=pairs, structure_pair_signs=structure_pair_signs(pairs))


def report_head(folder: str, plan: dict, structures: list, reps: list, folds: list, budgets: list, completeness: pd.DataFrame,
                events: pd.DataFrame, unexpected: list) -> list:
    """REPORT の条件・完全性・イベントの節。"""
    states = completeness.groupby(["series", "method"]).state.value_counts().unstack(fill_value=0)
    totals = events[["n_events", "failed_without_record", "completed_from_record", "journal_lock_removed", "n_shifted_records"]].sum()
    return [
        "# 範囲と予算の診断（探索の記録からの再集計。外側 held の性能は扱わない）", "",
        f"- 探索の結果フォルダ：{folder}（読むだけ）。計画：{plan['plan']}（7 節）。",
        f"- 対象：系列 current・wide、構造 {structures}、反復 {reps}、fold {folds}、n_init {plan['n_init']}、予算 {budgets}、β の格子 {len(plan['betas'])} 点（sha256 {plan['beta_grid_sha256']}）。",
        "- 値は、記録（evaluations.jsonl・selections.jsonl・events.jsonl）の値だけから集計した。状態・読み出し・得点は再計算していない。",
        "- TPE の方法の系列は、Sobol の最初の n_init 点 ＋ TPE の記録（structure_search_128.method_rows と同じ並び）。", "",
        "## 完全性（completeness.csv）",
        f"- 期待する stream：{len(completeness)} 本（系列 × 構造 × 反復 × 方法 × fold）。期待に無い stream フォルダ：{len(unexpected)} 件{'（' + '、'.join(unexpected) + '）' if unexpected else ''}。",
        "- 期待する記録数：Sobol は max(予算)、TPE は max(予算) − n_init。論理評価番号は Sobol が 1..、TPE が n_init + 1.. の連続。全記録の beta_grid_sha256 が plan.json と一致。"
        "j_beta の長さが格子の点数。snapshot が各予算にちょうど 1 つ。snapshot が、方法の系列の最初の budget 評価の最小の J（同値は先の点）と同じ試行・J。",
        "- 状態：不整合（hash・j_beta の長さの違い、または記録数が期待どおりで連続・snapshot・選択の照合が合わない）、不足（記録数が期待より少ない）、余剰（多い）、完全。",
        "```", states.to_string(), "```", "",
        "## イベント（events.csv）",
        f"- 合計：events.jsonl の行 {int(totals.n_events)}、FAIL にした試行（failed_without_record）{int(totals.failed_without_record)}、"
        f"記録から完了させた試行（completed_from_record）{int(totals.completed_from_record)}、除去した journal のロック {int(totals.journal_lock_removed)}。",
        f"- TPE の記録のうち optuna_trial_number ≠ logical_evaluation − 1 の記録：{int(totals.n_shifted_records)} 件（max_trial_shift は stream ごと。Sobol は空欄）。",
    ]


def report_tables(tables: dict, n_beta: int) -> list:
    """REPORT の表 3〜10 の定義・行数と、数えただけの合計。"""
    selections, edges = tables["selections"], tables["beta_edges"]
    evaluations, chosen = edges[edges.target == "evaluations"], edges[edges.target == "selection"]
    return [
        "", "## 表（行数と定義）",
        f"- selections.csv（{len(selections)} 行）：系列 × 方法 × 構造 × 反復 × fold × 予算の h*（params・z）、J(h*)、β*、beta_index、beta_at_edge（beta_index が 0 か最後 {n_beta - 1}）。",
        f"- current_vs_wide.csv（{len(tables['current_vs_wide'])} 行）：同じ（方法・構造・反復・fold・予算）での J(h*)_wide − J(h*)_current。",
        f"- budget_improvement.csv（{len(tables['budget_improvement'])} 行）：方法の系列の best-so-far の J（n_init・予算の低い方・高い方）と、relative_improvement = (J_low − J_high) / J_low。",
        f"- boundary.csv（{len(tables['boundary'])} 行）：方法の系列の最初の budget 点のうち J の小さい上位 {TOP_POINTS} 点（同値は先の点）の、変数ごとの z > 0.95（n_upper）・z < 0.05（n_lower）の数。",
        f"- wide_regions.csv（{len(tables['wide_regions'])} 行）：wide の上位 {TOP_POINTS} 点（top10）と h*（h_star）が各領域にある数。領域：漏れ率のどれかが < 0.01、input_scale < 0.01・> 1・> 3、"
        "inter_scale < 0.03・> 1・> 3（S 構造は inter_scale が無く空欄）。",
        f"- posthoc_subset.csv（{len(tables['posthoc_subset'])} 行）：wide の方法の系列の最初の budget 点のうち、現行の範囲の箱（RANGES[current]、端を含む）に入る点の数とその中の最良の J。"
        "同じ予算の直接の比較ではない。",
        f"- beta_edges.csv（{len(edges)} 行）：系列・方法・構造ごとの beta_index = 0（n_first）・最後（n_last）の数。target = evaluations は各 stream の自分の評価記録"
        "（TPE は共有の最初の n_init 点を含まない）、target = selection は h*（予算ごと）。",
        f"- structure_pairs.csv（{len(tables['structure_pairs'])} 行）：構造の対（a は簡潔な方）ごとの J(h*)_b − J(h*)_a と符号。structure_pair_signs.csv（{len(tables['structure_pair_signs'])} 行）：反復 × fold のセルの符号の数。"
        "n_sign_agree = max(正の数, 負の数)。統計的な検定はしない。",
        "", "## 数えた合計（解釈は書かない）",
        f"- β が格子の端の評価：番号 0 が {int(evaluations.n_first.sum())} / {int(evaluations.n.sum())}、最後が {int(evaluations.n_last.sum())} / {int(evaluations.n.sum())}。",
        f"- β* が格子の端の h*：番号 0 が {int(chosen.n_first.sum())} / {int(chosen.n.sum())}、最後が {int(chosen.n_last.sum())} / {int(chosen.n.sum())}（予算の分を合わせて）。",
    ]


def write_report(out: str, lines: list) -> None:
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="探索の結果フォルダ（読むだけ）")
    parser.add_argument("--structures", nargs="+", choices=list(STRUCTURES), default=list(STRUCTURES))
    parser.add_argument("--reps", type=int, nargs="+", default=None, help="既定は plan.json の反復")
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS)
    parser.add_argument("--budgets", type=int, nargs=2, default=None, help="snapshot の予算（昇順の 2 つ）。既定は plan.json の系列の予算")
    parser.add_argument("--name", default="range_budget_diagnostics", help="結果フォルダの名前")
    args = parser.parse_args()
    plan, _, _ = load_plan(args.folder)
    reps = args.reps or plan["reps"]
    budgets = args.budgets or plan["series"]["current"]["budgets"]
    with output.run_folder(args.name, f"範囲と予算の診断（探索 {args.folder} の記録からの再集計。構造 {args.structures}、反復 {reps}、予算 {budgets}）") as out:
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(search_folder=args.folder, plan_sha256=file_sha256(os.path.join(args.folder, "plan.json")), structures=args.structures,
                           reps=reps, folds=args.folds, budgets=budgets, argv=sys.argv), f, indent=1, ensure_ascii=False)
        diagnose(args.folder, out, args.structures, reps, args.folds, budgets)
    print(out)


if __name__ == "__main__":
    main()
