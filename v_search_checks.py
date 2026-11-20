"""V の探索（v_search.py）の完了後の完全性の確認と、報告用の表（2026-11-12 の利用者の指示）。記録を読むだけで、得点は計算し直さない。

確かめること：
  stream 60 本、評価の記録 57,600（Sobol 30 × 1,024 ＋ TPE 30 × 896）と論理評価 61,440（＝ 記録 ＋ 共有の 128 点 × 30）を分けて数える
  論理評価番号の連続（Sobol 1〜1,024、TPE 129〜1,024）、重複なし、TPE の seed ＝ 基本 seed ＋ n
  全記録の β 格子の sha256・主指標の sha256 が plan と一致、J と濃度別の NRMSE が有限
  TPE の journal：FAIL（state 3）の試行が無い、登録した 128 点の J が Sobol の最初の 128 点の J と一致
  snapshot 180 件（各 stream 256・512・1,024）が記録から同じ規則（J → 論理評価番号）で再現できる
  代表候補（representatives.csv）が記録から同じ規則で再現できる、evaluations.csv の行数
  凍結 045914 の manifest のファイルと、結果フォルダの code_sha256.csv のファイルが現在も一致
  ジョブのログの Traceback・Error、invocations の数、日付フォルダの README の状態
出力（新しい結果フォルダ）：checks.json、file_checks.csv、representatives_detail.csv、diff_vs_s128.csv、rep_best_range.csv、
  output_sha256.csv（探索の結果フォルダの全ファイル）、REPORT.md
使い方：python v_search_checks.py <探索の結果フォルダ> <凍結の manifest.csv>
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import v_search as vs
from awa_vca.data import file_sha256
from awa_vca.output import run_folder

CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]
N_SOBOL, N_TPE_OWN, N_INIT = 1024, 896, 128
BUDGETS = [256, 512, 1024]
FAIL_STATE = 3      # optuna.trial.TrialState.FAIL


def read_jsonl(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f]


def stream_records(folder: str) -> dict:
    """{(series, structure, rep, method): 記録の list}。"""
    out = {}
    for series in vs.RANGES:
        for structure in vs.STRUCTURES:
            for rep in vs.REPS:
                for method in vs.METHODS:
                    path = os.path.join(vs.stream_dir(folder, series, structure, rep, method), "evaluations.jsonl")
                    out[(series, structure, rep, method)] = read_jsonl(path)
    return out


def check_records(records: dict, plan: dict) -> dict:
    bad = dict(count=[], numbering=[], hash=[], nonfinite=[], tpe_seed=[])
    for key, rows in records.items():
        series, structure, rep, method = key
        trials = [r["trial"] for r in rows]
        expected = list(range(1, N_SOBOL + 1)) if method == "sobol" else list(range(N_INIT + 1, N_SOBOL + 1))
        if len(rows) != len(expected):
            bad["count"].append(key)
        if trials != expected or any(r["logical_evaluation"] != r["trial"] for r in rows):
            bad["numbering"].append(key)
        if any(r["beta_grid_sha256"] != plan["beta_grid_sha256"] or r["primary_metric_sha256"] != plan["primary_metric_sha256"] for r in rows):
            bad["hash"].append(key)
        if any(not np.isfinite(r["j"]) or not np.isfinite(np.array(r["nrmse_at_beta"])).all() for r in rows):
            bad["nonfinite"].append(key)
        if method == "tpe":
            base = vs.base_seed(series, structure, rep)
            if any(r["tpe_seed"] != base + r["trial"] for r in rows):
                bad["tpe_seed"].append(key)
    return {k: [list(map(str, v)) for v in vals] for k, vals in bad.items()}


def check_journals(folder: str, records: dict) -> dict:
    """TPE の journal の FAIL の数と、登録した 128 点の J と Sobol の最初の 128 点の一致。"""
    fails, register_mismatch = {}, []
    for (series, structure, rep, method) in records:
        if method != "tpe":
            continue
        d = vs.stream_dir(folder, series, structure, rep, method)
        n_fail = sum(1 for op in read_jsonl(os.path.join(d, "journal.log")) if op.get("state") == FAIL_STATE)
        if n_fail:
            fails[os.path.basename(d)] = n_fail
        registered = json.load(open(os.path.join(d, "stream.json")))["registered_j"]
        sobol_j = [r["j"] for r in records[(series, structure, rep, "sobol")][:N_INIT]]
        if registered != sobol_j:
            register_mismatch.append(os.path.basename(d))
    return dict(journal_fail=fails, register_mismatch=register_mismatch)


def best(rows: list) -> dict:
    return min(rows, key=lambda r: (r["j"], r["trial"]))


def check_snapshots(folder: str, records: dict) -> dict:
    """各 stream の snapshot を、記録から J → 論理評価番号 の規則で再現して照合する。"""
    n, mismatch = 0, []
    for key in records:
        series, structure, rep, method = key
        snaps = read_jsonl(os.path.join(vs.stream_dir(folder, *key), "selections.jsonl"))
        n += len(snaps)
        if [s["budget"] for s in snaps] != BUDGETS:
            mismatch.append(f"{key}: budgets {[s['budget'] for s in snaps]}")
            continue
        history = records[key] if method == "sobol" else records[(series, structure, rep, "sobol")][:N_INIT] + records[key]
        for s in snaps:
            b = best([r for r in history if r["trial"] <= s["budget"]])
            if (b["trial"], b["j"], b["beta_index"]) != (s["trial"], s["j"], s["beta_index"]):
                mismatch.append(f"{key} budget {s['budget']}")
    return dict(n_snapshots=n, snapshot_mismatch=mismatch)


def check_representatives(folder: str, records: dict) -> dict:
    """範囲・構造ごとの J 最小（同値は 反復 → Sobol を先 → 論理評価番号）を記録から求め、representatives.csv と照合する。"""
    table = pd.read_csv(os.path.join(folder, "representatives.csv"))
    mismatch = []
    for series in vs.RANGES:
        for structure in vs.STRUCTURES:
            rows = [r for (s, st, _, _), rs in records.items() if s == series and st == structure for r in rs]
            b = min(rows, key=lambda r: (r["j"], r["rep"], 0 if r["method"] == "sobol" else 1, r["trial"]))
            got = table[(table.series == series) & (table.structure == structure)]
            if len(got) != 1 or (int(got.rep.iloc[0]), got.method.iloc[0], int(got.trial.iloc[0])) != (b["rep"], b["method"], b["trial"]) \
                    or got.j.iloc[0] != b["j"]:
                mismatch.append(f"{series} {structure}")
    return dict(n_representatives=len(table), representative_mismatch=mismatch)


def check_files(manifest: str, folder: str) -> pd.DataFrame:
    """凍結の manifest と code_sha256.csv の各ファイルの、現在の sha256 との一致。"""
    rows = []
    for source, path in [("freeze_manifest", manifest), ("code_sha256", os.path.join(folder, "code_sha256.csv"))]:
        for _, r in pd.read_csv(path).iterrows():
            now = file_sha256(r.file) if os.path.exists(r.file) else "missing"
            rows.append(dict(source=source, file=r.file, frozen=r.sha256, current=now, match=now == r.sha256))
    return pd.DataFrame(rows)


def check_logs(folder: str) -> dict:
    flagged = {}
    for path in sorted(glob.glob(os.path.join(folder, "logs", "*.log"))):
        text = open(path).read()
        n = text.count("Traceback") + text.count("Error")
        if n:
            flagged[os.path.basename(path)] = n
    return dict(n_job_logs=len(glob.glob(os.path.join(folder, "logs", "*.log"))), logs_with_error=flagged,
                n_invocations=len(read_jsonl(os.path.join(folder, "invocations.jsonl"))))


def readme_status(folder: str) -> str:
    day_folder, sub = os.path.split(folder.rstrip("/"))
    lines = [l for l in open(os.path.join(day_folder, "README.md")).read().splitlines() if f"[{sub}]" in l]
    return lines[0].split("|")[-2].strip() if lines else "（行なし）"


def output_hashes(folder: str) -> pd.DataFrame:
    paths = sorted(p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if os.path.isfile(p))
    return pd.DataFrame([dict(file=os.path.relpath(p, folder), bytes=os.path.getsize(p), sha256=file_sha256(p)) for p in paths])


# ---------------------------------------------------------------- 報告用の表（集約の CSV を読むだけ）
def representatives_detail(folder: str) -> pd.DataFrame:
    rep = pd.read_csv(os.path.join(folder, "representatives.csv"))
    cols = ["series", "structure", "rep", "method", "trial", "j", "beta", "m0"] + [f"n0_c{int(c)}" for c in CONCENTRATIONS] \
        + [f"m0_c{int(c)}" for c in CONCENTRATIONS] + ["e_stim", "e_post"] + [c for c in rep.columns if c.startswith("param_")]
    return rep[cols]


def diff_vs_s128(detail: pd.DataFrame) -> pd.DataFrame:
    """同じ範囲の S128 の代表候補との差（J と濃度別の N0）と、差が負・正・0 の濃度の数。"""
    rows = []
    n0 = [f"n0_c{int(c)}" for c in CONCENTRATIONS]
    for series, g in detail.groupby("series", sort=False):
        ref = g[g.structure == "S128"].iloc[0]
        for _, r in g.iterrows():
            d = {c: r[c] - ref[c] for c in n0}
            rows.append(dict(series=series, structure=r.structure, j_diff=r.j - ref.j, **{f"{c}_diff": v for c, v in d.items()},
                             n_negative=sum(v < 0 for v in d.values()), n_positive=sum(v > 0 for v in d.values()),
                             n_zero=sum(v == 0 for v in d.values()), m0_diff=r.m0 - ref.m0))
    return pd.DataFrame(rows)


def rep_best_range(folder: str) -> pd.DataFrame:
    """反復ごとの最良の J（両方法をまとめた全履歴と、方法別）の 3 値と範囲。"""
    ev = pd.read_csv(os.path.join(folder, "evaluations.csv"))
    rows = []
    for (series, structure), g in ev.groupby(["series", "structure"], sort=False):
        for label, sub in [("both", g), ("sobol", g[g.method == "sobol"]), ("tpe_incl_shared", None)]:
            if label == "tpe_incl_shared":
                shared = g[(g.method == "sobol") & (g.trial <= N_INIT)]
                sub = pd.concat([shared, g[g.method == "tpe"]])
            vals = sub.groupby("rep").j.min().sort_index()
            rows.append(dict(series=series, structure=structure, history=label, rep1=vals[1], rep2=vals[2], rep3=vals[3],
                             mean=vals.mean(), range=vals.max() - vals.min()))
    return pd.DataFrame(rows)


def main(folder: str, manifest: str) -> None:
    plan = vs.load_plan(folder)
    records = stream_records(folder)
    n_records = sum(len(v) for v in records.values())
    checks = dict(search_folder=folder, freeze_manifest=manifest, freeze_manifest_sha256=file_sha256(manifest),
                  n_streams=len(records), n_stream_dirs=len(glob.glob(os.path.join(folder, "streams", "*"))),
                  n_records=n_records, n_records_expected=30 * N_SOBOL + 30 * N_TPE_OWN,
                  n_logical=n_records + 30 * N_INIT, n_logical_expected=60 * N_SOBOL,
                  n_evaluations_csv=len(pd.read_csv(os.path.join(folder, "evaluations.csv"), usecols=["j"])),
                  record_problems=check_records(records, plan), **check_journals(folder, records),
                  **check_snapshots(folder, records), **check_representatives(folder, records), **check_logs(folder),
                  readme_status=readme_status(folder), report_md_exists=os.path.exists(os.path.join(folder, "REPORT.md")))
    files = check_files(manifest, folder)
    checks["n_files_checked"], checks["n_files_mismatch"] = len(files), int((~files.match).sum())
    detail = representatives_detail(folder)
    tables = dict(representatives_detail=detail, diff_vs_s128=diff_vs_s128(detail), rep_best_range=rep_best_range(folder))
    hashes = output_hashes(folder)
    with run_folder("v_search_checks", f"V の探索の完了後の完全性の確認と報告の表（{folder}）") as out:
        json.dump(checks, open(os.path.join(out, "checks.json"), "w"), indent=1, ensure_ascii=False)
        files.to_csv(os.path.join(out, "file_checks.csv"), index=False)
        hashes.to_csv(os.path.join(out, "output_sha256.csv"), index=False)
        for name, t in tables.items():
            t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        refs = pd.read_csv(os.path.join(folder, "references.csv"))
        lines = ["# V の探索の完了後の確認と報告の表", "", f"- 探索：{folder}。凍結：{manifest}。記録を読むだけで、得点は計算し直していない。",
                 "- J_N は選択に使った 4 濃度 LOCO の得点で、選択から独立した性能の推定ではない。", "",
                 "## 確認", "", "```", json.dumps(checks, indent=1, ensure_ascii=False), "```", ""]
        for name, t in [*tables.items(), ("references", refs[refs.reference != "sobol_median"])]:
            cols = [c for c in t.columns if not str(c).startswith("param_")]
            lines += [f"## {name}", "", "```", t[cols].to_string(), "```", ""]
        open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
