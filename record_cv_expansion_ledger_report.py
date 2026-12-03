"""記録単位 CV の展開の凍結台帳の報告（採点の前）。台帳と、各段の結果フォルダの記録（選択・凍結・データ分離・共有状態・作業の記録・ログ）だけを読む。
外側評価の列・採点・得点は読まない（d_representatives.json の loss は外側学習 48 ペアでの当てはめの値で、評価の値ではない。この報告には出さない）。

出力（results/YYYY-MM-DD/record_cv_expansion_ledger_report/HHMMSS/）：
    folds.csv：fold ごとの状態・理由・開封の状況・内側と再学習の結果フォルダ・selection と凍結の manifest の完全な sha256・選択失敗・壁時計と試行の累計・最大メモリ・警告の数。
    models.csv：fold × モデルの採点の可否（凍結の models.json の scoreable と理由）。
    d_representatives.csv：fold × D の連鎖の代表解のラベル・名前・感度の代表解・特殊解（S_C・S_D1）の採用。
    checks.csv：fold ごとのデータ分離（内側・再学習）と、段の中の共有状態の一致。fold 間の共有状態の一致は、展開の管理処理が (1,1) と照合済み（照合に失敗すれば fold は未完了）。
    REPORT.md。
使い方：python record_cv_expansion_ledger_report.py results/YYYY-MM-DD/record_cv_expansion/HHMMSS <台帳の sha256>
"""
import os
import sys

import pandas as pd

import record_cv_expansion as exp
import record_cv_inner as ri
import record_cv_timing as rt
from awa_vca import data
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の展開の凍結台帳の報告（採点の前。台帳と各段の記録だけを読む）"
SPECIALS = ("S_C", "S_D1")


def max_memory_kb(folder: str) -> int:
    """段の作業の記録（tasks.csv）の vm_hwm_kb の最大（作業 1 つのプロセスの最大の常駐メモリ）。"""
    return int(pd.read_csv(os.path.join(folder, "tasks.csv")).vm_hwm_kb.max())


def solver_warnings(folder: str) -> int:
    """段の作業の記録の、ソルバーの警告の数の和（第 1 段と継続）。"""
    tasks = pd.read_csv(os.path.join(folder, "tasks.csv"))
    return int(sum(tasks[c].fillna(0).sum() for c in ("solver_warning_count_first", "solver_warning_count_cont") if c in tasks))


def log_warnings(entry: dict) -> int:
    """展開が残した段の標準出力のログの中の「Warning」の行の数。"""
    count = 0
    for stage in exp.STAGES:
        for launch in entry[stage]["launches"]:
            with open(launch["log"]) as f:
                count += sum("Warning" in line for line in f)
    return count


def fold_row(key: str, entry: dict) -> dict:
    stages = [s for s in exp.STAGES if entry[s]["folder"] and os.path.exists(os.path.join(entry[s]["folder"], "tasks.csv"))]
    return dict(fold=key, split_set=entry["split_set"], outer_fold=entry["outer_fold"], state=entry["state"], reason=entry["reason"], opened=entry["opened"],
                reused=entry["reused"], inner_folder=entry["inner"]["folder"], selection_sha256=entry["inner"]["result_sha256"],
                refit_folder=entry["refit"]["folder"], freeze_manifest_sha256=entry["refit"]["result_sha256"],
                selection_failures=";".join(f"{m}（{r}）" for m, r in entry["selection_failures"].items()),
                wall_seconds=None if entry["reused"] else entry["wall_seconds"], attempt_seconds=None if entry["reused"] else entry["attempt_seconds"],
                launches=None if entry["reused"] else sum(len(entry[s]["launches"]) for s in exp.STAGES),
                max_vm_hwm_mb=max([max_memory_kb(entry[s]["folder"]) / 1024 for s in stages], default=None),
                solver_warnings=sum(solver_warnings(entry[s]["folder"]) for s in stages),
                log_warning_lines=None if entry["reused"] else log_warnings(entry))


def model_rows(key: str, entry: dict) -> list:
    if entry["refit"]["result_sha256"] is None:
        return []
    models = ri.read_json(os.path.join(entry["refit"]["folder"], "frozen", "models.json"))
    return [dict(fold=key, model=m, role=v["role"], scoreable=v["scoreable"], reason=v["reason"]) for m, v in models.items()]


def d_rows(key: str, entry: dict) -> list:
    if entry["refit"]["result_sha256"] is None:
        return []
    reps = ri.read_json(os.path.join(entry["refit"]["folder"], "frozen", "d_representatives.json"))
    return [dict(fold=key, chain=chain, label=v["label"], representative=v["name"], sensitivity_representative=v["sensitivity_name"],
                 special_main=v["name"] in SPECIALS, special_sensitivity=v["sensitivity_name"] in SPECIALS, not_reaching=v["not_reaching"]) for chain, v in reps.items()]


def check_row(key: str, entry: dict) -> dict:
    row = dict(fold=key)
    for stage in exp.STAGES:
        folder = entry[stage]["folder"]
        path = folder and os.path.join(folder, "prepared", "data_separation.json")
        if path and os.path.exists(path):
            sep = ri.read_json(path)
            row.update({f"{stage}_separation_passed": sep["checks_passed"], f"{stage}_n_read": sep["n_read"], f"{stage}_eval_id_overlap": sep["read_eval_id_overlap"],
                        f"{stage}_eval_column_overlap": sep["read_eval_column_overlap"]})
    checks = entry["inner"]["folder"] and os.path.join(entry["inner"]["folder"], "checks.json")
    if checks and os.path.exists(checks):
        row["inner_states_identical"] = ri.read_json(checks)["all_identical"]
    row["states_match_fold_1_1"] = entry["state"] == exp.COMPLETE
    return row


def report_text(folder: str, sha: str, ledger: dict, folds: pd.DataFrame, models: pd.DataFrame, d: pd.DataFrame, checks: pd.DataFrame) -> str:
    budgets = ledger["budgets"]
    added = folds[~folds.reused]
    unscoreable = models[~models.scoreable]
    return "\n".join([
        "# 展開の凍結台帳の報告（採点の前）", "",
        f"展開の結果フォルダ：{folder}。台帳の sha256：{sha}。外側評価の列・採点・得点は読んでいない。", "",
        "## 予算（管理処理の壁時計）",
        f"- 全体：{ledger['wall_seconds_total']:.0f} 秒 ／ {budgets['total_limit_seconds']} 秒（残り {budgets['total_limit_seconds'] - ledger['wall_seconds_total']:.0f} 秒）。"
        f"うち各段の試行の累計 {ledger['attempt_seconds_total']:.0f} 秒。",
        f"- fold ごと：最大 {added.wall_seconds.max():.0f} 秒 ／ {budgets['fold_limit_seconds']} 秒。", "",
        "## fold ごとの状態", "", rt.markdown_table(folds), "",
        "## 採点できないモデル（凍結の models.json）", "", rt.markdown_table(unscoreable) if len(unscoreable) else "無し", "",
        "## D の代表解", "", rt.markdown_table(d), "",
        "## データ分離と共有状態", "", rt.markdown_table(checks), ""])


def main(folder: str, sha: str) -> int:
    ledger = exp.read_ledger(folder, sha)
    exp.verify_ledger_files(ledger)
    folds = pd.DataFrame([fold_row(k, e) for k, e in ledger["folds"].items()])
    models = pd.DataFrame([r for k, e in ledger["folds"].items() for r in model_rows(k, e)])
    d = pd.DataFrame([r for k, e in ledger["folds"].items() for r in d_rows(k, e)])
    checks = pd.DataFrame([check_row(k, e) for k, e in ledger["folds"].items()])
    with run_folder("record_cv_expansion_ledger_report", PURPOSE) as out:
        print("結果フォルダ:", out, flush=True)
        for name, table in dict(folds=folds, models=models, d_representatives=d, checks=checks).items():
            table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        ri.write_json(os.path.join(out, "inputs.json"), dict(expansion_folder=folder, ledger_sha256=sha, code={"record_cv_expansion_ledger_report.py": data.file_sha256("record_cv_expansion_ledger_report.py")}))
        with open(os.path.join(out, "REPORT.md"), "x") as f:
            f.write(report_text(folder, sha, ledger, folds, models, d, checks))
    print(out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("使い方: python record_cv_expansion_ledger_report.py <展開の結果フォルダ> <台帳の sha256>")
    sys.exit(main(sys.argv[1], sys.argv[2]))
