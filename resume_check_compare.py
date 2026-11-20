"""128 ノード基準の探索の、停止・再開の短い確認の照合（実データの内側の J だけ。外側 held は計算しない）。

止めずに走らせた基準の stream と、途中で止めて再開した stream の記録（evaluations.jsonl・selections.jsonl）を、
params・z・J・β・論理評価番号・試行番号・最終の選択で照合する。optuna_trial_number は、FAIL にした試行の分だけずれるので、別に数える。
二重起動の確認の stream は、記録数と基準との一致を見る。

使い方：python resume_check_compare.py <基準フォルダ> <照合するフォルダ> ...
"""
import json
import os
import sys

import pandas as pd

from awa_vca.output import run_folder

STREAM = "streams/AB_T128_rep1_tpe_fold2"
SOBOL = "streams/AB_T128_rep1_sobol_fold2"
EXACT = ("trial", "logical_evaluation", "params", "z", "j_beta", "j", "beta_index", "beta", "tpe_seed", "complete_before_ask")


def read_lines(path: str) -> list:
    return [json.loads(line) for line in open(path)]


def events(folder: str) -> list:
    path = os.path.join(folder, STREAM, "events.jsonl")
    return read_lines(path) if os.path.exists(path) else []


def compare(reference: str, folder: str) -> dict:
    """1 つのフォルダを基準と照合した 1 行。"""
    ref, got = read_lines(os.path.join(reference, STREAM, "evaluations.jsonl")), read_lines(os.path.join(folder, STREAM, "evaluations.jsonl"))
    ref_sel, got_sel = (read_lines(os.path.join(reference, STREAM, "selections.jsonl")),
                        read_lines(os.path.join(folder, STREAM, "selections.jsonl")))
    ref_sobol, got_sobol = (read_lines(os.path.join(reference, SOBOL, "evaluations.jsonl")),
                            read_lines(os.path.join(folder, SOBOL, "evaluations.jsonl")))
    mismatch = [k for k in EXACT if [r[k] for r in ref] != [r.get(k) for r in got]] if len(ref) == len(got) else ["件数"]
    shifted = sum(r["optuna_trial_number"] != g["optuna_trial_number"] for r, g in zip(ref, got))
    ev = events(folder)
    return dict(folder=os.path.basename(folder), n_ref=len(ref), n_got=len(got),
                exact_fields_mismatch=";".join(mismatch) or "なし",
                selections_equal=ref_sel == got_sel, sobol_equal=[r["j"] for r in ref_sobol] == [r["j"] for r in got_sobol],
                final_selection=json.dumps({s["budget"]: s["trial"] for s in got_sel}),
                optuna_trial_number_shifted=shifted,
                failed_without_record=json.dumps(sum((e.get("failed_without_record", []) for e in ev), [])),
                completed_from_record=json.dumps(sum((e.get("completed_from_record", []) for e in ev), [])),
                stale_journal_lock_removed=any(e["event"] == "残っていた journal のロックを消した" for e in ev))


def main(reference: str, folders: list) -> None:
    for f in [reference] + folders:
        if not os.path.exists(os.path.join(f, STREAM, "evaluations.jsonl")):
            raise ValueError(f"{f}: {STREAM}/evaluations.jsonl が無い")
    with run_folder("resume_check_compare", "128 ノード基準の探索の停止・再開・二重起動の短い確認の照合（内側の J のみ、外側 held なし）") as out:
        table = pd.DataFrame([compare(reference, f) for f in folders])
        table.to_csv(os.path.join(out, "resume_compare.csv"), index=False)
        print(table.to_string())
        print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
