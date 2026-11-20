"""外側の評価の前の凍結 manifest（2026-11-12 の指示 5 節）。既存の frozen_sha256.csv は上書きしない。

含めるもの（すべて sha256 と大きさ）：
  search：探索の結果フォルダの全ファイル（streams/ の evaluations.jsonl・selections.jsonl・stream.json・journal.log・lock を含む）
  derived：第 3 層・内側の要約・追補・小さい β の確認・記録だけのスケールの診断の結果フォルダの全ファイル
  config：正式の β の格子。code：探索・後処理・確認・外側の評価のコードと awa_vca/。test：関係するテストと、その実行の log の写し
  docs：仕様と計画。data：対応表・台帳と、train の V・Ca の元ファイル。environment：pip freeze・Python・OS（このフォルダに書いて hash する）
使い方：python outer_freeze_manifest.py <テストの log> <探索の結果フォルダ> <派生の結果フォルダ ...>
"""
import glob
import json
import os
import platform
import shutil
import subprocess
import sys

import pandas as pd

from awa_vca.data import file_sha256
from awa_vca.output import run_folder
from outer_evaluation_128 import CODE_FILES

CODE = sorted(set(CODE_FILES + glob.glob("awa_vca/*.py") + [
    "outer_freeze_manifest.py", "small_beta_check.py", "scale_record_diagnostics.py", "solver_accuracy_check.py", "state_diagnostics.py",
    "structure_search_128_collect.py", "range_budget_diagnostics.py", "conditional_sections.py", "search_inner_summary.py", "inner_fold_deltas.py",
    "run_structure_search_128.sh"]))
TESTS = ["tests/test_outer_evaluation_128.py", "tests/test_structure_search_128.py", "tests/test_range_budget_diagnostics.py",
         "tests/test_state_diagnostics.py"]
DOCS = ["docs/outer_evaluation_128_spec.md", "docs/structure_search_128_spec.md", "docs/structure_search_128_revision_plan.md"]
CONFIG = ["configs/beta_grid_search_35.json"]


def all_files(folder: str) -> list:
    return sorted(os.path.join(d, f) for d, _, files in os.walk(folder) for f in files)


def source_files() -> list:
    """train の記録の V・Ca の元ファイル（data/recordings.csv の role == train）。"""
    recordings = pd.read_csv("data/recordings.csv")
    train = recordings[recordings.role == "train"]
    return sorted(set(train.v_file) | set(train.ca_file)) + ["data/recordings.csv", "data/source_manifest.csv"]


def environment(folder: str) -> list:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    open(os.path.join(folder, "pip_freeze.txt"), "w").write(freeze)
    json.dump(dict(python=sys.version, executable=sys.executable, platform=platform.platform()),
              open(os.path.join(folder, "environment.json"), "w"), indent=1)
    return [os.path.join(folder, "pip_freeze.txt"), os.path.join(folder, "environment.json")]


def main(test_log: str, search_folder: str, derived: list) -> None:
    for path in [test_log, search_folder] + derived + CODE + TESTS + DOCS + CONFIG:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with run_folder("outer_freeze_manifest", f"外側の評価の前の凍結 manifest（探索 {search_folder}、streams を含む）") as folder:
        shutil.copy(test_log, os.path.join(folder, "pytest.log"))
        groups = dict(search=all_files(search_folder), derived=[f for d in derived for f in all_files(d)], config=CONFIG, code=[f for f in CODE if not f.startswith(("data/", "configs/"))],
                      test=TESTS + [os.path.join(folder, "pytest.log")], docs=DOCS, data=source_files(), environment=environment(folder))
        rows = [dict(kind=kind, file=path, sha256=file_sha256(path), bytes=os.path.getsize(path)) for kind, paths in groups.items() for path in paths]
        table = pd.DataFrame(rows)
        if table.file.duplicated().any():
            raise ValueError("manifest のファイルが重複している")
        table.to_csv(os.path.join(folder, "manifest.csv"), index=False)
        counts = table.groupby("kind").size().to_dict()
        selections = table[table.file.str.endswith("selections.jsonl")]
        lines = ["# 外側の評価の前の凍結 manifest", "",
                 f"- 探索：{search_folder}（streams/ を含む全ファイル）。派生：{', '.join(derived)}。",
                 f"- 種類ごとのファイル数：{counts}。合計 {len(table)} ファイル、{table.bytes.sum() / 1e9:.2f} GB。",
                 f"- selections.jsonl：{len(selections)} 本（外側の評価が読むもの。outer_evaluation_128.verify_manifest がこの表と照合する）。",
                 f"- テストの log：{test_log} の写し（pytest.log）。",
                 "- 既存の `results/2026-11-11/185250_search_inner_summary/frozen_sha256.csv` は上書きしていない。",
                 "- manifest.csv の sha256 は、日付フォルダの README と利用者への報告に書く。"]
        open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(folder, file_sha256(os.path.join(folder, "manifest.csv")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
