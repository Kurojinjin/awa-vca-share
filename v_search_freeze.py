"""本探索の前の凍結（docs/v_search_plan.md）。計画・コード・設定・テストのログ・環境の sha256 を manifest にする。データ・得点は読まない（元データの台帳の hash だけ）。
使い方：python v_search_freeze.py <pytest の全体のログ>（ログの最終行が passed で、failed・error を含まないこと）
"""
import os
import shutil
import subprocess
import sys

import pandas as pd

from awa_vca.data import file_sha256
from awa_vca.output import run_folder

FILES = ["docs/v_search_plan.md", "docs/v_metric_plan.md", "v_search.py", "v_search_collect.py", "v_search_rescore.py", "run_v_search.sh",
         "v_search_freeze.py", "v_metrics.py", "structure_search_128.py", "awa_vca/nested_selection.py", "awa_vca/train.py",
         "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/data.py", "awa_vca/output.py", "run.py",
         "tests/test_v_search.py", "tests/test_v_metrics.py", "configs/beta_grid_search_35.json",
         "results/2026-11-12/041642_v_metric_freeze/primary_metric.json", "results/2026-11-12/041642_v_metric_freeze/manifest.csv",
         "data/recordings.csv", "data/source_manifest.csv", "pyproject.toml"]


def main(pytest_log: str) -> None:
    last = open(pytest_log).read().strip().splitlines()[-1]
    if "passed" not in last or "failed" in last or "error" in last:
        raise ValueError(f"pytest のログの最終行が全合格でない: {last}")
    with run_folder("v_search_freeze", "4 濃度 LOCO での V の探索の前の凍結（計画・コード・設定・テスト・環境の sha256）") as folder:
        shutil.copy(pytest_log, os.path.join(folder, "pytest.log"))
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        open(os.path.join(folder, "pip_freeze.txt"), "w").write(freeze)
        rows = [dict(file=f, sha256=file_sha256(f)) for f in FILES]
        rows += [dict(file=os.path.join(folder, n), sha256=file_sha256(os.path.join(folder, n))) for n in ["pytest.log", "pip_freeze.txt"]]
        pd.DataFrame(rows).to_csv(os.path.join(folder, "manifest.csv"), index=False)
        print(folder, file_sha256(os.path.join(folder, "manifest.csv")))


if __name__ == "__main__":
    main(sys.argv[1])
