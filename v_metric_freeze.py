"""V の主指標の凍結（docs/v_metric_plan.md 13・14 節）。仕様（primary_metric.json）と、関わるファイルの sha256（manifest.csv）を新しい結果フォルダに書く。
読むのは train の 48 記録だけ（a_floor の再計算と照合）。モデルの予測・10⁻⁷ は読まない。
使い方：python v_metric_freeze.py <確認の結果フォルダ> <固定分母の結果フォルダ> <pytest のログ>
"""
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

import v_metrics as vm
from awa_vca.data import file_sha256
from awa_vca.output import run_folder
from structure_search_128 import load_train

FILES = ["docs/v_metric_plan.md", "v_metrics.py", "metric_checks.py", "metric_checks_fixed_n.py", "v_metric_freeze.py",
         "configs/v_metric_checks.json", "tests/test_v_metrics.py", "structure_search_128.py", "awa_vca/data.py", "awa_vca/train.py",
         "data/recordings.csv", "data/source_manifest.csv", "pyproject.toml"]


def primary_metric(a_floor: float, checks: str, fixed: str) -> dict:
    return dict(
        name="N0", decided="2026-11-12（利用者の判断。感度試験の合格による採用ではない）",
        target="刺激前（フレーム 0〜199）の平均からの V の変化。学習は各記録から自分の刺激前の平均を引く。評価は検証の濃度の個体平均から、その刺激前の平均を引く",
        window="フレーム 200〜599（400 フレーム）", smoothing="なし",
        element="NRMSE_cs = sqrt(mean_{t∈W} (ŷ′_cs,t − y′_c,t)²) ÷ d_c",
        denominator="d_c = max(a_c, a_floor)、a_c = sqrt(mean_{t∈W} y′_c,t²)（非平滑の検証の濃度の観測平均）",
        a_floor=a_floor, a_floor_definition="train 4 濃度の個体平均（基準補正済み）の刺激前の RMS の中央値。開発段階で定めた固定の尺度",
        aggregation="A：J_N = mean_{c,s} NRMSE_cs（濃度・seed に等しい重みの算術平均）",
        beta_selection="同じ主指標で β を選ぶ",
        always_report=["M0 = mean_{t∈W} (ŷ′ − y′)²（濃度別・集約）", "濃度別の N0", "予測 0 の値", "刺激中 200〜399・刺激後 400〜599 の誤差"],
        functions=dict(baseline="v_metrics.baseline_correct", element="v_metrics.nrmse", aggregation="v_metrics.aggregate_a",
                       a_floor="v_metrics.a_floor_from"),
        checks=[checks, fixed], readout_training="記録数の重み（変更なし）。濃度の正規化を学習の損失に入れたモデルの検証ではない",
        not_claimed=["雑音と真の応答を区別できる", "高さ 10%・遅れ 0.25 s・持続 0.5 s を検出できる",
                     "低応答の濃度を過度に重視しないことの完全な保証", "N0 が M0 より統計的に優れる"])


def main(checks: str, fixed: str, pytest_log: str) -> None:
    voltage, log10_c = load_train()
    if -7.0 in set(log10_c.tolist()):
        raise ValueError("10⁻⁷ の記録が読み込まれた")
    a_floor = vm.a_floor_from(voltage, log10_c)
    recorded = json.load(open(os.path.join(checks, "config.json")))["a_floor"]
    if a_floor != recorded:
        raise ValueError(f"a_floor が確認の記録と違う: {a_floor} ≠ {recorded}")
    if "passed" not in open(pytest_log).read().splitlines()[-1]:
        raise ValueError("pytest のログの最終行が passed でない")
    with run_folder("v_metric_freeze", "V の主指標 N0 の凍結（仕様と sha256）") as folder:
        spec = os.path.join(folder, "primary_metric.json")
        json.dump(primary_metric(a_floor, checks, fixed), open(spec, "w"), indent=1, ensure_ascii=False)
        shutil.copy(pytest_log, os.path.join(folder, "pytest.log"))
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        open(os.path.join(folder, "pip_freeze.txt"), "w").write(freeze)
        rows = [dict(kind="code_config_data", file=f, sha256=file_sha256(f)) for f in FILES]
        for d in [checks, fixed]:
            for name in sorted(os.listdir(d)):
                rows.append(dict(kind="check_result", file=os.path.join(d, name), sha256=file_sha256(os.path.join(d, name))))
        for name in ["primary_metric.json", "pytest.log", "pip_freeze.txt"]:
            rows.append(dict(kind="freeze", file=os.path.join(folder, name), sha256=file_sha256(os.path.join(folder, name))))
        table = pd.DataFrame(rows)
        if table.file.duplicated().any():
            raise ValueError("manifest に重複がある")
        table.to_csv(os.path.join(folder, "manifest.csv"), index=False)
        print(folder, "manifest.csv", file_sha256(os.path.join(folder, "manifest.csv")), "primary_metric.json", file_sha256(spec))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
