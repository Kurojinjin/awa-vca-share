"""入れ子の LOCO での V の比較の本実行の前の凍結（docs/v_structure_extension_plan.md 第 3 版、2026-11-13 の利用者の指示）。探索・外側の評価は実行しない。

保存するもの（新しい結果フォルダ）：
  copies/<元のパス>          計画・コード・テスト・設定・入力の台帳・時間の測定・合成データの確認・テストのログの写し（写しと元の sha256 を照合）
  expected_counts.json       主案の期待件数（Sobol の点と fold 別の記録を別の単位で）
  conditions.json            規模（主案）と選んだ根拠（時間の見積り・36 時間の規則）、範囲・予算・反復・seed・β の条件・順序・起動コマンドの範囲
  input_train_recorded.csv   train の V の入力の hash（data/source_manifest.csv の既存の記録。ここでは開かない）
  environment.json・pip_freeze.txt・pytest.log
  manifest.csv               file・kind・sha256（kind：frozen は元のパスで照合、generated はこのフォルダで作ったもの）
止まる条件：テスト全体のログが全合格でない、時間の測定の規則が主案でない、合成データの確認が通っていない、合成データの確認の後にコードが変わった、
  探索のコード・設定（v_nested_compare.CODE_FILES）が凍結の対象に無い、写しと元の hash が違う、manifest の照合に失敗。
使い方：python v_nested_freeze.py <テスト全体のログ> <時間の測定の結果フォルダ> <合成データの確認の結果フォルダ>
"""
import json
import os
import subprocess
import sys

import pandas as pd

import v_nested_compare as nc
from awa_vca.data import file_sha256
from awa_vca.output import run_folder
from v_final_eval_freeze import PACKAGES, check_pytest_log, copy_and_verify, environment, verify_manifest

FROZEN = ["docs/v_structure_extension_plan.md", "v_nested_compare.py", "run_v_nested_compare.sh", "v_nested_synthetic_check.py", "v_nested_freeze.py",
          "awa_vca/parallel_reservoir.py", "awa_vca/delay_models.py", "v_search.py", "v_metrics.py", "structure_search_128.py",
          "structure_search_128_collect.py", "awa_vca/nested_selection.py", "awa_vca/train.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py",
          "awa_vca/data.py", "awa_vca/output.py", "run.py", "v_final_eval.py", "v_final_eval_freeze.py", "tests/test_v_nested_compare.py",
          "pyproject.toml", "configs/beta_grid_search_35.json", "results/2026-11-12/041642_v_metric_freeze/primary_metric.json",
          "data/recordings.csv", "data/source_manifest.csv"]
CHANGED_AFTER_SYNTHETIC = ["v_nested_compare.py", "awa_vca/parallel_reservoir.py", "awa_vca/delay_models.py", "v_search.py", "v_metrics.py",
                           "structure_search_128.py", "awa_vca/nested_selection.py", "awa_vca/train.py", "awa_vca/single_reservoir.py", "awa_vca/reservoir.py"]


def check_timing(timing_folder: str) -> dict:
    """時間の測定の規則が主案（36 時間以内）であること。"""
    timing = json.load(open(os.path.join(timing_folder, "timing.json")))
    if timing["rule_choice"] != "main" or timing["time_limit_hours"] != nc.TIME_LIMIT_HOURS:
        raise ValueError(f"時間の測定の規則が主案でない: {timing['rule_choice']}")
    return timing


def check_synthetic(synthetic_folder: str) -> dict:
    """合成データの確認が通っていて、その後に探索のコードが変わっていないこと（ファイルの更新時刻で確かめる）。"""
    path = os.path.join(synthetic_folder, "checks.json")
    checks = json.load(open(path))
    if not (checks["seed_rows_finite"] and checks["comparisons_finite"] and checks["inner_and_outer_unchanged"]
            and checks["n_comparisons"] == checks["comparisons_expected"]):
        raise ValueError(f"合成データの確認が通っていない: {checks}")
    started = os.path.getmtime(os.path.join(synthetic_folder, "plan.json"))
    later = [f for f in CHANGED_AFTER_SYNTHETIC if os.path.getmtime(f) > started]
    if later:
        raise ValueError(f"合成データの確認の後にコードが変わった（確認をやり直す）: {later}")
    return checks


def recorded_train_hashes(source_manifest: str, recordings: str) -> pd.DataFrame:
    """train の V のファイルの、台帳に記録済みの hash。ファイルそのものは開かない（探索は Ca を読まない）。"""
    table = pd.read_csv(recordings)
    paths = sorted(set(table[table.role == "train"].v_file))
    ledger = pd.read_csv(source_manifest).set_index("path")
    missing = [p for p in paths if p not in ledger.index]
    if missing:
        raise ValueError(f"台帳に train のファイルの記録が無い: {missing}")
    return pd.DataFrame([dict(path=p, bytes=int(ledger.loc[p, "bytes"]), sha256=ledger.loc[p, "sha256"],
                              source=f"{source_manifest} の既存の記録（ここでは開いていない）") for p in paths])


def conditions(timing: dict, timing_folder: str, synthetic_folder: str) -> dict:
    main = next(e for e in timing["estimates"] if e["scale"] == "main")
    return dict(
        plan="docs/v_structure_extension_plan.md（第 3 版・確定）", scale="main", series=nc.SCALES["main"]["series"], budgets=nc.SCALES["main"]["budgets"],
        reps=nc.REPS, methods=nc.METHODS, n_init=nc.N_INIT, models=nc.MODELS, delay_models=nc.DELAY_MODELS, train_concentrations=nc.TRAIN_C,
        selection_seeds=nc.vs.SELECTION_SEEDS, outer_seeds=nc.OUTER_SEEDS, seed_halves=nc.SEED_HALVES, arms=nc.ARMS, floor_factors=nc.FLOOR_FACTORS,
        primary_comparisons=["Q1：T128-both − P128", "Q2：内側の J で 6 構造から選ぶ手順 − NL（主条件で選んだ構造・h・β* を感度条件でも使う）"],
        scale_choice=dict(rule=f"主案の実測にもとづく見積りが {nc.TIME_LIMIT_HOURS} 時間以内なら主案", estimate_h=main["total_h"], timing_folder=timing_folder,
                          note="見積りは完了時刻の保証ではない。共有の計算機の負荷で延びうる（測定中の負荷の平均は 20 コアに対して 27〜30）。"
                               "36 時間の規則は開始前の規模の選択だけに使い、実行中に長引いても縮小案へ変えない"),
        synthetic_check=synthetic_folder,
        order="全ての探索と、各予算の時点での内側の情報による選択を確定してから、実データの外側の評価へ進む",
        command_scope=dict(
            run="bash run_v_nested_compare.sh v_nested_compare main <manifest.csv> <sha256> 10：manifest の照合 → 結果フォルダの作成 → Sobol ジョブ 36 本 → "
                "TPE ジョブ 144 本 → 探索の完全性の確認（--check-search）。外側の評価はしない",
            outer="python v_nested_compare.py --outer <結果フォルダ>：manifest と探索の完全性を照合してから、外側の評価・DL と NL・表。開始の判断を別に受ける"))


def main(pytest_log: str, timing_folder: str, synthetic_folder: str) -> None:
    last_line = check_pytest_log(pytest_log)
    timing = check_timing(timing_folder)
    checks = check_synthetic(synthetic_folder)
    missing = [f for f in nc.CODE_FILES if f not in FROZEN]
    if missing:
        raise ValueError(f"探索のコード・設定が凍結の対象に無い: {missing}")
    evidence = [pytest_log, pytest_log + ".time", os.path.join(timing_folder, "timing.json"), os.path.join(synthetic_folder, "checks.json"),
                os.path.join(synthetic_folder, "plan.json"), "logs/2026-11-13/v_nested_timing.log", "logs/2026-11-13/v_nested_synthetic_check_final.log"]
    with run_folder("v_nested_freeze", "入れ子の比較の本実行の前の凍結（計画・コード・テスト・設定・時間の測定・環境の sha256。探索・外側の評価はしない）") as out:
        rows = copy_and_verify(FROZEN + evidence, out)
        json.dump(nc.expected_counts(nc.SCALES["main"]["series"], nc.SCALES["main"]["budgets"]), open(os.path.join(out, "expected_counts.json"), "w"),
                  indent=1, ensure_ascii=False)
        json.dump(conditions(timing, timing_folder, synthetic_folder), open(os.path.join(out, "conditions.json"), "w"), indent=1, ensure_ascii=False)
        recorded_train_hashes("data/source_manifest.csv", "data/recordings.csv").to_csv(os.path.join(out, "input_train_recorded.csv"), index=False)
        json.dump(environment(), open(os.path.join(out, "environment.json"), "w"), indent=1, ensure_ascii=False)
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        open(os.path.join(out, "pip_freeze.txt"), "w").write(freeze)
        open(os.path.join(out, "pytest.log"), "w").write(open(pytest_log).read())
        for name in ("expected_counts.json", "conditions.json", "input_train_recorded.csv", "environment.json", "pip_freeze.txt", "pytest.log"):
            path = os.path.join(out, name)
            rows.append(dict(file=path, kind="generated", sha256=file_sha256(path)))
        manifest = os.path.join(out, "manifest.csv")
        pd.DataFrame(rows).to_csv(manifest, index=False)
        n = verify_manifest(manifest)
        print(out, file_sha256(manifest), n, last_line, checks["n_comparisons"], PACKAGES)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
