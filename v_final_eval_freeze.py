"""10⁻⁷ の追加評価の前の凍結（docs/v_final_eval_plan.md 第 3 版 7 節、2026-11-13 の利用者の指示）。評価は実行しない。10⁻⁷ のファイルは開かない。

保存するもの（新しい結果フォルダ）：
  copies/<元のパス>      計画・コード・テスト・設定・探索と再採点の参照ファイル・事前の確認の結果とログの写し（写しと元の sha256 を照合）
  candidates.json        代表候補 10 件（識別情報・h・探索の J_N・β*・感度の係数 4/3 と実際に使う β）。探索の記録から機械可読の値で作る
  conditions.json        β の 2 条件、最終評価用 seed、対照の定義、表・図の順序、比較、再現の許容値、主指標・β 格子の sha256、予定のコマンド
  input_minus7_recorded.csv  10⁻⁷ の V・Ca の入力の hash（data/source_manifest.csv の既存の記録。今回は開いて計算し直していない）
  environment.json・pip_freeze.txt・pytest.log
  manifest.csv           file・kind・sha256。kind：frozen（元のパスのまま照合するファイル。写しあり）、search_record（探索の評価の記録。hash だけ）、
                         generated（この凍結フォルダで作ったファイル）
止まる条件：テスト全体のログが全合格でない、事前の確認の後にコードが変わった、事前の確認の候補と記録からの候補が違う、写しと元の hash が違う、
  manifest の照合に失敗。自動修正・候補の再選択・評価の実行はしない。
使い方：python v_final_eval_freeze.py <テスト全体のログ> <事前の確認の結果フォルダ>
"""
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys

import pandas as pd

import v_final_eval as fe
import v_search as vs
from awa_vca.data import file_sha256
from awa_vca.output import run_folder

SEARCH = "results/2026-11-12/155550_v_search"
RESCORE = "results/2026-11-13/000239_v_search_rescore"
FROZEN = ["docs/v_final_eval_plan.md", "docs/v_search_plan.md", "docs/v_metric_plan.md",
          "v_final_eval.py", "v_final_eval_freeze.py", "v_search.py", "v_metrics.py", "structure_search_128.py",
          "awa_vca/nested_selection.py", "awa_vca/train.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/data.py",
          "awa_vca/output.py", "run.py", "tests/test_v_final_eval.py", "tests/test_v_final_eval_freeze.py", "pyproject.toml",
          "configs/beta_grid_search_35.json", "data/recordings.csv", "data/source_manifest.csv",
          "results/2026-11-12/041642_v_metric_freeze/primary_metric.json", "results/2026-11-12/041642_v_metric_freeze/manifest.csv",
          "results/2026-11-12/045914_v_search_freeze/manifest.csv",
          f"{SEARCH}/plan.json", f"{SEARCH}/representatives.csv", f"{SEARCH}/code_sha256.csv", f"{SEARCH}/primary_metric.json",
          f"{SEARCH}/references.csv", f"{RESCORE}/rescore.csv", f"{RESCORE}/config.json",
          "logs/v_final_eval_check.log", "logs/2026-11-13/v_final_eval_check_rerun.log", "logs/2026-11-13/pytest_v_final_eval.log"]
CHECK_FILES = ["checks.json", "reproduction.csv", "candidates.csv", "search_hashes.csv", "source_files_opened.csv"]
PACKAGES = ["numpy", "scipy", "pandas", "matplotlib", "optuna"]


def check_pytest_log(path: str) -> str:
    """最終行が passed を含み、failed・error を含まないこと。返り値は最終行。"""
    last = open(path).read().strip().splitlines()[-1]
    if "passed" not in last or "failed" in last or "error" in last:
        raise ValueError(f"テスト全体のログの最終行が全合格でない: {last}")
    return last


def check_code_since_check(check_folder: str) -> None:
    """事前の確認（check）のときのコードの sha256 と、今のコードが同じこと。"""
    recorded = json.load(open(os.path.join(check_folder, "checks.json")))["code_sha256"]
    changed = [f for f, h in recorded.items() if file_sha256(f) != h]
    if changed:
        raise ValueError(f"事前の確認の後にコードが変わった（check をやり直す）: {changed}")


def recorded_input_hashes(source_manifest: str, recordings: str) -> pd.DataFrame:
    """10⁻⁷（role = test）の V・Ca のファイルの、台帳に記録済みの hash。ファイルそのものは開かない。"""
    table = pd.read_csv(recordings)
    test = table[table.role == "test"]
    paths = sorted(set(test.v_file) | set(test.ca_file))
    ledger = pd.read_csv(source_manifest).set_index("path")
    missing = [p for p in paths if p not in ledger.index]
    if missing:
        raise ValueError(f"台帳に 10⁻⁷ のファイルの記録が無い: {missing}")
    return pd.DataFrame([dict(path=p, bytes=int(ledger.loc[p, "bytes"]), sha256=ledger.loc[p, "sha256"],
                              source=f"{source_manifest} の既存の記録（今回は開いて計算し直していない）") for p in paths])


def candidate_entries(candidates: list) -> list:
    return [dict(order=k + 1, series=c["series"], structure=c["structure"], rep=c["rep"], method=c["method"], trial=c["trial"], j_search=c["j"],
                 params=c["params"], beta_star=c["beta"], sensitivity_factor="4/3", sensitivity_factor_value=fe.ARMS["sensitivity"],
                 beta_sensitivity=fe.arm_betas(c["beta"])[1]) for k, c in enumerate(candidates)]


def check_against_check_folder(entries: list, check_folder: str) -> None:
    """事前の確認の candidates.csv と、記録から作った候補が同じこと（== で照合）。"""
    saved = pd.read_csv(os.path.join(check_folder, "candidates.csv"), float_precision="round_trip")
    for e, (_, s) in zip(entries, saved.iterrows()):
        if (e["series"], e["structure"], e["rep"], e["method"], e["trial"], e["j_search"], e["beta_star"], e["beta_sensitivity"], e["params"]) != \
                (s.series, s.structure, int(s.rep), s.method, int(s.trial), float(s.j), float(s.beta), float(s.beta_sensitivity), json.loads(s.params)):
            raise ValueError(f"事前の確認の候補と記録からの候補が違う: {e['series']} {e['structure']}")
    if len(saved) != len(entries):
        raise ValueError("事前の確認の候補の数が違う")


def conditions(plan: dict, seeds: list, check_folder: str) -> dict:
    return dict(
        plan="docs/v_final_eval_plan.md（第 3 版・確定）", search_folder=SEARCH, rescore_folder=RESCORE, check_folder=check_folder,
        arms={"main": "β*", "sensitivity": "β* × 4/3"}, arm_factors=fe.ARMS, final_evaluation_seeds=seeds,
        train_concentrations=fe.TRAIN_C, test_concentration=fe.TEST_C, state_concentrations=fe.ALL_C,
        references=dict(zero="ŷ = 0", train4_mean="基準補正した train 4 濃度の個体平均を等しい重みで平均",
                        adjacent_mean="(ȳ′₋₈ ＋ ȳ′₋₆) ÷ 2（各濃度の個体平均を作ってから等しい重みで平均）"),
        order=dict(series=fe.SERIES_ORDER, structures=fe.STRUCTURE_ORDER), comparisons=[f"{a} − {b}" for a, b in fe.COMPARISONS],
        repro_rtol=fe.REPRO_RTOL, a_floor=plan["a_floor"], primary_metric_sha256=plan["primary_metric_sha256"],
        beta_grid_sha256=plan["beta_grid_sha256"], n_test_records=fe.N_TEST_RECORDS,
        command=("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/opt/conda_envs/awa_vca_tpe/bin/python v_final_eval.py evaluate "
                 f"{SEARCH} --rescore {RESCORE} --manifest <この凍結フォルダ>/manifest.csv --manifest-sha256 <manifest の sha256>"))


def environment() -> dict:
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                packages={p: importlib.metadata.version(p) for p in PACKAGES},
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})


def copy_and_verify(paths: list, folder: str) -> list:
    """写しを copies/<元のパス> に置き、写しと元の sha256 が同じことを確かめる。返り値は manifest の行。"""
    rows = []
    for path in paths:
        if not os.path.exists(path):
            raise ValueError(f"凍結の対象が無い: {path}")
        target = os.path.join(folder, "copies", path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(path, target)
        digest = file_sha256(path)
        if file_sha256(target) != digest:
            raise ValueError(f"写しの sha256 が元と違う: {path}")
        rows.append(dict(file=path, kind="frozen", sha256=digest))
    return rows


def verify_manifest(manifest: str) -> int:
    table = pd.read_csv(manifest)
    bad = [f for f, h in zip(table.file, table.sha256) if not os.path.exists(f) or file_sha256(f) != h]
    if bad:
        raise ValueError(f"manifest の照合に失敗: {bad}")
    return len(table)


def main(pytest_log: str, check_folder: str) -> None:
    last_line = check_pytest_log(pytest_log)
    check_code_since_check(check_folder)
    plan = vs.load_plan(SEARCH)
    seeds = fe.check_seeds(plan)
    entries = candidate_entries(fe.representative_candidates(SEARCH))
    check_against_check_folder(entries, check_folder)
    search_records = sorted(os.path.join(vs.stream_dir(SEARCH, s, st, r, m), "evaluations.jsonl")
                            for s in fe.SERIES_ORDER for st in fe.STRUCTURE_ORDER for r in vs.REPS for m in vs.METHODS)
    check_paths = [os.path.join(check_folder, n) for n in CHECK_FILES]
    with run_folder("v_final_eval_freeze", "10⁻⁷ の追加評価の前の凍結（計画・コード・候補・条件・テスト・環境の sha256。10⁻⁷ は開かない）") as out:
        rows = copy_and_verify(FROZEN + check_paths, out)
        rows += [dict(file=p, kind="search_record", sha256=file_sha256(p)) for p in search_records]
        json.dump(entries, open(os.path.join(out, "candidates.json"), "w"), indent=1, ensure_ascii=False)
        json.dump(conditions(plan, seeds, check_folder), open(os.path.join(out, "conditions.json"), "w"), indent=1, ensure_ascii=False)
        recorded_input_hashes("data/source_manifest.csv", "data/recordings.csv").to_csv(os.path.join(out, "input_minus7_recorded.csv"), index=False)
        json.dump(environment(), open(os.path.join(out, "environment.json"), "w"), indent=1, ensure_ascii=False)
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        open(os.path.join(out, "pip_freeze.txt"), "w").write(freeze)
        shutil.copy(pytest_log, os.path.join(out, "pytest.log"))
        for name in ("candidates.json", "conditions.json", "input_minus7_recorded.csv", "environment.json", "pip_freeze.txt", "pytest.log"):
            path = os.path.join(out, name)
            rows.append(dict(file=path, kind="generated", sha256=file_sha256(path)))
        manifest = os.path.join(out, "manifest.csv")
        pd.DataFrame(rows).to_csv(manifest, index=False)
        n = verify_manifest(manifest)
        print(out, file_sha256(manifest), n, last_line)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
