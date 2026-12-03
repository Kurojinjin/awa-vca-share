"""record_cv_expansion.py・record_cv_expansion_aggregate.py・record_cv_outer_refit.py のモデル単位の選択失敗のテスト。合成データだけ（実データの学習・採点・CLI は走らせない）。

- fold の config の生成：split と split seed、各段の項目だけが違い、科学的な仕様は既存の config と同じ（実 config はファイルを読んで確かめるだけ）
- 展開の実行（偽の段 tests/fake_stage.py：段の終了コードと結果フォルダの状態の読み方、順序、予算、停止、再開、SIGTERM、ハッシュ・台帳、(1,1) の照合）
- 展開の実行（本物の段を、合成データのサンドボックスでサブプロセスとして 1〜2 回）：台帳のハッシュ、採点されないこと、再開と通しのハッシュの一致、採点のサブコマンド
- モデル単位の選択失敗（record_cv_outer_refit.py）：そのモデルだけ失敗、他は再学習、依存は φ ごと、selection の破損・欠損は止まる、
  全モデルが選択済みのとき、変更の前（docs/history/code_snapshots）と後で frozen/ と freeze_manifest がバイトで同じ
- 集計：手計算との一致（分割セットの平均、欠の扱い、ΔJ、J_out^{−9}、共通 fold の差）、欠けた fold を黙って除かないこと
結果フォルダは tmp の中。偽の段・本物の段のサブプロセスは、tmp のサンドボックス（コードへのシンボリックリンクと results/）を cwd にして起動する。
"""
import contextlib
import glob
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading

import numpy as np
import pandas as pd
import pytest
import threadpoolctl

import record_cv_expansion as exp
import record_cv_expansion_aggregate as agg
import record_cv_inner as ri
import record_cv_outer_refit as refit
import record_cv_outer_score as score
import record_cv_splits as splits_script
from awa_vca import check_folder, data
from awa_vca import record_cv_data as rd
from tests import record_cv_fixtures as fx
from tests import test_record_cv_outer as ot

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT = os.path.join(REPO, "docs/history/code_snapshots/2026-11-24_before_expansion/record_cv_outer_refit_cb926e954a7b.py")
SNAPSHOT_SHA256 = "cb926e954a7bf456fcb7002d8a0ceedd7cf08c452c13c26a1d4c727679267fcf"


# ---------------------------------------------------------------- サンドボックス（cwd を tmp にして、コードの相対パスと results/ をそこに向ける）
def make_sandbox(root: str) -> str:
    """root に、コード（*.py と awa_vca/）へのシンボリックリンクと results/（検証済みコードの記録 results/2026-11-22 だけをリンク）を作る。"""
    os.makedirs(os.path.join(root, "results"))
    os.symlink(os.path.join(REPO, "results", "2026-11-22"), os.path.join(root, "results", "2026-11-22"))
    for name in os.listdir(REPO):
        if name.endswith(".py") or name == "awa_vca":
            os.symlink(os.path.join(REPO, name), os.path.join(root, name))
    return root


@contextlib.contextmanager
def in_sandbox(root: str):
    previous = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


def read(path):
    with open(path) as f:
        return f.read()


def dump(path: str, obj) -> str:
    with open(path, "w") as f:
        json.dump(obj, f)
    return path


def latest(pattern: str) -> str:
    return sorted(p for p in glob.glob(pattern) if os.path.isdir(p))[-1]


def run_script(script: str, *args) -> str:
    """本物のスクリプトを cwd（サンドボックス）でサブプロセスとして実行し、結果フォルダ（標準出力の「結果フォルダ:」の行）を返す。"""
    done = subprocess.run([sys.executable, os.path.join(REPO, script), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return next(line for line in done.stdout.splitlines() if line.startswith("結果フォルダ: "))[len("結果フォルダ: "):]


# ================================================================ fold の config の生成（実 config を読むだけ）
def real_config():
    cfg = exp.load_config("configs/record_cv_expansion.json")
    return cfg, exp.read_bases(cfg)


def test_real_expansion_config_lists_the_19_folds_in_order():
    cfg, _ = real_config()
    folds = exp.fold_list(cfg)
    assert len(folds) == 19 and folds[:4] == [(1, 2), (1, 3), (1, 4), (2, 1)] and folds[-1] == (5, 4) and (1, 1) not in folds
    assert folds == [(s, f) for s in range(1, 6) for f in range(1, 5) if (s, f) != (1, 1)]
    assert cfg["split_seed_base"] == 2026112310 and cfg["processes"] == 4 and cfg["fold_limit_seconds"] == 14400 and cfg["total_limit_seconds"] == 108000
    assert cfg["existing"]["selection_sha256"].startswith("a2881d2a") and cfg["existing"]["freeze_manifest_sha256"].startswith("7f15839d")


def test_fold_configs_differ_only_in_split_and_stage_items():
    cfg, bases = real_config()
    manifest = exp.build_manifest(cfg, bases)
    for fold in exp.fold_list(cfg) + [(1, 1)]:
        inner = exp.inner_config(cfg, bases, fold, 123.0)
        outer = exp.outer_config(cfg, bases, fold, "results/x/record_cv_inner/000001", "a" * 64, 456.0)
        assert inner["split"] == outer["split"] == dict(split_set=fold[0], outer_fold=fold[1], split_seed=2026112310 + fold[0])
        assert {k for k in inner if inner[k] != bases["inner"].get(k)} <= {"design", "split", "limit_seconds"}
        assert {k for k in outer if outer[k] != bases["outer"].get(k)} <= {"design", "split", "selection", "inner_run", "limit_seconds"}
        assert set(inner) == set(bases["inner"]) and set(outer) == set(bases["outer"])
        assert ri.digest({k: inner[k] for k in exp.SHARED_KEYS}) == ri.digest({k: outer[k] for k in exp.SHARED_KEYS}) == manifest["shared_science_digest"]
        assert outer["selection"]["path"] == "results/x/record_cv_inner/000001/selection.json" and outer["inner_run"] == "results/x/record_cv_inner/000001"
    base_split = bases["inner"]["split"]
    assert exp.split_of(cfg, (1, 1)) == base_split == bases["outer"]["split"]                                # (1,1) の split は既存の config と同じ
    assert exp.inner_config(cfg, bases, (1, 2), 1.0) == exp.inner_config(cfg, bases, (1, 2), 1.0)           # 決定的


def test_manifest_records_digests_per_fold_and_is_deterministic():
    cfg, bases = real_config()
    manifest = exp.build_manifest(cfg, bases)
    assert manifest == exp.build_manifest(cfg, bases)
    assert [f["fold"] for f in manifest["folds"]] == [exp.fold_key(f) for f in exp.fold_list(cfg)] and len({f["inner_science_digest"] for f in manifest["folds"]}) == 19
    assert all(len(f["inner_science_digest"]) == 64 for f in manifest["folds"]) and "limit_seconds" not in json.dumps(manifest)       # 予算は manifest に入れない
    expected = ri.digest(ri.scientific_config(exp.inner_config(cfg, bases, (2, 3), None)))
    assert next(f for f in manifest["folds"] if f["fold"] == "2-3")["inner_science_digest"] == expected


def test_existing_fold_is_checked_against_the_recorded_hashes_and_code_differences_are_listed():
    cfg, _ = real_config()
    existing = exp.check_existing(cfg)
    assert existing["failures"] == {}
    table = exp.compare_code(existing["code"], exp.current_code(), cfg["allowed_code_changes"])
    assert [f for f, row in table.items() if row["changed"]] == ["record_cv_outer_refit.py"]                      # (1,1) から変わったのは再学習の 1 ファイルだけ
    assert table["record_cv_outer_refit.py"]["fold_1_1"] == SNAPSHOT_SHA256 and data.file_sha256(SNAPSHOT) == SNAPSHOT_SHA256
    for name in ("record_cv_inner.py", "record_cv_aggregate.py", "record_cv_outer_score.py"):
        assert table[name]["fold_1_1"] == table[name]["current"] and not table[name]["changed"]
    wrong = dict(cfg, existing=dict(cfg["existing"], selection_sha256="0" * 64))
    with pytest.raises(ValueError, match="selection.json の sha256 が config の記録と違う"):
        exp.check_existing(wrong)
    wrong = dict(cfg, existing=dict(cfg["existing"], freeze_manifest_sha256="0" * 64))
    with pytest.raises(ValueError, match="freeze_manifest.json の sha256 が config の記録と違う"):
        exp.check_existing(wrong)


def test_code_changes_other_than_the_allowed_file_are_refused():
    current = exp.current_code()
    old = dict(current, **{"awa_vca/record_cv_objective.py": "0" * 64})
    with pytest.raises(ValueError, match="許可していないファイル.*record_cv_objective"):
        exp.compare_code(old, current, ["record_cv_outer_refit.py"])
    assert exp.compare_code(dict(current, **{"record_cv_outer_refit.py": "0" * 64}), current, ["record_cv_outer_refit.py"])["record_cv_outer_refit.py"]["changed"]


def test_config_checks_stop_on_wrong_hash_duplicates_and_budget(tmp_path):
    cfg, _ = real_config()
    for name, changes in (("sha", dict(inner_config=dict(cfg["inner_config"], sha256="0" * 64))), ("dup", dict(folds=cfg["folds"] + [cfg["folds"][0]])),
                          ("existing", dict(folds=cfg["folds"] + [[1, 1]])), ("budget", dict(fold_limit_seconds=0))):
        path = dump(os.path.join(str(tmp_path), f"{name}.json"), dict(cfg, **changes))
        with pytest.raises(ValueError):
            exp.load_config(path)


# ================================================================ 偽の段での展開の実行
class Fake:
    """偽の段で展開を動かす道具：サンドボックス、起動したコマンドの記録、偽の段の動作の指定、config の作成。"""

    def __init__(self, root: str, monkeypatch):
        self.root, self.commands = root, []
        monkeypatch.chdir(root)
        monkeypatch.setenv("FAKE_STAGE_SPEC", os.path.join(root, "spec.json"))
        self.clock = os.path.join(root, "fake_clock.txt")
        monkeypatch.setenv("FAKE_CLOCK", self.clock)
        monkeypatch.setattr(exp, "wall_clock", self.wall_clock)                    # 管理処理の壁時計を、偽の段が進める偽の時計にする
        monkeypatch.setattr(exp, "stage_command", self.stage_command)
        self.set_spec()
        self.make_existing()

    def wall_clock(self) -> float:
        return float(open(self.clock).read()) if os.path.exists(self.clock) else 0.0

    def advance(self, seconds: float) -> None:
        now = self.wall_clock()
        with open(self.clock, "w") as f:
            f.write(repr(now + seconds))

    def stage_command(self, script, config_path, resume):
        self.commands.append((script, config_path, resume))
        return [sys.executable, os.path.join(REPO, "tests", "fake_stage.py"), script, config_path] + (["--resume", resume] if resume else [])

    def set_spec(self, inner=None, refit=None) -> None:
        dump(os.path.join(self.root, "spec.json"), dict(inner=inner or dict(seconds=5), refit=refit or dict(seconds=3)))

    def make_existing(self) -> None:
        """既存の (1,1) の結果（内側・再学習・採点のフォルダの最小限のファイル）と、内側・外側の既存の config。"""
        shared = dict(recordings="x", validated_code="y", record_cv=dict(folder="z"), log10_concentrations=[-9], sobol=dict(m=1), upstream=dict(n=8), candidates=dict(a=1),
                      objective=dict(a=1), fit=dict(a=1), d1_starts=["a"], d2_starts=["b"], processes=2)
        inner_dir, refit_dir, score_dir = "old/inner", "old/refit", "old/score"
        for d in (inner_dir, refit_dir, score_dir):
            os.makedirs(d)
        models = {m: dict(status="選択", model=m) for m in refit.agg.SELECTING}
        sel = dump(os.path.join(inner_dir, "selection.json"), dict(models=models, references={}))
        dump(os.path.join(inner_dir, "meta.json"), dict(code={f: data.file_sha256(f) for f in ri.CODE_FILES}))
        open(os.path.join(inner_dir, "selection_sha256.txt"), "w").write(data.file_sha256(sel) + "\n")
        dump(os.path.join(inner_dir, "attempts.jsonl"), dict(attempt=1, event="start", unix=0.0))
        dump(os.path.join(inner_dir, "shared_state_attempt1.json"), dict(by_h={"0": dict(sha256="state-0"), "1": dict(sha256="state-1")}))
        freeze = dump(os.path.join(refit_dir, "freeze_manifest.json"), dict(files={}, selection=dict(sha256=data.file_sha256(sel)),
                                                                           code={f: data.file_sha256(f) for f in refit.CODE_FILES}))
        open(os.path.join(refit_dir, "freeze_sha256.txt"), "w").write(data.file_sha256(freeze) + "\n")
        dump(os.path.join(score_dir, "meta.json"), dict(manifest_sha256=data.file_sha256(freeze), code={f: data.file_sha256(f) for f in score.CODE_FILES}))
        open(os.path.join(score_dir, "summary.csv"), "w").write("model\n")
        base_inner = dump("base_inner.json", dict(shared, n_inner=3, split=dict(split_set=1, outer_fold=1, split_seed=2026112311), design="d", limit_seconds=1))
        base_outer = dump("base_outer.json", dict(shared, split=dict(split_set=1, outer_fold=1, split_seed=2026112311), selection=dict(path=sel, sha256="0" * 64),
                                                  inner_run=inner_dir, design="d", limit_seconds=1))
        self.existing = dict(fold=[1, 1], inner_run=inner_dir, selection_sha256=data.file_sha256(sel), refit_run=refit_dir, freeze_manifest_sha256=data.file_sha256(freeze),
                             score_run=score_dir)
        self.bases = (base_inner, base_outer)

    def config(self, name="expansion.json", folds=((1, 2), (1, 3)), fold_limit=1000.0, total_limit=10000.0, **changes) -> str:
        cfg = dict(design="test", inner_config=dict(path=self.bases[0], sha256=data.file_sha256(self.bases[0])),
                   outer_config=dict(path=self.bases[1], sha256=data.file_sha256(self.bases[1])), split_seed_base=2026112310, folds=[list(f) for f in folds],
                   existing=self.existing, processes=2, fold_limit_seconds=fold_limit, total_limit_seconds=total_limit,
                   allowed_code_changes=["record_cv_outer_refit.py"], science_unchanged_tests=["t"])
        return dump(name, dict(cfg, **changes))

    def run(self, config: str, resume=None) -> tuple:
        code = exp.main(config, resume)
        folder = resume or latest("results/*/record_cv_expansion/*")
        return code, folder

    def scripts(self, since=0) -> list:
        """起動した段の（スクリプト名、fold、起動の番号）。fold は config のファイル名（<fold>_<段>_<番号>.json）から。"""
        return [(s, os.path.basename(c).split("_")[0], r is not None) for s, c, r in self.commands[since:]]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    make_sandbox(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", REPO)
    return Fake(str(tmp_path), monkeypatch)


def ledger_of(folder: str) -> dict:
    return exp.read_ledger(folder)


def test_folds_run_in_order_and_the_ledger_records_selection_and_freeze_hashes(fake):
    config = fake.config(folds=((1, 2), (1, 3), (2, 1)))
    code, folder = fake.run(config)
    ledger = ledger_of(folder)
    assert code == 0
    assert fake.scripts() == [(s, k, False) for k in ("1-2", "1-3", "2-1") for s in ("record_cv_inner.py", "record_cv_outer_refit.py")]         # 内側 → 再学習 を fold の順に
    assert ledger["fold_order"] == ["1-1", "1-2", "1-3", "2-1"] and all(e["state"] == exp.COMPLETE for e in ledger["folds"].values())
    for key in ("1-2", "1-3", "2-1"):
        entry = ledger["folds"][key]
        assert entry["inner"]["result_sha256"] == data.file_sha256(os.path.join(entry["inner"]["folder"], "selection.json"))
        assert entry["refit"]["result_sha256"] == data.file_sha256(os.path.join(entry["refit"]["folder"], "freeze_manifest.json"))
        outer = ri.read_json(entry["refit"]["config"])                                                   # 外側の config は内側の結果（selection の sha256）を指す
        assert outer["selection"] == dict(path=os.path.join(entry["inner"]["folder"], "selection.json"), sha256=entry["inner"]["result_sha256"])
        assert outer["inner_run"] == entry["inner"]["folder"] and outer["split"]["split_seed"] == 2026112310 + entry["split_set"] and not entry["reused"]
        assert entry["opened"] == exp.UNOPENED and entry["wall_seconds"] == 8.0 and entry["attempt_seconds"] == 8.0 and entry["selection_failures"] == {}
    assert read(os.path.join(folder, exp.LEDGER_SHA)).strip() == data.file_sha256(os.path.join(folder, exp.LEDGER)) and ledger["wall_seconds_total"] == 24.0
    assert not [s for s, _, _ in fake.scripts() if "score" in s] and not glob.glob("results/*/record_cv_outer_score/*")        # 採点はしない
    assert "完了" in read(glob.glob("results/*/record_cv_expansion/README.md")[0])


def test_existing_fold_is_recorded_as_opened_checked_and_not_rerun(fake):
    code, folder = fake.run(fake.config())
    entry = ledger_of(folder)["folds"]["1-1"]
    assert entry["reused"] and entry["opened"] == exp.OPENED and entry["state"] == exp.COMPLETE and entry["score_folder"] == "old/score"
    assert entry["inner"]["result_sha256"] == fake.existing["selection_sha256"] and entry["refit"]["result_sha256"] == fake.existing["freeze_manifest_sha256"]
    assert not [c for c in fake.commands if os.path.basename(c[1]).startswith("1-1_")]                      # (1,1) の段は起動しない
    assert ledger_of(folder)["code_vs_fold_1_1"]["record_cv_outer_refit.py"]["changed"] is False and ledger_of(folder)["science_unchanged_tests"] == ["t"]


def test_existing_fold_hash_mismatch_stops_before_any_stage(fake):
    with open(os.path.join(fake.existing["inner_run"], "selection.json"), "a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="既存の \\(1,1\\) の selection.json の sha256"):
        fake.run(fake.config())
    assert fake.commands == [] and not glob.glob("results/*/record_cv_expansion")


def test_fold_budget_stops_saves_and_resume_carries_the_total(fake):
    fake.set_spec(inner=dict(seconds=60), refit=dict(seconds=60))
    code, folder = fake.run(fake.config(fold_limit=100.0))
    ledger = ledger_of(folder)
    assert code == 1 and ledger["folds"]["1-2"]["state"] == exp.UNFINISHED and "fold の予算" in ledger["folds"]["1-2"]["reason"]
    assert ledger["folds"]["1-3"]["state"] == exp.NOT_STARTED and fake.scripts() == [("record_cv_inner.py", "1-2", False), ("record_cv_outer_refit.py", "1-2", False)]
    assert ledger["folds"]["1-2"]["inner"]["result_sha256"] and ledger["folds"]["1-2"]["refit"]["result_sha256"] is None and ledger["folds"]["1-2"]["wall_seconds"] == 100.0
    assert ri.read_json(ledger["folds"]["1-2"]["refit"]["config"])["limit_seconds"] == 40.0                      # 再学習に渡した上限 = fold の残り
    n = len(fake.commands)
    code, _ = fake.run(fake.config(fold_limit=1000.0), folder)                                                      # 延長した config で再開
    ledger = ledger_of(folder)
    assert code == 0 and fake.scripts(n)[0] == ("record_cv_outer_refit.py", "1-2", True)                           # 再学習だけを --resume で続ける（内側はやり直さない）
    assert [s for s, k, _ in fake.scripts(n) if k == "1-2"] == ["record_cv_outer_refit.py"] and ledger["folds"]["1-2"]["wall_seconds"] == 100.0 + 60.0
    assert ri.read_json(ledger["folds"]["1-2"]["refit"]["config"])["limit_seconds"] == 40.0 + (1000.0 - 100.0)    # 累計 + 残り
    assert len(ledger["folds"]["1-2"]["refit"]["launches"]) == 2 and len(ledger["folds"]["1-2"]["inner"]["launches"]) == 1


def test_total_budget_stops_the_whole_run_and_resume_skips_completed_folds(fake):
    fake.set_spec(inner=dict(seconds=60), refit=dict(seconds=60))
    code, folder = fake.run(fake.config(folds=((1, 2), (1, 3), (1, 4)), total_limit=150.0))
    ledger = ledger_of(folder)
    assert code == 1 and ledger["folds"]["1-2"]["state"] == exp.COMPLETE and ledger["folds"]["1-3"]["state"] == exp.UNFINISHED
    assert "全体の予算" in ledger["folds"]["1-3"]["reason"] and ledger["folds"]["1-4"]["state"] == exp.NOT_STARTED
    assert ri.read_json(ledger["folds"]["1-3"]["inner"]["config"])["limit_seconds"] == 30.0                       # 全体の残り（150 - 120）
    assert ledger["wall_seconds_total"] == 150.0 and fake.scripts()[-1] == ("record_cv_inner.py", "1-3", False)
    n = len(fake.commands)
    code, _ = fake.run(fake.config(folds=((1, 2), (1, 3), (1, 4)), total_limit=10000.0), folder)
    ledger = ledger_of(folder)
    assert code == 0 and not [c for c in fake.scripts(n) if c[1] == "1-2"]                                         # 完了した fold を飛ばす
    assert fake.scripts(n)[0] == ("record_cv_inner.py", "1-3", True) and ledger["wall_seconds_total"] == 150.0 + 120.0 + 120.0
    n = len(fake.commands)
    code, _ = fake.run(fake.config(folds=((1, 2), (1, 3), (1, 4)), total_limit=10000.0), folder)                   # 全て完了した展開の再開は何も起動しない
    assert code == 0 and len(fake.commands) == n


def test_a_stage_budget_of_zero_left_does_not_start_the_stage(fake):
    code, folder = fake.run(fake.config(fold_limit=1.0, total_limit=10000.0))
    ledger = ledger_of(folder)
    assert code == 1 and fake.scripts() == [("record_cv_inner.py", "1-2", False)] and ledger["folds"]["1-2"]["state"] == exp.UNFINISHED
    code, _ = fake.run(fake.config(fold_limit=1.0), folder)                                                          # 延長しなければ、残りが無いので始めない
    assert code == 1 and len(fake.commands) == 1 and "始めない" in ledger_of(folder)["folds"]["1-2"]["reason"]


# ---------------------------------------------------------------- 予算は管理処理の壁時計（準備・起動・待機・検査を含む）。試行の記録の累計は内訳
def test_budget_counts_stage_startup_outside_the_attempt_records(fake):
    fake.set_spec(inner=dict(seconds=10, overhead=50), refit=dict(seconds=10))
    code, folder = fake.run(fake.config(folds=((1, 2),)))
    entry = ledger_of(folder)["folds"]["1-2"]
    assert code == 0 and entry["wall_seconds"] == 70.0 and entry["attempt_seconds"] == 20.0 and entry["inner"]["attempt_seconds"] == 10.0
    assert ledger_of(folder)["wall_seconds_total"] == 70.0 and ledger_of(folder)["attempt_seconds_total"] == 20.0


def test_fold_budget_is_judged_on_the_wall_clock_not_on_the_attempt_records(fake):
    fake.set_spec(inner=dict(seconds=10, overhead=50), refit=dict(seconds=60))
    code, folder = fake.run(fake.config(fold_limit=65.0))
    entry = ledger_of(folder)["folds"]["1-2"]
    assert ri.read_json(entry["refit"]["config"])["limit_seconds"] == 5.0                                            # 65 − 60（試行の累計なら 55 になる）
    assert code == 1 and entry["state"] == exp.UNFINISHED and "fold の予算" in entry["reason"] and entry["wall_seconds"] == 65.0 and entry["attempt_seconds"] == 15.0


def test_preparation_before_the_first_fold_counts_toward_the_total_budget(fake, monkeypatch):
    real = exp.check_existing
    monkeypatch.setattr(exp, "check_existing", lambda cfg: fake.advance(40.0) or real(cfg))                         # 照合に 40 秒かかったことにする
    fake.set_spec(inner=dict(seconds=50), refit=dict(seconds=60))
    code, folder = fake.run(fake.config(total_limit=100.0))
    ledger = ledger_of(folder)
    entry = ledger["folds"]["1-2"]
    assert ri.read_json(entry["inner"]["config"])["limit_seconds"] == 60.0 and ri.read_json(entry["refit"]["config"])["limit_seconds"] == 10.0   # 100 − 40、100 − 90
    assert code == 1 and "全体の予算" in entry["reason"] and entry["refit"]["result_sha256"] is None
    assert ledger["wall_seconds_total"] == 100.0 and ledger["attempt_seconds_total"] == 60.0 and entry["wall_seconds"] == 60.0


def test_the_manager_stops_a_running_stage_when_the_wall_clock_budget_runs_out(fake):
    fake.set_spec(inner=dict(advance_then_wait=200.0))                                                               # 段の中の上限では止まらない段
    code, folder = fake.run(fake.config(fold_limit=100.0))
    ledger = ledger_of(folder)
    entry = ledger["folds"]["1-2"]
    assert code == 1 and entry["state"] == exp.UNFINISHED and "fold の予算の上限（管理処理の壁時計" in entry["reason"]
    assert stage_end(entry["inner"]["folder"]) == "中断で未完了" and entry["inner"]["result_sha256"] is None
    assert ledger["folds"]["1-3"]["state"] == exp.NOT_STARTED and [s for s, _, _ in fake.scripts()] == ["record_cv_inner.py"]          # 次の fold へ進まない


def test_aggregate_code_is_outside_the_fixed_code_of_the_running_expansion():
    assert "record_cv_expansion_aggregate.py" not in exp.CODE_FILES and "record_cv_outer_refit.py" in exp.CODE_FILES


STOPS = [("inner", dict(outcome="非有限値で停止"), "非有限値で停止"), ("inner", dict(outcome="共有状態の不一致で停止"), "共有状態の不一致で停止"),
         ("inner", dict(outcome="異常終了で中断"), "異常終了で中断"), ("inner", dict(outcome="失敗の作業あり"), "失敗の作業あり"),
         ("refit", dict(outcome="非有限値で停止"), "非有限値で停止"), ("refit", dict(outcome="共有状態の不一致で停止"), "共有状態の不一致で停止"),
         ("refit", dict(outcome="異常終了で中断"), "異常終了で中断"),
         ("inner", dict(bad_sha=True), "ハッシュの不一致"), ("refit", dict(bad_sha=True), "ハッシュの不一致"),
         ("inner", dict(no_attempt_record=True, returncode=1), "終了の記録を残さずに終了"), ("refit", dict(no_folder=True), "結果フォルダを作る前に終了"),
         ("inner", dict(returncode=1), "完了（終了コード 1）"), ("inner", dict(bad_state=True), "共有状態の不一致（fold 間"), ("refit", dict(bad_state=True), "共有状態の不一致（fold 間")]


@pytest.mark.parametrize("stage,behavior,text", STOPS)
def test_integrity_errors_stop_everything_and_do_not_freeze(fake, stage, behavior, text):
    fake.set_spec(**{stage: behavior})
    code, folder = fake.run(fake.config(folds=((1, 2), (1, 3))))
    ledger = ledger_of(folder)
    first, second = ledger["folds"]["1-2"], ledger["folds"]["1-3"]
    assert code == 1 and first["state"] == exp.UNFINISHED and text in first["reason"]                              # 止めた fold は未完了（推定の未達とは別）
    assert second["state"] == exp.NOT_STARTED and not [c for c in fake.scripts() if c[1] == "1-3"]                 # 次の fold へ進まない
    assert first["refit"]["result_sha256"] is None                                                                  # 凍結を記録しない
    assert (first["inner"]["result_sha256"] is None) == (stage == "inner") and read(os.path.join(folder, exp.LEDGER_SHA)).strip() == data.file_sha256(os.path.join(folder, exp.LEDGER))
    if stage == "inner":
        assert fake.scripts() == [("record_cv_inner.py", "1-2", False)]                                              # 内側が止まれば再学習を始めない


def test_sigterm_is_forwarded_to_the_child_and_records_unfinished(fake):
    fake.set_spec(inner=dict(wait_for_sigterm=True))
    timer = threading.Timer(3.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code, folder = fake.run(fake.config())
    finally:
        timer.cancel()
    ledger = ledger_of(folder)
    assert code == 1 and ledger["folds"]["1-2"]["state"] == exp.UNFINISHED and "中断で未完了" in ledger["folds"]["1-2"]["reason"]
    assert ledger["folds"]["1-3"]["state"] == exp.NOT_STARTED and stage_end(ledger["folds"]["1-2"]["inner"]["folder"]) == "中断で未完了"


def stage_end(folder: str):
    return [json.loads(line) for line in read(os.path.join(folder, "attempts.jsonl")).splitlines()][-1]["outcome"]


def test_resume_refuses_a_changed_specification_code_or_tampered_hash(fake, monkeypatch):
    fake.set_spec(inner=dict(seconds=60), refit=dict(seconds=60))
    code, folder = fake.run(fake.config(fold_limit=100.0))
    assert code == 1
    with pytest.raises(ValueError, match="再開しない.*split_seed_base"):
        fake.run(fake.config(split_seed_base=2026112399), folder)
    with pytest.raises(ValueError, match="再開しない.*folds"):
        fake.run(fake.config(folds=((1, 2),)), folder)
    changed = dict(exp.current_code(), **{"awa_vca/record_cv_tasks.py": "0" * 64})
    with monkeypatch.context() as mp:
        mp.setattr(exp, "current_code", lambda: changed)
        with pytest.raises(ValueError, match="再開しない.*code"):
            fake.run(fake.config(fold_limit=1000.0), folder)
    ledger = ledger_of(folder)
    with open(os.path.join(ledger["folds"]["1-2"]["inner"]["folder"], "selection.json"), "a") as f:                  # 完了済みの selection を書き換える
        f.write(" ")
    with pytest.raises(ValueError, match="ハッシュの不一致"):
        fake.run(fake.config(fold_limit=1000.0), folder)
    assert ledger_of(folder)["folds"]["1-2"]["state"] == exp.UNFINISHED                                              # 凍結も完了も書き足していない


def test_resume_without_attempt_record_stops_instead_of_switching(fake):
    code, folder = fake.run(fake.config(fold_limit=1.0))
    ledger = ledger_of(folder)
    assert code == 1
    ledger["folds"]["1-2"]["inner"]["folder"] = "results/fake/inner/none"
    os.makedirs("results/fake/inner/none")
    run = dict(folder=folder, cfg=ri.read_json(os.path.join(folder, "config.json")), ledger=ledger, clock=exp.new_clock(ledger["wall_seconds_total"]))
    exp.save_ledger(run)
    code, _ = fake.run(fake.config(fold_limit=100000.0), folder)
    assert code == 1 and "試行の記録が無く、再開できない" in ledger_of(folder)["folds"]["1-2"]["reason"]


def test_selection_failures_are_recorded_per_model_from_the_inner_selection(fake):
    fake.set_spec(inner=dict(failures={"D2": "採点できる代表解が無い fold がある", "A": "対象が無い"}))
    code, folder = fake.run(fake.config(folds=((1, 2),)))
    failures = ledger_of(folder)["folds"]["1-2"]["selection_failures"]
    assert code == 0 and sorted(failures) == ["A", "D2"] and all(v.startswith("選択失敗：") for v in failures.values())


# ---------------------------------------------------------------- 採点のサブコマンドは、台帳が最終で sha256 が合うときだけ
def forbid_scoring(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("採点を起動してはいけない")
    monkeypatch.setattr(exp.subprocess, "run", refuse)


def test_scoring_refuses_a_ledger_that_is_not_final_or_has_another_sha256(fake, monkeypatch):
    fake.set_spec(inner=dict(seconds=60), refit=dict(seconds=60))
    folds = ((1, 2), (1, 3), (1, 4))
    code, folder = fake.run(fake.config(folds=folds, total_limit=150.0))
    sha = data.file_sha256(os.path.join(folder, exp.LEDGER))
    forbid_scoring(monkeypatch)
    with pytest.raises(ValueError, match="台帳が最終でない.*1-4"):                                                        # 止めた fold の後は未着手のまま
        exp.score(folder, sha)
    code, _ = fake.run(fake.config(folds=folds, total_limit=10000.0), folder)
    assert code == 0
    with pytest.raises(ValueError, match="台帳の sha256"):
        exp.score(folder, sha)                                                                                       # 古い台帳の sha256
    with pytest.raises(ValueError, match="台帳の sha256"):
        exp.score(folder, "0" * 64)
    assert not glob.glob("results/*/record_cv_expansion_score")                                                      # 結果フォルダも作らない


def test_scoring_refuses_a_tampered_freeze_or_changed_code_and_never_targets_the_existing_fold(fake, monkeypatch):
    code, folder = fake.run(fake.config())
    ledger = ledger_of(folder)
    sha = data.file_sha256(os.path.join(folder, exp.LEDGER))
    assert exp.scoring_targets(ledger) == ["1-2", "1-3"]                                                             # (1,1) は採点し直さない
    forbid_scoring(monkeypatch)
    changed = dict(exp.current_code(), **{"record_cv_outer_score.py": "0" * 64})
    with monkeypatch.context() as mp:
        mp.setattr(exp, "current_code", lambda: changed)
        with pytest.raises(ValueError, match="コードが、台帳を作ったときと違う"):
            exp.score(folder, sha)
    with open(os.path.join(ledger["folds"]["1-3"]["refit"]["folder"], "freeze_manifest.json"), "a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="ハッシュの不一致"):
        exp.score(folder, sha)
    unfinished = dict(ledger, folds=dict(ledger["folds"], **{"1-3": dict(ledger["folds"]["1-3"], state=exp.UNFINISHED)}))
    assert exp.scoring_targets(unfinished) == ["1-2"]                                                                # 未完了の fold は採点しない


# ================================================================ 本物の段（合成データ）での展開
@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """合成データの世界と、既存の (1,1) 相当の内側・再学習・採点（本物のスクリプトをサブプロセスで 1 回ずつ）。返り値：dict。"""
    root = make_sandbox(str(tmp_path_factory.mktemp("sandbox")))
    with in_sandbox(root):
        base = json.load(open(fx.make_world(os.path.join(root, "world"), garbage_eval=False)))
        base.update(processes=2, limit_seconds=3600, design="合成データの (1,1)", n_inner=3)
        base_inner = dump("base_inner.json", base)
        inner = run_script("record_cv_inner.py", base_inner)
        selection = os.path.join(inner, "selection.json")
        outer = {k: base[k] for k in refit.SAME_AS_INNER}
        outer.update(selection=dict(path=selection, sha256=data.file_sha256(selection)), inner_run=inner, processes=2, limit_seconds=3600, design="合成データの (1,1)")
        base_outer = dump("base_outer.json", outer)
        refit_folder = run_script("record_cv_outer_refit.py", base_outer)
        manifest_sha = data.file_sha256(os.path.join(refit_folder, "freeze_manifest.json"))
        score_folder = run_script("record_cv_outer_score.py", base_outer, refit_folder, manifest_sha)
        existing = dict(fold=[1, 1], inner_run=inner, selection_sha256=data.file_sha256(selection), refit_run=refit_folder, freeze_manifest_sha256=manifest_sha,
                        score_run=score_folder)
    return dict(root=root, base_inner=base_inner, base_outer=base_outer, existing=existing)


def real_config_file(sandbox: dict, name: str, folds=((1, 2),), total=100000.0) -> str:
    cfg = dict(design="test", inner_config=dict(path=sandbox["base_inner"], sha256=data.file_sha256(sandbox["base_inner"])),
               outer_config=dict(path=sandbox["base_outer"], sha256=data.file_sha256(sandbox["base_outer"])), split_seed_base=splits_script.SPLIT_SEED_BASE,
               folds=[list(f) for f in folds], existing=sandbox["existing"], processes=2, fold_limit_seconds=100000.0, total_limit_seconds=total,
               allowed_code_changes=["record_cv_outer_refit.py"], science_unchanged_tests=["t"])
    return dump(name, cfg)


class Spy:
    """exp.stage_command の呼び出しを記録して、本物のコマンドを返す。"""

    def __init__(self, monkeypatch):
        self.commands = []
        real = exp.stage_command
        monkeypatch.setattr(exp, "stage_command", lambda script, config, resume: self.commands.append((script, config, resume)) or real(script, config, resume))


@pytest.fixture(scope="module")
def straight(sandbox):
    """本物の内側・再学習を通しで 1 fold（(1,2)）。返り値：(展開のフォルダ, 起動したコマンド)。"""
    with in_sandbox(sandbox["root"]), pytest.MonkeyPatch.context() as mp:
        spy = Spy(mp)
        code = exp.main(real_config_file(sandbox, "straight.json"))
        folder = latest("results/*/record_cv_expansion/*")
    assert code == 0
    return folder, spy.commands


def test_real_stages_run_in_order_with_hashes_and_without_scoring(sandbox, straight):
    folder, commands = straight
    with in_sandbox(sandbox["root"]):
        ledger = ledger_of(folder)
        entry = ledger["folds"]["1-2"]
        assert [c[0] for c in commands] == ["record_cv_inner.py", "record_cv_outer_refit.py"] and entry["state"] == exp.COMPLETE
        assert entry["inner"]["result_sha256"] == read(os.path.join(entry["inner"]["folder"], "selection_sha256.txt")).strip()
        assert entry["refit"]["result_sha256"] == read(os.path.join(entry["refit"]["folder"], "freeze_sha256.txt")).strip()
        assert ri.read_json(os.path.join(entry["inner"]["folder"], "config.json"))["split"] == dict(split_set=1, outer_fold=2, split_seed=splits_script.SPLIT_SEED_BASE + 1)
        manifest = ri.read_json(os.path.join(entry["refit"]["folder"], "freeze_manifest.json"))
        assert manifest["eval_columns_read"] == [] and manifest["selection"]["sha256"] == entry["inner"]["result_sha256"]
        assert len([d for d in glob.glob("results/*/record_cv_outer_score/*") if os.path.isdir(d)]) == 1                                                            # 採点は (1,1) の 1 回だけ。展開の実行は採点を起動しない
        separation = ri.read_json(os.path.join(entry["refit"]["folder"], "prepared", "data_separation.json"))
        assert separation["checks_passed"] and not separation["read_eval_id_overlap"] and separation["n_read"] == 48
        reference = ledger["state_sha256_by_h"]
        assert len(reference) == 4 and all(exp.state_hashes(entry[s]["folder"])[h] == reference[h] for s in ("inner", "refit") for h in exp.state_hashes(entry[s]["folder"]))   # 上流の状態は fold に依らない
        assert ledger["folds"]["1-1"]["reused"] and ledger["folds"]["1-1"]["score_folder"] == sandbox["existing"]["score_run"]
        assert not [f for f, row in ledger["code_vs_fold_1_1"].items() if row["changed"]]                                     # 合成の (1,1) は今のコードで作った


def test_real_resume_after_a_time_limit_reproduces_the_straight_hashes(sandbox, straight):
    folder_straight, _ = straight
    with in_sandbox(sandbox["root"]), pytest.MonkeyPatch.context() as mp:
        spy = Spy(mp)
        mp.setattr(exp, "wall_clock", lambda: 0.0)              # 1 回目は管理処理の時計を止め、段の中の上限（limit_seconds = 0.5）で止める。管理処理の打ち切りは偽の段のテストで確かめる
        code = exp.main(real_config_file(sandbox, "short.json", total=0.5))                                          # 内側が 0.5 秒で時間上限になる
        mp.undo()
        spy = Spy(mp)
        folder = latest("results/*/record_cv_expansion/*")
        assert folder != folder_straight and code == 1 and ledger_of(folder)["folds"]["1-2"]["state"] == exp.UNFINISHED
        assert not os.path.exists(os.path.join(ledger_of(folder)["folds"]["1-2"]["inner"]["folder"], "selection.json"))
        before = ledger_of(folder)["folds"]["1-2"]["inner"]["attempt_seconds"]
        code = exp.main(real_config_file(sandbox, "long.json"), folder)
        entry = ledger_of(folder)["folds"]["1-2"]
        assert code == 0 and entry["inner"]["attempt_seconds"] > before and len(entry["inner"]["launches"]) == 2
        assert spy.commands[0][2] == entry["inner"]["folder"] and ri.read_json(spy.commands[0][1])["limit_seconds"] > 0.5
        straight_entry = ledger_of(folder_straight)["folds"]["1-2"]
        assert entry["inner"]["result_sha256"] == straight_entry["inner"]["result_sha256"]                           # selection が通しの実行と一致
        frozen_resumed = ri.read_json(os.path.join(entry["refit"]["folder"], "freeze_manifest.json"))["files"]
        frozen_straight = ri.read_json(os.path.join(straight_entry["refit"]["folder"], "freeze_manifest.json"))["files"]
        assert frozen_resumed == frozen_straight and len(frozen_straight) == 6                                      # 凍結の各ファイルのハッシュが一致


def test_real_scoring_subcommand_scores_only_added_completed_folds_after_the_ledger_check(sandbox, straight, monkeypatch):
    folder, _ = straight
    with in_sandbox(sandbox["root"]):
        sha = data.file_sha256(os.path.join(folder, exp.LEDGER))
        with pytest.raises(ValueError, match="台帳の sha256"):
            exp.score(folder, "f" * 64)
        assert exp.score(folder, sha) == 0
        out = latest("results/*/record_cv_expansion_score/*")
        index = ri.read_json(os.path.join(out, "score_index.json"))
        assert list(index["folds"]) == ["1-2"] and index["ledger_sha256"] == sha and index["folds"]["1-2"]["returncode"] == 0     # (1,1) は採点し直さない
        scored = index["folds"]["1-2"]["score_folder"]
        summary = pd.read_csv(os.path.join(scored, "summary.csv"))
        assert len(summary) == 12 and np.isfinite(summary.set_index("model").loc[["A", "B", "C", "E", "ref_zero", "ref_train_mean"], "j_out"]).all()
        assert ri.read_json(os.path.join(scored, "meta.json"))["manifest_sha256"] == ledger_of(folder)["folds"]["1-2"]["refit"]["result_sha256"]
        assert data.file_sha256(os.path.join(folder, exp.LEDGER)) == sha                                           # 台帳は変えない


# ================================================================ モデル単位の選択失敗（record_cv_outer_refit.py）
@pytest.fixture(scope="module")
def clean_world(tmp_path_factory):
    return fx.make_world(str(tmp_path_factory.mktemp("clean_world")), garbage_eval=False)


def outer_with_failures(world: str, root, name: str, failed: tuple) -> str:
    """全モデルを選択済みにした外側の config を作り、failed のモデルを選択不能に書き換える（selection の sha256 も更新）。"""
    config = ot.make_outer(world, str(root), name)
    cfg = json.load(open(config))
    selection = ri.read_json(cfg["selection"]["path"])
    for model in failed:
        selection["models"][model] = dict(status="選択不能", model=model, n_candidates=6, n_eligible=0, reasons={"採点できる代表解が無い fold がある": 6})
    dump(cfg["selection"]["path"], selection)
    cfg["selection"]["sha256"] = data.file_sha256(cfg["selection"]["path"])
    return dump(config, cfg)


def refit_here(config: str, results) -> tuple:
    code, folder = ot.run_refit_here(config, results)
    return code, folder


def plan_ids(folder: str) -> list:
    return [t["id"] for t in ri.read_json(os.path.join(folder, "plan.json"))]


def test_a_model_with_no_selection_fails_alone_and_the_others_are_refit(clean_world, tmp_path):
    config = outer_with_failures(clean_world, tmp_path, "d2", ("D2",))
    code, folder = refit_here(config, tmp_path / "results")
    models = ri.read_json(os.path.join(folder, "frozen", "models.json"))
    assert code == 0 and not models["D2"]["scoreable"] and models["D2"]["selection_failed"] and models["D2"]["reason"].startswith("選択失敗") and models["D2"]["phi"] is None
    assert all(models[m]["scoreable"] for m in models if m not in ("D2", "D1", "D1_sens", "D2_sens")) and not any("selection_failed" in models[m] for m in models if m != "D2")
    assert all(models[m]["phi"] is not None and models[m]["task"] for m in ("D1", "D1_sens", "D2_sens"))                                       # 他のモデルは φ のとおり再学習
    assert "d2_select:h0:b0" in plan_ids(folder) and models["D2_sens"]["task"] == "d2_select:h0:b0"            # D2_sens が同じ連鎖を使うので D2 の作業は残る（φ ごとの依存）
    predictions = ri.read_npz(os.path.join(folder, "frozen", "predictions.npz"))
    assert "D2" not in predictions and "A" in predictions and "ref_zero" in predictions


def test_dependencies_follow_phi_when_d2_and_d2_sens_both_fail_or_a_closed_model_fails(clean_world, tmp_path):
    config = outer_with_failures(clean_world, tmp_path, "d2both", ("D2", "D2_sens", "A"))
    code, folder = refit_here(config, tmp_path / "results")
    models = ri.read_json(os.path.join(folder, "frozen", "models.json"))
    ids = plan_ids(folder)
    assert code == 0 and not [i for i in ids if i.startswith(("d2c_fit", "d2ab_fit", "d2_select"))] and "ac:A" not in ids and "ac:A_aux" in ids        # D2 の連鎖・A の作業を作らない
    assert [m for m in models if not models[m]["scoreable"]] == ["A", "D2", "D2_sens"]
    assert "selection_failed" not in models["D1"] and "selection_failed" not in models["D1_sens"] and "d1_select:h1:b0" in ids and "d1_select:h0:b0" in ids       # D1・D1_sens は進む
    assert all(models[m]["scoreable"] for m in ("B", "C", "E", "A_aux", "C_aux", "ref_zero", "ref_train_mean"))


def test_d1_failure_keeps_d2_chain_with_its_own_prerequisite(clean_world, tmp_path):
    config = outer_with_failures(clean_world, tmp_path, "d1", ("D1", "D1_sens"))
    code, folder = refit_here(config, tmp_path / "results")
    models = ri.read_json(os.path.join(folder, "frozen", "models.json"))
    ids = plan_ids(folder)
    assert code == 0 and models["D2"]["phi"] is not None and "selection_failed" not in models["D2"] and "d_prep:h0:b0" in ids and "d2_select:h0:b0" in ids and not [i for i in ids if i.startswith("d1_select:h1")]


def test_the_score_stage_reports_selection_failures_as_unscoreable_with_the_reason(clean_world, tmp_path):
    config = outer_with_failures(clean_world, tmp_path, "score", ("D2", "E"))
    code, folder = refit_here(config, tmp_path / "results")
    sha = data.file_sha256(os.path.join(folder, "freeze_manifest.json"))
    with ot.results_in(tmp_path / "score_results"):
        assert score.main(config, folder, sha) == 0
    summary = pd.read_csv(latest(str(tmp_path / "score_results" / "*" / "record_cv_outer_score" / "*")) + "/summary.csv").set_index("model")
    assert summary.loc[["D2", "E"], "status"].tolist() == ["採点不能", "採点不能"] and summary.loc["D2", "reason"].startswith("選択失敗") and np.isnan(summary.loc["E", "j_out"])
    assert summary.loc["A", "status"] == "採点" and np.isfinite(summary.loc["A", "j_out"]) and summary.loc["D2_sens", "status"] == "採点"


def selection_config(clean_world, tmp_path, name: str) -> tuple:
    config = ot.make_outer(clean_world, str(tmp_path), name)
    return config, json.load(open(config))


def test_missing_corrupt_or_mismatched_selection_stops_with_an_integrity_error(clean_world, tmp_path):
    config, cfg = selection_config(clean_world, tmp_path, "broken")
    path = cfg["selection"]["path"]
    original = read(path)
    with open(path, "w") as f:
        f.write(original[:-20])                                                                                  # 破損
    with ot.results_in(tmp_path / "results"), pytest.raises(ValueError, match="selection.json の sha256 が config の記録と違う"):
        refit.main(config)
    os.remove(path)                                                                                              # 欠損
    with ot.results_in(tmp_path / "results"), pytest.raises(FileNotFoundError):
        refit.main(config)
    selection = json.loads(original)
    del selection["models"]["E"]                                                                                 # モデルの集合が期待と違う（ハッシュは合わせてある）
    dump(path, selection)
    cfg["selection"]["sha256"] = data.file_sha256(path)
    with ot.results_in(tmp_path / "results"), pytest.raises(ValueError, match="モデルが期待と違う"):
        refit.main(dump(config, cfg))
    selection = json.loads(original)
    selection["models"]["A"]["phi"]["alpha"] += 1e-9                                                             # φ が候補集合と合わない（他のモデルが選択失敗でも止まる）
    selection["models"]["D2"].update(status="選択不能", reasons={"x": 1})
    dump(path, selection)
    cfg["selection"]["sha256"] = data.file_sha256(path)
    with ot.results_in(tmp_path / "results"), pytest.raises(ValueError, match="A: 上流の点が候補集合"):
        refit.main(dump(config, cfg))
    assert not os.path.exists(tmp_path / "results")                                                              # 結果フォルダも作らない


def load_snapshot():
    assert data.file_sha256(SNAPSHOT) == SNAPSHOT_SHA256
    spec = importlib.util.spec_from_file_location("record_cv_outer_refit_before_expansion", SNAPSHOT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_sync(module, config: str, results) -> str:
    """同期の実行器で module.main を実行し、結果フォルダを返す。"""
    with ot.results_in(results), pytest.MonkeyPatch.context() as mp, threadpoolctl.threadpool_limits(limits=1):
        mp.setattr(module, "ProcessPoolExecutor", ot.SyncExecutor)
        assert module.main(config) == 0
    return latest(str(results / "*" / "record_cv_outer_refit" / "*"))


def test_refit_freeze_is_byte_identical_before_and_after_the_change_when_all_models_are_selected(clean_world, tmp_path):
    config = ot.make_outer(clean_world, str(tmp_path))
    before = run_sync(load_snapshot(), config, tmp_path / "before")
    after = run_sync(refit, config, tmp_path / "after")
    names = sorted(os.listdir(os.path.join(before, "frozen")))
    assert names == sorted(os.listdir(os.path.join(after, "frozen"))) and len(names) == 6
    for name in names:
        assert open(os.path.join(before, "frozen", name), "rb").read() == open(os.path.join(after, "frozen", name), "rb").read(), name
    manifest = {k: ri.read_json(os.path.join(f, "freeze_manifest.json")) for k, f in (("before", before), ("after", after))}
    stripped = {k: {n: v for n, v in m.items() if n not in ("code", "created_jst")} for k, m in manifest.items()}      # コードの sha256 の欄と作成時刻は除く
    assert json.dumps(stripped["before"], sort_keys=True) == json.dumps(stripped["after"], sort_keys=True)
    assert set(manifest["before"]["code"]) == set(manifest["after"]["code"])


# ================================================================ 集計（合成の採点結果）
SET_FOLDS = [(s, f) for s in (1, 2) for f in (1, 2, 3, 4)]
CONCENTRATIONS = [-9, -8, -7, -6, -5]
BASE = {m: 1.0 + 0.3 * i for i, m in enumerate(agg.NON_REFERENCE)}
BASE.update(ref_zero=4.0, ref_train_mean=2.23)


def q_value(model: str, fold: tuple, ci: int) -> float:
    """合成の Q_c：モデルの基準 + fold の項 + モデルと fold の交互作用（符号が変わる）+ 濃度の項。"""
    i, mi = fold[0] * 10 + fold[1], list(BASE).index(model)
    return BASE[model] + 0.1 * fold[1] + 0.05 * ((i * mi) % 3) + 0.01 * ci


MISSING = {(1, 2): {"D2": "選択失敗"}, (1, 4): {"A_aux": "採点不能"}}            # 採点できないモデル
UNFINISHED_FOLDS = [(2, 3)]


def synthetic_summary_and_scores() -> tuple:
    summary, scores = [], []
    for fold in SET_FOLDS:
        if fold in UNFINISHED_FOLDS:
            continue
        meta = dict(fold=f"{fold[0]}-{fold[1]}", split_set=fold[0], outer_fold=fold[1])
        for model in BASE:
            role = refit.ROLES[model]
            cause = MISSING.get(fold, {}).get(model)
            if cause:
                summary.append(dict(meta, model=model, role=role, status="採点不能", reason="選択失敗：内側の選択が選択不能" if cause == "選択失敗" else "主の代表解のラベルが 無効", label=None,
                                    representative=None, sensitivity_representative=None, opened="x"))
                continue
            q = [q_value(model, fold, ci) for ci in range(5)]
            rep = "S_C" if (model == "D1" and fold[1] % 2 == 0) else ("D1-a" if model in agg.D_MODELS else None)
            summary.append(dict(meta, model=model, role=role, status="採点", reason=None, label="最適化解" if rep else None, representative=rep, sensitivity_representative=rep,
                                j_out=float(np.mean(q)), j_raw=float(np.mean(q)) + 1, j_half=float(np.mean(q)) + 2, j_double=float(np.mean(q)) + 3, j_common=float(np.mean(q)) + 4,
                                opened="x"))
            scores += [dict(meta, model=model, role=role, log10_concentration=c, q=q[ci]) for ci, c in enumerate(CONCENTRATIONS)]
    return pd.DataFrame(summary), pd.DataFrame(scores)


def synthetic_ledger() -> dict:
    folds = {}
    for fold in SET_FOLDS:
        key = f"{fold[0]}-{fold[1]}"
        folds[key] = dict(split_set=fold[0], outer_fold=fold[1], state=exp.UNFINISHED if fold in UNFINISHED_FOLDS else exp.COMPLETE, reason="fold の予算" if fold in UNFINISHED_FOLDS else None,
                          reused=fold == (1, 1), opened=exp.OPENED if fold == (1, 1) else exp.UNOPENED, selection_failures={"D2": "x"} if fold == (1, 2) else {},
                          inner=exp.new_stage(), refit=exp.new_stage())
    return dict(fold_order=list(folds), folds=folds)


def synthetic_analysis() -> tuple:
    summary, scores = synthetic_summary_and_scores()
    denominators = pd.DataFrame([dict(fold=k, split_set=0, outer_fold=0, log10_concentration=c, floor_active=(c == -9), W1=True, W2=False, W3=False)
                                 for k in summary.fold.unique() for c in CONCENTRATIONS])
    loaded = dict(summary=summary, scores=scores, denominators=denominators)
    return agg.analysis(synthetic_ledger(), loaded), loaded


def j_out(model: str, fold: tuple) -> float:
    return float(np.mean([q_value(model, fold, ci) for ci in range(5)]))


def scored(model: str, fold: tuple) -> bool:
    return fold not in UNFINISHED_FOLDS and model not in MISSING.get(fold, {})


def test_set_means_use_only_sets_where_all_four_folds_are_scored_and_show_missing_with_reasons():
    tables, _ = synthetic_analysis()
    means = tables["set_means"]
    row = means[(means.model == "A") & (means.split_set == 1) & (means.metric == agg.PRIMARY)].iloc[0]
    expected = np.mean([j_out("A", (1, f)) for f in (1, 2, 3, 4)])                                                # 手計算：4 fold の J_out の平均
    assert row.status == "平均" and row.value == pytest.approx(expected) and row.n_scored == 4 and row.missing == ""
    assert expected == pytest.approx(1.27)                                                                         # A：基準 1.0 + 0.1 × 平均 fold 番号 2.5 + 0.01 × 平均濃度番号 2、交互作用 0
    d2 = means[(means.model == "D2") & (means.split_set == 1) & (means.metric == agg.PRIMARY)].iloc[0]
    assert d2.status == "欠" and np.isnan(d2.value) and d2.n_scored == 3 and d2.missing == "fold 2：選択失敗"           # 黙って 3 fold で平均しない
    aux = means[(means.model == "A_aux") & (means.split_set == 1) & (means.metric == agg.PRIMARY)].iloc[0]
    assert aux.status == "欠" and aux.missing == "fold 4：採点不能"
    second = means[(means.split_set == 2) & (means.metric == agg.PRIMARY)]
    assert (second.status == "欠").all() and second.value.isna().all() and (second.missing == "fold 3：未完了").all()  # 未完了の fold があるセットは全モデルが欠


def test_five_set_summary_lists_values_min_median_max_without_any_uncertainty_columns():
    tables, _ = synthetic_analysis()
    summary = tables["set_summary"]
    a = summary[(summary.model == "A") & (summary.metric == agg.PRIMARY)].iloc[0]
    assert a.n_sets == 1 and a.set1 == pytest.approx(np.mean([j_out("A", (1, f)) for f in (1, 2, 3, 4)])) and np.isnan(a.set2) and a.missing_sets == "2"
    assert a["min"] == a["median"] == a["max"] == a.set1
    d2 = summary[(summary.model == "D2") & (summary.metric == agg.PRIMARY)].iloc[0]
    assert d2.n_sets == 0 and np.isnan(d2["min"]) and d2.missing_sets == "1;2"
    names = " ".join(c.lower() for t in tables.values() if isinstance(t, pd.DataFrame) for c in t.columns)
    assert not any(word in names for word in ("stderr", "std_err", "sem", "ci_", "confidence", "p_value", "pvalue"))


def test_five_set_summary_statistics_with_complete_sets():
    means = pd.DataFrame([dict(split_set=s, model="A", role="main", metric="j_out", n_folds=4, n_scored=4, status="平均", value=v, missing="") for s, v in zip(range(1, 6), (3.0, 1.0, 5.0, 2.0, 4.0))])
    row = agg.set_summary(means).iloc[0]
    assert (row["min"], row["median"], row["max"], row.n_sets) == (1.0, 3.0, 5.0, 5) and [row[f"set{s}"] for s in range(1, 6)] == [3.0, 1.0, 5.0, 2.0, 4.0]


def test_reference_differences_by_fold_and_concentration_and_counts():
    tables, loaded = synthetic_analysis()
    diffs = tables["reference_difference"]
    metric = diffs[diffs.metric == agg.PRIMARY]
    row = metric[(metric.model == "C") & (metric.fold == "1-3") & (metric.reference == "ref_train_mean")].iloc[0]
    assert row.delta == pytest.approx(j_out("C", (1, 3)) - j_out("ref_train_mean", (1, 3))) and row.value == pytest.approx(j_out("C", (1, 3)))
    assert metric[(metric.model == "D2") & (metric.fold == "1-2")].empty and metric[metric.fold == "2-3"].empty               # どちらかが採点できなければ作らない
    folds = [f for f in SET_FOLDS if scored("D1", f)]
    lower = sum(j_out("D1", f) < j_out("ref_train_mean", f) for f in folds)
    counts = tables["reference_counts"]
    c = counts[(counts.model == "D1") & (counts.reference == "ref_train_mean") & (counts.metric == agg.PRIMARY)].iloc[0]
    assert (c.n_lower, c.n_scored, c.lower_over_scored) == (lower, len(folds), f"{lower}/{len(folds)}") and 0 < lower < len(folds)    # 符号が fold で変わる
    by_c = tables["concentration_differences"]
    r = by_c[(by_c.model == "B") & (by_c.fold == "2-1") & (by_c.reference == "ref_zero") & (by_c.log10_concentration == -7)].iloc[0]
    assert r.delta_q == pytest.approx(q_value("B", (2, 1), 2) - q_value("ref_zero", (2, 1), 2))


def test_exploratory_minus9_matches_the_hand_calculation_and_is_kept_apart_from_the_primary():
    tables, _ = synthetic_analysis()
    values = tables["values"]
    row = values[(values.metric == agg.EXPLORATORY) & (values.model == "C") & (values.fold == "1-3")].iloc[0]
    assert row.value == pytest.approx(np.mean([q_value("C", (1, 3), ci) for ci in range(1, 5)]))                     # (1/4) Σ_{c≠10⁻⁹} Q_c
    assert row.value != pytest.approx(j_out("C", (1, 3)))
    assert agg.EXPLORATORY == "j_out_minus9_exploratory" and "探索的・事後追加" in agg.EXPLORATORY_NOTE and "主指標・選択・探索規則には使わない" in agg.EXPLORATORY_NOTE
    assert set(values.metric) == {agg.PRIMARY, *agg.SENSITIVITY}


def test_common_fold_set_is_one_list_and_pairwise_sets_are_separate():
    tables, _ = synthetic_analysis()
    folds = tables["common_folds"]
    everyone = [f"{s}-{f}" for s, f in SET_FOLDS if all(scored(m, (s, f)) for m in agg.NON_REFERENCE)]
    main = [f"{s}-{f}" for s, f in SET_FOLDS if all(scored(m, (s, f)) for m in agg.MAIN_MODELS)]
    assert folds["全モデル"] == everyone == ["1-1", "1-3", "2-1", "2-2", "2-4"] and folds["主 6 モデル"] == main and "1-4" in main
    diffs = tables["common_fold_differences"]
    one = diffs[(diffs.group == "全モデル") & (diffs.model_a == "A") & (diffs.model_b == "E") & (diffs.metric == agg.PRIMARY)]
    assert one.fold.tolist() == everyone and one.delta.tolist() == pytest.approx([j_out("A", tuple(map(int, k.split("-")))) - j_out("E", tuple(map(int, k.split("-")))) for k in everyone])
    summary = tables["common_fold_summary"]
    s = summary[(summary.group == "全モデル") & (summary.model_a == "A") & (summary.model_b == "E") & (summary.metric == agg.PRIMARY)].iloc[0]
    assert s.n_folds == len(everyone) and s.mean_delta == pytest.approx(np.mean(one.delta))
    own = tables["pairwise_differences"]
    pair = own[(own.model_a == "A") & (own.model_b == "A_aux") & (own.metric == agg.PRIMARY)].iloc[0]                  # 対ごとの集合は共通の集合より広い
    expected = [f"{s}-{f}" for s, f in SET_FOLDS if scored("A", (s, f)) and scored("A_aux", (s, f))]
    assert pair.folds == ";".join(expected) and pair.n_folds == len(expected) > len(everyone)


def test_fold_status_counts_failures_and_reasons_and_marks_opening():
    tables, _ = synthetic_analysis()
    fold_status = tables["fold_status"].set_index("fold")
    assert fold_status.loc["1-2", "selection_failures"] == "D2" and "D2（選択失敗）" in fold_status.loc["1-2", "missing"] and fold_status.loc["1-2", "n_scored"] == 11
    assert fold_status.loc["1-4", "missing"] == "A_aux（採点不能）" and fold_status.loc["2-3", "state"] == exp.UNFINISHED and fold_status.loc["2-3", "n_scored"] == 0
    assert fold_status.loc["1-1", "opened"].startswith("開封済み") and fold_status.loc["2-2", "opened"].startswith("追加 fold")
    reps = tables["d_representatives"]
    rates = tables["special_rates"].set_index("model")
    d1 = reps[(reps.model == "D1") & (reps.status == "採点")]
    assert rates.loc["D1", "n_special"] == int(d1.is_special.sum()) == sum(1 for s, f in SET_FOLDS if f % 2 == 0 and scored("D1", (s, f))) and rates.loc["D2", "n_special"] == 0
    flags = tables["denominators"].set_index("fold")
    assert flags.loc["1-1", "floor_active"] == "-9" and bool(flags.loc["1-1", "W1"]) and not bool(flags.loc["1-1", "W2"])


def test_sets_2_to_5_summary_leaves_out_set_1_and_is_labelled_auxiliary():
    tables, _ = synthetic_analysis()
    aux = tables["set_summary_sets2to5"]
    a = aux[(aux.model == "A") & (aux.metric == agg.PRIMARY)].iloc[0]
    assert "set1" not in aux.columns and a.n_sets == 0 and a.missing_sets == "2" and (aux.note == agg.SETS_NOTE).all()     # 合成ではセット 2 が欠
    assert "独立な確認実験ではない" in agg.SETS_NOTE and agg.SETS_WITHOUT_FIRST == (2, 3, 4, 5)
    means = pd.DataFrame([dict(split_set=s, model="A", role="main", metric="j_out", n_folds=4, n_scored=4, status="平均", value=v, missing="") for s, v in zip(range(1, 6), (9.0, 1.0, 5.0, 2.0, 4.0))])
    row = agg.set_summary(means[means.split_set.isin(agg.SETS_WITHOUT_FIRST)]).iloc[0]
    assert (row["min"], row["median"], row["max"], row.n_sets) == (1.0, 3.0, 5.0, 4)                                  # セット 1 の 9.0 を含めない


def test_inner_minus9_share_refuses_a_selection_that_does_not_match_the_inner_scores(tmp_path):
    directory = str(tmp_path / "inner")
    os.makedirs(directory)
    path = write_inner(directory, "1-2", (1, 2), ())
    selection = ri.read_json(path)
    selection["models"]["B"]["j_sel"] += 1e-6
    dump(path, selection)
    ledger = dict(folds={"1-2": dict(split_set=1, outer_fold=2, opened=exp.UNOPENED, selection_failures={}, inner=dict(exp.new_stage(), folder=directory, result_sha256="x"))})
    with pytest.raises(ValueError, match="1-2 の B：scores.csv の J_sel が selection.json と合わない"):
        agg.inner_minus9_shares(ledger)


def test_a_set_with_missing_outer_folds_in_the_ledger_is_refused():
    summary, scores = synthetic_summary_and_scores()
    ledger = synthetic_ledger()
    del ledger["folds"]["1-4"]
    with pytest.raises(ValueError, match="外側 fold の数"):
        agg.analysis(ledger, dict(summary=summary, scores=scores, denominators=pd.DataFrame()))


def test_metric_values_refuse_nonfinite_numbers():
    summary, scores = synthetic_summary_and_scores()
    summary.loc[(summary.model == "A") & (summary.fold == "1-1"), "j_raw"] = np.nan
    with pytest.raises(ValueError, match="非有限値"):
        agg.metric_values(summary, scores)


def inner_q(model: str, fold: tuple, k: int, ci: int) -> float:
    """合成の内側の Q_{c,k}（内側 fold k = 1..3、濃度番号 ci）。10⁻⁹ だけ大きい。"""
    return 0.5 + 0.01 * agg.MODELS.index(model) + 0.1 * k + 0.02 * fold[1] + (1.0 if ci == 0 else 0.05 * ci)


def write_inner(directory: str, key: str, fold: tuple, failed: tuple) -> str:
    """合成の内側の selection.json と scores.csv（選ばれた番号 index だけ本物の値、別の番号は偽の値）。返り値：selection.json のパス。"""
    selecting = [m for m in agg.MODELS if m not in agg.REFERENCES]
    rows, models = [], {}
    for model in agg.MODELS:
        index = 0 if model in agg.REFERENCES else 7
        for k in (1, 2, 3):
            q = {f"q_{c}": inner_q(model, fold, k, ci) for ci, c in enumerate(CONCENTRATIONS)}
            rows.append(dict(model=model, index=index, fold=k, **q))
            rows.append(dict(model=model, index=index + 1, fold=k, **{c: 9.0 for c in q}))
        j_sel = float(np.mean([inner_q(model, fold, k, ci) for k in (1, 2, 3) for ci in range(5)]))
        if model in selecting:
            models[model] = dict(status="選択不能", model=model) if model in failed else dict(status="選択", model=model, index=index, j_sel=j_sel)
    references = {m: dict(model=m, j_sel=float(np.mean([inner_q(m, fold, k, ci) for k in (1, 2, 3) for ci in range(5)]))) for m in agg.REFERENCES}
    pd.DataFrame(rows).to_csv(os.path.join(directory, "scores.csv"), index=False)
    return dump(os.path.join(directory, "selection.json"), dict(models=models, references=references))


def write_synthetic_world(root) -> tuple:
    """合成の台帳（8 fold）・凍結と採点のフォルダを作る。返り値：(展開のフォルダ, 台帳の sha256, 採点のフォルダ)。"""
    summary, scores = synthetic_summary_and_scores()
    folder, score_folder = str(root / "expansion"), str(root / "scoring")
    os.makedirs(folder), os.makedirs(score_folder)
    ledger = synthetic_ledger()
    index = dict(ledger_sha256=None, folds={})
    for key, entry in ledger["folds"].items():
        entry.update(inner=exp.new_stage(), refit=exp.new_stage(), score_folder=None)
        if entry["state"] != exp.COMPLETE:
            continue
        for stage, (name, txt) in dict(inner=("selection.json", "selection_sha256.txt"), refit=("freeze_manifest.json", "freeze_sha256.txt")).items():
            directory = str(root / f"{stage}_{key}")
            os.makedirs(os.path.join(directory, "frozen"))
            fold = (entry["split_set"], entry["outer_fold"])
            path = write_inner(directory, key, fold, tuple(entry["selection_failures"])) if stage == "inner" else dump(os.path.join(directory, name), dict(key=key))
            sha = data.file_sha256(path)
            entry[stage].update(folder=directory, result_sha256=sha)
        pd.DataFrame([dict(target="t", log10_concentration=c, floor_active=c == -9, W1=True, W2=False, W3=False) for c in CONCENTRATIONS]).to_csv(
            os.path.join(entry["refit"]["folder"], "frozen", "normalization_scales.csv"), index=False)
        sd = str(root / f"score_{key}")
        os.makedirs(sd)
        summary[summary.fold == key].drop(columns=["fold", "split_set", "outer_fold", "opened"]).to_csv(os.path.join(sd, "summary.csv"), index=False)
        scores[scores.fold == key].drop(columns=["fold", "split_set", "outer_fold"]).to_csv(os.path.join(sd, "scores.csv"), index=False)
        dump(os.path.join(sd, "meta.json"), dict(manifest_sha256=entry["refit"]["result_sha256"]))
        if entry["reused"]:
            entry["score_folder"] = sd
        else:
            index["folds"][key] = dict(score_folder=sd, returncode=0)
    ledger_path = os.path.join(folder, exp.LEDGER)
    ri.write_json(ledger_path, ledger)
    sha = data.file_sha256(ledger_path)
    open(os.path.join(folder, exp.LEDGER_SHA), "w").write(sha + "\n")
    index["ledger_sha256"] = sha
    ri.write_json(os.path.join(score_folder, "score_index.json"), index)
    return folder, sha, score_folder


def test_aggregate_main_reads_checked_inputs_and_writes_separate_primary_and_sensitivity_tables(tmp_path):
    folder, sha, score_folder = write_synthetic_world(tmp_path)
    with ot.results_in(tmp_path / "results"):
        assert agg.main(folder, sha, score_folder) == 0
    out = latest(str(tmp_path / "results" / "*" / "record_cv_expansion_aggregate" / "*"))
    primary = pd.read_csv(os.path.join(out, "primary_set_means.csv"))
    sensitivity = pd.read_csv(os.path.join(out, "sensitivity_set_means.csv"))
    assert set(primary.metric) == {"j_out"} and set(sensitivity.metric) == set(agg.SENSITIVITY)                       # 主と感度を別のファイルに
    assert (primary[primary.split_set == 2].status == "欠").all()
    report = read(os.path.join(out, "REPORT.md"))
    assert agg.EXPLORATORY_NOTE in report and "標準誤差・信頼区間・p 値は作らない" in report and "個体 ID・測定日が無い" in report and "(1,1)" in report
    for text in ("全記録を過去の解析で見ている", "設計の選択は、全記録を見た後", "行列 seed は 1 個", "U_D 2 点 × B_D 5 点", "開封済みなのは (1,1) だけ", "絶対値は比べない"):
        assert text in report
    for text in (agg.SETS_NOTE, agg.SHARE_NOTE, "部分完了の結果を 20 fold 全体の代わりに扱わない", "構造一般の優劣、機構の同定、生物学的な必然性は結論しない"):
        assert text in report
    assert os.path.exists(os.path.join(out, "primary_set_summary_sets2to5.csv")) and os.path.exists(os.path.join(out, "sensitivity_set_summary_sets2to5.csv"))
    shares = pd.read_csv(os.path.join(out, "inner_minus9_share.csv"))
    row = shares[(shares.fold == "1-3") & (shares.model == "C")].iloc[0]
    q = np.array([[inner_q("C", (1, 3), k, ci) for ci in range(5)] for k in (1, 2, 3)])
    assert row.share_minus9 == pytest.approx(q[:, 0].sum() / q.sum()) and row.j_sel == pytest.approx(q.mean())        # 手計算：Σ_k Q_{−9,k} / Σ_k Σ_c Q_{c,k}
    assert row.share_minus9_by_inner_fold == ";".join(f"{v:.4f}" for v in q[:, 0] / q.sum(axis=1)) and (shares.note == agg.SHARE_NOTE).all()
    assert shares[(shares.fold == "1-2") & (shares.model == "D2")].iloc[0].status == "選択失敗"                          # 選択失敗は値を作らない
    assert set(shares[shares.model == "ref_zero"].status) == {"選択"} and set(shares.fold) == {f"{s}-{f}" for s, f in SET_FOLDS if (s, f) not in UNFINISHED_FOLDS}
    assert ri.read_json(os.path.join(out, "inputs.json"))["code"] == {"record_cv_expansion_aggregate.py": data.file_sha256("record_cv_expansion_aggregate.py")}
    summary = pd.read_csv(os.path.join(out, "summary_by_fold.csv"))
    assert set(summary[summary.fold == "1-1"].opened) == {"開封済み（既存の採点を見た後）"} and set(summary[summary.fold == "1-3"].opened) == {"追加 fold：台帳の固定の後に採点"}
    # 入力の検査：台帳の sha256 が違う・採点が別の凍結を採点している・採点の索引の失敗は止める
    with ot.results_in(tmp_path / "results2"), pytest.raises(ValueError, match="台帳の sha256"):
        agg.main(folder, "0" * 64, score_folder)
    meta_path = os.path.join(str(tmp_path / "score_1-3"), "meta.json")
    dump(meta_path, dict(manifest_sha256="0" * 64))
    with ot.results_in(tmp_path / "results3"), pytest.raises(ValueError, match="違う凍結を採点している"):
        agg.main(folder, sha, score_folder)
    assert not os.path.exists(tmp_path / "results2") and not os.path.exists(tmp_path / "results3")


def test_aggregate_refuses_a_ledger_that_is_not_final(tmp_path):
    folder, sha, score_folder = write_synthetic_world(tmp_path)
    ledger = ri.read_json(os.path.join(folder, exp.LEDGER))
    ledger["folds"]["2-3"]["state"] = exp.RUNNING
    ri.write_json(os.path.join(folder, exp.LEDGER), ledger)
    new_sha = data.file_sha256(os.path.join(folder, exp.LEDGER))
    open(os.path.join(folder, exp.LEDGER_SHA), "w").write(new_sha + "\n")
    with ot.results_in(tmp_path / "results"), pytest.raises(ValueError, match="台帳が最終でない"):
        agg.main(folder, new_sha, score_folder)
