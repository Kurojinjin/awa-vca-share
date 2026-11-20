"""v_final_eval_freeze.py のテスト。合成の一時ファイルだけを使う（実データ・10⁻⁷ を開かない）。"""
import json
import os

import pandas as pd
import pytest

import v_final_eval as fe
import v_final_eval_freeze as fz


def test_check_pytest_log(tmp_path):
    ok = tmp_path / "ok.log"
    ok.write_text("....\n300 passed in 500.00s\n")
    assert fz.check_pytest_log(str(ok)) == "300 passed in 500.00s"
    for text in ("1 failed, 299 passed in 5s", "299 passed, 1 error in 5s", "no tests ran"):
        bad = tmp_path / "bad.log"
        bad.write_text(text + "\n")
        with pytest.raises(ValueError):
            fz.check_pytest_log(str(bad))


def test_recorded_input_hashes_reads_ledger_only(tmp_path):
    """台帳の記録を返すだけで、ファイルそのものは無くてもよい（開かない）。台帳に無ければ止まる。"""
    recordings = tmp_path / "recordings.csv"
    pd.DataFrame([dict(role="train", v_file="data/source/a9.csv", ca_file="data/source/b9.csv"),
                  dict(role="test", v_file="data/source/a7.csv", ca_file="data/source/b7.csv"),
                  dict(role="test", v_file="data/source/a7.csv", ca_file="data/source/b7.csv")]).to_csv(recordings, index=False)
    ledger = tmp_path / "ledger.csv"
    pd.DataFrame([dict(path=p, bytes=10, sha256=p[-6:] * 4) for p in ["data/source/a7.csv", "data/source/b7.csv", "data/source/a9.csv"]]).to_csv(ledger, index=False)
    table = fz.recorded_input_hashes(str(ledger), str(recordings))
    assert list(table.path) == ["data/source/a7.csv", "data/source/b7.csv"]
    assert table.sha256.tolist() == ["a7.csv" * 4, "b7.csv" * 4]
    pd.DataFrame([dict(path="data/source/a7.csv", bytes=10, sha256="x")]).to_csv(ledger, index=False)
    with pytest.raises(ValueError, match="記録が無い"):
        fz.recorded_input_hashes(str(ledger), str(recordings))


def test_copy_and_verify_and_manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("src")
    open("src/a.txt", "w").write("a")
    out = tmp_path / "freeze"
    out.mkdir()
    rows = fz.copy_and_verify(["src/a.txt"], str(out))
    assert rows[0]["kind"] == "frozen" and open(out / "copies" / "src" / "a.txt").read() == "a"
    manifest = out / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    assert fz.verify_manifest(str(manifest)) == 1
    open("src/a.txt", "w").write("b")
    with pytest.raises(ValueError, match="照合に失敗"):
        fz.verify_manifest(str(manifest))
    with pytest.raises(ValueError, match="無い"):
        fz.copy_and_verify(["src/missing.txt"], str(out))


def test_candidate_entries_keep_factor_and_actual_beta():
    c = dict(series="current", structure="T128", rep=3, method="tpe", trial=911, j=0.56, beta=31.622776601683793, params=dict(alpha_s=0.04))
    e = fz.candidate_entries([c])[0]
    assert e["beta_star"] == 31.622776601683793 and e["sensitivity_factor"] == "4/3"
    assert e["beta_sensitivity"] == fe.arm_betas(c["beta"])[1] == 31.622776601683793 * (4.0 / 3.0)
    assert json.loads(json.dumps(e))["beta_sensitivity"] == e["beta_sensitivity"]      # JSON で値が変わらない


def test_check_against_check_folder_detects_difference(tmp_path):
    c = dict(series="current", structure="T128", rep=3, method="tpe", trial=911, j=0.5639600539900533, beta=100.0, params=dict(alpha_s=0.04))
    entries = fz.candidate_entries([c])
    fe.candidate_table([c]).to_csv(tmp_path / "candidates.csv", index=False)
    fz.check_against_check_folder(entries, str(tmp_path))
    fe.candidate_table([dict(c, trial=912)]).to_csv(tmp_path / "candidates.csv", index=False)
    with pytest.raises(ValueError, match="違う"):
        fz.check_against_check_folder(entries, str(tmp_path))
