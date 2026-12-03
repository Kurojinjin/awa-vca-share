"""formal_numeric_checks.py（N1 の改訂後の手順と N2〜N10 の正式の実行）のテスト。合成入力だけ。結果フォルダは tmp_path に作る。"""
import json

import pandas as pd
import pytest

import formal_numeric_checks as fc
import jacobian_richardson_check as jr
from tests.test_voltage_models import small_config


def basic_table(categories: list) -> pd.DataFrame:
    return pd.DataFrame(dict(model="D2", beta=1.0, point=[f"点{i}" for i in range(len(categories))], coordinate="log s", category=categories))


def test_final_verdicts_rules():
    """不一致は補完で救済しない。未確定だけを補完の分類で置き換える。"""
    basic = basic_table([jr.CONSISTENT, jr.ANALYTIC_MISMATCH, jr.REFERENCE_UNSETTLED, jr.REFERENCE_UNSETTLED])
    complement = pd.DataFrame(dict(model="D2", beta=1.0, point=["点1", "点2", "点3"], coordinate="log s",
                                   category=[jr.CONSISTENT, jr.CONSISTENT, jr.REFERENCE_UNSETTLED]))
    assert fc.final_verdicts(basic, complement).tolist() == [fc.BASIC_CONSISTENT, jr.ANALYTIC_MISMATCH, fc.COMPLEMENT_CONSISTENT, "補完でも数値参照未確定"]
    assert fc.final_verdicts(basic_table([jr.CONSISTENT]), None).tolist() == [fc.BASIC_CONSISTENT]


def test_complement_targets_merge_betas():
    basic = pd.concat([basic_table([jr.CONSISTENT, jr.REFERENCE_UNSETTLED]).assign(beta=b) for b in (1e-8, 1.0)], ignore_index=True)
    assert [(t["model"], t["point"], t["coordinate"]) for t in fc.complement_targets(basic)] == [("D2", "点1", "log s")]


def configs(tmp_path):
    base_path, cs_path = tmp_path / "base.json", tmp_path / "cs.json"
    base_path.write_text(json.dumps(small_config()))
    cs_path.write_text(json.dumps(dict(steps=[1e-20, 1e-30, 1e-40], h_main=1e-20, copy_tol=1e-14, targets=[])))
    config = tmp_path / "formal.json"
    config.write_text(json.dumps(dict(base_config=str(base_path), complex_config=str(cs_path), richardson_h_main=1e-4)))
    return config


def run_folder_of(tmp_path):
    return next(p for p in (tmp_path / "results").glob("*/formal_numeric_checks/*") if p.is_dir())


def test_main_runs_n1_to_n10(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path / "results"))
    assert fc.main(str(configs(tmp_path))) == 0
    folder = run_folder_of(tmp_path)
    checks = pd.read_csv(folder / "checks.csv")
    assert set(checks["id"]) >= {"N1", "N2", "N3", "N4a", "N5", "N6", "N7a", "N7b", "N8", "N9", "N10"}
    assert "N1-刻み" not in set(checks["id"])                                          # 旧 N1 の刻みの記録は使わない
    assert (checks["合否"] != "不合格").all()
    columns = pd.read_csv(folder / "n1_columns.csv")
    assert (columns["final"] == fc.BASIC_CONSISTENT).all()
    assert len(pd.read_csv(folder / "code_sha256.csv")) == len(fc.CODE_FILES) + 3


def mark_first(category: str):
    """jr.model_table の結果の D2 の最初の log s の列（両 β）の分類を category にする。"""
    original = jr.model_table

    def marked(base, syn, name, h_main):
        table = original(base, syn, name, h_main)
        if name == "D2":
            point = table[table["coordinate"] == "log s"]["point"].iloc[0]
            table.loc[(table["coordinate"] == "log s") & (table["point"] == point), "category"] = category
        return table
    return marked


def test_unsettled_column_is_complemented(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(jr, "model_table", mark_first(jr.REFERENCE_UNSETTLED))
    assert fc.main(str(configs(tmp_path))) == 0
    folder = run_folder_of(tmp_path)
    columns = pd.read_csv(folder / "n1_columns.csv")
    assert (columns["final"] == fc.COMPLEMENT_CONSISTENT).sum() == 2                     # 1 列 × 2 β
    assert pd.read_csv(folder / "n1_complement_copy_match.csv")["passed"].all()
    assert (pd.read_csv(folder / "n1_complement_columns.csv")["category"] == jr.CONSISTENT).all()


def test_mismatch_is_not_rescued_and_stops(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(jr, "model_table", mark_first(jr.ANALYTIC_MISMATCH))
    assert fc.main(str(configs(tmp_path))) == 1
    folder = run_folder_of(tmp_path)
    checks = pd.read_csv(folder / "checks.csv")
    assert set(checks["id"]) == {"N1"}                                                  # N2〜N10 は実行しない
    assert not (folder / "n1_complement_columns.csv").exists()
    assert (pd.read_csv(folder / "n1_columns.csv")["final"] == jr.ANALYTIC_MISMATCH).sum() == 2
