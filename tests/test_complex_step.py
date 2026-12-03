"""complex_step_check.py（複素ステップ微分による独立照合）のテスト。合成入力だけ。結果フォルダは tmp_path に作る。"""
import json

import numpy as np
import pandas as pd
import pytest

import complex_step_check as cs
import voltage_numeric_checks as vnc
from awa_vca import passive_voltage as pv
from awa_vca import record_cv_objective as ro
from tests.test_voltage_models import small_config


def test_complex_step_is_exact_for_sin():
    """Im sin(x + ih)/h = cos x（丸めの範囲で）。引き算の桁落ちが無いので h = 1e-20 でもよい。"""
    x = 0.7
    for h in (1e-20, 1e-30, 1e-40):
        assert np.imag(np.sin(x + 1j * h)) / h == pytest.approx(np.cos(x), rel=1e-15)


def test_copy_keeps_imaginary_part_where_body_drops_it():
    tau = np.exp(np.log(0.2) + 1e-20j)
    assert np.imag(cs.decay_copy(tau)) != 0.0
    with pytest.warns(np.ComplexWarning):
        assert isinstance(pv.decay(tau), float)                                    # 本体は虚部を捨てる（このため写しが要る）
    z = np.array([-3.0, 0.2, 5.0])
    from scipy.special import expit, logit
    np.testing.assert_allclose(cs.expit_copy(z), expit(z), rtol=1e-15)
    np.testing.assert_allclose(cs.logit_copy(np.array([0.1, 0.25, 0.5])), logit(np.array([0.1, 0.25, 0.5])), rtol=1e-15, atol=1e-16)


@pytest.fixture(scope="module")
def setup():
    base = small_config()
    return base, vnc.build_synthetic(base)


@pytest.mark.parametrize("name", ["D1", "D2"])
def test_copy_matches_body_for_real_and_zero_imaginary_input(setup, name):
    base, syn = setup
    labels, points = vnc.jacobian_points(base, syn, name)
    rows = cs.match_rows(name, labels[0], points[0], syn["x"], vnc.model_inputs(syn, name)[3]["scales"], base["n1"]["betas"], 1e-14)
    assert len(rows) == 2 * (1 + len(base["n1"]["betas"]))
    assert all(r["passed"] for r in rows), rows


@pytest.mark.parametrize("name", ["D1", "D2"])
def test_complex_step_matches_analytic_jacobian(setup, name):
    """小さい大きさの全列で、複素ステップの列と解析ヤコビ行列の列が相対 1e-10 で一致する（写しと参照の計算の確認）。"""
    base, syn = setup
    _, jacobian, _, dataset = vnc.model_inputs(syn, name)
    x, n, scales = syn["x"], syn["x"].shape[2], dataset["scales"]
    p = vnc.jacobian_points(base, syn, name)[1][0]
    analytic = ro.residual_jacobian(np.array([jacobian(p, x_c)[1] for x_c in x]), scales, n, 1e-2)
    for j in range(len(p)):
        reference = cs.complex_step_column(name, p, j, 1e-20, x, scales, [1e-2])
        assert reference["delta"] == pytest.approx(1e-20 * max(1.0, abs(p[j])), rel=1e-15)
        column = reference["columns"][1e-2]
        assert np.linalg.norm(column - analytic[:, j]) <= 1e-10 * np.linalg.norm(column)


def small_cs_config(tmp_path):
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(small_config()))
    targets = [dict(model="D2", point="kappa@0.999", coordinate="log s", role="試験"),
               dict(model="D1", point="乱数0", coordinate="w0", role="試験")]
    config = tmp_path / "cs.json"
    config.write_text(json.dumps(dict(base_config=str(base_path), steps=[1e-20, 1e-30, 1e-40], h_main=1e-20, copy_tol=1e-14, targets=targets)))
    return config


def test_main_saves_files_and_classifies(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path / "results"))
    assert cs.main(str(small_cs_config(tmp_path))) == 0
    folder = next(p for p in (tmp_path / "results").glob("*/complex_step_check/*") if p.is_dir())
    assert sorted(p.name for p in folder.iterdir()) == ["REPORT.md", "checks.csv", "code_sha256.csv", "columns.csv", "copy_diff.txt", "copy_match.csv", "environment.json"]
    columns = pd.read_csv(folder / "columns.csv")
    assert len(columns) == 2 * 2                                                       # 2 列 × 2 β
    assert (columns["category"] == "整合").all()
    for h in (1e-20, 1e-30, 1e-40):
        np.testing.assert_allclose(columns[f"h@{h:g}"], h, rtol=1e-15)                   # CSV の読み戻しで末尾の桁が変わりうる
        np.testing.assert_allclose(columns[f"delta@{h:g}"], h * np.maximum(1.0, np.abs(columns["p"])), rtol=1e-15)
    assert "expit_copy" in (folder / "copy_diff.txt").read_text()


def test_copy_mismatch_stops_after_saving(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path / "results"))
    original = cs.d2_forward_copy
    monkeypatch.setattr(cs, "d2_forward_copy", lambda p, x: tuple(state * (1.0 + 1e-10) for state in original(p, x)))
    with pytest.raises(cs.CopyMismatchError):
        cs.main(str(small_cs_config(tmp_path)))
    folder = next(p for p in (tmp_path / "results").glob("*/complex_step_check/*") if p.is_dir())
    match = pd.read_csv(folder / "copy_match.csv")
    assert not match[match["model"] == "D2"]["passed"].any() and match[match["model"] == "D1"]["passed"].all()
    assert not (folder / "columns.csv").exists()
