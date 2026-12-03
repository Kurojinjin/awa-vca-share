"""jacobian_richardson_check.py（N1 参照計算法の改訂案に関する追加診断）のテスト。合成入力だけ。結果フォルダは tmp_path に作る。"""
import json

import numpy as np
import pandas as pd
import pytest

import jacobian_richardson_check as jr
from tests.test_voltage_models import small_config


def central(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


def test_richardson_removes_second_order_error():
    """sin の微分：中心差分の誤差は h² に比例、R(h) の誤差は h⁴ に比例（h を半分で約 1/16）。"""
    x = 0.7
    errors_d, errors_r = [], []
    for h in (0.1, 0.05):
        d_full, d_half = central(np.sin, x, h), central(np.sin, x, h / 2)
        errors_d.append(abs(d_full - np.cos(x)))
        errors_r.append(abs(jr.richardson(np.array([[d_full]]), np.array([[d_half]]))[0, 0] - np.cos(x)))
    assert errors_d[0] / errors_d[1] == pytest.approx(4.0, rel=0.01)
    assert errors_r[0] / errors_r[1] == pytest.approx(16.0, rel=0.05)
    assert errors_r[0] < 1e-3 * errors_d[0]


def test_judged_error_uses_fixed_small_class_and_tolerance():
    reference = np.array([[1.0, 1e-9], [0.0, 0.0]])                  # 列 0 の ‖·‖ = 1、列 1 = 1e-9（小さい列）
    norm = np.linalg.norm(reference, axis=0)
    small = norm < 1e-8
    other = reference + np.array([[5e-7, 5e-10], [0.0, 0.0]])
    result = jr.judged_error(other, reference, norm, small, 1e-6, 1e-9)
    assert result["passed"].tolist() == [True, True]
    worse = reference + np.array([[2e-6, 2e-9], [0.0, 0.0]])
    assert jr.judged_error(worse, reference, norm, small, 1e-6, 1e-9)["passed"].tolist() == [False, False]


def test_classify_categories():
    analytic = np.array([True, False, True, False])
    reference = np.array([True, True, False, False])
    assert jr.classify(analytic, reference).tolist() == [jr.CONSISTENT, jr.ANALYTIC_MISMATCH, jr.REFERENCE_UNSETTLED, jr.REFERENCE_UNSETTLED]


@pytest.fixture(scope="module")
def small_run():
    base = small_config()
    return base, jr.run_diagnostic(base, 1e-4)


def test_diagnostic_columns_and_perturbation_checks(small_run):
    base, (rows, table, seconds, syn) = small_run
    n = base["upstream"]["n"]
    assert len(rows) == 2 * len(base["n1"]["betas"])
    assert set(table["model"]) == {"D1", "D2"}
    for h in (1e-4, 5e-5, 2.5e-5):
        assert table[f"in_box@{h:g}"].all() and table[f"in_domain@{h:g}"].all()
        np.testing.assert_allclose(table[f"h_actual@{h:g}"], table[f"h_nominal@{h:g}"], rtol=1e-8)
        np.testing.assert_allclose(table[f"h_nominal@{h:g}"], h * np.maximum(1.0, np.abs(table["p"])))
    assert set(table["coordinate"]) >= {"w0", "log tau_v", "m_rest", "kappa", "g_r", "log tau_r"}
    d1 = table[(table["model"] == "D1") & (table["beta"] == base["n1"]["betas"][0])]
    assert len(d1) == (base["n1"]["n_random_points"] + 5 * len(base["n1"]["edge_positions"])) * (n + 5)


def test_diagnostic_small_class_follows_main_reference_norm(small_run):
    base, (_, table, _, _) = small_run
    np.testing.assert_array_equal(table["small"], table["norm_main"] < base["n1"]["small_norm"])
    expected = np.where(~table["reference_passed"], jr.REFERENCE_UNSETTLED, np.where(table["analytic_passed"], jr.CONSISTENT, jr.ANALYTIC_MISMATCH))
    np.testing.assert_array_equal(table["category"], expected)


def test_diagnostic_small_size_is_consistent(small_run):
    """小さい大きさ（n = 8）では全列が整合（解析ヤコビ行列は既存のテストで式と照合済み）。"""
    _, (rows, table, _, _) = small_run
    assert (table["category"] == jr.CONSISTENT).all(), table[table["category"] != jr.CONSISTENT][["model", "point", "coordinate", "category"]]


def test_main_saves_files(tmp_path, monkeypatch):
    from awa_vca import check_folder
    monkeypatch.setattr(check_folder, "RESULTS", str(tmp_path))
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(small_config()))
    config = tmp_path / "richardson.json"
    config.write_text(json.dumps(dict(base_config=str(base_path), h_main=1e-4)))
    assert jr.main(str(config)) == 0
    folder = next(p for p in tmp_path.glob("*/jacobian_richardson_check/*") if p.is_dir())
    assert sorted(p.name for p in folder.iterdir()) == ["REPORT.md", "checks.csv", "code_sha256.csv", "columns.csv", "environment.json"]
    assert len(pd.read_csv(folder / "code_sha256.csv")) == len(jr.CODE_FILES) + 2
