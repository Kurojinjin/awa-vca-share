"""状態診断・β の格子の規則・数値解法の比較の検証（docs/structure_search_128_revision_plan.md 3〜5 節）。合成データで確かめる。"""
import math

import numpy as np
import pandas as pd
import pytest

import solver_accuracy_check as sc
import state_diagnostics as sd
from awa_vca import data, reservoir, single_reservoir, train
from awa_vca.nested_selection import DENSITY, SPECTRAL_RADIUS


# ---------------------------------------------------------------- 状態は既存の関数と一致する
def test_two_stage_states_match_reservoir_run():
    m = reservoir.make_matrices(20261109, 128, 128, DENSITY, SPECTRAL_RADIUS, 0.3, 0.5)
    u = data.stimulus(-6.0)
    xs, xv = reservoir.run(m, u, 0.05, 0.4)
    out = sd.run_two(m, u, 0.05, 0.4)
    assert np.array_equal(out["xS"], xs) and np.array_equal(out["xV"], xv)
    assert np.allclose(out["aS"], out["directS"] + out["recurrentS"]) and np.allclose(out["aV"], out["interV"] + out["recurrentV"])


def test_single_states_match_single_reservoir_run():
    m = single_reservoir.make_matrices(20261110, 256, DENSITY, SPECTRAL_RADIUS, 2.0)
    u = data.stimulus(-9.0)
    assert np.array_equal(sd.run_single(m, u, 0.7)["x"], single_reservoir.run(m, u, 0.7))


def test_diagnose_reads_no_observations(monkeypatch):
    """状態診断は観測を読まない（load_traces を呼ぶと止まるようにしても動く）。記録の数だけを読む。"""
    monkeypatch.setattr(data, "load_traces", lambda *a, **k: (_ for _ in ()).throw(AssertionError("観測を読んだ")))
    counts = sd.train_counts()
    assert counts == {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}
    result = sd.diagnose(("T128", dict(alpha_s=0.1, alpha_v=1.0, input_scale=0.001, inter_scale=10.0), 20261109, "grid", counts))
    assert {r["structure"] for r in result["gram"]} == {"T128", "T128-both"}                     # αS ≠ αV なので tied は無い
    assert all(r["window"] != "pre" for r in result["summary"])                                    # 刺激前は集計に入れない


# ---------------------------------------------------------------- 集計の定義
def test_difference_ratio_and_linear_value():
    x = np.ones((10, 3))
    assert sd.difference_ratio(x, 2 * x) == pytest.approx(1 / 1.5)
    assert math.isnan(sd.difference_ratio(np.zeros((5, 2)), np.zeros((5, 2))))                     # 分母 0 は未定義
    assert sd.linear_ratio(-6.0, -5.0) == pytest.approx(1 / 4.5)                                    # u = 4, 5
    assert sd.linear_ratio(-9.0, -5.0) == pytest.approx(4 / 3)


def test_linear_regime_ratio_matches_theory():
    """s_in が小さい単一のリザバーでは、状態は u にほぼ比例し、r はほぼ線形の理論値になる。"""
    counts = {c: 1 for c in sd.CONCENTRATIONS}
    result = sd.diagnose(("S128", dict(alpha=0.1, input_scale=1e-4), 20261109, "grid", counts))
    stim = [r for r in result["difference"] if r["window"] == "stim"]
    assert all(abs(r["ratio_to_linear"] - 1) < 1e-3 for r in stim)


def test_gram_rows_trace_and_blocks():
    rng = np.random.default_rng(0)
    states = {c: {"xS": dict(x=rng.normal(size=(600, 128))), "xV": dict(x=0.01 * rng.normal(size=(600, 128)))} for c in sd.CONCENTRATIONS}
    counts = {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}
    rows = {r["set"]: r for r in sd.gram_rows(states, "T128-both", counts)}
    pair = rows["pair-9-8"]
    g = 8 * np.hstack([states[-9.0]["xS"]["x"], states[-9.0]["xV"]["x"]]).T @ np.hstack([states[-9.0]["xS"]["x"], states[-9.0]["xV"]["x"]])
    g += 16 * np.hstack([states[-8.0]["xS"]["x"], states[-8.0]["xV"]["x"]]).T @ np.hstack([states[-8.0]["xS"]["x"], states[-8.0]["xV"]["x"]])
    assert pair["q"] == pytest.approx(np.trace(g) / 256)
    assert pair["q_xS"] == pytest.approx(np.trace(g[:128, :128]) / 128) and pair["q_xV"] == pytest.approx(np.trace(g[128:, 128:]) / 128)
    assert len(rows) == 6 + 4 + 1 and rows["train4"]["set_kind"] == "train" and rows["refit_without-9"]["set_kind"] == "refit_"


# ---------------------------------------------------------------- β の格子の規則
def gram_table(rows):
    return pd.DataFrame([dict(structure=s, is_reference=ref, set_kind=kind, q=q) for s, ref, kind, q in rows])


def test_beta_grid_rule_known_values():
    table = gram_table([("T128", True, "pair", 10.0), ("T128", True, "refit_", 100.0),
                        ("T128", False, "pair", 1e-4), ("T128", False, "refit_", 1e4),
                        ("T128", False, "train", 1e-30), ("T128", False, "pair", 0.0)])               # train は規則に使わない、q = 0 は未定義
    grid = sd.beta_grid(table)
    k = grid["per_structure"]["T128"]
    assert k["lambda_lo"] == pytest.approx(1e-8) and k["lambda_hi"] == pytest.approx(100.0)
    assert grid["beta_lo"] == pytest.approx(1e-12) and grid["beta_hi"] == pytest.approx(1e6)
    assert (grid["j_lo"], grid["j_hi"], grid["n_points"]) == (-24, 12, 37)
    assert grid["undefined_q_rows"] == 1 and grid["exceeds_report_points"] is False
    assert any(abs(b - 1e-6) < 1e-18 for b in grid["grid"]) and any(abs(b - 1e3) < 1e-9 for b in grid["grid"])


def test_beta_grid_keeps_existing_range_and_rounds_outward():
    table = gram_table([("S128", True, "pair", 1.0), ("S128", False, "pair", 1.5)])
    grid = sd.beta_grid(table)
    assert grid["beta_lo"] == 1e-6 and grid["beta_hi"] == 1500.0                                    # 既存の範囲を必ず含む
    assert grid["j_lo"] == -12 and grid["j_hi"] == 7                                               # 1500 → 10^3.5 へ外向き


def test_beta_grid_reports_many_points_without_truncation():
    table = gram_table([("S128", True, "pair", 1.0), ("S128", False, "pair", 1e-20)])
    grid = sd.beta_grid(table)
    assert grid["exceeds_report_points"] and grid["n_points"] == len(grid["grid"]) > sd.REPORT_POINTS


def test_beta_grid_needs_reference():
    with pytest.raises(ValueError, match="基準点"):
        sd.beta_grid(gram_table([("S128", False, "pair", 1.0)]))


# ---------------------------------------------------------------- 解き方
def synthetic_problem(d=20, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    states = {c: scale * rng.normal(size=(600, d)) for c in sd.CONCENTRATIONS}
    log10_c = np.repeat(sd.CONCENTRATIONS, [2, 3, 2, 3])
    voltage = rng.normal(size=(len(log10_c), 600))
    return states, voltage, log10_c


def test_design_matrix_reproduces_gram_and_rhs():
    states, voltage, log10_c = synthetic_problem()
    terms = train.gram_terms(states, voltage, log10_c)
    members = [-9.0, -6.0]
    z, y = sc.design(states, voltage, log10_c, members)
    assert np.allclose(z.T @ z, sum(terms[c][2] * terms[c][0] for c in members))
    assert np.allclose(z.T @ y, sum(terms[c][1] for c in members))


def test_three_solvers_agree_on_well_conditioned_problem():
    states, voltage, log10_c = synthetic_problem()
    terms = train.gram_terms(states, voltage, log10_c)
    members, betas = [-9.0, -8.0, -5.0], [1e-3, 1.0, 1e3]
    w_solve, _ = sc.solve_all(terms, members, betas)
    w_eig, _, _ = sc.eig_all(terms, members, betas)
    w_svd, _, _ = sc.svd_all(*sc.design(states, voltage, log10_c, members), betas)
    for a, b, c in zip(w_solve, w_eig, w_svd):
        assert np.allclose(a, c, rtol=1e-10, atol=0) and np.allclose(b, c, rtol=1e-10, atol=0)


def test_decimal_reference_matches_on_small_problem():
    """XV と ZY の 2 つの定義で、decimal の G・b が float の G・b と合い、解が solve と合う。残差は高精度で小さい。"""
    states, voltage, log10_c = synthetic_problem(d=6)
    members = [-8.0, -6.0]
    terms = train.gram_terms(states, voltage, log10_c)
    xv = [(int((log10_c == c).sum()), states[c], voltage[log10_c == c].sum(0)) for c in members]
    z, y = sc.design(states, voltage, log10_c, members)
    g_float = sum(terms[c][2] * terms[c][0] for c in members)
    for blocks in (xv, [(1, z, y)]):
        g, b = sc.decimal_normal(blocks, 50)
        assert np.allclose(np.array(g, dtype=float), g_float, rtol=1e-12)
        exact = sc.decimal_solve(g, b, 0.5, 50)
        assert np.allclose(np.array(exact, dtype=float), train.solve_readout(terms, members, 0.5), rtol=1e-12)
        assert sc.decimal_residual(g, b, 0.5, exact, 50) < 1e-40


def test_decimal_precisions_converge_on_ill_conditioned_problem():
    """ランク 1 に近い問題・小さい β でも、50 桁と 100 桁の解は一致する（収束の確認の仕組み）。"""
    rng = np.random.default_rng(1)
    base = rng.normal(size=(600, 1))
    states = {c: base @ rng.normal(size=(1, 5)) + 1e-9 * rng.normal(size=(600, 5)) for c in sd.CONCENTRATIONS}
    log10_c = np.repeat(sd.CONCENTRATIONS, 2)
    voltage = rng.normal(size=(len(log10_c), 600))
    blocks = [(2, states[c], voltage[log10_c == c].sum(0)) for c in (-9.0, -8.0)]
    w50 = sc.decimal_solve(*sc.decimal_normal(blocks, 50), 1e-20, 50)
    w100 = sc.decimal_solve(*sc.decimal_normal(blocks, 100), 1e-20, 100)
    assert max(abs(a - b) / abs(b) for a, b in zip(w50, w100)) < 1e-15


def test_svd_keeps_all_singular_values_and_reuses_decomposition():
    assert sc.SVD_TRUNCATION == 0.0
    states, voltage, log10_c = synthetic_problem()
    z, y = sc.design(states, voltage, log10_c, [-9.0, -8.0])
    calls = []
    original = np.linalg.svd
    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)
    np.linalg.svd = counting
    try:
        weights, _, s = sc.svd_all(z, y, [1e-6, 1.0, 1e3])
    finally:
        np.linalg.svd = original
    assert len(calls) == 1 and len(weights) == 3 and len(s) == z.shape[1]


def test_solve_failure_is_recorded_not_raised():
    states, voltage, log10_c = synthetic_problem(d=20)
    states = {c: np.repeat(x[:, :1], 20, axis=1) for c, x in states.items()}                       # 列がすべて同じ（ランク 1）
    terms = train.gram_terms(states, voltage, log10_c)
    weights, _ = sc.solve_all(terms, [-9.0, -8.0], [0.0, 1.0])
    assert weights[0] is None and weights[1] is not None


def test_selection_tie_rule_and_tolerance():
    assert sc.chosen_index(np.array([2.0, 1.0, 1.0, 3.0])) == 2                                      # 同値は大きい β
    rows = []
    for method, j in (("svd", [1.0, 0.5, 0.5000001]), ("solve", [1.0, 0.5000001, 0.5]), ("eig", [1.0, 0.5, 0.6])):
        rows += [dict(structure="T128", case="通常", outer=-9.0, method=method, beta_index=i, mse=v) for i, v in enumerate(j)]
    table = sc.selection_table(pd.DataFrame(rows)).set_index("method")
    assert not table.loc["solve", "same"] and table.loc["solve", "within"]                           # 番号は違うが J の差は 2e−7
    assert table.loc["eig", "same"] and table.loc["eig", "failed_betas"] == 0


def test_selection_marks_failed_betas():
    rows = [dict(structure="T128", case="通常", outer=-9.0, method="svd", beta_index=i, mse=v) for i, v in enumerate([1.0, 0.5])]
    rows += [dict(structure="T128", case="通常", outer=-9.0, method="solve", beta_index=1, mse=0.5)]   # β 0 は解けなかった
    rows += [dict(structure="T128", case="通常", outer=-9.0, method="eig", beta_index=i, mse=v) for i, v in enumerate([1.0, 0.5])]
    table = sc.selection_table(pd.DataFrame(rows)).set_index("method")
    assert table.loc["solve", "failed_betas"] == 1 and not table.loc["solve", "within"]


def test_random_points_are_fixed_and_inside_wide_range():
    a, b = sd.random_points(), sd.random_points()
    assert a == b and len(a) == 4 * sd.RANDOM_COUNT
    for _, p, kind in a:
        assert kind == "random"
        for key, value in p.items():
            lo, hi = sd.WIDE["alpha" if key.startswith("alpha") else key]
            assert lo <= value <= hi
