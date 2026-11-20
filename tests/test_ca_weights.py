"""Ca の濃度の重みの比較の部品の単体検証（docs/ca_weight_plan.md 6・10・11 節）。"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from awa_vca import data, direct_ca
from ca_pathway_compare import BETA_GRID, fit_linear_logged, stacked_residual
from ca_weight_compare import (concentration_weights, fit_weighted, objective, select_beta_weighted, solve_weighted_ridge, train_counts,
                               unit_weights, weight_rows, weights_table, weighted_residual, within_term)

N = 600
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]
COUNTS = {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}


def toy_observations(seed: int = 0) -> tuple:
    """濃度ごとの個体数が違う人工データ。voltage_hat {c: (N,)}、calcium (個体, N)、log10_c (個体,)。"""
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    voltage_hat = {c: (c + 10) * 0.3 * ((t >= 200) & (t < 400)) * np.exp(-(t - 200).clip(0) / 80) for c in (-8.0, -6.0, -5.0)}
    log10_c = np.array([-8.0] * 5 + [-6.0] * 2 + [-5.0] * 3)
    calcium = np.array([2.0 * voltage_hat[c] + rng.standard_normal(N) for c in log10_c])
    return voltage_hat, calcium, log10_c


# ---------------------------------------------------------------- 重み
def test_weights_sum_to_total_and_each_concentration_gets_equal_share():
    log10_c = np.repeat(CONCENTRATIONS, [COUNTS[c] for c in CONCENTRATIONS])
    table = weights_table(log10_c)
    for (held, kind, inner), g in table.groupby(["held_out", "kind", table.inner_held.fillna(0.0)]):
        total = g.n_total.iloc[0]
        assert np.isclose((g.q * g.n).sum(), total, rtol=1e-12, atol=0)          # Σ_i q_i = N
        assert np.allclose(g.weight_sum, total / len(g), rtol=1e-12, atol=0)      # 各濃度の合計 = N / m
        assert np.allclose(g.share_new, 1 / len(g), rtol=1e-12, atol=0)
        assert np.isclose(g.share_current.sum(), 1.0, rtol=1e-12)
    assert (table[table.kind == "outer"].m == 3).all() and (table[table.kind == "inner"].m == 2).all()
    assert len(table) == 4 * 3 + 4 * 3 * 2


def test_q_is_a_float_formula_not_rounded():
    q = concentration_weights({-9.0: 8, -8.0: 16, -5.0: 16})            # held = 10⁻⁶
    assert q[-9.0] == 40 / (3 * 8) and q[-8.0] == 40 / (3 * 16)
    assert q[-9.0] != 1.667


def test_inner_weights_are_recomputed_for_the_remaining_two_concentrations():
    rng = np.random.default_rng(1)
    p = 4
    z_states = {c: rng.standard_normal((30, p)) for c in (-9.0, -8.0, -6.0)}
    log10_c = np.array([-9.0] * 8 + [-8.0] * 16 + [-6.0] * 8)
    obs = rng.standard_normal((len(log10_c), 30))
    seen = []

    def spy(counts):
        seen.append(dict(counts))
        return concentration_weights(counts)

    select_beta_weighted(z_states, obs, log10_c, [1.0], spy)
    assert seen == [{-8.0: 16, -6.0: 8}, {-9.0: 8, -6.0: 8}, {-9.0: 8, -8.0: 16}]      # 各内側 fold で、残る 2 濃度だけ
    assert concentration_weights(seen[0]) == {-8.0: 24 / (2 * 16), -6.0: 24 / (2 * 8)}   # q' = N_inner / (2 n_c)
    rows = weight_rows(-5.0, "inner", seen[0], inner_held=-9.0)
    assert [r["q"] for r in rows] == [0.75, 1.5] and all(r["m"] == 2 and r["n_total"] == 24 for r in rows)


def test_counts_match_recordings_csv():
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    expected = recordings.groupby("log10_concentration").size().to_dict()
    _, _, log10_c = data.load_traces(recordings)
    assert train_counts(log10_c) == expected == COUNTS


# ---------------------------------------------------------------- 残差と目的
def test_unit_weighted_residual_is_identical_to_the_previous_residual():
    voltage_hat, calcium, log10_c = toy_observations()
    predict = lambda v: 1.7 * v
    previous = stacked_residual(predict, voltage_hat, calcium, log10_c)
    weighted = weighted_residual(predict, voltage_hat, calcium, log10_c, unit_weights(train_counts(log10_c)))
    assert np.array_equal(previous, weighted)


def test_loss_is_between_plus_within():
    voltage_hat, calcium, log10_c = toy_observations(2)
    q = concentration_weights(train_counts(log10_c))
    prediction = {c: 1.5 * v for c, v in voltage_hat.items()}
    result = objective(prediction, calcium, log10_c, q)
    between = sum(q[c] * (log10_c == c).sum() * np.sum((calcium[log10_c == c].mean(0) - prediction[c]) ** 2) for c in prediction) / calcium.size
    assert np.isclose(result["loss"], between + result["within"], rtol=1e-12)
    assert np.isclose(result["between"], between, rtol=1e-9)
    assert result["within"] == within_term(calcium, log10_c, q)
    unit = objective(prediction, calcium, log10_c, unit_weights(q))
    assert np.isclose(unit["loss"], np.mean(stacked_residual(lambda v: v, prediction, calcium, log10_c) ** 2), rtol=1e-12)


def test_prediction_within_a_concentration_does_not_depend_on_the_individual():
    voltage_hat, calcium, log10_c = toy_observations(3)
    q = concentration_weights(train_counts(log10_c))
    residual = weighted_residual(lambda v: 2.0 * v, voltage_hat, calcium, log10_c, q)
    start = 0
    for c in sorted(voltage_hat):
        n = int((log10_c == c).sum())
        rows = residual[start:start + n * N].reshape(n, N)
        assert np.allclose(rows / np.sqrt(q[c]) + calcium[log10_c == c], 2.0 * voltage_hat[c][None], rtol=1e-12, atol=1e-12)
        start += n * N
    assert start == residual.size


# ---------------------------------------------------------------- 解析解（予測が係数について線形）
def test_weighted_least_squares_matches_closed_form_for_linear_prediction():
    rng = np.random.default_rng(4)
    basis = {c: rng.standard_normal((50, 2)) for c in (-8.0, -6.0, -5.0)}
    log10_c = np.array([-8.0] * 5 + [-6.0] * 2 + [-5.0] * 3)
    obs = rng.standard_normal((len(log10_c), 50))
    q = concentration_weights(train_counts(log10_c))

    def residual(theta):
        return weighted_residual(lambda b: b @ theta, basis, obs, log10_c, q)

    solution = least_squares(residual, np.zeros(2), method="trf", jac="3-point", xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    a = sum(q[c] * (log10_c == c).sum() * basis[c].T @ basis[c] for c in basis)
    b = sum(q[c] * basis[c].T @ obs[log10_c == c].sum(0) for c in basis)
    assert np.allclose(solution, np.linalg.solve(a, b), rtol=1e-7, atol=0)    # 残差は係数について線形（数値微分の誤差の範囲で一致）
    mean_fit = np.linalg.solve(sum(basis[c].T @ basis[c] for c in basis), sum(basis[c].T @ obs[log10_c == c].mean(0) for c in basis))
    assert np.allclose(np.linalg.solve(a, b), mean_fit, rtol=1e-9)          # 濃度の平均波形に等しい重みで当てはめるのと同じ解


def test_q_equal_one_fit_reproduces_the_previous_fit():
    voltage_hat, calcium, log10_c = toy_observations(5)
    previous_coef, previous = fit_linear_logged(voltage_hat, calcium, log10_c)
    coef, table = fit_weighted("linear", voltage_hat, calcium, log10_c, unit_weights(train_counts(log10_c)), bounds={})
    assert np.array_equal(table.loss, previous.loss) and coef == previous_coef


# ---------------------------------------------------------------- direct
def toy_direct(seed: int = 6) -> tuple:
    rng = np.random.default_rng(seed)
    p = 6
    z_states = {c: rng.standard_normal((40, p)) for c in (-8.0, -6.0, -5.0)}
    log10_c = np.array([-8.0] * 5 + [-6.0] * 2 + [-5.0] * 3)
    return z_states, rng.standard_normal((len(log10_c), 40)), log10_c


def test_weighted_ridge_matches_stacked_sqrt_q_system():
    z_states, obs, log10_c = toy_direct()
    q = concentration_weights(train_counts(log10_c))
    beta = 0.7
    w = solve_weighted_ridge(direct_ca.gram_terms(z_states, obs, log10_c), sorted(z_states), q, beta)
    design = np.vstack([np.sqrt(q[c]) * z_states[c] for c in log10_c])                  # 個体を縦に並べ、√q を掛ける
    target = np.concatenate([np.sqrt(q[c]) * y for c, y in zip(log10_c, obs)])
    stacked = np.linalg.solve(design.T @ design + beta * np.eye(design.shape[1]), design.T @ target)
    assert np.allclose(w, stacked, rtol=1e-9)


def test_weighted_ridge_with_unit_weights_equals_direct_ca_solve():
    z_states, obs, log10_c = toy_direct()
    terms = direct_ca.gram_terms(z_states, obs, log10_c)
    w = solve_weighted_ridge(terms, sorted(z_states), unit_weights(train_counts(log10_c)), 0.7)
    assert np.array_equal(w, direct_ca.solve(terms, sorted(z_states), 0.7))


def test_beta_selection_with_unit_weights_equals_direct_ca_select_beta():
    z_states, obs, log10_c = toy_direct(7)
    beta, table = select_beta_weighted(z_states, obs, log10_c, BETA_GRID, unit_weights)
    previous_beta, previous = direct_ca.select_beta(z_states, obs, log10_c, BETA_GRID)
    assert beta == previous_beta
    assert pd.testing.assert_frame_equal(table, previous) is None
