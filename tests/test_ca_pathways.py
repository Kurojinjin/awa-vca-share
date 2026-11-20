"""Ca 経路比較の部品の単体検証（docs/ca_pathway_plan.md 第 2 版 5.4・5.5 節）。"""
import inspect

import numpy as np
import pandas as pd

from awa_vca import calcium, direct_ca, exp_drive, linear_drive, model
from awa_vca.data import FS
from ca_pathway_compare import (BETA_GRID, CANDIDATES, SIGN_MIN_COUNT, differences, fit_exp_logged, fit_fold, fit_linear_logged,
                                predict_exp, predict_gated, predict_linear, readout_fold, record_fold, sign_tag, sign_tags)

TAU_K = 0.4
N = 600
T = np.arange(N)


def pulse(height: float, first: int = 200, last: int = 300) -> np.ndarray:
    """基礎状態（0）から始まる V̂ の山 (N,)。"""
    v = np.zeros(N)
    v[first:last] = height * np.exp(-(T[first:last] - first) / 40.0)
    return v


def toy_voltage_hat(peak_scale: float = 1.0) -> tuple:
    """2 濃度の V̂ {c: (N,)} と個体のラベル（3 個体ずつ）。山の高さが濃度で違う。"""
    voltage_hat = {-8.0: pulse(1.0 * peak_scale), -6.0: pulse(2.5 * peak_scale)}
    return voltage_hat, np.array([-8.0] * 3 + [-6.0] * 3)


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ---------------------------------------------------------------- direct
def test_filter_states_zero_initial_state():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, 3))
    x[:100] = 0.0
    z = direct_ca.filter_states(x, TAU_K)
    assert z.shape == x.shape
    assert np.all(z[:100] == 0.0)                                   # x = 0 の区間は出力 0
    a_k = np.exp(-1 / FS / TAU_K)
    assert np.allclose(z[100], (1 - a_k) * x[100], rtol=1e-12)     # 最初に入力が来たフレーム
    x0 = np.full((5, 2), 2.0)
    assert np.allclose(direct_ca.filter_states(x0, TAU_K)[0], (1 - a_k) * 2.0, rtol=1e-12)   # 最初のフレームが (1 − aK) x[0]


def test_direct_prediction_is_linear_in_filtered_states():
    rng = np.random.default_rng(1)
    x, w = rng.standard_normal((N, 20)), rng.standard_normal(20)
    direct = direct_ca.predict_calcium(x, w, TAU_K)
    assert np.allclose(direct, direct_ca.filter_states(x, TAU_K) @ w, rtol=1e-12, atol=1e-12 * np.abs(direct).max())
    assert np.allclose(direct, calcium.observe(x @ w, TAU_K, 1 / FS, 0.0), rtol=1e-12)


def test_direct_weighted_solution_matches_stacked_ridge():
    rng = np.random.default_rng(2)
    p, beta = 8, 0.7
    z_states = {-8.0: rng.standard_normal((50, p)), -6.0: rng.standard_normal((50, p)), -5.0: rng.standard_normal((50, p))}
    log10_c = np.array([-8.0] * 2 + [-6.0] * 4 + [-5.0] * 3)
    obs = rng.standard_normal((len(log10_c), 50))
    terms = direct_ca.gram_terms(z_states, obs, log10_c)
    w = direct_ca.solve(terms, [-8.0, -6.0, -5.0], beta)
    design = np.vstack([z_states[c] for c in log10_c])                # 個体を縦に並べる (Σ n_c T, p)
    target = np.concatenate(list(obs))
    stacked = np.linalg.solve(design.T @ design + beta * np.eye(p), design.T @ target)
    assert np.allclose(w, stacked, rtol=1e-9)


def test_select_beta_table_and_choice():
    rng = np.random.default_rng(3)
    p = 6
    z_states = {c: rng.standard_normal((40, p)) for c in (-8.0, -6.0, -5.0)}
    log10_c = np.array([-8.0] * 2 + [-6.0] * 2 + [-5.0] * 2)
    obs = rng.standard_normal((6, 40))
    beta, table = direct_ca.select_beta(z_states, obs, log10_c, BETA_GRID)
    assert len(table) == 3 * len(BETA_GRID) and set(table.columns) == {"beta", "inner_held", "mse"}
    assert set(table.inner_held) == {-8.0, -6.0, -5.0}
    score = table.groupby("beta").mse.mean()
    assert score[beta] == score.min()
    zero_states = {c: np.zeros((40, p)) for c in z_states}            # w = 0 なので全 β で同点 → 大きい β
    tied, _ = direct_ca.select_beta(zero_states, obs, log10_c, BETA_GRID)
    assert tied == max(BETA_GRID)


# ---------------------------------------------------------------- exp
def test_exp_matches_gated_when_theta_far_above_vhat():
    voltage = pulse(1.0)
    theta, sigma, g0, tau_c = 8.0, 0.4, 3.0, 2.0                      # θ/σ = 20：シグモイドの裾だけを使う
    gated = predict_gated(voltage, dict(theta=theta, sigma=sigma, g0=g0, tau_c=tau_c))
    exp = predict_exp(voltage, dict(log_a=np.log(g0) - theta / sigma, sigma=sigma, tau_c=tau_c))
    assert relative_error(exp, gated) < 1e-6
    assert gated.max() > 0


def test_exp_raises_when_not_finite():
    try:
        exp_drive.predict_calcium(np.full(N, 10.0), 0.0, 0.01, 1.0, TAU_K)
    except ValueError:
        return
    raise AssertionError("exp があふれても止まらない")


# ---------------------------------------------------------------- V̂ の原点
def test_exp_shift_keeps_influx_and_changes_only_the_rest_level():
    """V̂ + c と log A − c/σ で流入 J は同じ。基礎状態は V̂ = 0 に結びついているので、F̂Ca は一定値だけずれる（τC A (1 − exp(−c/σ))）。"""
    voltage, c, log_a, sigma, tau_c = pulse(1.0), 0.5, -2.0, 0.8, 0.5
    base = exp_drive.predict_calcium(voltage, log_a, sigma, tau_c, TAU_K)
    shifted = exp_drive.predict_calcium(voltage + c, log_a - c / sigma, sigma, tau_c, TAU_K)
    assert np.allclose(shifted["influx"], base["influx"], rtol=1e-12)
    offset = tau_c * np.exp(log_a) * (1 - np.exp(-c / sigma))
    assert np.isclose(shifted["calcium"][-1] - base["calcium"][-1], offset, rtol=1e-6)     # 山から十分たった後


def test_linear_shift_adds_constant_gain_level():
    """V̂ + c では J が a c だけ増え、基礎状態は 0 のままなので、F̂Ca は定常で τC a c だけずれる。"""
    voltage, c, a, tau_c = pulse(1.0), 0.5, 2.0, 0.5
    base = linear_drive.predict_calcium(voltage, a, tau_c, TAU_K)
    shifted = linear_drive.predict_calcium(voltage + c, a, tau_c, TAU_K)
    assert np.isclose(shifted["calcium"][-1] - base["calcium"][-1], tau_c * a * c, rtol=1e-6)
    assert np.allclose(shifted["influx"] - base["influx"], a * c, rtol=1e-12)


# ---------------------------------------------------------------- 予測は係数と V̂（xV）だけから
def test_predictions_take_only_coefficients_and_input():
    assert list(inspect.signature(exp_drive.predict_calcium).parameters) == ["voltage", "log_a", "sigma", "tau_c", "tau_k"]
    assert list(inspect.signature(linear_drive.predict_calcium).parameters) == ["voltage", "a", "tau_c", "tau_k"]
    assert list(inspect.signature(direct_ca.predict_calcium).parameters) == ["x", "w", "tau_k"]
    assert list(inspect.signature(model.predict_calcium).parameters) == ["voltage", "ca", "tau_k"]


def test_prediction_is_zero_before_stimulus():
    voltage = pulse(1.0)
    outputs = [predict_gated(voltage, dict(theta=3.0, sigma=0.4, g0=5.0, tau_c=2.0)),
               predict_exp(voltage, dict(log_a=-3.0, sigma=0.8, tau_c=2.0)),
               predict_linear(voltage, dict(a=1.5, tau_c=2.0))]
    x = np.zeros((N, 4))
    x[200:300] = np.array([1.0, -0.5, 0.3, 0.8])
    outputs.append(direct_ca.predict_calcium(x, np.array([0.5, 1.0, -2.0, 0.7]), TAU_K))
    for out in outputs:
        assert np.allclose(out[:200], 0.0, atol=1e-9)
        assert np.abs(out[200:]).max() > 1e-3


# ---------------------------------------------------------------- 人工データ（予測の回復を主に確かめる）
def artificial_calcium(predict, voltage_hat: dict, log10_c: np.ndarray, noise: float) -> np.ndarray:
    rng = np.random.default_rng(10)
    return np.array([predict(voltage_hat[c]) + noise * rng.standard_normal(N) for c in log10_c])


def test_linear_fit_recovers_coefficients_and_prediction():
    voltage_hat, log10_c = toy_voltage_hat()
    truth = dict(a=2.0, tau_c=3.0)
    obs = artificial_calcium(lambda v: predict_linear(v, truth), voltage_hat, log10_c, 0.02)
    coef, table = fit_linear_logged(voltage_hat, obs, log10_c)
    assert len(table) == 16
    for column in ("cost", "loss", "n_residuals", "status", "message", "nfev", "njev", "optimality", "active_mask", "at_bound", "seconds",
                   "start_a", "start_tau_c"):
        assert column in table
    assert relative_error(predict_linear(voltage_hat[-6.0], coef), predict_linear(voltage_hat[-6.0], truth)) < 0.02
    assert abs(coef["a"] / truth["a"] - 1) < 0.05 and abs(coef["tau_c"] / truth["tau_c"] - 1) < 0.05


def test_exp_fit_recovers_prediction_and_coefficients_with_wide_vhat_range():
    voltage_hat, log10_c = toy_voltage_hat(peak_scale=1.5)            # V̂ の最大は 1.5 と 3.75：σ = 0.8 で exp の曲がりが見える
    truth = dict(log_a=-2.0, sigma=0.8, tau_c=2.0)
    obs = artificial_calcium(lambda v: predict_exp(v, truth), voltage_hat, log10_c, 0.02)
    coef, table = fit_exp_logged(voltage_hat, obs, log10_c)
    assert len(table) == 16
    for c in voltage_hat:
        assert relative_error(predict_exp(voltage_hat[c], coef), predict_exp(voltage_hat[c], truth)) < 0.05
    assert abs(coef["sigma"] / truth["sigma"] - 1) < 0.1 and abs(coef["tau_c"] / truth["tau_c"] - 1) < 0.1
    assert abs(coef["log_a"] - truth["log_a"]) < 0.3


def test_direct_prediction_recovery_on_artificial_data():
    rng = np.random.default_rng(5)
    p = 10
    x_states = {c: np.cumsum(rng.standard_normal((N, p)) * 0.05, axis=0) * (c + 10) for c in (-8.0, -6.0, -5.0)}
    z_states = {c: direct_ca.filter_states(x, TAU_K) for c, x in x_states.items()}
    w_true = rng.standard_normal(p)
    log10_c = np.array([-8.0] * 2 + [-6.0] * 2 + [-5.0] * 2)
    obs = np.array([direct_ca.predict_calcium(x_states[c], w_true, TAU_K) for c in log10_c])
    obs = obs + 0.01 * rng.standard_normal(obs.shape)
    beta, _ = direct_ca.select_beta(z_states, obs, log10_c, BETA_GRID)
    w = direct_ca.solve(direct_ca.gram_terms(z_states, obs, log10_c), sorted(z_states), beta)
    for c in z_states:
        assert relative_error(direct_ca.predict_calcium(x_states[c], w, TAU_K), direct_ca.predict_calcium(x_states[c], w_true, TAU_K)) < 0.05


# ---------------------------------------------------------------- 符号タグ
def test_sign_tag_rules():
    all_negative = -np.ones(15)
    assert sign_tag([-1.0, -2.0, -0.5], all_negative) == "3 探索・seed で同じ符号"
    twelve = np.r_[-np.ones(SIGN_MIN_COUNT), np.ones(15 - SIGN_MIN_COUNT)]
    assert sign_tag([-1.0, -2.0, -0.5], twelve) == "3 探索・seed で同じ符号"
    eleven = np.r_[-np.ones(SIGN_MIN_COUNT - 1), np.ones(15 - SIGN_MIN_COUNT + 1)]
    assert sign_tag([-1.0, -2.0, -0.5], eleven) == "3 探索で同じ符号"
    assert sign_tag([1.0, 2.0, 0.5], np.ones(15)) == "3 探索・seed で同じ符号"
    assert sign_tag([-1.0, 0.5, -0.5], all_negative) == "探索によって変わる"
    assert sign_tag([0.0, 0.5, 0.5], np.ones(15)) == "探索によって変わる"


# ---------------------------------------------------------------- 1 fold の記録（人工データ）
def test_fold_records_have_one_row_per_candidate(tmp_path):
    rng = np.random.default_rng(7)
    concentrations = [-9.0, -8.0, -6.0, -5.0]
    log10_c = np.repeat(concentrations, 2)
    states = {c: np.cumsum(rng.standard_normal((N, 5)) * 0.05, axis=0) * (c + 10) * (T[:, None] > 200) for c in concentrations}
    voltage = np.array([states[c] @ np.ones(5) for c in log10_c]) + 0.01 * rng.standard_normal((8, N))
    ca = np.array([calcium.observe(np.maximum(states[c] @ np.ones(5), 0.0), TAU_K, 1 / FS, 0.0) for c in log10_c])
    z_states = {c: direct_ca.filter_states(x, TAU_K) for c, x in states.items()}
    bounds = {"theta": [-2, 6], "sigma": [0.05, 5], "g0": [0.001, 1000], "tau_c": [0.1, 30]}
    held = -8.0
    readout = readout_fold(states, 1.0, held, voltage, log10_c)
    fits = fit_fold(states, z_states, readout, ca, log10_c, held, bounds)
    key = dict(model="T100", search=1, fresh_seed=1, held_out=held)
    record_fold(str(tmp_path), key, readout, fits, ca, log10_c, concentrations, None)
    for name, rows in (("fits", 4), ("fold_metrics", 4), ("held_predictions", 5), ("fit_starts", 48), ("direct_beta_scores", 33)):
        assert len(pd.read_csv(tmp_path / f"{name}.csv")) == rows, name
    table = pd.read_csv(tmp_path / "fits.csv")
    assert list(table.candidate) == list(CANDIDATES) and set(table.fold_kind) == {"内側の fold"}
    assert list(table.n_params) == [4, 3, 2, 100]
    assert table.loc[table.candidate == "direct", "beta"].iloc[0] in BETA_GRID
    split = pd.read_csv(tmp_path / "train_loss_split.csv")
    assert np.allclose(split.sse, split.between + split.within) and len(split) == 12
    metrics = pd.read_csv(tmp_path / "fold_metrics.csv")
    diff = differences(metrics)
    assert len(diff) == 4 * 2 and set(diff.role) == {"主", "補助"}


def test_sign_tags_table_from_differences():
    rows = [dict(pair="exp − gated", role="主", model="T100", search=s, fresh_seed=seed, held_out=h, fold_kind="内側の fold",
                 delta=-1.0 if s != 3 or seed < 4 else 1.0)
            for s in (1, 2, 3) for seed in range(5) for h in (-8.0, "4 fold 平均")]
    tags = sign_tags(pd.DataFrame(rows))
    assert list(tags.held_out) == [-8.0, "4 fold 平均"]
    assert (tags.n_total == 15).all() and (tags.n_negative == 14).all() and (tags.n_positive == 1).all()
    assert set(tags.tag) == {"3 探索・seed で同じ符号"}
