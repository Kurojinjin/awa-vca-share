"""Ca 構造比較の部品の単体検証（docs/ca_structure_plan.md）。"""
import numpy as np
import pandas as pd

from awa_vca import model, train
from ca_structure_compare import N_STARTS, fit_calcium_logged, loss_split, nmse

BOUNDS = {"theta": [-2, 6], "sigma": [0.05, 5], "g0": [0.001, 1000], "tau_c": [0.1, 30]}


def toy_data():
    rng = np.random.default_rng(0)
    t = np.arange(600)
    voltage_hat = {c: (c + 10) * 0.4 * ((t >= 200) & (t < 400)) * np.exp(-(t - 200).clip(0) / 80) for c in (-8.0, -6.0)}
    truth = model.CalciumParams(theta=1.5, sigma=0.5, g0=5.0, tau_c=2.0)
    log10_c = np.array([-8.0] * 3 + [-6.0] * 3)
    calcium = np.array([model.predict_calcium(voltage_hat[c], truth, 0.4)["calcium"] + 0.05 * rng.standard_normal(600) for c in log10_c])
    return voltage_hat, calcium, log10_c


def test_logged_fit_matches_current_fit_calcium():
    voltage_hat, calcium, log10_c = toy_data()
    ca_new, table = fit_calcium_logged(voltage_hat, calcium, log10_c, BOUNDS)
    ca_old, table_old = train.fit_calcium(voltage_hat, calcium, log10_c, 0.4, BOUNDS, N_STARTS, 0)
    assert np.allclose(table.loss.to_numpy(), table_old.loss.to_numpy(), rtol=1e-12)
    assert np.allclose(list(vars(ca_new).values()), list(vars(ca_old).values()), rtol=1e-12)
    for column in ("cost", "n_residuals", "status", "message", "nfev", "njev", "optimality", "active_mask", "seconds", "start_theta"):
        assert column in table
    assert np.allclose(table.cost, 0.5 * table.loss * table.n_residuals)


def test_loss_split_adds_up():
    voltage_hat, calcium, log10_c = toy_data()
    ca = model.CalciumParams(theta=1.0, sigma=0.4, g0=3.0, tau_c=1.5)
    rows = pd.DataFrame(loss_split(voltage_hat, calcium, log10_c, ca))
    assert np.allclose(rows.sse, rows.between + rows.within)


def test_nmse_window_and_zero_denominator():
    mean = np.zeros(600)
    mean[200:] = 2.0
    prediction = mean.copy()
    prediction[:200] = 100.0                                  # 窓（10〜30 s）の外の誤差は数えない
    value, denominator = nmse(prediction, mean)
    assert value == 0.0 and denominator == 4.0
    value, denominator = nmse(np.ones(600), np.zeros(600))
    assert np.isnan(value) and denominator == 0.0
