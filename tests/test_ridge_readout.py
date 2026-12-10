"""リッジの読み出し（awa_vca/base/ridge_readout.py）のテスト。旧 tests/test_model.py の gram_ridge の部分。実行: python -m pytest tests -q"""
import numpy as np

from awa_vca.base import ridge_readout


# 濃度ごとのグラム行列で解いたリッジ = 個体を縦に並べたリッジ
def test_gram_ridge_equals_stacked():
    rng = np.random.default_rng(0)
    concentrations = [-9, -8, -6]
    log10_c = np.repeat(concentrations, [3, 4, 3])
    states = {c: rng.normal(size=(600, 10)) for c in concentrations}
    voltage = rng.normal(size=(len(log10_c), 600))
    w = ridge_readout.solve_readout(ridge_readout.gram_terms(states, voltage, log10_c), concentrations, 1.0)
    x = np.vstack([states[c] for c in log10_c])
    y = voltage.ravel()
    w_stacked = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    assert np.max(np.abs(w - w_stacked)) / np.max(np.abs(w_stacked)) < 1e-8


# 設計行列の SVD で解いたリッジ = グラム行列で解いたリッジ
def test_svd_ridge_equals_gram():
    rng = np.random.default_rng(1)
    concentrations = [-9, -8, -6]
    log10_c = np.repeat(concentrations, [3, 4, 3])
    states = {c: rng.normal(size=(600, 10)) for c in concentrations}
    voltage = rng.normal(size=(len(log10_c), 600))
    terms = ridge_readout.gram_terms(states, voltage, log10_c)
    z, y = ridge_readout.design_matrix(states, voltage, log10_c, concentrations)
    betas = [1e-3, 1.0]
    for beta, w in zip(betas, ridge_readout.ridge_svd(z, y, betas)):
        w_gram = ridge_readout.solve_readout(terms, concentrations, beta)
        assert np.max(np.abs(w - w_gram)) / np.max(np.abs(w_gram)) < 1e-8
