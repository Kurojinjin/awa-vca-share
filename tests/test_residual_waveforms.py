"""analyses/search_checks/residual_waveforms.py のテスト（合成の例だけ。描画はしない）。

確かめること：図 b の量の窓平均・4 濃度平均が cs.j_score の seed 平均と一致する、d5 と d の差の記録（4 濃度は d、10⁻⁹ は d5）。
"""
import numpy as np
import pytest

from analyses.coupled_fig1d import search as cs
from analyses.search_checks import residual_waveforms as rw
from awa_vca.base.timebase import FOUR_INDEX


def synthetic(seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(4, 3, 5, 600)), rng.normal(size=(4, 5, 600)), rng.uniform(0.5, 2.0, size=(4, 5))


def test_window_score_matches_j_score():
    prediction, mean, d5 = synthetic()
    score = rw.window_score(rw.squared_error(prediction, mean, d5))
    expected = [np.mean([cs.j_score(prediction[f, s][FOUR_INDEX], mean[f][FOUR_INDEX], d5[f][FOUR_INDEX]) for s in range(3)]) for f in range(4)]
    np.testing.assert_allclose(score, expected, rtol=1e-12)


def test_full_denominator_and_gap():
    _, _, d5 = synthetic()
    d4 = d5[:, FOUR_INDEX].copy()
    d4[1, 0] *= 1.1
    full = rw.full_denominator(d4, d5)
    np.testing.assert_array_equal(full[:, FOUR_INDEX], d4)
    np.testing.assert_array_equal(full[:, 0], d5[:, 0])
    gap = rw.d_gap(d4, d5)
    assert gap["n_folds_differ"] == 1 and np.isclose(gap["max_rel_diff"], 0.1 / 1.1)


def test_noise_scale_and_exceedance():
    """σ/√m は学習側の標準偏差（ddof = 1）を評価側の本数の平方根で割ったもの。|z| > 2 の割合は窓の中で数える。"""
    import numpy as np
    from analyses.search_checks import residual_waveforms as rw
    from awa_vca.base.timebase import ALL_C
    rng = np.random.default_rng(0)
    train_c = np.repeat(ALL_C, 3)
    eval_c = np.repeat(ALL_C, 4)
    train = rng.normal(size=(len(train_c), 600))
    rec = dict(train_v=train, train_c=train_c, eval_c=eval_c)
    scale = rw.noise_scale([rec], "v")
    assert scale.shape == (1, 5, 600)
    np.testing.assert_allclose(scale[0, 0], train[train_c == ALL_C[0]].std(axis=0, ddof=1) / 2)
    z = np.zeros((1, 5, 600))
    z[0, 1, 200:300] = 3.0
    np.testing.assert_allclose(rw.exceedance(z), [0, 0.25, 0, 0, 0])


def test_fold_measures_matches_j_score():
    """residual_tables.fold_measures の all4 の J は cs.j_score の seed 平均、ratio は J / J_floor。"""
    import numpy as np
    from analyses.coupled_fig1d import search as cs
    from analyses.search_checks import residual_tables as rt
    from awa_vca.base.timebase import FOUR_INDEX
    rng = np.random.default_rng(1)
    pred, mean = rng.normal(size=(2, 3, 5, 600)), rng.normal(size=(2, 5, 600))
    d, scale = rng.uniform(0.5, 2, size=(2, 5)), rng.uniform(0.1, 1, size=(2, 5, 600))
    m = rt.fold_measures(pred, mean, d, scale)
    expected = [np.mean([cs.j_score(pred[f, s][FOUR_INDEX], mean[f][FOUR_INDEX], d[f][FOUR_INDEX]) for s in range(3)]) for f in range(2)]
    np.testing.assert_allclose(m["j"][:, -1], expected)
    np.testing.assert_allclose(m["ratio"][:, :5], m["j"][:, :5] / m["j_floor"][:, :5])
