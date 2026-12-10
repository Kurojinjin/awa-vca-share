"""null_noise_comparison の確認：差し引いた帰無が真の波形の J と平均で一致すること、幅 0 の平滑化が元の帰無と一致すること。"""
import numpy as np

from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig1d import null_noise_comparison as nn


def test_noise_corrected_null_matches_true_mean_on_average():
    rng = np.random.default_rng(0)
    truth = np.sin(np.linspace(0, 6, 600))[None, :] * np.array([1.0, 2.0, 3.0, 4.0])[:, None]      # (4, 600)
    target = truth + 0.1                                                                               # 評価平均（ずれを持たせる）
    d = np.ones(4)
    log10_c = np.repeat(nn.FOUR_C, 6)
    corrected, original = [], []
    for _ in range(400):
        records = np.repeat(truth, 6, axis=0) + rng.normal(0, 0.5, (24, 600))
        j = cs.j_score(nn.concentration_means(records, log10_c), target, d)
        original.append(j)
        corrected.append(j - nn.noise_term(records, log10_c, d))
    j_true = cs.j_score(truth, target, d)
    assert abs(np.mean(corrected) - j_true) < 0.002 < np.mean(original) - j_true


def test_zero_width_smoothing_is_original_null():
    x = np.random.default_rng(1).normal(size=(4, 600))
    assert np.array_equal(nn.smooth(x, 0.0), x)
    assert not np.allclose(nn.smooth(x, 0.25), x)
