"""構造比較の候補の検証（docs/structure_comparison_design.md）。"""
import numpy as np

from awa_vca import data, reservoir, single_reservoir
from structure_compare import MODELS, readout_features, to_params


def test_single_reservoir_basics():
    m = single_reservoir.make_matrices(1, 50, 0.2, 0.9, 0.3)
    assert np.isclose(np.max(np.abs(np.linalg.eigvals(m["W"]))), 0.9)
    assert np.all(np.abs(m["Win"]) <= 0.3)
    x0 = single_reservoir.run(m, np.zeros(100), 0.3)
    assert np.all(x0 == 0)                                     # 入力 0 なら状態 0 のまま
    x1 = single_reservoir.run(m, data.stimulus(-6), 0.3)
    assert np.all(x1[: data.STIM_FIRST] == 0) and np.any(x1[data.STIM_FIRST] != 0)
    assert np.array_equal(x1, single_reservoir.run(single_reservoir.make_matrices(1, 50, 0.2, 0.9, 0.3), data.stimulus(-6), 0.3))


def test_feature_shapes():
    for model, n_features in [("T100", 100), ("S100", 100), ("S200", 200), ("T100-both", 200), ("T100-tied", 100)]:
        z = np.full(len(MODELS[model]["space"]), 0.5)
        x = readout_features(model, to_params(z, MODELS[model]["space"]), 20261109, [-6.0])[-6.0]
        assert x.shape == (600, n_features)


def test_two_stage_variants_match_reservoir_run():
    params = dict(alpha_s=0.05, alpha_v=0.2, input_scale=0.1, inter_scale=0.3)
    m = reservoir.make_matrices(20261109, 100, 100, 0.2, 0.9, 0.1, 0.3)
    xs, xv = reservoir.run(m, data.stimulus(-6), 0.05, 0.2)
    assert np.array_equal(readout_features("T100", params, 20261109, [-6.0])[-6.0], xv)
    assert np.array_equal(readout_features("T100-both", params, 20261109, [-6.0])[-6.0], np.hstack([xs, xv]))
    tied = readout_features("T100-tied", dict(alpha=0.1, input_scale=0.1, inter_scale=0.3), 20261109, [-6.0])[-6.0]
    assert np.array_equal(tied, reservoir.run(m, data.stimulus(-6), 0.1, 0.1)[1])


def test_tied_range_is_intersection():
    assert MODELS["T100-tied"]["space"]["alpha"] == (0.02, 0.5)
    assert MODELS["S100"]["space"]["alpha"] == (0.01, 1.0)
