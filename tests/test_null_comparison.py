"""null_comparison の小さな確認：帰無との差の向き、印での分け方の件数、読み方の規則。"""
import numpy as np

from analyses.coupled_fig1d import null_comparison as nc


def test_null_delta_sign_and_sum():
    j_v, j_ca = np.full((3, 5), 0.4), np.full((3, 5), 0.5)
    d = nc.null_deltas(j_v, j_ca, np.full(3, 0.5), np.full(3, 0.3))
    assert np.allclose(d["J_V"], -0.1) and np.allclose(d["J_Ca"], 0.2)      # V はモデルが良い（負）、Ca は悪い（正）
    assert np.allclose(d["J"], d["J_V"] + d["J_Ca"])


def test_null_delta_is_seed_independent_on_null_side():
    j = np.arange(10.0).reshape(2, 5)
    d = nc.null_deltas(j, j, np.array([1.0, 2.0]), np.zeros(2))
    assert np.allclose(np.diff(d["J_V"], axis=1), np.diff(j, axis=1))          # 帰無は seed によらないので seed 間の差はモデルの差そのもの


def test_pooled_counts_add_up():
    rng = np.random.default_rng(0)
    delta, flag = rng.normal(size=(16, 5)), rng.random((16, 5)) < 0.7
    row = nc.pooled(delta, flag)
    assert row["flagged_n"] + row["unflagged_n"] == delta.size


def test_within_fold_and_flagged_only():
    delta = np.array([[-1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.5, -0.5, 3.0]])
    flag = np.array([[True, False, False], [True, True, True], [False, True, False]])
    w = nc.within_fold(delta, flag)
    assert w["within_n_folds"] == 2 and w["within_n_flagged_better"] == 2         # 印なしだけ・印ありだけの fold は除く
    o = nc.flagged_only(delta, flag)
    assert o["only_n_folds"] == 3 and o["only_n_dropped"] == 0 and np.isclose(o["only_median"], -0.5)
    none = nc.flagged_only(delta, np.zeros_like(flag))
    assert none["only_n_folds"] == 0 and np.isnan(none["only_median"])


def test_reading_rules():
    base = dict(within_n_folds=10)
    assert nc.reading(dict(base, only_median=-0.01, within_n_flagged_better=6)) == "未収束が原因"
    assert nc.reading(dict(base, only_median=0.05, within_n_flagged_better=5)) == "印ありでも負けが残る"
    assert nc.reading(dict(base, only_median=0.05, within_n_flagged_better=7)) == "切り分けられない"
    assert nc.reading(dict(base, only_median=np.nan, within_n_flagged_better=0)) == "切り分けられない"
