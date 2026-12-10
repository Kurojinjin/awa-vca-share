"""analyses/data_description/properties.py の手計算・性質のテスト（合成データだけ。実データは読まない）。"""
import numpy as np

from analyses.data_description import properties as dp


def test_d_plus_scale_and_sign():
    x = np.sin(np.linspace(0, 3, 400)) + 0.1
    assert abs(dp.d_plus(x, 2.5 * x)) < 1e-12
    assert abs(dp.d_plus(x, -x) - 2.0) < 1e-12
    assert abs(dp.r_plus(x, 2.5 * x)) < 1e-12
    assert abs(dp.r_plus(x, -x) - 1.0) < 1e-12


def test_windows_are_half_open_and_do_not_overlap():
    assert dp.frames((0.0, 10.0)) == slice(0, 200)
    assert dp.frames((10.0, 13.0)) == slice(200, 260)
    assert dp.frames((8.0, 10.0)) == slice(160, 200)
    assert dp.frames((13.0, 20.0)) == slice(260, 400)
    for name, window, baseline, kind in dp.COVARIATION_WINDOWS:
        w, b = dp.frames(window), dp.frames(baseline)
        assert b.stop <= w.start, name
        if kind == "fake":
            assert w.stop <= 200, name


def test_permutation_keeps_concentration_and_breaks_pairing_only():
    c = np.repeat([-8, -7, -6], [5, 7, 4])
    perms = dp.permutations_within(c, np.random.default_rng(0), 50)
    for row in perms:
        assert np.array_equal(c[row], c)
        assert sorted(row) == list(range(len(c)))
    fv = np.arange(len(c), dtype=float)
    rho, null = dp.spearman_with_permutation(fv, fv.copy(), c, perms)
    assert abs(rho - 1.0) < 1e-12
    assert null.mean() < 0.5


def test_t50_interpolation_and_boundary():
    y = np.zeros(600)
    y[200:] = np.linspace(0, 10, 400)          # フレーム 200 で 0、1 フレームに 10/399
    peak = 4.0
    t, status = dp.t50(y, peak)
    k_exact = 200 + 2.0 / (10 / 399)          # y = 2 になるフレーム
    assert status == "ok" and abs(t - (k_exact / 20 - 10)) < 1e-9
    y2 = y + 3.0
    assert dp.t50(y2, peak)[1] == "boundary"
    assert dp.t50(y, 0.0)[1] == "no_peak"
    assert dp.t50(np.zeros(600), 1.0)[1] == "no_cross"


def test_shift_and_synthetic_scale_true_size():
    ca = np.tile(np.arange(600, dtype=float), (3, 1))
    shifted = dp.shift_ca(ca, 2)
    assert np.all(shifted[:, :2] == 0) and np.array_equal(shifted[:, 2:], ca[:, :-2])
    rng = np.random.default_rng(1)
    records = np.zeros((10, 600))
    records[:, 200:400] = 1.0
    records += rng.normal(0, 0.01, records.shape)
    out = dp.synthetic_shape(records, 2.0, "scale", np.random.default_rng(2))
    assert out["true_d_plus"] == 0.0
    peak = dp.synthetic_shape(records, 1.0, "peak", np.random.default_rng(3))
    assert peak["true_d_plus"] > 0.0
