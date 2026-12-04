"""v_peak_alignment の小さな確認：ずらしの向き、時刻のずれたパルスはそろえると平均の山が戻ること。"""
import numpy as np

import v_peak_alignment as pa


def test_shift_direction_and_nan_edges():
    x = np.arange(600.0)
    right = pa.shift(x, 3)
    assert np.isnan(right[:3]).all() and right[3] == 0.0
    left = pa.shift(x, -2)
    assert np.isnan(left[-2:]).all() and left[0] == 2.0


def test_aligned_mean_recovers_jittered_peak():
    v = np.zeros((4, 600))
    for i, frame in enumerate((210, 220, 230, 240)):
        v[i, frame] = 1.0
    row = pa.summary_row(v, pa.PEAK)
    assert np.isclose(row["mean_peak"], 0.25) and np.isclose(row["aligned_peak"], 1.0)
    assert np.isclose(row["blunting"], 0.25) and np.isclose(row["record_peak_median"], 1.0)
