"""chi_zm_sensitivity.change_row の読み（計画書 4 節）の確認。"""
import numpy as np

import chi_zm_sensitivity as cz

JUDGE = np.ones(16, bool)


def test_readings():
    rng = np.random.default_rng(0)
    old = 1.0 + rng.normal(0, 0.05, (16, 5))                    # seed の揺れ → δ_P_old は 0.05 程度
    assert cz.change_row(old, old + 0.001, JUDGE)["reading"] == "変わらない"
    assert cz.change_row(old, old - 0.5, JUDGE)["reading"] == "上限が制約"
    assert cz.change_row(old, old + 0.5, JUDGE)["reading"] == "中間"
