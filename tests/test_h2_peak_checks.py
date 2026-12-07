"""h2_peak_checks.py：平滑化なしの山の誤差が既存の定義と一致すること、平滑化が観測と予測に同じようにかかること、収束の絞り込みの集計（合成データだけ）。"""
import numpy as np

import coupled_judgment as cj
import h2_peak_checks as hp

PEAK = {"log10_c": -6, "start": 200, "stop": 240}
CONFIG = {"peak": PEAK, "judge_split_sets": [2, 3], "criteria": {"judge": {"min_wins": 2, "min_sets": 1}}}


def test_unsmoothed_matches_existing_and_smoothing_is_shared():
    rng = np.random.default_rng(0)
    v_hat = rng.normal(size=(3, 2, 5, 600))
    run = {"eval_mean_v": rng.normal(size=(3, 5, 600)), "d_v": rng.uniform(0.5, 1.0, size=(3, 4))}
    ours = hp.peak_error(v_hat, run["eval_mean_v"], run["d_v"], PEAK, 0)
    assert np.allclose(ours, cj.peak_error(v_hat, run, {"peak": PEAK}))
    same = np.tile(run["eval_mean_v"][:, None], (1, 2, 1, 1))      # 予測 = 観測なら、どの平滑化でも誤差 0
    assert np.allclose(hp.peak_error(same, run["eval_mean_v"], run["d_v"], PEAK, 2), 0.0)


def test_converged_row_uses_only_paired_cells():
    delta = np.array([[-1.0, 5.0], [-2.0, -2.0], [3.0, 3.0], [-1.0, -1.0]])
    ok = np.array([[True, False], [True, True], [False, False], [True, True]])
    sets = np.array([2, 2, 3, 3])
    row = hp.converged_row(delta, ok, sets, CONFIG, 0.5)
    assert row["n_folds_kept"] == 3 and row["n_folds_dropped"] == 1 and row["n_pairs_kept"] == 5
    assert row["delta_med_judge"] == -1.0 and row["wins_judge"] == 3
