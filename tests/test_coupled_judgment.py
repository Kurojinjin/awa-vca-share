"""analyses/coupled_fig1d/judgment.py のテスト（合成の小さい例だけ。実データは読まない）。

確かめること：δ_P の手計算、共通の基準のラベル（支持・悪い・保留・区別できない）、関門で「支持」が止まる、H1 の V・Ca の条件（案 A）で「支持」が止まる、
frame_error が window で j_score と一致する、山の誤差・刺激後の誤差（案 B）の手計算、関門の fold の数え方、1 本抜きの評価平均、
直接の項の RMS の比（案 C）、group の仕事が欠けたら止まる。
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig1d import search as cs
from awa_vca.coupled import direct as cd
from awa_vca.calcium.prior_sensitivity import WINDOW
from awa_vca.base.timebase import ALL_C, FOUR_INDEX

with open("configs/coupled_judgment.json") as f:
    CONFIG = json.load(f)
SETS = np.repeat([1, 2, 3, 4, 5], 4)                    # 20 fold = 5 組 × 4
N_SEEDS = 5


def delta_matrix(per_fold: float, seed_shift: float = 0.01) -> np.ndarray:
    """ΔX[f, s] (20, 5)：fold ごとに per_fold、seed の違いは seed_shift × (s − 2)。"""
    return per_fold + seed_shift * (np.arange(N_SEEDS) - 2.0)[None, :] * np.ones((len(SETS), 1))


def test_delta_p_hand_calculation():
    delta = np.array([[0.0, 1.0, 3.0], [0.0, 2.0, 5.0], [0.0, 4.0, 9.0]])
    pairs = cj.seed_pair_diffs(delta)
    assert pairs.shape == (3, 3)
    assert cj.delta_p(pairs, np.ones(3, bool)) == 5.0           # 組 (0, 2) の d = [−3, −5, −9] の中央値 −5
    assert cj.delta_p(pairs, np.array([True, True, False])) == 4.0   # 組 (0, 2) の d = [−3, −5] の中央値 −4
    median, q75 = cj.delta_q(pairs, 0.75)
    assert median == np.median(np.abs(pairs)) and q75 == np.quantile(np.abs(pairs), 0.75)


def test_common_criteria_labels():
    x = np.full(16, -1.0)
    sets = np.repeat([2, 3, 4, 5], 4)
    assert cj.judge_scope(x, sets, 0.1, 12, 3)["label"] == "支持"
    assert cj.judge_scope(-x, sets, 0.1, 12, 3)["label"] == "悪い"
    assert cj.judge_scope(np.zeros(16), sets, 0.0, 12, 3)["label"] == "区別できない"      # 中央値 0 < −0 は偽、勝ちなし
    partial = x.copy()
    partial[:8] = 1.0                                                                       # 8 勝 8 敗：中央値は −1 と 1 の間で 0、② ③ は未達
    assert cj.judge_scope(partial, sets, 0.1, 12, 3)["label"] == "区別できない"
    close = np.full(16, -0.05)                                                              # 勝ち 16、組 4 つ負、だが |中央値| < δ
    result = cj.judge_scope(close, sets, 0.1, 12, 3)
    assert result["label"] == "保留" and result["c2"] and result["c3"] and not result["c1"]
    one_set_loses = x.copy()
    one_set_loses[:4] = 1.0                                                                 # 1 組が逆：12 勝、3 組、中央値は負
    assert cj.judge_scope(one_set_loses, sets, 0.1, 12, 3)["label"] == "支持"
    assert cj.judge_scope(one_set_loses, sets, 0.1, 13, 3)["label"] == "保留"             # 勝ち数の基準を 13 にすると ② が欠ける


def test_evaluate_pair_reports_judge_and_all_folds():
    delta = delta_matrix(-1.0)
    row = cj.evaluate_pair(delta, SETS, CONFIG)
    assert row["label_judge"] == "支持" and row["label_all"] == "支持"
    assert row["wins_judge"] == 16 and row["set_neg_judge"] == 4 and row["set_neg_all"] == 5
    assert row["delta_p_judge"] == pytest.approx(0.04)           # seed の差 (s − s′) × 0.01 の最大は 4 × 0.01、どの fold でも同じなので中央値も 0.04
    assert cj.evaluate_pair(-delta, SETS, CONFIG)["label_judge"] == "悪い"
    assert cj.evaluate_pair(delta_matrix(0.0), SETS, CONFIG)["label_judge"] == "区別できない"


def test_gate_blocks_supported_side():
    assert cj.gated("支持", False, True) == cj.GATE_BLOCKED
    assert cj.gated("支持", True, False) == "支持"
    assert cj.gated("悪い", False, True) == "悪い"
    assert cj.gated("悪い", True, False) == cj.GATE_BLOCKED_OPPONENT
    assert cj.gated("保留", False, False) == "保留"


def test_h1_support_needs_v_and_ca_not_bad():
    total, good, bad = delta_matrix(-1.0), delta_matrix(-0.5), delta_matrix(0.5)
    assert cj.h1_judgement(total, good, good, SETS, CONFIG, (True, True))["label"] == "支持"
    assert cj.h1_judgement(total, good, bad, SETS, CONFIG, (True, True))["label"] == cj.COMPONENT_BAD
    assert cj.h1_judgement(total, good, good, SETS, CONFIG, (False, True))["label"] == cj.GATE_BLOCKED
    component = cj.h1_component_bad(good, bad, SETS, CONFIG)
    assert component["bad_ca"] and not component["bad_v"] and component["delta_p_v"] == pytest.approx(0.04)


def test_frame_error_equals_j_score_on_window():
    rng = np.random.default_rng(0)
    prediction, mean, d = rng.normal(size=(4, 600)), rng.normal(size=(4, 600)), np.array([0.5, 1.0, 2.0, 3.0])
    assert cj.frame_error(prediction, mean, d, WINDOW) == pytest.approx(cs.j_score(prediction, mean, d), rel=1e-12)


def synthetic_run(f: int = 2, s: int = 2) -> dict:
    rng = np.random.default_rng(1)
    return dict(eval_mean_v=rng.normal(size=(f, 5, 600)), eval_mean_ca=rng.normal(size=(f, 5, 600)), d_v=np.array([[0.5, 1.0, 2.0, 4.0]] * f), d_ca=np.array([[1.0, 1.0, 1.0, 1.0]] * f))


def test_peak_error_hand_calculation():
    run = synthetic_run()
    v_hat = np.zeros((2, 2, 5, 600))
    run["eval_mean_v"][:] = 0.0
    run["eval_mean_v"][0, 3, 210] = 2.0                      # 10⁻⁶（ALL_C の 3 番、d の 2 番 = 2.0）：観測の山 2.0
    v_hat[0, 1, 3, 230] = 5.0                                # fold 0・seed 1 の予測の山 5.0
    v_hat[0, 0, 3, 250] = 99.0                               # フレーム 240 以降は見ない
    p = cj.peak_error(v_hat, run, CONFIG)
    assert p.shape == (2, 2)
    assert p[0, 1] == pytest.approx(abs(5.0 - 2.0) / 2.0) and p[0, 0] == pytest.approx(2.0 / 2.0) and p[1, 1] == 0.0


def test_post_stimulus_error_uses_frames_400_on_with_j_denominator():
    run = synthetic_run()
    v_hat, ca_hat = np.zeros((2, 2, 5, 600)), np.zeros((2, 2, 5, 600))
    run["eval_mean_v"][:], run["eval_mean_ca"][:] = 0.0, 0.0
    v_hat[0, 0, 3, 450:500] = 2.0                            # 10⁻⁶（FOUR の 2 番、d_v = 2.0）の 50 フレームで 2 ずれる
    v_hat[0, 0, 3, 300:350] = 100.0                          # フレーム 400 より前は見ない
    ca_hat[0, 0, 4, 400:600] = 1.0                           # 10⁻⁵（d_ca = 1）の 200 フレームで 1 ずれる
    e = cj.post_stimulus_error(v_hat, ca_hat, run, CONFIG)
    v_part = (1 / 4) * ((2.0 ** 2) * 50 / 200) / 2.0 ** 2
    ca_part = (1 / 4) * (1.0 ** 2) * 200 / 200 / 1.0 ** 2
    assert e[0, 0] == pytest.approx(v_part + ca_part) and e[1, 1] == 0.0


def test_gate_row_counts_folds_by_seed_mean():
    f = 4
    inputs = dict(sigma2_9_v=np.full(f, 4.0), sigma2_9_ca=np.full(f, 1.0), m9=np.full(f, 2))   # 閾値 V √2、Ca √0.5
    rms_v, rms_ca = np.full((f, 2), 1.0), np.full((f, 2), 0.5)
    rms_v[0], rms_ca[1], rms_v[2, 0] = 2.0, 1.0, 2.0       # fold 0 は V が超過、fold 1 は Ca が超過、fold 2 は seed 0 だけ V が超過（平均 1.5 > 1.414 で超過）
    measures = dict(rms9_v=rms_v, rms9_ca=rms_ca)
    row = cj.gate_row("g", measures, inputs, dict(CONFIG, gate=dict(CONFIG["gate"], min_folds=1)))
    assert row["n_pass"] == 1 and row["n_pass_v"] == 2 and row["n_pass_ca"] == 3 and row["n_pass_all_seeds"] == 1 and row["gate_ok"]
    assert not cj.gate_row("g", measures, inputs, dict(CONFIG, gate=dict(CONFIG["gate"], min_folds=2)))["gate_ok"]


def test_means_without_removes_one_record():
    records = np.arange(6 * 600, dtype=float).reshape(6, 600)
    log10_c = np.array([-9, -9, -8, -7, -6, -5])
    full = cj.means_without(records, log10_c, 1)
    assert np.array_equal(full[0], records[0]) and np.array_equal(full[1], records[2])
    with pytest.raises(ValueError):
        cj.means_without(records, log10_c, 2)                # 10⁻⁸ の記録がなくなる


def test_direct_term_rms_ratio_hand_calculation():
    r = 2
    x = np.concatenate([[0.5, 0.8, 0.4, 0.3, 0.5, 2.0, 0.0, 0.0, 5.0], [0.1, 0.2], [3.0, -1.0]])   # DYNAMIC 9 個、w (2)、w_z (2)
    xi = np.zeros((5, 600, r))
    xi[:, 250, :] = 1.0
    q = np.zeros((5, 600))
    q[:, 300] = 4.0
    direct, inflow = cj.direct_term_rms(xi, x, 6.0, 0.4, q)
    a_z = math.exp(-0.05 / 2.0)
    assert direct == pytest.approx(np.full(5, (1 - a_z) * 2.0 / math.sqrt(400)))          # w_zᵀξ = 3 − 1 = 2 が 1 フレーム
    assert inflow == pytest.approx(np.full(5, (1 - a_z) * 2.0 * 4.0 / math.sqrt(400)))
    zero = np.concatenate([x[:-2], [0.0, 0.0]])
    assert (cj.direct_term_rms(xi, zero, 6.0, 0.4, q)[0] == 0).all()                       # w_z = 0 なら直接の項は 0


def test_coefficient_array_checks_names():
    names = cd.make_region(1.0, 2, 1.0).names
    values = {name: float(i) for i, name in enumerate(names)}
    assert cj.coefficient_array(json.dumps(values), 2).tolist() == list(range(len(names)))
    with pytest.raises(ValueError):
        cj.coefficient_array(json.dumps({"tau_v": 1.0}), 2)


def test_group_cells_stops_when_jobs_are_missing():
    keys, seeds = [(1, 1), (1, 2)], [10, 11]
    rows = [dict(group="g", split_set=s, outer_fold=o, seed=seed) for s, o in keys for seed in seeds]
    run = dict(keys=keys, seeds=seeds, jobs=pd.DataFrame(rows))
    assert cj.group_cells(run, "g").tolist() == [[0, 1], [2, 3]]
    run["jobs"] = pd.DataFrame(rows[:-1])
    with pytest.raises(ValueError):
        cj.group_cells(run, "g")
