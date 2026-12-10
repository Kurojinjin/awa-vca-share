"""analyses/search_checks/sufficiency_summary.py の部品のテスト（合成のデータだけ。実データは読まない）。計画 第 3 版 6・11 節。"""
import json

import numpy as np
import pandas as pd

from analyses.search_checks import sufficiency_summary as ss

with open("configs/coupled_judgment.json") as f:
    CONFIG = json.load(f)
SETS = np.repeat([2, 3, 4, 5], 4)                       # 16 fold
SEED_NOISE = 0.001 * np.arange(5)                       # seed の揺れ（δ_P = 0.004）


def delta_matrix(level: float) -> np.ndarray:
    """ΔX[f, s]（F = 16、S = 5）：どの fold も level、seed で少しだけ揺れる。"""
    return level + np.tile(SEED_NOISE, (16, 1))


def endpoints(losses, met=None, at_bound="", x=None) -> pd.DataFrame:
    """1 仕事の 64 終点（開始点 0〜63）。losses (64,)。X は x（既定は loss と同じ）。"""
    met = np.zeros(64, bool) if met is None else np.asarray(met)
    x = np.asarray(losses) if x is None else np.asarray(x)
    return pd.DataFrame(dict(model="main", split_set=2, outer_fold=1, seed=1, start=np.arange(64), loss=losses, q_opt=1e-3, status=0, valid=True, met=met, nfev=400,
                             at_bound=at_bound, prediction_finite=True, **{q: x for q in ss.X_NAMES}))


def test_gain_and_valley_count():
    losses = np.full(64, 2.0)
    losses[:4] = [1.0, 1.2, 1.3, 1.5]
    losses[[10, 20, 30]] = [0.9, 0.905, 0.95]            # 最良 0.9。1 % 以内（≤ 0.909）は 2 つ
    m = ss.job_metrics(endpoints(losses))
    assert np.isclose(m["gain"], 0.1) and m["k"] == 2 and m["loss_4"] == 1.0 and m["loss_64"] == 0.9
    assert np.isclose(m["loss_8"], 1.0) and np.isclose(m["loss_16"], 0.9)        # 開始点 10 は先頭 16 に入る
    assert np.isclose(m["ref_miss_4"], (1 - 2 / 64) ** 4)


def test_gain_is_zero_when_first_four_already_best_and_met_only_gain_is_separate():
    losses = np.full(64, 2.0)
    losses[:4] = [1.0, 1.2, 1.3, 1.5]
    losses[7] = 0.8
    met = np.zeros(64, bool)
    met[[1, 7]] = True                                   # met は先頭 4 の中の開始点 1（1.2）と 7（0.8）
    m = ss.job_metrics(endpoints(losses, met))
    assert np.isclose(m["gain"], 0.2) and np.isclose(m["gain_met"], (1.2 - 0.8) / 1.2)
    assert ss.job_metrics(endpoints(losses))["gain_met"] != ss.job_metrics(endpoints(losses))["gain_met"]   # met が無ければ NaN（未定義）


def test_boundary_flag_and_invalid_endpoints():
    losses = np.full(64, 2.0)
    losses[:4] = 1.0
    ep = endpoints(losses, at_bound="tau_m:low")
    ep.loc[0, ["valid", "loss"]] = [False, np.nan]       # 無効な終点は最良に数えない
    m = ss.job_metrics(ep)
    assert m["best_sticks"] and m["loss_4"] == 1.0 and m["k"] == 3


def test_coverage_reading_thresholds_are_80_job_counts():
    assert ss.coverage_reading(4 / 80) == "4 開始点でほぼ足りている"
    assert ss.coverage_reading(5 / 80) == "一部の仕事で足りない"
    assert ss.coverage_reading(19 / 80) == "一部の仕事で足りない"
    assert ss.coverage_reading(20 / 80) == "4 開始点では足りない"


def test_bias_reading_needs_all_three_above_both_controls():
    assert ss.bias_reading(dict(main=0.3, g5=0.4, direct=0.2, oneway=0.1, kq_zero=0.05))
    assert not ss.bias_reading(dict(main=0.3, g5=0.4, direct=0.2, oneway=0.25, kq_zero=0.05))


def test_sensitivity_changes_classification_only_when_shift_is_large():
    delta = delta_matrix(-0.10)                           # 新が良い（支持）
    same = ss.classify_shifted(delta, SETS, CONFIG, 0.0, 0.01)
    assert same["base_label"] == "支持" and not same["changed_main_only"] and not same["changed_opponent_only"]
    flipped = ss.classify_shifted(delta, SETS, CONFIG, 0.0, 0.25)       # 相手だけを 0.25 良くする → ΔX = +0.15
    assert flipped["opponent_only_label"] == "悪い" and flipped["changed_opponent_only"] and not flipped["changed_main_only"]
    assert np.isclose(flipped["delta_med_opponent_only"], 0.15 + SEED_NOISE.mean())


def test_sensitivity_sign_main_better_helps_main():
    delta = delta_matrix(+0.10)                           # 新が悪い（悪い）
    out = ss.classify_shifted(delta, SETS, CONFIG, 0.25, 0.25)
    assert out["base_label"] == "悪い"
    assert out["main_only_label"] == "支持" and out["changed_main_only"]          # 新を 0.25 良くする → ΔX = −0.15
    assert out["opponent_only_label"] == "悪い" and not out["changed_opponent_only"]    # 相手を良くしても、悪いまま


def test_shift_is_improvement_direction_only():
    deltas = pd.DataFrame(dict(model="g5", **{f"d_{q}": [0.0, -0.3, 0.2, 0.0] for q in ss.X_NAMES}))
    shift = ss.shift_table(deltas).set_index("x")
    assert np.isclose(shift.loc["j", "max_shift"], 0.3) and shift.loc["j", "median_shift"] == 0.0     # 中央値は 0（良くなる向きが半数未満）
    worse_only = pd.DataFrame(dict(model="g5", **{f"d_{q}": [0.1, 0.2] for q in ss.X_NAMES}))
    assert ss.shift_table(worse_only).max_shift.eq(0.0).all()                                         # 悪くなる向きは足さない


def test_reference_is_loss_minimum_over_a3_b_and_64_and_ties_give_zero_d():
    key = dict(model="main", split_set=2, outer_fold=1, seed=1)
    rep64 = pd.DataFrame([dict(loss=1.0, **{q: 5.0 for q in ss.X_NAMES})], index=pd.MultiIndex.from_tuples([("main", 2, 1, 1)], names=["model"] + ss.KEYS))
    def ref(method, loss, x):
        return dict(dataset="fig1d", method=method, start=0, valid=True, prediction_finite=True, loss=loss, **{q: x for q in ss.X_NAMES}, **key)
    better = ss.reference_deltas(rep64, pd.DataFrame([ref("A3", 1.2, 9.0), ref("B", 0.9, 4.0)]), "fig1d").iloc[0]
    assert better.source == "B" and np.isclose(better.loss_gain, 0.1) and np.isclose(better.d_j, -1.0)
    none = ss.reference_deltas(rep64, pd.DataFrame([ref("A3", 1.2, 9.0), ref("B", 1.0, 0.0)]), "fig1d").iloc[0]      # 損失が同じなら X だけ違っても d = 0
    assert none.source == "coverage_64" and none.loss_gain == 0.0 and none.d_j == 0.0


def test_pair_matrix_orders_folds_and_seeds():
    index = pd.MultiIndex.from_tuples([("main", s, o, seed) for s in (3, 2) for o in (2, 1) for seed in (2, 1)], names=["model"] + ss.KEYS)
    rep = pd.DataFrame(dict(j=np.arange(8.0)), index=index)
    matrix, sets = ss.pair_matrix(rep, "main", "j")
    assert matrix.shape == (4, 2) and list(sets) == [2, 2, 3, 3] and matrix[0].tolist() == [7.0, 6.0]


def test_nesting_counts_violations_at_one_percent():
    metrics = pd.DataFrame([dict(model=m, split_set=2, outer_fold=1, seed=s, loss_4=l, loss_64=l)
                            for s in (1, 2) for m, l in (("main", 1.0 if s == 1 else 1.02), ("oneway", 1.0), ("kq_zero", 1.0))])
    table = ss.nesting_table(metrics).query("k == 64").set_index("opponent")
    assert table.loc["oneway", "n_violation"] == 1 and table.loc["oneway", "fraction_main_le"] == 0.5


def test_sufficiency_reading_follows_11_4_and_11_8():
    assert ss.sufficiency_reading(0, 0.8, False, False) == "足りている"
    assert ss.sufficiency_reading(2, 0.8, False, False) == "判定には足りている"
    assert ss.sufficiency_reading(0, 0.8, False, True) == "判定には足りている（最悪の場合に注意）"
    assert ss.sufficiency_reading(0, 0.8, True, True) == "足りない"
    assert ss.sufficiency_reading(0, 0.5, False, False) == "判定には足りている（k の基準を満たさない）"


def test_check_baseline_stops_when_label_differs_from_pair_judgments():
    sensitivity = pd.DataFrame([dict(panel="fig1d", rule="best_loss", stat="max", hypothesis="H1", quantity="J", base_label="支持")])
    pairs = pd.DataFrame([dict(r=3, hypothesis="H1", quantity="J", label_judge="支持")])
    ss.check_baseline(sensitivity, pairs, "best_loss", "fig1d")
    try:
        ss.check_baseline(sensitivity, pairs.assign(label_judge="保留"), "best_loss", "fig1d")
    except ValueError:
        return
    raise AssertionError("分類が違うのに止まらなかった")
