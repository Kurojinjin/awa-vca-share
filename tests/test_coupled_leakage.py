"""外側評価の記録が学習側の量に入らないことのテスト（docs/coupled/coupled_implementation_spec.md 14.3 節。合成の小さい例だけ。実データは読まない）。

方法：外側評価の記録の V・Ca の値を大きく変える（または NaN にする）入力で coupled_search.fold_data を計算し、
学習側に関わる量（ρ、E の元になる peak、A_T、分母 d・a・濃度平均、学習側の記録、内側 fold）が完全に同じで、評価平均だけが変わることを確かめる。
同じ入力で、リッジの β の選択（ridge_prediction。内側 3 fold を含む）と学習側の予測が変わらず、評価側の得点（j_v）だけが変わることも確かめる。
探索の点の選択（select_points）は外側評価の得点だけを使い、判定の fold（split_set 2〜5）は探索の fold（split_set 1）と重ならないことを、設定から確かめる。
"""
import json

import numpy as np
import pandas as pd
import pytest

from analyses.coupled_fig1d import search as cs
from awa_vca.base import data
from awa_vca.voltage import filter_readout as fr
from awa_vca.base.timebase import ALL_C

CONFIG = dict(denominators=dict(w2_coefficient=0.5, w3_ratio=100.0))
N_PER_C, N_EVAL_PER_C = 6, 2


def synthetic_loaded(seed: int = 0) -> tuple:
    """covariation.load() と同じ形 (v, ca, log10_c, ids)。濃度ごとに学習 6 記録（10⁻⁹ は 3）と評価 2 記録。応答は刺激の間（フレーム 200〜399）の矩形に濃度の大きさ、雑音つき。"""
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    shape = ((t >= 200) & (t < 400)).astype(float)
    log10_c, role = [], []
    for c in ALL_C:
        n_train = 3 if c == -9 else N_PER_C
        log10_c += [c] * (n_train + N_EVAL_PER_C)
        role += ["outer_train"] * n_train + ["outer_eval"] * N_EVAL_PER_C
    log10_c = np.array(log10_c)
    amplitude = (log10_c + 10.0)[:, None] * 0.5
    v = amplitude * shape + rng.normal(scale=0.1, size=(len(log10_c), 600))
    ca = amplitude * 2.0 * shape - 0.01 * t[None, :] + rng.normal(scale=0.1, size=(len(log10_c), 600))
    ids = [f"r{i:02d}" for i in range(len(log10_c))]
    return v, ca, log10_c, ids, role


def synthetic_split(ids: list, role: list, log10_c: np.ndarray) -> pd.DataFrame:
    """select_split の返り値と同じ列。外側学習の記録は、濃度ごとに内側 fold を 1・2・3 の順に割り当てる。"""
    inner, counter = [], {}
    for rid, r, c in zip(ids, role, log10_c):
        if r == "outer_train":
            counter[c] = counter.get(c, 0) + 1
            inner.append(float((counter[c] - 1) % 3 + 1))
        else:
            inner.append(np.nan)
    return pd.DataFrame(dict(split_set=1, outer_fold=1, pair_id=ids, role=role, inner_fold=inner))


def fold_for(v: np.ndarray, ca: np.ndarray, log10_c: np.ndarray, ids: list, role: list) -> dict:
    return cs.fold_data(synthetic_split(ids, role, log10_c), (v, ca, log10_c, ids), CONFIG)


def disturbed(kind: str) -> tuple:
    """外側評価の記録の V・Ca だけを変えた入力 (v, ca, log10_c, ids, role)。large は大きな値を足す、nan は NaN にする。"""
    v, ca, log10_c, ids, role = synthetic_loaded()
    evaluation = np.array(role) == "outer_eval"
    v, ca = v.copy(), ca.copy()
    if kind == "large":
        v[evaluation] = v[evaluation] * 50.0 + 1000.0
        ca[evaluation] = ca[evaluation] * -30.0 - 500.0
    else:
        v[evaluation], ca[evaluation] = np.nan, np.nan
    return v, ca, log10_c, ids, role


def assert_same(a, b) -> None:
    """dict・配列・数の入れ子が完全に同じ（浮動小数点の配列は NaN が同じ位置にあれば同じ）。"""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    else:
        x, y = np.asarray(a), np.asarray(b)
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f")


@pytest.mark.parametrize("kind", ["large", "nan"])
def test_evaluation_records_do_not_enter_training_quantities(kind):
    base = fold_for(*synthetic_loaded())
    changed = fold_for(*disturbed(kind))
    for key in ("rho", "peak", "a_t", "records", "train_c", "inner", "scales"):          # ρ・E の元（peak）・A_T・学習側の記録・内側 fold・分母 d・濃度平均
        assert_same(base[key], changed[key])
    assert not np.array_equal(base["eval_mean"]["v"], changed["eval_mean"]["v"], equal_nan=True)   # 評価平均は変わる（検査が空でないことの確認）
    assert not np.array_equal(base["eval_mean"]["ca"], changed["eval_mean"]["ca"], equal_nan=True)


def test_beta_selection_and_training_prediction_ignore_evaluation_records():
    base, changed = fold_for(*synthetic_loaded()), fold_for(*disturbed("large"))
    features = np.array([fr.filter_bank(data.stimulus(c), fr.time_constants(8, 0.05, 50.0)) for c in ALL_C])
    for target in ("v", "ca"):
        prediction, beta = cs.ridge_prediction(features, base, target)
        prediction_changed, beta_changed = cs.ridge_prediction(features, changed, target)
        assert beta == beta_changed and np.array_equal(prediction, prediction_changed)    # 内側 3 fold を含む β の選択と予測は同じ
    scores, scores_changed = cs.score_row(prediction, prediction, base), cs.score_row(prediction, prediction, changed)
    assert scores["train_j_v"] == scores_changed["train_j_v"] and scores["train_j_ca"] == scores_changed["train_j_ca"]
    assert scores["j_v"] != scores_changed["j_v"]                                            # 評価側の得点だけが変わる


def test_selection_uses_only_evaluation_scores_of_search_folds():
    with open("configs/coupled_search.json") as f:
        search = json.load(f)
    with open("configs/coupled_judgment.json") as f:
        judgment = json.load(f)
    assert search["split_set"] not in judgment["judge_split_sets"]                         # 判定の fold は、探索の選択に使った fold を含まない
    rows = [dict(group="g", point=p, model="main", j_v=jv, j_ca=jc, train_j_v=tv, train_j_ca=tc) for p, jv, jc, tv, tc in [("a", 1.0, 1.0, 9.0, 9.0), ("b", 0.5, 0.5, 0.0, 9.0)]]
    base = cs.select_points(pd.DataFrame(rows), 1)[1]
    flipped = [dict(row, train_j_v=row["train_j_ca"], train_j_ca=row["train_j_v"] + 100.0) for row in rows]
    assert base.point.tolist() == ["b"] == cs.select_points(pd.DataFrame(flipped), 1)[1].point.tolist()   # 学習側の得点を変えても選ばれる点は同じ
