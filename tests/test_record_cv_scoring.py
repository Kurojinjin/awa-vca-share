"""awa_vca/record_cv_scoring.py の式と、record_cv_aggregate.py の対象・選択の規則のテスト。合成の小さい例で、手計算の数値と照合する。

手計算の例（濃度 2 つ、窓 W = フレーム 200〜599 の中だけ値を決め、窓の外は大きい値にして使われないことも確かめる）：
    fold 1：ŷ = (2, −1)、ȳ_V = (0.5, 1)、d = (3, 2)  →  M = (2.25, 4)、Q = (0.25, 1)、fold の得点 0.625
    fold 2：Q = (0.5, 0.5) → 0.5、fold 3：Q = (1, 2) → 1.5   →  J_sel = (0.625 + 0.5 + 1.5)/3 = 0.875
"""
import numpy as np
import pytest

import record_cv_aggregate as agg
from awa_vca import record_cv_scoring as rs

PRED_OUTSIDE = 1e6


def window_array(values: list) -> np.ndarray:
    """(C, 600)：窓 W の中は values[c]（定数）、窓の外は大きい値（使われれば結果が変わる）。"""
    out = np.full((len(values), 600), PRED_OUTSIDE)
    out[:, 200:600] = np.array(values)[:, None]
    return out


def test_m_q_n_and_record_mse_by_hand():
    prediction, mean, d = window_array([2.0, -1.0]), window_array([0.5, 1.0]), np.array([3.0, 2.0])
    m = rs.window_mse(prediction, mean)
    np.testing.assert_allclose(m, [2.25, 4.0], rtol=0, atol=1e-15)                 # (2 − 0.5)² = 2.25、(−1 − 1)² = 4
    np.testing.assert_allclose(rs.normalized_mse(m, d), [0.25, 1.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(rs.normalized_rmse(m, d), [0.5, 1.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(rs.record_mse(m, np.array([1.0, 0.25])), [3.25, 4.25], rtol=0, atol=1e-15)
    assert rs.fold_score(np.array([0.25, 1.0])) == 0.625


def test_time_varying_error_uses_mean_over_the_window_only():
    prediction, mean = window_array([0.0]), window_array([0.0])
    prediction[0, 200:600] = np.where(np.arange(400) % 2 == 0, 1.0, -1.0)           # 誤差 ±1 → M = 1
    prediction[0, 200:300] += 2.0                                                    # 前半 100 フレームは誤差 3 か 1 → (9 + 1)/2 = 5 が 100 フレーム
    m = rs.window_mse(prediction, mean)
    assert m[0] == pytest.approx((100 * 5.0 + 300 * 1.0) / 400)


def test_selection_score_averages_classes_equally_then_folds():
    q = np.array([[0.25, 1.0], [0.5, 0.5], [1.0, 2.0]])
    assert rs.selection_score(q) == pytest.approx(0.875)
    assert [rs.fold_score(row) for row in q] == [0.625, 0.5, 1.5]
    with pytest.raises(ValueError, match="非有限"):
        rs.selection_score(np.array([[0.25, np.nan]]))
    with pytest.raises(ValueError, match="非有限"):
        rs.normalized_mse(np.array([1.0, np.inf]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="非有限"):
        rs.window_mse(np.full((1, 600), np.nan), np.zeros((1, 600)))


def test_means_and_within_variance_by_hand():
    records = np.zeros((4, 600))
    records[0, 200:600], records[1, 200:600] = 3.0, 1.0                              # 濃度 −9：平均 2、σ² = 1
    records[2, 200:600], records[3, 200:600] = 5.0, 5.0                              # 濃度 −5：平均 5、σ² = 0
    log10_c = np.array([-9, -9, -5, -5])
    mean = rs.concentration_means(records, log10_c, [-9, -5])
    assert mean[0, 300] == 2.0 and mean[1, 300] == 5.0
    np.testing.assert_allclose(rs.within_variance(records, log10_c, [-9, -5], mean), [1.0, 0.0])
    with pytest.raises(ValueError, match="記録の無い濃度"):
        rs.concentration_means(records, log10_c, [-9, -7, -5])


def test_choose_largest_beta_then_smallest_index_among_equivalent():
    rows = [dict(index=0, beta=1e-4, j_sel=1.0, eligible=True, reason=""), dict(index=1, beta=1e-2, j_sel=1.0 + 5e-13, eligible=True, reason=""),
            dict(index=2, beta=1.0, j_sel=1.5, eligible=True, reason=""), dict(index=3, beta=1e5, j_sel=0.5, eligible=False, reason="対象外")]
    chosen = rs.choose(rows, 1e-12, 1e-9)
    assert (chosen["status"], chosen["index"], chosen["tie"], chosen["tied"], chosen["n_eligible"]) == ("選択", 1, True, [0, 1], 3)     # 絶対 5e-13 ≤ 1e-12 は同値
    rows[1]["j_sel"] = 1.0 + 5e-12                                                    # 絶対 5e-12 > 1e-12、相対 5e-12 < 1e-9 → max(1e-12, 1e-9·1) = 1e-9 以下で同値
    assert rs.choose(rows, 1e-12, 1e-9)["index"] == 1
    rows[1]["j_sel"] = 1.0 + 5e-9                                                     # 相対 5e-9 > 1e-9：同値でない
    chosen = rs.choose(rows, 1e-12, 1e-9)
    assert chosen["index"] == 0 and chosen["tie"] is False
    same_beta = [dict(index=5, beta=1.0, j_sel=2.0, eligible=True, reason=""), dict(index=2, beta=1.0, j_sel=2.0, eligible=True, reason="")]
    assert rs.choose(same_beta, 1e-12, 1e-9)["index"] == 2                            # β が同じなら番号の小さい方


def test_choose_without_eligible_candidates_records_no_selection_and_reasons():
    rows = [dict(index=i, beta=1.0, j_sel=None, eligible=False, reason="fold 1 = 無効") for i in range(3)] + [dict(index=3, beta=1.0, j_sel=None, eligible=False, reason="fold 2 = 未達のみ")]
    chosen = rs.choose(rows, 1e-12, 1e-9)
    assert chosen == dict(n_candidates=4, n_eligible=0, status=rs.NO_SELECTION, reasons={"fold 1 = 無効": 3, "fold 2 = 未達のみ": 1})


def test_d_eligibility_requires_all_three_folds():
    assert rs.main_eligibility(["最適化解", "特殊解", "最適化解"]) == (True, "")
    eligible, reason = rs.main_eligibility(["最適化解", "未達のみ", "特殊解"])
    assert not eligible and "fold 2 = 未達のみ" in reason
    assert not rs.main_eligibility(["無効", "特殊解", "特殊解"])[0]
    assert rs.sensitivity_eligibility(["未達のみ", "特殊解", "最適化解"]) == (True, "")                    # 感度の版は有効・未達を含める
    assert not rs.sensitivity_eligibility(["無効", "特殊解", "特殊解"])[0]


def d_candidate(model, index, beta, q, labels):
    return agg.candidate(model, index, q, labels, h=0, beta_index=index, beta=beta)


def test_ineligible_d_candidate_is_not_averaged_over_scoreable_folds():
    """3 fold の全てで採点できる代表解が無ければ、J_sel は付けず（採点できる fold だけの平均にしない）、選択の対象外。"""
    q = [np.array([0.1, 0.1]), np.array([0.1, 0.1]), np.array([0.1, 0.1])]           # 未達のみの fold の予測も採点してある（診断用）が、対象外
    partial = agg.evaluate(d_candidate("D1", 0, 1e-2, q, ["最適化解", "最適化解", "未達のみ"]))
    assert partial["eligible"] is False and partial["j_sel"] is None and "fold 3 = 未達のみ" in partial["reason"]
    unscored = agg.evaluate(d_candidate("D1", 1, 1.0, [q[0], q[1], None], ["最適化解", "特殊解", "無効"]))
    assert unscored["eligible"] is False and unscored["j_sel"] is None
    good = agg.evaluate(d_candidate("D1", 2, 1e-4, [np.array([0.3, 0.5]), np.array([0.2, 0.2]), np.array([0.4, 0.4])], ["特殊解", "最適化解", "特殊解"]))
    assert good["eligible"] and good["j_sel"] == pytest.approx((0.4 + 0.2 + 0.4) / 3)


def test_selection_includes_special_solution_representatives():
    """代表解が特殊解の fold を含む候補も、全 fold で最適化解か特殊解なら対象になり、J_sel が最小なら選ばれる。"""
    cands = [agg.evaluate(d_candidate("D1", 0, 1e-2, [np.array([0.5, 0.5])] * 3, ["最適化解"] * 3)),
             agg.evaluate(d_candidate("D1", 1, 1e-4, [np.array([0.2, 0.2])] * 3, ["特殊解", "特殊解", "最適化解"])),
             agg.evaluate(d_candidate("D1", 2, 1.0, [np.array([0.1, 0.1])] * 3, ["最適化解", "最適化解", "未達のみ"]))]
    cfg = dict(objective=dict(eps_abs=1e-12, eps_rel=1e-9), candidates=dict(beta_main=[1.0] * 35, beta_d=[1e-4, 1e-2, 1.0], g_v=[1.0] * 9))
    entry = agg.selection_entry("D1", cands, cfg)
    assert entry["status"] == "選択" and entry["index"] == 1 and entry["n_eligible"] == 2 and entry["beta"] == 1e-4
    all_out = agg.selection_entry("D1", [cands[2]], cfg)
    assert all_out["status"] == rs.NO_SELECTION and all_out["n_eligible"] == 0           # 全候補が対象外 → 選択不能（別の規則に切り替えない）


def test_sensitivity_candidate_uses_its_own_rule_and_is_reported_separately():
    q = [np.array([0.1, 0.1])] * 3
    sens = agg.evaluate(d_candidate("D1_sens", 0, 1e-2, q, ["代表解あり", "代表解あり", "代表解あり"]))
    assert sens["eligible"] and sens["j_sel"] == pytest.approx(0.1)
    assert not agg.evaluate(d_candidate("D1_sens", 0, 1e-2, [q[0], q[1], None], ["代表解あり", "代表解あり", "無効"]))["eligible"]


def test_closed_form_candidates_are_always_eligible_and_use_all_folds():
    cand = agg.evaluate(agg.candidate("A", 0, np.array([[0.25, 1.0], [0.5, 0.5], [1.0, 2.0]]), beta_index=0, beta=1.0, h=0))
    assert cand["eligible"] and cand["j_sel"] == pytest.approx(0.875)
    rows = agg.score_rows(cand, [-9, -5])
    assert [r["fold"] for r in rows] == [1, 2, 3] and rows[0]["q_-9"] == 0.25 and rows[2]["fold_j"] == 1.5 and rows[0]["j_sel"] == cand["j_sel"]
