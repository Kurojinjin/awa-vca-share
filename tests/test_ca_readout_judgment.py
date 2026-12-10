"""analyses/readout_stage3/judgment.py の判定の部品のテスト（合成の配列だけ。実データは読まない）。計画 第 4 版 5.1 節・5.3 節。"""
import json

import numpy as np

from analyses.readout_stage3 import judgment as rj

with open("configs/coupled_judgment.json") as f:
    CONFIG = json.load(f)
SETS = np.repeat([1, 2, 3, 4, 5], 4)
JUDGE = SETS >= 2
RNG = np.random.default_rng(20261207)


def errors(shift: float) -> tuple:
    """main の e₅₀ ≈ +1 s（遅すぎ）、新は shift だけ |e₅₀| を変える。seed の揺れは 0.02 s。(20, 5)。"""
    e_main = 1.0 + RNG.normal(0, 0.02, (20, 5))
    return e_main + shift + RNG.normal(0, 0.02, (20, 5)), e_main


def test_cell_values_rules():
    e_new = np.array([[0.5, np.nan, 0.2, np.nan]])
    e_main = np.array([[-1.0, 0.3, np.nan, np.nan]])
    delta, status = rj.cell_values(e_new, e_main, np.array([True]))
    assert delta[0, 0] == -0.5 and delta[0, 1] == np.inf and np.isnan(delta[0, 2]) and np.isnan(delta[0, 3])
    assert status.tolist() == [["both", "new_missing", "main_missing", "both_missing"]]
    _, status = rj.cell_values(e_new, e_main, np.array([False]))
    assert (status == "obs_missing").all()


def test_time_condition_closer_farther_and_null():
    obs = np.ones(20, bool)
    assert rj.time_condition(*errors(-0.3), obs, SETS, JUDGE, CONFIG)["label"] == "近づいた"
    assert rj.time_condition(*errors(+0.3), obs, SETS, JUDGE, CONFIG)["label"] == "遠ざかった"
    assert rj.time_condition(*errors(0.0), obs, SETS, JUDGE, CONFIG)["label"] in ("保留", "区別できない")


def test_new_missing_counts_as_loss_and_exclusions_make_incomparable():
    obs = np.ones(20, bool)
    e_new, e_main = errors(-0.3)
    e_new[:, :3] = np.nan                                     # 新だけ未算出が各 fold で 3/5 → fold の中央値は +∞（負け）
    assert rj.time_condition(e_new, e_main, obs, SETS, JUDGE, CONFIG)["label"] == "遠ざかった"
    e_new, e_main = errors(-0.3)
    e_main[4:8, :] = np.nan                                   # main だけ未算出の判定 fold が 4 → 使える fold 12 < 14
    assert rj.time_condition(e_new, e_main, obs, SETS, JUDGE, CONFIG)["label"] == "比較不能"
    e_new, e_main = errors(-0.3)
    e_main[4:20, 0:2] = np.nan                                # 除外 32 セル > 16（fold は 3/5 で使える）
    out = rj.time_condition(e_new, e_main, obs, SETS, JUDGE, CONFIG)
    assert out["n_usable_folds"] == 16 and out["label"] == "比較不能"


def test_panel_time_and_classify_rows():
    assert rj.panel_time(["近づいた", "近づいた"]) == "満たす"
    assert rj.panel_time(["近づいた", "遠ざかった"]) == "悪い"
    assert rj.panel_time(["近づいた", "比較不能"]) == "比較不能"
    assert rj.panel_time(["近づいた", "保留"]) == "満たさない"
    c = rj.classify
    assert c(True, "満たす", "支持", "保留", "保留") == "評価困難"
    assert c(False, "比較不能", "支持", "保留", "保留") == "評価困難"
    assert c(False, "満たす", "支持", "保留", "保留") == "Ca の波形・立ち上がりの改善が基準を満たした"
    assert c(False, "満たす", "保留", "保留", "保留") == "立ち上がりのみ改善"
    assert c(False, "満たす", "悪い", "保留", "保留") == "改善に伴うトレードオフ"      # Ca の中のトレードオフ
    assert c(False, "満たさない", "支持", "保留", "保留") == "Ca の誤差のみ改善"
    assert c(False, "悪い", "支持", "保留", "保留") == "改善に伴うトレードオフ"        # 時間が悪い
    assert c(False, "満たす", "支持", "悪い", "保留") == "改善に伴うトレードオフ"      # V が悪い
    assert c(False, "満たす", "保留", "保留", "悪い") == "改善に伴うトレードオフ"
    assert c(False, "満たさない", "保留", "保留", "保留") == "一貫した改善を確認できず"
    assert c(False, "悪い", "保留", "保留", "保留") == "一貫した改善を確認できず"
