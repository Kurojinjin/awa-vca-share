"""awa_vca の Ca の段階 A の入力・採点（ca_stage_a_inputs・ca_stage_a_scoring）のテスト。合成の入力だけ（実データの Ca・外側評価の Ca は読まない）。

確かめること：状態の sha256・凍結の manifest の不一致で止まること、採点の窓・分類（直接 − ゲートつきの対だけに当たること）、直接 Ca の予測が観測・摂動の腕で共有されること。
"""
import json

import numpy as np
import pytest

from awa_vca.calcium import data as cd
from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.calcium import stage_a_inputs as inp
from awa_vca.calcium import stage_a_scoring as sc
from awa_vca.base import data
from awa_vca.record_cv import tasks as rct

CONCENTRATIONS = [-9, -8, -7, -6, -5]
EVAL_COUNTS = [2, 4, 4, 2, 4]


def fake_refit_folder(tmp_path) -> tuple:
    """腕 A・B・D1 の凍結の記録（models.json・config.json・tasks/<task>/result.json、状態の sha256）を持つ小さい refit フォルダ。"""
    folder = tmp_path / "refit"
    (folder / "frozen").mkdir(parents=True)
    spec = dict(n_upstream=5, n_voltage=5, density=1.0, spectral_radius=0.9)
    phi = dict(A=dict(h=0, alpha=0.2, input_scale=0.1), D1=dict(h=1, alpha=0.3, input_scale=0.2),
               B=dict(h=2, alpha=None, input_scale=0.1, alpha_s=0.2, alpha_v=0.5, inter_scale=0.3))
    tasks = dict(A="ac:A", B="b", D1="d1_select:h1:b0")
    (folder / "frozen" / "models.json").write_text(json.dumps({arm: dict(phi=phi[arm], task=tasks[arm]) for arm in phi}))
    (folder / "freeze_manifest.json").write_text(json.dumps({"files": {"frozen/models.json": data.file_sha256(str(folder / "frozen" / "models.json"))}}))
    (folder / "config.json").write_text(json.dumps(dict(upstream=dict(matrix_seed=3, n=6, density=0.5, spectral_radius=0.9), log10_concentrations=CONCENTRATIONS,
                                                       candidates=dict(beta_main=np.geomspace(1e-12, 1e5, 35).tolist(), two_stage=spec))))
    shas = dict(A=rct.state_sha256(rct.single_states(3, 6, 0.5, 0.9, 0.2, 0.1, CONCENTRATIONS)),
                D1=rct.state_sha256(rct.single_states(3, 6, 0.5, 0.9, 0.3, 0.2, CONCENTRATIONS)),
                B=rct.state_sha256(rct.two_stage_states(3, spec, 0.2, 0.5, 0.1, 0.3, CONCENTRATIONS)))
    for arm, task in tasks.items():
        (folder / "tasks" / task).mkdir(parents=True)
        (folder / "tasks" / task / "result.json").write_text(json.dumps({"state_sha256": shas[arm]}))
    return folder, shas, tasks


def test_upstream_state_sha256_is_checked_for_every_arm(tmp_path):
    folder, shas, tasks = fake_refit_folder(tmp_path)
    for arm in ("A", "B", "D1"):
        states = inp.upstream_states(str(folder), arm, CONCENTRATIONS)
        assert states["state_sha256"] == shas[arm] and states["x"].shape == (5, 600, 5 if arm == "B" else 6) and len(states["betas"]) == 35
    for arm in ("A", "B", "D1"):
        (folder / "tasks" / tasks[arm] / "result.json").write_text(json.dumps({"state_sha256": "0" * 64}))
        with pytest.raises(ValueError, match="sha256 が記録と違う"):
            inp.upstream_states(str(folder), arm, CONCENTRATIONS)
    (folder / "frozen" / "models.json").write_text("{}")
    with pytest.raises(ValueError, match="凍結のファイルが manifest と違う"):
        inp.upstream_states(str(folder), "A", CONCENTRATIONS)


def test_frozen_prediction_file_is_checked_against_the_freeze_manifest(tmp_path):
    folder = tmp_path / "refit"
    (folder / "frozen").mkdir(parents=True)
    np.savez(folder / "frozen" / "predictions.npz", A=np.zeros((5, 600)))
    (folder / "freeze_manifest.json").write_text(json.dumps({"files": {"frozen/predictions.npz": data.file_sha256(str(folder / "frozen" / "predictions.npz"))}}))
    assert cd.checked_frozen(str(folder), "predictions.npz")
    np.savez(folder / "frozen" / "predictions.npz", A=np.ones((5, 600)))
    with pytest.raises(ValueError, match="凍結のファイルが manifest と違う"):
        cd.checked_frozen(str(folder), "predictions.npz")


def test_agreement_categories_follow_section_8_2():
    def result(label, mean, n_front, n_back):
        return dict(label=label, mean_delta=mean, n_front=n_front, n_back=n_back)
    strong = {arm: result(cps.FRONT_LOWER, -0.1, 18, 2) for arm in sc.MODEL_ARMS}
    assert sc.agreement(strong)["category"] == sc.STRONG and sc.agreement(strong)["n_directional"] == 5
    same = dict(strong, B=result(cps.NO_DIRECTION, -0.01, 12, 8))
    assert sc.agreement(same)["category"] == sc.SAME and sc.agreement(same)["n_directional"] == 4          # 各腕が「向きなし」でも当たりうる
    no_majority = dict(strong, D1=result(cps.NO_DIRECTION, -0.01, 10, 10))
    assert sc.agreement(no_majority)["category"] == sc.DIVERGENT                                                # 多数側なしの腕がある
    opposite = dict(strong, D2=result(cps.BACK_LOWER, 0.1, 2, 18))
    assert sc.agreement(opposite)["category"] == sc.DIVERGENT
    mean_opposite = dict(strong, B=result(cps.NO_DIRECTION, 0.01, 12, 8))
    assert sc.agreement(mean_opposite)["category"] == sc.DIVERGENT                                              # 平均の符号と多数側が食い違う


# ---------------------------------------------------------------- 採点の道具
def test_score_rows_compute_the_window_metrics():
    t = np.arange(600)
    target = dict(mean=np.zeros((5, 600)), sigma2=np.ones(5), n=np.array(EVAL_COUNTS))
    prediction = np.zeros((5, 600))
    prediction[:, 300] = 2.0                                                  # 刺激中（200〜399）の 1 フレームだけ 2
    d = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    fold, by_c = sc.score_rows("main:A:linear", prediction, target, d, CONCENTRATIONS)
    assert fold["row"] == "main" and fold["arm"] == "A" and fold["candidate"] == "linear"
    assert fold["j"] == pytest.approx(np.mean(4.0 / 400 / d ** 2)) and fold["q_after"] == 0.0 and fold["q_stimulus"] == pytest.approx(np.mean(4.0 / 200 / d ** 2))
    assert fold["j_full"] == pytest.approx(np.mean(4.0 / 600 / d ** 2)) and fold["mse"] == pytest.approx(4.0 / 400)
    q = 4.0 / 400 / d ** 2
    assert fold["j_without_-9"] == pytest.approx(np.mean(q[1:])) and fold["j_without_-8"] == pytest.approx(np.mean(np.delete(q, 1)))
    assert by_c[1]["noise_floor"] == pytest.approx(1.0 / 4) and by_c[0]["m_main"] == pytest.approx(4.0 / 400)
    assert sc.parse_key("reference:zero") == ("reference", "-", "zero")
    with pytest.raises(ValueError, match="行:腕:候補"):
        sc.parse_key("a:b")
    with pytest.raises(ValueError, match="形か値が不正"):
        sc.window_mse(np.zeros((5, 600)), np.zeros((4, 600)), sc.WINDOWS["main"])
    assert t.shape == (600,)


def test_direct_predictions_are_shared_by_the_observation_and_perturbation_arms():
    assert [sc.source_arm(arm, "direct") for arm in ("A", "B", "D1", "D2", "obs_mean", "obs_records", "A_amp0.8")] == ["A", "B", "D1", "D2", "A", "A", "A"]
    assert sc.source_arm("obs_mean", "gated") == "obs_mean"
