"""ca_stage_a.py・ca_stage_a_score.py・awa_vca/ca_stage_a*.py（Ca 計画の段階 A）のテスト。合成の入力だけ（実データの Ca・外側評価の Ca は読まない）。

確かめること：計画書（付録 D を含む）・境界・摂動・固定の表・凍結 V̂・状態の sha256 の不一致で止まること、凍結の段が外側評価の Ca を読まないこと（外側評価の Ca の列を
読めない文字列にした合成の世界で動く）、直接 Ca の β の内側選択が direct_ca_inner の関数と record_cv_objective.denominators を通ること（V̂ を引数に持たない）、
採点の段が台帳の不一致で外側評価の Ca を読む前に止まること、resume で結果が変わらないこと、分類が直接 − ゲートつきの対だけに当たること、
合成の小さいデータで凍結から採点まで通ること、時間測定の見込みの式。
"""
import copy
import inspect
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import threadpoolctl

import ca_prior_sensitivity as run05
import ca_stage_a as script
import ca_stage_a_score as score_script
from awa_vca import ca_data as cd
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import ca_stage_a as sa
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import ca_stage_a_scoring as sc
from awa_vca import data
from awa_vca import direct_ca_inner as dci
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_tasks as rct
from tests import record_cv_fixtures as fx
from tests.test_ca_prior_sensitivity import synthetic_voltage, write_calcium
from tests.test_ca_prior_sensitivity_v4 import synthetic_fold as base_fold, toy_direct_problem

CONCENTRATIONS = [-9, -8, -7, -6, -5]
EVAL_COUNTS = [2, 4, 4, 2, 4]
CONFIG_PATH = "configs/ca_stage_a.json"
SMALL_ARMS = ["A", "B", "D1", "D2", "obs_mean", "obs_records", "A_amp0.8"]
SMALL_ROWS = ["main", "tau_k_0.2", "wide_bounds", "fixed"]


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    with threadpoolctl.threadpool_limits(1):
        yield


# ---------------------------------------------------------------- 合成の入力
def small_config(arms: list = SMALL_ARMS, rows: list = SMALL_ROWS) -> dict:
    """本番の設定を小さくしたもの（開始点 2、max_nfev 8、腕・行を絞る）。"""
    config = script.load_config(CONFIG_PATH)
    config = copy.deepcopy(config)
    config["starts"]["n_starts"] = 2
    config["fit"].update(max_nfev=8)
    config["fit"]["continuation"]["max_nfev"] = 8
    config["arms"] = list(arms)
    config["rows"] = {name: config["rows"][name] for name in rows}
    return config


def stage_fold(seed: int = 1, outer_fold: int = 1) -> dict:
    """read_fold_inputs の返り値と同じ形の合成の fold（小さい上流 P = 6）。境界は本番の fold 1-1 の設定ファイル（読むだけ）。"""
    base = base_fold(seed, outer_fold)
    v, rng = synthetic_voltage(), np.random.default_rng(seed + 100)
    v_hat = {"A": v, "B": 1.2 * v, "C": 1.05 * v, "D1": 0.9 * v, "D2": 1.1 * v}
    states = {arm: dict(x=rct.single_states(3 + i, 6, 0.5, 0.9, 0.2, 0.1, CONCENTRATIONS), state_sha256="s", phi=dict(h=i), betas=base["betas"]) for i, arm in enumerate(v_hat)}
    log10_c = base["log10_c"]
    train_v = np.array([v[CONCENTRATIONS.index(int(c))] for c in log10_c]) + 0.05 * rng.standard_normal((48, 600))
    eval_log10_c = np.repeat(np.array(CONCENTRATIONS, dtype=float), [2, 4, 4, 2, 4])
    eval_v = np.array([v[CONCENTRATIONS.index(int(c))] for c in eval_log10_c]) + 0.02 * rng.standard_normal((16, 600))
    observed = dict(train=train_v, train_log10_c=log10_c, train_ids=base["ids"], evaluation=eval_v, evaluation_log10_c=eval_log10_c,
                    evaluation_mean=np.array([eval_v[eval_log10_c == c].mean(axis=0) for c in CONCENTRATIONS]), evaluation_columns={})
    with open("configs/ca_bounds_v4/1-1.json") as f:
        bounds = json.load(f)["candidates"]
    return dict(split_set=1, outer_fold=outer_fold, ids=base["ids"], records=base["records"], log10_c=log10_c, baseline=base["baseline"], columns={}, v_hat=v_hat, states=states,
                observed=observed, inner=base["inner"], bounds=bounds, separation=dict(eval_columns_read=0, n_ids_read=48), n_eval=base["n_eval"],
                frozen={arm: dict(path="p", sha256="s") for arm in v_hat}, refit_folder="r")


def fixing_for(outer_fold: int = 1) -> dict:
    return {(1, outer_fold, "linear"): [], (1, outer_fold, "gated"): ["tau_c"], (1, outer_fold, "exp"): ["s_e"]}


def run_tiny_fold(config: dict, seed: int = 1, outer_fold: int = 1) -> dict:
    fold = stage_fold(seed, outer_fold)
    ctx = sa.fold_context(fold, config, inp.load_perturbations(config), fixing_for(outer_fold))
    return dict(sa.collect(sa.fold_steps(ctx)), info=sa.fold_info(fold))


def drop_seconds(rows: list) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.drop(columns=[c for c in frame.columns if c == "seconds"])


def same_results(a: dict, b: dict) -> None:
    assert a["units"] == b["units"] and sorted(a["predictions"]) == sorted(b["predictions"])
    for key in a["predictions"]:
        np.testing.assert_array_equal(a["predictions"][key], b["predictions"][key])
    for name in a["tables"]:
        pd.testing.assert_frame_equal(drop_seconds(a["tables"][name]), drop_seconds(b["tables"][name]))


@pytest.fixture(scope="module")
def tiny():
    config = small_config()
    return config, run_tiny_fold(config)


# ---------------------------------------------------------------- 計画書・境界・摂動・固定の表の照合
def test_plan_sha_mismatch_stops_the_run(tmp_path):
    config = script.load_config(CONFIG_PATH)
    record = inp.plan_record(config)
    assert set(record) == {"v35", "v4", "appendix", "appendix_b", "appendix_c", "appendix_d", "appendix_e"}
    assert record["appendix_d"]["sha256"] == "49b3da7abbc127632b18e3d477bd0d3f44e0822fbe8dfec9821b2517ac583192"
    assert record["v4"]["sha256"] == "ebaca1ff70b7128bca9522ccf5c8230cbdbe13be49a52d9469d73285074401a6"
    altered = tmp_path / "plan.md"
    altered.write_text("変えた計画書")
    for name in ("v4", "appendix", "appendix_b", "appendix_c", "appendix_d", "appendix_e"):
        wrong = copy.deepcopy(config)
        wrong["plans"][name] = str(altered)
        with pytest.raises(ValueError, match="固定の値と違う"):
            inp.plan_record(wrong)
        with pytest.raises(ValueError, match="固定の値と違う"):
            script.run_info(wrong, CONFIG_PATH)
    changed_v35 = copy.deepcopy(config)
    changed_v35["plans"]["v35"] = str(altered)
    assert inp.plan_record(changed_v35)["v35"]["sha256"] == data.file_sha256(str(altered))          # 第 3.5 版は記録するだけ


def test_run_info_records_plans_deviation_scoring_code_and_seeds():
    config = script.load_config(CONFIG_PATH)
    info = script.run_info(config, CONFIG_PATH)
    assert set(script.SCORE_CODE_FILES) <= set(info["sha256"]) and "ca_stage_a_score.py" in info["sha256"] and len(info["git"]["head"]) == 40
    assert info["starts"]["seed"] == 20261129 and info["max_nfev"] == 800 and config["starts"]["n_starts"] == 16
    assert "内側 V̂" in info["deviations"][0]["item"] and "β だけ" in info["deviations"][0]["reason"]
    assert info["inputs_sha256"]["perturbation"] == "04bde11accb2c4494af1549018199b424f16bd144f7b090a2b12448eb62f8927"


def test_bounds_perturbation_and_fixing_are_checked_against_their_sha256(tmp_path):
    config = script.load_config(CONFIG_PATH)
    assert len(inp.bounds_listing(config)) == 20 and set(inp.load_bounds(config, 1, 1)) == {"linear", "gated", "exp"}
    assert len(inp.load_perturbations(config)) == 4 and len(inp.load_fixing(config)) == 60
    folder = tmp_path / "bounds"
    shutil.copytree(config["bounds"]["folder"], folder)
    moved = copy.deepcopy(config)
    moved["bounds"]["folder"] = str(folder)
    assert inp.load_bounds(moved, 2, 3)
    (folder / "2-3.json").write_text((folder / "2-3.json").read_text().replace('"main"', '"main "', 1))
    with pytest.raises(ValueError, match="sha256 が設定の値と違う"):
        inp.load_bounds(moved, 2, 3)
    (folder / "manifest.json").write_text((folder / "manifest.json").read_text() + " ")
    with pytest.raises(ValueError, match="sha256 が設定の値と違う"):
        inp.bounds_listing(moved)
    for key, loader in (("perturbation", inp.load_perturbations), ("fixing", inp.load_fixing)):
        wrong = copy.deepcopy(config)
        wrong[key]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="sha256 が設定の値と違う"):
            loader(wrong)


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


# ---------------------------------------------------------------- 外側評価の Ca を読まない
@pytest.fixture(scope="module")
def garbage_world(tmp_path_factory):
    """外側評価（fold 1-1）の Ca の列を、読めば止まる文字列にした合成の世界。V の列は全て有効（外側評価の V は読んでよい）。"""
    folder = str(tmp_path_factory.mktemp("world"))
    fx.make_world(folder, garbage_eval=False)
    recordings = os.path.join(folder, "recordings.csv")
    write_calcium(folder, recordings)
    pairs = rd.pair_table(recordings)
    splits = rd.load_splits(os.path.join(folder, "record_cv", "splits.csv"))
    split = rd.select_split(splits, 1, 1)
    rows = pairs.set_index("recording_id")
    for rid in split[split.role == rd.OUTER_EVAL].pair_id:
        path, column = rows.loc[rid].ca_file, int(rows.loc[rid].ca_column)
        frame = pd.read_csv(path, header=None, dtype=object)
        frame[column] = "garbage"
        frame.to_csv(path, header=False, index=False)
    return pairs, splits, split


def test_the_freeze_stage_reads_calcium_for_outer_train_only(garbage_world, monkeypatch):
    pairs, splits, split = garbage_world
    config = script.load_config(CONFIG_PATH)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    calls, original = [], cd.read_calcium_raw
    monkeypatch.setattr(cd, "read_calcium_raw", lambda p, ids, allowed, forbidden: (calls.append(dict(ids=list(ids), allowed=list(allowed), forbidden=list(forbidden))), original(p, ids, allowed, forbidden))[1])
    monkeypatch.setattr(cd, "frozen_voltage", lambda *a, **k: dict(v_hat=synthetic_voltage(), path="p", sha256="s", refit_folder="r"))
    monkeypatch.setattr(inp, "upstream_states", lambda refit, arm, conc: dict(x=np.zeros((5, 600, 2)), state_sha256="s", phi={}, betas=[1.0] * 35))
    fold = inp.read_fold_inputs(config, pairs, splits, "unused", 1, 1)                  # 外側評価の Ca の列は読めない文字列。読めばここで止まる
    assert len(calls) == 1 and calls[0]["ids"] == calls[0]["allowed"] == train and calls[0]["forbidden"] == evaluation
    assert not set(calls[0]["ids"]) & set(evaluation) and fold["records"].shape == (48, 600)
    assert fold["separation"] == dict(n_ids_read=48, n_outer_train=48, n_outer_eval_not_read=16, n_columns_read=48, eval_columns_read=0)
    assert fold["observed"]["train"].shape == (48, 600) and fold["observed"]["evaluation_mean"].shape == (5, 600)      # 外側評価の V′ は読む
    with pytest.raises(ValueError, match="外側学習でない"):
        original(pairs, train + evaluation[:1], train, evaluation)                      # 外側評価の ID を渡すと、読む前に止まる
    with pytest.raises((ValueError, TypeError)):
        sc.read_evaluation(pairs, split, CONCENTRATIONS)                                # 外側評価の列は、確かに読めない（採点の段だけが読む）
    eval_column = pairs.set_index("recording_id").loc[evaluation[0]]
    columns = dict(fold["columns"], **{eval_column.ca_file: sorted(set(fold["columns"].get(eval_column.ca_file, [])) | {int(eval_column.ca_column)})})
    with pytest.raises(ValueError, match="外側評価の記録の Ca の列を読んだ"):
        inp.data_separation(pairs, split, fold["ids"], columns)


# ---------------------------------------------------------------- 直接 Ca の β の内側選択
def test_direct_beta_selection_uses_the_shared_functions_and_the_shared_denominators(monkeypatch):
    z_states, records, log10_c, inner, _ = toy_direct_problem(0.5)
    betas = np.geomspace(1e-12, 1e5, 35).tolist()
    objective = dict(w2_coefficient=0.5, w3_ratio=100.0)
    selected, denominators = [], []
    original_select, original_denominators = dci.select_beta, ro.denominators
    monkeypatch.setattr(dci, "select_beta", lambda *a, **k: (selected.append(1), original_select(*a, **k))[1])
    monkeypatch.setattr(ro, "denominators", lambda records_, *a, **k: (denominators.append(len(records_)), original_denominators(records_, *a, **k))[1])
    result = sa.direct_unit(z_states, records, log10_c, inner, CONCENTRATIONS, betas, objective)
    assert len(selected) == 1 and denominators == [32, 32, 32]                         # 内側学習 32 から d を 3 回（record_cv_objective.denominators）
    assert result["beta_index"] in range(35) and result["at_grid_end"] == (result["beta_index"] in (0, 34)) and 0 < result["trace"] < 6 * 5 * 600
    assert result["prediction"].shape == (5, 600) and result["beta"] == betas[result["beta_index"]]
    plain = dci.fit_direct(z_states, records, log10_c, inner, CONCENTRATIONS, betas, objective)
    np.testing.assert_allclose(result["prediction"], plain["prediction"])


def test_beta_selection_functions_do_not_take_the_voltage_prediction():
    """利用者の決定 1：内側で選ぶのは直接 Ca の β だけで、V̂ に依らない。β を選ぶ関数は V̂ を引数に持たない。"""
    for function in (dci.select_beta, dci.fit_direct, dci.inner_scores, dci.readout_weights, sa.direct_unit, sa.direct_step):
        names = set(inspect.signature(function).parameters)
        assert not any(("v_hat" in n or "voltage" in n or n in ("v", "v_train", "arms")) for n in names), (function.__name__, names)
    assert set(inspect.signature(dci.select_beta).parameters) == {"z_states", "records", "log10_c", "inner", "concentrations", "betas", "objective"}


def test_outer_denominators_come_from_record_cv_objective(monkeypatch):
    calls, original = [], ro.denominators
    monkeypatch.setattr(ro, "denominators", lambda records, *a, **k: (calls.append(len(records)), original(records, *a, **k))[1])
    config = small_config()
    ctx = sa.fold_context(stage_fold(), config, inp.load_perturbations(config), fixing_for())
    assert calls == [48] and ctx["scales"]["d"].shape == (5,)
    rows = sa.denominator_rows(ctx)
    assert {r["scope"] for r in rows} == {"outer", "inner1", "inner2", "inner3"} and calls[1:] == [32, 32, 32] and len(rows) == 20


# ---------------------------------------------------------------- 摂動・腕・当てはめ
def test_perturbations_follow_the_fixed_rules():
    config = script.load_config(CONFIG_PATH)
    v = synthetic_voltage()
    arms = {spec["name"]: inp.perturb(v, spec) for spec in inp.load_perturbations(config)}
    assert list(arms) == config["arms"][7:]
    np.testing.assert_allclose(arms["A_amp0.8"], 0.8 * v)
    np.testing.assert_allclose(arms["A_amp1.2"], 1.2 * v)
    np.testing.assert_array_equal(arms["A_delay+0.5s"][:, :10], 0.0)
    np.testing.assert_array_equal(arms["A_delay+0.5s"][:, 10:], v[:, :-10])
    np.testing.assert_array_equal(arms["A_delay-0.5s"][:, :-10], v[:, 10:])
    np.testing.assert_array_equal(arms["A_delay-0.5s"][:, -10:], np.repeat(v[:, -1:], 10, axis=1))
    with pytest.raises(ValueError, match="摂動のずらしが不正"):
        inp.shift_frames(v, 10, "repeat_last_at_end")


def test_arm_inputs_follow_the_scope_table():
    config = script.load_config(CONFIG_PATH)
    fold = stage_fold()
    arms = sa.arm_inputs(fold, inp.load_perturbations(config), config["arms"], CONCENTRATIONS)
    assert list(arms) == config["arms"]
    for name in ("A", "B", "C", "D1", "D2"):
        assert arms[name]["train"] is arms[name]["evaluation"] and arms[name]["upstream"] == name and arms[name]["groups"] is None
    assert arms["obs_mean"]["train"].shape == (5, 600) and arms["obs_mean"]["upstream"] == "A"
    np.testing.assert_array_equal(arms["obs_mean"]["evaluation"], fold["observed"]["evaluation_mean"])
    assert arms["obs_records"]["train"].shape == (48, 600) and arms["obs_records"]["groups"] is fold["observed"]["train_log10_c"]
    np.testing.assert_array_equal(arms["obs_records"]["evaluation"], fold["observed"]["evaluation"])          # 評価も各記録の V′（予測を濃度ごとに平均）
    assert arms["obs_records"]["evaluation_groups"] is fold["observed"]["evaluation_log10_c"]
    assert all(arms[name]["evaluation_groups"] is None for name in arms if name != "obs_records")
    np.testing.assert_allclose(arms["A_amp1.2"]["train"], 1.2 * fold["v_hat"]["A"])
    np.testing.assert_array_equal(arms["A_amp1.2"]["train"], arms["A_amp1.2"]["evaluation"])


def test_generic_fit_matches_the_stage_05_fit_and_the_record_arm_averages_predictions():
    config = small_config()
    ctx = sa.fold_context(stage_fold(), config, inp.load_perturbations(config), fixing_for())
    region, free = ctx["regions"]["main"]["linear"], np.arange(2)
    starts = sa.starts_for(config, 2)
    target, d, v = ctx["scales"]["mean"], ctx["scales"]["d"], ctx["fold"]["v_hat"]["A"]
    ours = sa.fit_endpoints(sa.make_predictor("linear", v, None, CONCENTRATIONS, 0.4), region, target, d, free, starts, config["fit"])
    theirs = cps.fit_candidate("linear", region, v, target, d, free, starts, config["fit"], 0.4)
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        np.testing.assert_array_equal(a["u"], b["u"])
        assert a["loss"] == b["loss"] and a["met"] == b["met"]
    records, groups = ctx["arms"]["obs_records"]["train"], ctx["arms"]["obs_records"]["groups"]
    x = np.array([0.7, 2.0])
    predictor = sa.make_predictor("linear", records, groups, CONCENTRATIONS, 0.4)
    expected = np.array([np.mean([cps.predict("linear", x, r[None, :], 0.4)[0] for r in records[groups == c]], axis=0) for c in CONCENTRATIONS])
    np.testing.assert_allclose(predictor(x), expected, atol=1e-12)            # 濃度ごとに、記録ごとの予測を平均（線形なので V̂ の平均の予測と同じ）
    np.testing.assert_allclose(predictor(x), cps.predict("linear", x, sa.group_means(records, groups, CONCENTRATIONS), 0.4), atol=1e-12)


def test_the_rectified_linear_candidate_is_linear_on_max_v_hat(tiny):
    config, result = tiny
    v = np.array([[-1.0, 0.5, 2.0]] * 5)
    np.testing.assert_array_equal(sa.rectified(v, "linear_relu"), np.maximum(v, 0.0))
    assert sa.rectified(v, "linear") is v
    a = result["predictions"]["main:A:linear_relu"]
    x = json.loads(pd.DataFrame(result["tables"]["fits"]).query("row == 'main' and arm == 'A' and candidate == 'linear_relu'").x.iloc[0])
    np.testing.assert_allclose(a, cps.predict("linear", np.array(x), np.maximum(stage_fold()["v_hat"]["A"], 0.0), 0.4), atol=1e-12)


def test_sigma_alternate_is_the_best_endpoint_of_the_other_class():
    region = cps.make_region("gated", dict(theta_g=[-2, 6], s_g=[0.05, 5], g_g=[0.001, 1000], tau_c=[0.1, 30]))
    def end(s_u, loss, met=True, valid=True):
        return dict(u=np.array([0.5, s_u, 0.5, 0.5]), loss=loss, met=met, valid=valid)
    endpoints = [end(0.0, 1.0), end(0.5, 1.2), end(0.5, 1.1, met=False), end(0.001, 0.9, met=False), end(0.6, 0.8, met=False, valid=False)]
    best = cps.representative(endpoints)
    assert best == 0 and sa.sigma_lower(region, "gated", endpoints[0]["u"], 0.01)
    assert sa.alternate_endpoint(region, "gated", endpoints, best, 0.01) == 1                 # 内部解のうち、一次最適性を満たす最小損失（無効な終点は数えない）
    assert sa.alternate_endpoint(region, "gated", [end(0.0, 1.0), end(0.005, 2.0)], 0, 0.01) is None
    interior = [end(0.5, 1.0), end(0.0, 3.0), end(0.001, 2.0)]
    assert sa.alternate_endpoint(region, "gated", interior, cps.representative(interior), 0.01) == 2
    assert sa.bound_flags(region, np.array([0.005, 0.5, 0.999, 0.5]), 0.01) == "theta_g:low,g_g:high"


# ---------------------------------------------------------------- fold の処理
def test_tiny_fold_produces_the_planned_units_and_tables(tiny):
    config, result = tiny
    units = sa.units(config)
    assert len(units) == len(set(units))
    direct = [u for u in units if u[2] == "direct"]
    assert {arm for _, arm, _ in direct} == {"A", "B", "D1", "D2"} and len(direct) == 4 * 2          # 直接 Ca は上流の腕だけ（観測 V・摂動の腕は A と共有）、行は main・τ_K 0.2 だけ（広げた境界・固定には無い）
    predictions = result["predictions"]
    assert "reference:zero" in predictions and "reference:train_mean" in predictions and not predictions["reference:zero"].any()
    assert all(p.shape == (5, 600) and np.isfinite(p).all() for p in predictions.values())
    assert "main:obs_records:direct" not in predictions and "main:A:direct" in predictions and "tau_k_0.2:D2:direct" in predictions
    assert all(f"main:{arm}:{c}" in predictions for arm in config["arms"] for c in ("linear", "gated", "exp", "linear_relu"))
    assert "wide_bounds:A:direct" not in predictions and "fixed:A:exp" in predictions and "fixed:A:linear_relu" not in predictions
    t = {name: pd.DataFrame(rows) for name, rows in result["tables"].items()}
    fits = t["fits"]
    assert len(fits) == len(units) and set(fits.row) == set(SMALL_ROWS)
    assert {"representative", "met", "stage", "loss", "nfev", "at_bound", "sigma_at_lower", "u", "x"} <= set(fits.columns)
    direct_fits = fits[fits.candidate == "direct"]
    assert {"beta", "beta_index", "at_grid_end", "trace", "inner_j"} <= set(direct_fits.columns) and direct_fits.trace.notna().all()
    assert set(t["denominators"].scope) == {"outer", "inner1", "inner2", "inner3"}
    assert set(t["arm_differences"].arm) == {"B", "C", "D1", "D2"} and set(t["perturbation_size"].arm) == {"A_amp0.8"} and set(t["voltage_error"].arm) == {"A", "B", "C", "D1", "D2"}
    assert {"fraction"} <= set(t["voltage_negative"].columns) and {"frac_negative_window", "min_window", "max_abs_pre_stimulus"} <= set(t["prediction_summary"].columns)
    obs_pre = t["prediction_summary"].query("row == 'main' and arm == 'obs_mean'").max_abs_pre_stimulus
    assert (obs_pre > 0).any()                                                                       # 観測 V の腕は刺激前の V′ が揺れる
    model_pre = t["prediction_summary"].query("row == 'main' and arm == 'A' and candidate != 'direct'").max_abs_pre_stimulus
    assert (model_pre < 1e-9).all()
    swaps = t["swaps"]
    assert len(swaps) == len(config["arms"]) * 2 and set(swaps.candidate) == {"gated", "exp"}
    for row in swaps.itertuples():
        assert (f"sigma_swap:{row.arm}:{row.candidate}" in predictions) == bool(row.has_alternate)


def test_the_fixed_row_fixes_coefficients_from_the_table_and_copies_the_main_row_otherwise(tiny):
    config, result = tiny
    fits = pd.DataFrame(result["tables"]["fits"]).set_index(["row", "arm", "candidate"])
    p = result["predictions"]
    np.testing.assert_array_equal(p["fixed:A:linear"], p["main:A:linear"])                       # 固定する係数が無い → 主と同じ
    assert not fits.loc[("fixed", "A", "linear")].refit and fits.loc[("main", "A", "linear")].refit
    u = json.loads(fits.loc[("fixed", "A", "gated")].u)
    assert fits.loc[("fixed", "A", "gated")].refit and u[3] == cps.FIXED_UNIT and fits.loc[("fixed", "A", "gated")].n_free == 3     # τ_C を座標 0.5 に固定
    assert json.loads(fits.loc[("fixed", "A", "exp")].u)[1] == cps.FIXED_UNIT
    assert inp.free_indices(("a", "tau_c"), ["tau_c"]).tolist() == [0] and inp.free_indices(("a", "tau_c"), []).tolist() == [0, 1]
    with pytest.raises(ValueError, match="固定の表の係数が候補に無い"):
        inp.free_indices(("a", "tau_c"), ["s_g"])


def test_fold_processing_is_deterministic(tiny):
    config, first = tiny
    same_results(first, run_tiny_fold(config))


def quick_worker(task):
    config, split_set, outer_fold, _ = task
    return dict(info=dict(split_set=split_set, outer_fold=outer_fold), predictions={}, tables={}, units=[])


def tiny_worker(task):
    """再開のテスト用：小さい fold を本物の処理で最後まで計算する。task = (config, split_set, outer_fold, score_folder)。"""
    config, split_set, outer_fold, _ = task
    return run_tiny_fold(config, seed=10 + outer_fold, outer_fold=outer_fold)


def test_resume_gives_identical_results(tmp_path):
    import pickle
    config = small_config(arms=["A", "obs_records"], rows=["main", "fixed"])
    tasks = [(config, 1, f, "unused") for f in (1, 2)]
    fresh, resumed = str(tmp_path / "fresh"), str(tmp_path / "resumed")
    os.makedirs(fresh)
    os.makedirs(resumed)
    guard = dict(after_folds=2, max_hours=100)
    run05.run_folds(tasks, fresh, tiny_worker, 2, guard)
    with open(run05.work_path(fresh, 1, 1), "rb") as handle:                        # 前の実行で fold 1-1 が終わっていた
        previous = pickle.load(handle)
    run05.write_atomic_pickle(run05.work_path(resumed, 1, 1), dict(previous, marker="previous"))
    run05.run_folds(tasks, resumed, tiny_worker, 2, guard)
    for f in (1, 2):
        with open(run05.work_path(fresh, 1, f), "rb") as a, open(run05.work_path(resumed, 1, f), "rb") as b:
            x, y = pickle.load(a), pickle.load(b)
        assert (y.get("marker") == "previous") == (f == 1)                          # 終わっていた fold は計算し直さない
        same_results(x, y)


def test_the_time_guard_stops_when_the_first_folds_are_too_slow(tmp_path):
    config = script.load_config(CONFIG_PATH)
    assert config["time_guard"] == dict(after_folds=4, max_hours=10, note=config["time_guard"]["note"]) and config["processes"] == 4
    os.makedirs(tmp_path / "work")
    tasks = [(config, 1, f, "unused") for f in (1, 2, 3, 4)]
    with pytest.raises(ValueError, match="上限"):
        run05.run_folds(tasks, str(tmp_path / "work"), quick_worker, 2, dict(after_folds=2, max_hours=0.0))
    assert len(run05.done_folds(str(tmp_path / "work"))) >= 2                       # 終わった fold は作業領域に残り、resume で再開できる


# ---------------------------------------------------------------- 時間測定の見込み
def test_timing_steps_cover_every_unit_kind_and_the_projection_is_a_formula(tiny):
    config, _ = tiny
    box, measured = {}, []
    fold = stage_fold()
    for name, function in script.timing_steps(box, config, fold, inp.load_perturbations(config), fixing_for()):
        function()
        measured.append(name)
    assert measured[:3] == ["context", "description", "direct"]
    assert {n for n in measured[3:]} == {f"{b}:{k}:{c}" for b in ("main", "sensitivity") for k in ("standard", "records") for c in ("linear", "linear_relu", "gated", "exp")} - {"sensitivity:standard:exp", "sensitivity:records:exp"}
    seconds = {"load": 1.0, "context": 2.0, "description": 3.0, "direct": 5.0, **{n: 10.0 for n in measured[3:]}}
    fractions = dict(linear=0.0, gated=1.0, exp=0.5)
    n_direct = len([u for u in sa.units(config) if u[2] == "direct"])
    n_free = len([u for u in sa.units(config) if config["rows"][u[0]]["free_coefficients"] == "all" and u[2] != "direct"])
    n_fixed = {c: len([u for u in sa.units(config) if config["rows"][u[0]]["free_coefficients"] != "all" and u[2] == c]) for c in fractions}
    expected = 6.0 + 5.0 * n_direct + 10.0 * (n_free + sum(fractions[c] * n for c, n in n_fixed.items()))
    assert script.fold_seconds(seconds, config, fractions) == pytest.approx(expected)
    result = script.projection(seconds, config, fractions)
    assert result["wall_hours"] == pytest.approx(20 * expected / 4 / 3600) and not result["condition3_hit"]
    slow = {k: v * 1e6 for k, v in seconds.items()}
    assert script.projection(slow, config, fractions)["condition3_hit"]                          # 30 時間超なら開かない
    assert script.refit_fractions(inp.load_fixing(script.load_config(CONFIG_PATH))) == dict(linear=7 / 20, gated=1.0, exp=1 / 20)


def patched_timing(monkeypatch, tmp_path):
    """run_timing を、実データの Ca を読まずに動かす：入力の読み込みを合成の fold に、結果フォルダを tmp に差し替える。"""
    import contextlib

    @contextlib.contextmanager
    def folder(name, purpose):
        out = tmp_path / "timing"
        os.makedirs(out, exist_ok=True)
        yield str(out)

    monkeypatch.setattr(script, "run_folder", folder)
    monkeypatch.setattr(inp, "read_fold_inputs", lambda *a, **k: stage_fold())
    monkeypatch.setattr(cd, "score_folders", lambda *a, **k: {(1, 1): "unused"})
    return tmp_path / "timing"


def test_run_timing_writes_units_a_projection_and_the_condition_3_verdict(monkeypatch, tmp_path):
    out = patched_timing(monkeypatch, tmp_path)
    config = small_config()
    script.run_timing(config, CONFIG_PATH, "1-1", 300.0)
    units = pd.read_csv(out / "units.csv")
    assert units.unit.iloc[0] == "load" and {"context", "description", "direct", "main:records:exp", "sensitivity:standard:gated"} <= set(units.unit) and not {"sensitivity:standard:exp", "sensitivity:records:exp"} & set(units.unit)
    timing = json.load(open(out / "timing.json"))
    assert not timing["limit_reached"] and timing["projection"]["wall_hours"] > 0 and timing["projection"]["processes"] == 4 and timing["projection"]["condition3_hours"] == 30
    report = open(out / "REPORT.md").read()
    assert "条件 3" in report and "内側 V̂" in report and "壁時計" in report and script.FORMULA in report
    shutil.rmtree(out)
    script.run_timing(config, CONFIG_PATH, "1-1", 0.0)                                          # 上限に達したら、測れた分だけ保存し、見込みは出さない
    stopped = json.load(open(out / "timing.json"))
    assert stopped["limit_reached"] and stopped["projection"] is None and "判定できない" in open(out / "REPORT.md").read()


def test_run_timing_keeps_the_measured_units_when_a_unit_fails(monkeypatch, tmp_path):
    out = patched_timing(monkeypatch, tmp_path)
    original = sa.nonlinear_step

    def failing(ctx, row, arm, candidate, done):
        if row == "wide_bounds" and arm == "A" and candidate == "gated":
            raise ValueError("exp が有限でない")
        return original(ctx, row, arm, candidate, done)

    monkeypatch.setattr(sa, "nonlinear_step", failing)
    with pytest.raises(ValueError, match="exp が有限でない"):                                       # 例外は止めずに上げる
        script.run_timing(small_config(), CONFIG_PATH, "1-1", 300.0)
    assert {"main:records:exp", "sensitivity:standard:linear_relu"} <= set(pd.read_csv(out / "units.csv").unit)


# ---------------------------------------------------------------- 凍結の台帳と採点の段
def relabeled(result: dict, split_set: int, outer_fold: int) -> dict:
    """同じ fold の結果を別の fold の結果として使う（集計・採点のテスト用。行の fold の列と info だけ書き換える）。"""
    tables = {name: [dict(row, **{k: v for k, v in (("split_set", split_set), ("outer_fold", outer_fold)) if k in row}) for row in rows] for name, rows in result["tables"].items()}
    info = dict(result["info"], split_set=split_set, outer_fold=outer_fold)
    return dict(result, tables=tables, info=info)


@pytest.fixture(scope="module")
def frozen(tiny, tmp_path_factory):
    """20 fold 分の凍結（同じ合成の結果を 20 fold に使い回す）→ frozen/・台帳。返り値：(config、結果フォルダ、台帳の sha256、設定のパス)。"""
    config, result = tiny
    out = str(tmp_path_factory.mktemp("freeze"))
    os.makedirs(os.path.join(out, "work"))
    for s, f in inp.FOLDS:
        run05.write_atomic_pickle(run05.work_path(os.path.join(out, "work"), s, f), relabeled(result, s, f))
    with open(os.path.join(out, "run_info.json"), "w") as handle:
        json.dump(script.run_info(config, CONFIG_PATH), handle)
    script.finish(config, CONFIG_PATH, out)
    return config, out, data.file_sha256(os.path.join(out, "freeze_manifest.json"))


def test_finish_writes_the_ledger_and_records_that_evaluation_calcium_was_not_read(frozen):
    config, out, sha = frozen
    manifest = json.load(open(os.path.join(out, "freeze_manifest.json")))
    assert open(os.path.join(out, "freeze_sha256.txt")).read().strip() == sha
    predictions = {k: v for k, v in manifest["files"].items() if k.startswith("frozen/predictions/")}
    assert sorted(predictions) == sorted(f"frozen/predictions/{s}-{f}.npz" for s, f in inp.FOLDS)
    assert manifest["predictions_listing_sha256"] == inp.listing_sha256(predictions) and manifest["n_prediction_files"] == 20
    assert set(manifest["scoring_code"]) == set(script.SCORE_CODE_FILES) and "ca_stage_a_score.py" in manifest["scoring_code"]
    assert manifest["eval_calcium"] == dict(read=False, columns_read_total=0, folds=20) and manifest["plans"]["appendix_d"]["sha256"].startswith("49b3da7a")
    info = json.load(open(os.path.join(out, "run_info.json")))
    assert info["eval_calcium_read"]["read"] is False and "内側 V̂" in info["deviations"][0]["item"]
    report = open(os.path.join(out, "REPORT.md")).read()
    assert script.SENTENCE_OLD_RULE in report and "内側 V̂ の学び直し" in report and "β だけ" in report and sha in report and "ca_stage_a_score.py" in report
    assert inp.frozen_listing(out) == manifest["files"]


def test_scoring_stops_on_any_ledger_mismatch_before_reading_evaluation_calcium(frozen, monkeypatch):
    config, out, sha = frozen
    def forbidden(*a, **k):
        raise AssertionError("外側評価の Ca を読んだ")
    monkeypatch.setattr(sc, "read_evaluation", forbidden)
    monkeypatch.setattr(cd, "read_calcium_raw", forbidden)
    assert score_script.check_freeze(config, CONFIG_PATH, out, sha)["n_prediction_files"] == 20
    with pytest.raises(ValueError, match="不正"):
        score_script.check_freeze(config, CONFIG_PATH, out, "abc")
    with pytest.raises(ValueError, match="引数と違う"):
        score_script.check_freeze(config, CONFIG_PATH, out, "0" * 64)
    prediction = os.path.join(out, "frozen", "predictions", "3-2.npz")
    original = open(prediction, "rb").read()
    try:
        with open(prediction, "ab") as handle:                                           # 予測ファイルが 1 バイトでも変わると止まる
            handle.write(b"x")
        with pytest.raises(ValueError, match="台帳の記録"):
            score_script.check_freeze(config, CONFIG_PATH, out, sha)
        with pytest.raises(ValueError, match="台帳の記録"):
            run_score_without_folder(config, out, sha)
    finally:
        with open(prediction, "wb") as handle:
            handle.write(original)
    extra = os.path.join(out, "frozen", "extra.csv")
    open(extra, "w").write("a")
    try:
        with pytest.raises(ValueError, match="台帳の記録"):
            score_script.check_freeze(config, CONFIG_PATH, out, sha)
    finally:
        os.remove(extra)
    manifest_path = os.path.join(out, "freeze_manifest.json")
    saved = open(manifest_path).read()
    sha_path = os.path.join(out, "freeze_sha256.txt")
    try:
        tampered = json.loads(saved)
        tampered["scoring_code"]["ca_stage_a_score.py"] = "0" * 64                       # 採点スクリプトの sha256 が台帳と違う
        open(manifest_path, "w").write(json.dumps(tampered))
        new_sha = data.file_sha256(manifest_path)
        open(sha_path, "w").write(new_sha + "\n")
        with pytest.raises(ValueError, match="採点の段のコード"):
            score_script.check_freeze(config, CONFIG_PATH, out, new_sha)
        open(sha_path, "w").write("0" * 64 + "\n")
        open(manifest_path, "w").write(saved)
        with pytest.raises(ValueError, match="freeze_sha256.txt"):
            score_script.check_freeze(config, CONFIG_PATH, out, sha)
    finally:
        open(manifest_path, "w").write(saved)
        open(sha_path, "w").write(sha + "\n")
    wrong = copy.deepcopy(config)
    wrong["plans"]["appendix_d_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="固定の値と違う"):
        score_script.check_freeze(wrong, CONFIG_PATH, out, sha)
    assert score_script.check_freeze(config, CONFIG_PATH, out, sha)


def run_score_without_folder(config: dict, out: str, sha: str) -> None:
    """run_score は台帳の照合で止まる（結果フォルダも作らず、データも読まない）。"""
    score_script.run_score(config, CONFIG_PATH, out, sha)


def synthetic_evaluation(pairs, split, concentrations) -> dict:
    """外側評価の Ca の代わりの合成の目標（採点の段の入力）。"""
    rng = np.random.default_rng(7)
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, 1 - np.exp(-(t - 200) / 50.0))
    mean = np.array([0.3 * (c + 10) * shape for c in concentrations]) + 0.02 * rng.standard_normal((5, 600))
    return dict(ids=[], columns={}, mean=mean, sigma2=np.array([0.01, 0.02, 0.02, 0.01, 0.02]), n=np.array(EVAL_COUNTS))


def test_scoring_runs_end_to_end_on_a_synthetic_freeze(frozen, tmp_path, monkeypatch):
    config, folder, sha = frozen
    read = []
    monkeypatch.setattr(sc, "read_evaluation", lambda pairs, split, conc: (read.append(1), synthetic_evaluation(pairs, split, conc))[1])
    manifest = score_script.check_freeze(config, CONFIG_PATH, folder, sha)
    assert not read                                                                        # 照合の間は読まない
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    out = str(tmp_path / "score")
    os.makedirs(out)
    score_script.score_and_report(config, manifest, sha, folder, pairs, splits, out)
    assert len(read) == 20
    scores, by_c = pd.read_csv(os.path.join(out, "scores.csv")), pd.read_csv(os.path.join(out, "scores_by_concentration.csv"))
    n_keys = len(np.load(os.path.join(folder, "frozen", "predictions", "1-1.npz")).files)
    assert len(scores) == 20 * n_keys and len(by_c) == 20 * n_keys * 5
    assert {"j", "j_full", "mse", "q_stimulus", "q_after", "j_without_-9", "j_without_-5"} <= set(scores.columns)
    reference = scores[(scores.row == "reference") & (scores.candidate == "zero") & (scores.split_set == 1) & (scores.outer_fold == 1)].j.iloc[0]
    target = synthetic_evaluation(None, None, CONCENTRATIONS)["mean"]
    d = pd.read_csv(os.path.join(folder, "frozen", "denominators.csv")).query("scope == 'outer' and split_set == 1 and outer_fold == 1").sort_values("concentration").d.to_numpy()
    assert reference == pytest.approx(np.mean(np.mean(target[:, 200:] ** 2, axis=1) / d ** 2))      # 予測 0 の J_Ca = mean_c mean_W ȳ² / d²
    classification = pd.read_csv(os.path.join(out, "classification.csv"))
    assert set(classification.pair) == {"direct-gated"} and "label" in classification and set(classification.row) == set(SMALL_ROWS) | {"sigma_swap"}
    assert set(classification.arm) == set(config["arms"]) and classification[classification.arm == "A"].power_checked.all() and not classification[classification.arm == "B"].power_checked.any()
    numbers = pd.read_csv(os.path.join(out, "delta_numbers.csv"))
    assert "label" not in numbers and {"direct-linear", "linear-gated", "direct-exp", "gated-linear_relu"} <= set(numbers.pair)
    assert {"mean_delta", "median_delta", "relative_delta"} <= set(numbers.columns)
    assert set(pd.read_csv(os.path.join(out, "agreement.csv")).category) <= {sc.STRONG, sc.SAME, sc.DIVERGENT}
    assert {"main", "reference"} >= set(pd.read_csv(os.path.join(out, "noise_floor.csv")).pair.str.split("-").str[0].map(lambda x: "main")) | {"main"}
    report = open(os.path.join(out, "REPORT.md")).read()
    for text in (score_script.SENTENCE_OLD_RULE, "0.563〜0.943", "約 0.78", "15/20 以上", score_script.THRESHOLD_TABLE.splitlines()[0], "検出力を確かめていない", "検出力が不足のため分類しない",
                 "内側 V̂ の学び直し", "多重性", "ノイズの床", "格子の端", "不定"):
        assert text in report, text
    assert "ゲートの機構が支持された" not in report.replace("書かない", "")
    for name in ("run_info.json", "config.json", "adoption.csv", "grid_end.csv", "reference.csv", "sign_agreement.csv", "indefinite.csv"):
        assert os.path.exists(os.path.join(out, name))
    info = json.load(open(os.path.join(out, "run_info.json")))
    assert info["freeze_manifest_sha256"] == sha and "ca_stage_a_score.py" in info["scoring_code"]


# ---------------------------------------------------------------- 分類・一致（作った数値で）
def crafted_scores(config: dict, deltas: dict) -> pd.DataFrame:
    """deltas {腕: ΔJ (20,)} から、主の行などの J を作る（直接 = 1、ゲートつき = 1 − ΔJ、他の候補 = 1。直接 − ゲートつきの ΔJ が deltas になる）。
    直接 Ca は上流の腕（A・B・D1・D2）だけに持つ。入れ替えの行（sigma_swap）は作らない。"""
    rows = []
    for (s, f), i in zip(inp.FOLDS, range(20)):
        for row, spec in config["rows"].items():
            for arm in config["arms"]:
                for candidate in spec["candidates"]:
                    if candidate == "direct" and arm not in sc.MODEL_ARMS:
                        continue
                    rows.append(dict(split_set=s, outer_fold=f, row=row, arm=arm, candidate=candidate, j=1.0 - deltas[arm][i] if candidate == "gated" else 1.0))
    return pd.DataFrame(rows)


def test_classification_applies_the_thresholds_to_direct_minus_gated_only():
    config = small_config()
    config["rows"] = {"main": config["rows"]["main"]}
    config["sigma_swap"] = dict(source_row="main", candidates=["gated", "exp"])
    sets = np.array([s for s, _ in inp.FOLDS])
    front = np.full(20, -0.1)                                                  # 直接が全 fold で低い
    back = np.full(20, 0.1)
    mixed = np.where(np.arange(20) % 2 == 0, -0.1, 0.1)
    scores = crafted_scores(config, {"A": front, "B": back, "D1": mixed, "D2": front, "obs_mean": back, "obs_records": front, "A_amp0.8": mixed})
    scores = pd.concat([scores, scores[scores.row == "main"].assign(row="sigma_swap").query("candidate in ['gated', 'exp']")])      # 入れ替えの行（主と同じ）
    classification = sc.classification_rows(scores, config)
    assert set(classification.pair) == {"direct-gated"}                        # 分類するのは直接 − ゲートつきだけ
    labels = classification[classification.row == "main"].set_index("arm").label
    assert labels["A"] == cps.FRONT_LOWER and labels["B"] == cps.BACK_LOWER and labels["D1"] == cps.NO_DIRECTION and labels["obs_mean"] == cps.BACK_LOWER
    a = classification[(classification.row == "main") & (classification.arm == "A")].iloc[0]
    assert a.n_front == 20 and a.margin_front == 5 and a.mean_delta == pytest.approx(-0.1) and a.relative_delta == pytest.approx(-0.1) and a.sets_front == 5
    assert (classification[classification.row == "main"].set_index("arm").role.to_dict()["A"], classification[classification.row == "main"].set_index("arm").role["B"]) == ("主", "感度（検出力を確かめていない）")
    assert not sc.indefinite_rows(classification).indefinite.any()
    numbers = sc.delta_rows(scores, config)
    assert "label" not in numbers and set(numbers.pair) == {"direct-gated", "direct-linear", "linear-gated", "direct-exp", "linear-exp", "gated-exp", "direct-linear_relu", "linear-linear_relu", "gated-linear_relu"}
    assert sets.shape == (20,)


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


def test_sigma_swap_changes_the_label_to_indefinite():
    config = small_config()
    config["rows"] = {"main": config["rows"]["main"]}
    config["sigma_swap"] = dict(source_row="main", candidates=["gated", "exp"])
    front = np.full(20, -0.1)
    scores = crafted_scores(config, {arm: front for arm in config["arms"]})
    swap = scores[(scores.row == "main") & scores.candidate.isin(["gated", "exp"])].assign(row="sigma_swap")
    swap.loc[swap.candidate == "gated", "j"] = 1.5                          # 入れ替えた解のゲートつきが悪い → 直接が低いのは変わらない
    changed = swap.copy()
    changed.loc[changed.candidate == "gated", "j"] = 0.5                    # 入れ替えた解のゲートつきが良い → ゲートつきが低いに変わる
    same = sc.indefinite_rows(sc.classification_rows(pd.concat([scores, swap]), config))
    flipped = sc.indefinite_rows(sc.classification_rows(pd.concat([scores, changed]), config))
    assert not same.indefinite.any() and flipped.indefinite.all()
    assert (flipped.label_main == cps.FRONT_LOWER).all() and (flipped.label_sigma_swap == cps.BACK_LOWER).all()


def test_sentences_follow_the_fixed_wording():
    assert "整合する" in sc.SENTENCES[cps.BACK_LOWER] and "パーシモニー" in sc.SENTENCES[cps.BACK_LOWER] and "機構が支持" not in sc.SENTENCES[cps.BACK_LOWER]
    assert sc.SENTENCES[cps.FRONT_LOWER].startswith("ゲートつきが表せない形が") and "不要" not in sc.SENTENCES[cps.FRONT_LOWER]
    assert "区別できなかった" in sc.SENTENCES[cps.NO_DIRECTION] and "同等" not in sc.SENTENCES[cps.NO_DIRECTION]
    row = pd.Series(dict(label=cps.NO_DIRECTION))
    assert "「一貫した向きなし」だった" in score_script.claim_line(row, False) and "0.90・0.80（閾値ちょうど）" in score_script.claim_line(row, False)
    assert "「不定」" in score_script.claim_line(row, True)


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


@pytest.mark.parametrize("module, allowed", [("ca_stage_a_score", script.SCORE_CODE_FILES), ("ca_stage_a", script.SCORE_CODE_FILES + script.CODE_FILES)])
def test_code_files_cover_the_import_closure(module, allowed):
    """スクリプトが import する自分たちのモジュールが、全て run_info・台帳に載る（採点の段のコードが、台帳の外で変わらないように）。"""
    code = (f"import sys, os, {module}\n"
            "root = os.getcwd()\n"
            "print('\\n'.join(sorted(os.path.relpath(m.__file__, root) for m in sys.modules.values() if getattr(m, '__file__', None) and os.path.abspath(m.__file__).startswith(root + os.sep) and '/tests/' not in m.__file__ and '/site-packages/' not in m.__file__)))")
    imported = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert set(imported) <= set(allowed), sorted(set(imported) - set(allowed))
    assert all(os.path.exists(path) for path in script.SCORE_CODE_FILES + script.CODE_FILES)


def test_new_code_does_not_use_the_cholesky_direct_ca_or_legacy():
    """付録 B2：直接 Ca のリッジは direct_ca_inner（SVD）だけで解く。legacy/ は import しない。"""
    import ast
    for path in ("ca_stage_a.py", "ca_stage_a_score.py", "awa_vca/ca_stage_a.py", "awa_vca/ca_stage_a_inputs.py", "awa_vca/ca_stage_a_scoring.py"):
        source = open(path).read()
        tree = ast.parse(source)
        calls = [f"{n.func.value.id}.{n.func.attr}" for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)]
        assert "direct_ca.solve" not in calls and "direct_ca.select_beta" not in calls and "legacy" not in source.replace("legacy/ は", ""), path
    assert "dci.fit_direct" in open("awa_vca/ca_stage_a.py").read() and "ro.denominators" in open("awa_vca/ca_stage_a.py").read()


def test_record_arm_evaluation_averages_the_per_record_predictions():
    """観測 V（各記録）の評価の予測は、外側評価の各記録の V′ の予測を濃度ごとに平均したもの（平均の V′ の予測ではない。利用者の決定 2026-11-30）。"""
    config = script.load_config(CONFIG_PATH)
    fold = stage_fold()
    arms = sa.arm_inputs(fold, inp.load_perturbations(config), config["arms"], CONCENTRATIONS)
    x = np.array([0.0, 0.5, 2.0])                              # exp：log A、s_e、τ_C（非線形なので平均の予測と予測の平均が違う）
    ours = sa.evaluation_prediction("exp", x, arms["obs_records"], "exp", 0.4, CONCENTRATIONS)
    per_record = cps.predict("exp", x, fold["observed"]["evaluation"], 0.4)
    expected = np.array([per_record[fold["observed"]["evaluation_log10_c"] == c].mean(axis=0) for c in CONCENTRATIONS])
    np.testing.assert_allclose(ours, expected)
    of_mean = cps.predict("exp", x, fold["observed"]["evaluation_mean"], 0.4)
    assert not np.allclose(ours, of_mean)


def test_excluded_unit_is_not_run_and_is_recorded_as_a_deviation():
    """付録 E の (a)：広げた境界 × exp は、全腕・全 fold で当てない。逸脱（腕 C の追加・E を入れていないことを含む）を run_info に残す。"""
    config = script.load_config(CONFIG_PATH)
    units = sa.units(config)
    assert not [u for u in units if u[0] == "wide_bounds" and u[2] == "exp"]
    assert ("wide_bounds", "obs_records", "linear") in units and ("main", "obs_records", "exp") in units and ("main", "C", "exp") in units and ("wide_bounds", "C", "gated") in units
    assert {(e["row"], e["candidate"]) for e in config["exclusions"]} == {("wide_bounds", "exp")} and [e["arm"] for e in config["exclusions"]] == config["arms"]
    assert config["exp_overflow"]["limit"] == 300.0
    items = [d["item"] for d in script.DEVIATIONS]
    assert "内側 V̂" in items[0] and any("C を感度として足した" in i and "E は入れていない" in i for i in items)
    assert any("全腕・全 fold で当てない" in i for i in items) and any("各記録の V′ で予測" in i for i in items)


def test_arm_c_is_a_model_arm_with_its_own_upstream():
    """腕 C は感度のモデルの腕で、直接 Ca は C 自身の上流（source_arm が C）を使う（付録 E1 の (i)）。"""
    config = script.load_config(CONFIG_PATH)
    assert config["frozen"]["model_arms"] == ["A", "B", "C", "D1", "D2"] and "C" in config["arms"]
    assert "C" in sa.MODEL_ARMS and "C" in sc.MODEL_ARMS and sc.source_arm("C", "direct") == "C"
    assert ("main", "C", "direct") in sa.units(config)
    assert "E" not in config["arms"] and "E" not in config["frozen"]["model_arms"]

def test_timing_does_not_measure_the_excluded_unit():
    config = script.load_config(CONFIG_PATH)
    names = [name for name, _ in script.timing_steps({}, config, {}, [], {})]
    assert not {"sensitivity:records:exp", "sensitivity:standard:exp"} & set(names) and "main:records:exp" in names and "sensitivity:standard:gated" in names


def test_exp_exponent_rule_and_unexcluded_overflow_stops():
    """exp の指数の溢れの点検（付録 E2）：規則は log A の上限 + V の最大 / s_e（V > 0 なら下限）。限界（300）を超えうる組が exclusions に無ければ止める。"""
    assert script.exp_exponent_max(np.array([-1.0, 5.9]), [-86.9, 53.8], [0.005, 50.0]) == pytest.approx(53.8 + 5.9 / 0.005)
    assert script.exp_exponent_max(np.array([-2.0, -1.0]), [-40.0, 6.9], [0.05, 5.0]) == pytest.approx(6.9 - 1.0 / 5.0)
    table = pd.DataFrame([dict(split_set=1, outer_fold=1, row="wide_bounds", arm="obs_records", input="train", bounds="sensitivity", v_max=5.9, exponent_max=1233.0,
                               overflow=True, excluded=True),
                          dict(split_set=1, outer_fold=1, row="main", arm="A", input="train", bounds="main", v_max=2.0, exponent_max=47.0, overflow=False, excluded=False)])
    summary = script.exp_overflow_summary(table, 300.0)
    assert summary["n_checked"] == 2 and summary["n_overflow"] == 1 and summary["overflow"][0]["arm"] == "obs_records" and summary["limit"] == 300.0
    with pytest.raises(ValueError, match="exclusions に無い"):
        script.exp_overflow_summary(table.assign(excluded=False), 300.0)


def test_relative_delta_is_display_only():
    """ΔJ の相対の大きさは表示だけ：分類の結果は ΔJ と分割セットだけから決まり（cps.classify_direction）、相対の大きさの分母を変えても変わらない。"""
    rng = np.random.default_rng(3)
    delta = rng.standard_normal(20) - 0.5
    base = cps.classify_direction(delta, sc.split_sets())
    table = pd.DataFrame([dict(split_set=s, outer_fold=f, row="main", arm="A", candidate=c, j=(1.0 + d if c == "direct" else 1.0))
                          for (s, f), d in zip(sc.FOLDS, delta) for c in ("direct", "gated")])
    config = script.load_config(CONFIG_PATH)
    out = sc.classify_arm_set(table, config, "main", ["A"], ["direct", "gated"], "j")["A"]
    assert out["label"] == base["label"] and out["n_front"] == base["n_front"]
    shifted = table.assign(j=table.j + 10.0)                    # 両方の J に同じ値を足す：ΔJ は同じ、相対の大きさの分母だけが変わる
    out2 = sc.classify_arm_set(shifted, config, "main", ["A"], ["direct", "gated"], "j")["A"]
    assert out2["label"] == out["label"] and out2["relative_delta"] != out["relative_delta"]
