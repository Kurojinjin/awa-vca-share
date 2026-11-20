"""v_search.py・v_search_collect.py のテスト（docs/v_search_plan.md 5 節）。得点の計算は合成データだけで行う（実データの得点を使わない）。"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import structure_search_128 as ss
import v_metrics as vm
import v_search as vs
import v_search_collect as vc
import v_search_rescore as vr
from awa_vca import data, train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import STRUCTURES, grid_sha256, readout_states

BETAS = [1e-3, 1e-1, 10.0]
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]


def synthetic(seed: int = 0) -> tuple:
    """4 濃度（記録数 2・3・2・3）の合成の V (10, 600)。刺激中に濃度に応じた応答 ＋ 平滑な揺らぎ ＋ 記録ごとのずれ。"""
    rng = np.random.default_rng(seed)
    log10_c = np.repeat(CONCENTRATIONS, [2, 3, 2, 3])
    t = np.arange(600) / 20
    response = np.where((t >= 10) & (t < 20), 1 - np.exp(-(t - 10) / 0.5), 0.0)
    voltage = np.array([(c + 10) * 0.2 * response + rng.normal(size=600).cumsum() * 0.02 + rng.normal() for c in log10_c])
    return voltage, log10_c


def make_folder(tmp_path, n_init=4, budgets=(6, 8), seeds=(20261109, 20261110), a_floor=0.1):
    folder = tmp_path / "search"
    os.makedirs(folder / "streams")
    metric = folder / "primary_metric.json"
    metric.write_text(json.dumps(dict(name="N0", smoothing="なし", a_floor=a_floor)))
    code = tmp_path / "code.txt"
    code.write_text("v1")
    pd.DataFrame([dict(file=str(code), sha256=file_sha256(str(code)))]).to_csv(folder / "code_sha256.csv", index=False)
    plan = dict(name="test", n_init=n_init, budgets=list(budgets), selection_seeds=list(seeds), betas=BETAS, beta_grid_sha256=grid_sha256(BETAS),
                primary_metric_sha256=file_sha256(str(metric)), a_floor=a_floor, rescore_seeds=[20261124, 20261125],
                final_evaluation_seeds=[20261114, 20261115])
    (folder / "plan.json").write_text(json.dumps(plan))
    return str(folder), code


def strip(records: list) -> list:
    """時間の欄を除いた記録（決定的な部分だけを比べる）。"""
    return [{k: v for k, v in r.items() if not k.startswith("sec_")} for r in records]


def records(folder, structure, method, rep=1, series="wide"):
    return ss.read_records(os.path.join(vs.stream_dir(folder, series, structure, rep, method), "evaluations.jsonl"))


# ---------------------------------------------------------------- 得点
def test_n0_matches_frozen_definition():
    """J_N の要素：基準補正した train3 で読み出しを解き（正規方程式で独立に解く）、v_metrics.nrmse と同じ値になること。"""
    voltage, log10_c = synthetic()
    params = dict(alpha=0.3, input_scale=0.5)
    states = readout_states("single", 128, params, 20261109, CONCENTRATIONS)
    scores = vs.n0_scores([states], voltage, log10_c, 0.1, BETAS)
    corrected = vm.baseline_correct(voltage)
    for f, held in enumerate(CONCENTRATIONS):
        rest = [c for c in CONCENTRATIONS if c != held]
        z, y = train.design_matrix(states, corrected, log10_c, rest)
        observed = vm.baseline_correct(voltage[log10_c == held].mean(0))
        for b, beta in enumerate(BETAS):
            w = np.linalg.solve(z.T @ z + beta * np.eye(z.shape[1]), z.T @ y)
            expected = float(vm.nrmse(states[held] @ w, observed, 0.0, 0.1))
            assert scores["nrmse"][0, f, b] == pytest.approx(expected, rel=1e-6)
            assert scores["e"][0, f, b] == pytest.approx(float(vm.squared_error(states[held] @ w, observed, 0.0)), rel=1e-6)
    j_beta, j, index = vs.objective_n0(scores["nrmse"])
    np.testing.assert_allclose(j_beta, scores["nrmse"].mean(axis=(0, 1)))
    assert j == j_beta.min()


def test_objective_tie_takes_larger_beta_and_rejects_nonfinite():
    nrmse = np.ones((2, 4, 3))
    assert vs.objective_n0(nrmse)[2] == 2
    nrmse[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        vs.objective_n0(nrmse)


def test_same_candidate_is_deterministic(tmp_path):
    voltage, log10_c = synthetic()
    folder, _ = make_folder(tmp_path)
    plan = vs.load_plan(folder)
    key = dict(series="wide", method="sobol", structure="T128", rep=1)
    params = dict(alpha_s=0.2, alpha_v=0.4, input_scale=0.3, inter_scale=0.5)
    a = vs.evaluate(key, 1, params, np.zeros(4), voltage, log10_c, plan)
    b = vs.evaluate(key, 1, params, np.zeros(4), voltage, log10_c, plan)
    assert strip([ss.clean(a)]) == strip([ss.clean(b)])


# ---------------------------------------------------------------- Sobol・TPE・再開・snapshot
def test_sobol_resume_equals_straight_run_and_snapshots_written_once(tmp_path):
    voltage, log10_c = synthetic()
    straight, _ = make_folder(tmp_path / "a")
    plan = vs.load_plan(straight)
    vs.run_sobol(straight, "wide", "S128", 1, voltage, log10_c, plan)
    resumed, _ = make_folder(tmp_path / "b")
    vs.run_sobol(resumed, "wide", "S128", 1, voltage, log10_c, plan)
    path = os.path.join(vs.stream_dir(resumed, "wide", "S128", 1, "sobol"), "evaluations.jsonl")
    lines = open(path).readlines()
    open(path, "w").writelines(lines[:5])                       # 6 点目の前で止まった状態（snapshot 6 は未記録のまま残す）
    snap = os.path.join(vs.stream_dir(resumed, "wide", "S128", 1, "sobol"), "selections.jsonl")
    open(snap, "w").write("")
    vs.run_sobol(resumed, "wide", "S128", 1, voltage, log10_c, plan)
    assert strip(records(straight, "S128", "sobol")) == strip(records(resumed, "S128", "sobol"))
    vs.run_sobol(resumed, "wide", "S128", 1, voltage, log10_c, plan)   # 済んだ stream を再実行しても何も足さない
    snaps = ss.read_records(snap)
    assert [s["budget"] for s in snaps] == [6, 8]
    assert len(records(resumed, "S128", "sobol")) == 8


def test_tpe_registers_shared_points_and_resume_after_failure_gives_same_proposals(tmp_path, monkeypatch):
    voltage, log10_c = synthetic()
    straight, _ = make_folder(tmp_path / "a")
    plan = vs.load_plan(straight)
    vs.run_sobol(straight, "wide", "S128", 1, voltage, log10_c, plan)
    vs.run_tpe(straight, "wide", "S128", 1, voltage, log10_c, plan)
    info = json.load(open(os.path.join(vs.stream_dir(straight, "wide", "S128", 1, "tpe"), "stream.json")))
    assert info["registered_j"] == [r["j"] for r in records(straight, "S128", "sobol")[:4]]   # 共有の初期点の J_N は Sobol 側と同一
    resumed, _ = make_folder(tmp_path / "b")
    vs.run_sobol(resumed, "wide", "S128", 1, voltage, log10_c, plan)
    original = vs.evaluate
    calls = {"n": 0}

    def failing(key, trial, *args, **kwargs):
        if trial == 6 and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("提案の後・記録の前の停止")
        return original(key, trial, *args, **kwargs)

    monkeypatch.setattr(vs, "evaluate", failing)
    with pytest.raises(RuntimeError):
        vs.run_tpe(resumed, "wide", "S128", 1, voltage, log10_c, plan)
    vs.run_tpe(resumed, "wide", "S128", 1, voltage, log10_c, plan)
    a = [(r["trial"], r["params"], r["tpe_seed"], r["j"]) for r in records(straight, "S128", "tpe")]
    b = [(r["trial"], r["params"], r["tpe_seed"], r["j"]) for r in records(resumed, "S128", "tpe")]
    assert a == b and [r[0] for r in a] == [5, 6, 7, 8]


def test_tpe_requires_shared_sobol_points(tmp_path):
    voltage, log10_c = synthetic()
    folder, _ = make_folder(tmp_path)
    with pytest.raises(ValueError):
        vs.run_tpe(folder, "wide", "S128", 1, voltage, log10_c, vs.load_plan(folder))


def test_lock_blocks_second_process_without_writing(tmp_path):
    voltage, log10_c = synthetic()
    folder, _ = make_folder(tmp_path)
    directory = vs.stream_dir(folder, "wide", "S128", 1, "sobol")
    with ss.stream_lock(directory):
        script = (f"import v_search as vs, numpy as np, json; from tests.test_v_search import synthetic; v, c = synthetic(); "
                  f"vs.run_sobol({folder!r}, 'wide', 'S128', 1, v, c, vs.load_plan({folder!r}))")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        assert result.returncode != 0 and "lock" in result.stderr
    assert not os.path.exists(os.path.join(directory, "evaluations.jsonl"))


# ---------------------------------------------------------------- 照合
def test_hash_checks_stop_before_writing(tmp_path):
    folder, code = make_folder(tmp_path)
    plan = json.load(open(os.path.join(folder, "plan.json")))
    bad = dict(plan, betas=[1e-3, 1e-1, 11.0])
    open(os.path.join(folder, "plan.json"), "w").write(json.dumps(bad))
    with pytest.raises(ValueError):
        vs.load_plan(folder)
    open(os.path.join(folder, "plan.json"), "w").write(json.dumps(plan))
    open(os.path.join(folder, "primary_metric.json"), "a").write(" ")
    with pytest.raises(ValueError):
        vs.load_plan(folder)
    folder2, code2 = make_folder(tmp_path / "x")
    code2.write_text("v2")
    with pytest.raises(ValueError, match="コード"):
        vs.load_plan(folder2)


def test_existing_records_with_other_metric_hash_stop(tmp_path):
    voltage, log10_c = synthetic()
    folder, _ = make_folder(tmp_path)
    plan = vs.load_plan(folder)
    directory = vs.stream_dir(folder, "wide", "S128", 1, "sobol")
    os.makedirs(directory)
    ss.append_record(os.path.join(directory, "evaluations.jsonl"), dict(trial=1, beta_grid_sha256=plan["beta_grid_sha256"], primary_metric_sha256="other"))
    with pytest.raises(ValueError):
        vs.run_sobol(folder, "wide", "S128", 1, voltage, log10_c, plan)


def test_frozen_primary_metric_and_a_floor():
    spec = vs.load_primary_metric()
    with pytest.raises(ValueError):
        vs.load_primary_metric(expected_sha256="0" * 64)
    voltage, log10_c = synthetic()
    with pytest.raises(ValueError):
        vs.check_a_floor(spec["a_floor"], voltage, log10_c)
    vs.check_a_floor(vm.a_floor_from(voltage, log10_c), voltage, log10_c)


def test_test_concentration_files_are_never_read(monkeypatch):
    """load_train が読む（hash を取る・CSV を読む）ファイルに、10⁻⁷（test）の記録のファイルが無いこと。"""
    recordings = data.load_recordings("data/recordings.csv")
    test_files = set(recordings[recordings.role == "test"].v_file) | set(recordings[recordings.role == "test"].ca_file)
    train_files = set(recordings[recordings.role == "train"].v_file) | set(recordings[recordings.role == "train"].ca_file)
    assert test_files and not (test_files & train_files)
    seen = []
    original_read, original_hash = data._read_csv_file, data.file_sha256
    monkeypatch.setattr(data, "_read_csv_file", lambda path: seen.append(path) or original_read(path))
    monkeypatch.setattr(data, "file_sha256", lambda path: seen.append(path) or original_hash(path))
    voltage, log10_c = vs.load_train()
    assert len(log10_c) == 48 and -7.0 not in set(log10_c.tolist())
    assert seen and not (set(seen) & test_files)


def test_import_has_no_side_effects(tmp_path):
    before = sorted(os.listdir("results"))
    result = subprocess.run([sys.executable, "-c", "import v_search, v_search_collect"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert sorted(os.listdir("results")) == before


def test_base_seeds_unique_and_separate_from_previous_search():
    seeds = [vs.base_seed(s, t, r) for s in vs.RANGES for t in STRUCTURES for r in vs.REPS]
    assert len(set(seeds)) == len(seeds)
    assert min(np.diff(sorted(seeds))) > vs.MAX_TRIAL
    assert min(seeds) >= 200_000_000 > ss.base_seed("wide", "T128-both", 3, 3) + 999


# ---------------------------------------------------------------- 集約
def test_collect_counts_shared_points_once_and_representative_rule(tmp_path):
    voltage, log10_c = synthetic()
    folder, _ = make_folder(tmp_path)
    plan = vs.load_plan(folder)
    for rep in [1, 2]:
        vs.run_sobol(folder, "wide", "S128", rep, voltage, log10_c, plan)
        vs.run_tpe(folder, "wide", "S128", rep, voltage, log10_c, plan)
    evaluations = vc.all_evaluations(folder)
    assert len(evaluations) == 2 * (8 + 4)
    best = vc.representatives(evaluations).iloc[0]
    assert best.j == evaluations.j.min()
    table = pd.DataFrame([dict(series="wide", structure="S128", j=1.0, rep=2, method="sobol", trial=3),
                          dict(series="wide", structure="S128", j=1.0, rep=1, method="tpe", trial=7),
                          dict(series="wide", structure="S128", j=1.0, rep=1, method="sobol", trial=5)])
    pick = vc.representatives(table).iloc[0]
    assert (pick.rep, pick.method, pick.trial) == (1, "sobol", 5)


# ---------------------------------------------------------------- 上位候補の再採点（v_search_rescore.py）
def test_rescore_keeps_beta_fixed_dedupes_and_marks_representative(tmp_path):
    voltage, log10_c = synthetic()
    folder, _ = make_folder(tmp_path)
    plan = vs.load_plan(folder)
    vs.run_sobol(folder, "wide", "S128", 1, voltage, log10_c, plan)
    vs.run_tpe(folder, "wide", "S128", 1, voltage, log10_c, plan)
    rows = vr.history(folder, "wide", "S128")
    assert len(rows) == 8 + 4                                   # 共有の初期点は Sobol 側の 1 回だけ
    duplicate = dict(rows[0], rep=2, trial=99)                   # 同じ h・β* の重複
    top, dup = vr.top_candidates(rows + [duplicate], 3)
    assert len(top) == 3 and len({(json.dumps(r["params"], sort_keys=True), r["beta_index"]) for r in top}) == 3
    if duplicate["j"] <= top[-1]["j"]:
        assert len(dup) == 1
    assert top[0]["j"] == min(r["j"] for r in rows)
    same = vr.rescore(top[0], voltage, log10_c, plan, plan["selection_seeds"])   # 選択用 seed なら探索の J_N に戻る（β を選び直していない）
    assert same["j_rescore"] == pytest.approx(top[0]["j"], rel=1e-12)
    table, _ = vr.rescore_table(folder, voltage, log10_c, plan, plan["rescore_seeds"], 3)
    assert list(table.rank_select) == [1, 2, 3] and table.representative.tolist() == [True, False, False]
    assert set(table.beta) <= set(BETAS)
    assert sorted(table.rank_rescore) == [1, 2, 3]


def test_seed_sets_are_disjoint():
    assert not (set(vs.SELECTION_SEEDS) & set(vs.RESCORE_SEEDS))
    assert not (set(vs.SELECTION_SEEDS) & set(vs.FINAL_EVALUATION_SEEDS))
    assert not (set(vs.RESCORE_SEEDS) & set(vs.FINAL_EVALUATION_SEEDS))
    assert len(vs.SELECTION_SEEDS) == len(vs.RESCORE_SEEDS) == 10 and len(vs.FINAL_EVALUATION_SEEDS) == 5
