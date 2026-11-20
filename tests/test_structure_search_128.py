"""128 ノード基準の探索・外側の評価の検証（docs/structure_search_128_revision_plan.md、前の計画 docs/structure_search_128_plan.md 10 節）。合成データ・小さなノード数で確かめる。

実データを読むのは、旧 100 ノードの候補の S1 の再現（読み取りのみ）だけ。結果フォルダには書かない（tmp_path に書く）。
複製環境（optuna 4.3.0）で実行する。この環境の pip check は tensorflow と typing_extensions の非互換を報告するが、この解析は tensorflow を使わない。
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock
from argparse import Namespace

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.distributions import FloatDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

import solver_accuracy_check as sc
import structure_search_128 as ss
import structure_search_128_collect as collect
import structure_search_128_outer as outer
from awa_vca import data, model, nested_selection as ns, train
from awa_vca import waveform_features as wf
from awa_vca.evaluate import features
from awa_vca.nested_selection import LEGACY_BETAS, STRUCTURES

N_INIT, BUDGETS = 8, [12, 16]
TEST_GRID = [10 ** (j / 2) for j in range(-6, 5)]                       # テスト用の格子：0.5 桁刻み、1e-3〜1e2 の 11 点（旧の 10 点と点数を変える）
N_BETA = len(TEST_GRID)
TIMING = ("sec_state", "sec_solve", "sec_propose", "sec_register", "state_shared_folds", "optuna_trial_number")   # optuna_trial_number は FAIL の有無で変わる
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]
SMALL = {"S128": 16, "S256": 24, "T128-tied": 16, "T128": 16, "T128-both": 16}


@pytest.fixture(autouse=True)
def small_structures(monkeypatch):
    """ノード数を小さくして速くする（構造の名前・種類・簡潔さの順はそのまま）。"""
    for name, n in SMALL.items():
        monkeypatch.setitem(STRUCTURES, name, (STRUCTURES[name][0], n))


def synthetic(seed: int = 0, per: int = 4) -> tuple:
    """合成の V (recordings, 600) と log10_c。濃度ごとに振幅が違う山にノイズ。"""
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    bump = ((t >= 200) & (t < 400)) * (1 - np.exp(-(t - 200).clip(0) / 15)) * np.exp(-(t - 200).clip(0) / 120)
    log10_c = np.repeat(CONCENTRATIONS, per)
    amplitude = (log10_c + 10) * 0.5
    return amplitude[:, None] * bump[None] + 0.05 * rng.standard_normal((len(log10_c), 600)), log10_c


def write_beta_grid(path, betas, sha=None) -> None:
    """β の格子の設定ファイル（grid と grid_sha256）。sha を渡せば、その値を書く（食い違いの検査用）。"""
    json.dump(dict(grid=betas, grid_sha256=sha or ns.grid_sha256(betas)), open(path, "w"))


def write_plan(folder, betas=TEST_GRID) -> None:
    """tmp フォルダに、prepare 相当の最小の plan.json（n_init・betas・beta_grid_sha256）と streams/ を用意する（あれば何もしない）。"""
    os.makedirs(os.path.join(folder, "streams"), exist_ok=True)
    path = os.path.join(folder, "plan.json")
    if not os.path.exists(path):
        json.dump(dict(n_init=N_INIT, betas=betas, beta_grid_sha256=ns.grid_sha256(betas)), open(path, "w"))


def snapshot(folder) -> dict:
    """フォルダの下の全ファイルの {相対パス: サイズ}（空のディレクトリは含まない）。"""
    return {os.path.relpath(os.path.join(d, f), folder): os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(folder) for f in files}


def search(folder, voltage, log10_c, structure="S128", series="current", rep=1, folds=(0, 1, 2, 3), budgets=BUDGETS, tpe=True) -> str:
    write_plan(folder)
    ss.run_sobol_job(folder, series, structure, rep, list(folds), list(budgets), voltage, log10_c)
    if tpe:
        for f in folds:
            ss.run_tpe_job(folder, series, structure, rep, f, N_INIT, list(budgets), voltage, log10_c)
    return str(folder)


def records(folder, method, fold, structure="S128", series="current", rep=1, name="evaluations.jsonl") -> list:
    return ss.read_records(os.path.join(ss.stream_dir(str(folder), series, structure, rep, method, fold), name))


def strip(rows: list) -> list:
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """止めずに走らせた基準の結果：S128、反復 1、全 fold、Sobol と TPE、予算 12・16、n_init 8。"""
    original = dict(STRUCTURES)
    for name, n in SMALL.items():                                      # モジュールの fixture は、関数ごとの縮小より先に作られる
        STRUCTURES[name] = (STRUCTURES[name][0], n)
    voltage, log10_c = synthetic()
    folder = tmp_path_factory.mktemp("base")
    search(folder, voltage, log10_c)
    STRUCTURES.update(original)
    return folder


# ---------------------------------------------------------------- 2. 旧 100 ノードの再現
def test_old_candidates_reproduced_by_new_path(monkeypatch):
    """T100 の旧候補 0〜15 の S1 を、新しい経路（SVD、ノード数 100・旧範囲の候補・旧の 4 fold・LEGACY_BETAS）で再現する。
    旧は solve なので、MSE は完全には一致しない。選ばれた β の番号が同じこと、J(h) の相対差 ≤ 1e-6 を確かめ、β ごとの最大の相対差を表示する。"""
    import search_compare as old
    monkeypatch.undo()                                                      # ノード数の縮小を戻す（ここは 100 ノード）
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    voltage, _, log10_c = data.load_traces(recordings)
    scores = np.load(old.OLD_SCORES)["mse"]                                 # (candidate, seed, fold, beta)
    params = old.old_candidate_params(range(16))
    worst_mse, worst_j_beta, worst_j = np.zeros(len(LEGACY_BETAS)), np.zeros(len(LEGACY_BETAS)), 0.0
    for i, p in enumerate(params):
        mine = ns.s1_scores("two", 100, p, ns.SELECTION_SEEDS, voltage, log10_c, LEGACY_BETAS)
        j_beta, j, index = ns.objective(mine, LEGACY_BETAS)
        old_j, old_beta = old.objective_from_scores(scores[i])
        old_j_beta = scores[i].mean(axis=1).mean(axis=0)
        worst_mse = np.maximum(worst_mse, np.abs(mine / scores[i] - 1).max(axis=(0, 1)))
        worst_j_beta = np.maximum(worst_j_beta, np.abs(j_beta / old_j_beta - 1))
        worst_j = max(worst_j, abs(j / old_j - 1))
        assert index == LEGACY_BETAS.index(old_beta), (i, index, old_beta)
    print("\n旧 100 ノードの再現：β ごとの最大の相対差（候補 16 × seed 5 × fold 4）")
    for beta, a, b in zip(LEGACY_BETAS, worst_mse, worst_j_beta):
        print(f"  β = {beta:g}：MSE {a:.3e}、J(h, β) {b:.3e}")
    print(f"  J(h) の最大の相対差 {worst_j:.3e}")
    assert worst_j <= 1e-6, (worst_j, worst_mse.tolist())


# ---------------------------------------------------------------- 3・4. 外側 held・他の fold の影響が無い
def test_held_observation_does_not_change_that_folds_selection(base, tmp_path):
    voltage, log10_c = synthetic()
    changed = voltage.copy()
    changed[log10_c == CONCENTRATIONS[1]] += np.random.default_rng(5).normal(0, 3, (4, 600))       # fold 1 の held の観測だけを変える
    folder = search(tmp_path, changed, log10_c, folds=(1,))
    for method in ("sobol", "tpe"):
        assert strip(records(folder, method, 1)) == strip(records(base, method, 1))                # J(h, β)・β*・提案の列
    assert records(folder, "sobol", 1, name="selections.jsonl") == records(base, "sobol", 1, name="selections.jsonl")
    assert records(folder, "tpe", 1, name="selections.jsonl") == records(base, "tpe", 1, name="selections.jsonl")
    other = search(tmp_path / "other", changed, log10_c, folds=(2,), tpe=False)                    # 対照：変えた観測は他の fold の train3 に入るので、その J は変わる
    assert records(other, "sobol", 2)[0]["j"] != records(base, "sobol", 2)[0]["j"]


def test_other_folds_results_do_not_change_that_folds_selection(base, tmp_path):
    """その fold の train3 の観測は同じ。他の fold の Sobol の J・study（journal）・選択を壊しても、その fold は変わらない。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "corrupted")
    shutil.copytree(base, folder)
    rng = np.random.default_rng(1)
    for fold in (0, 2, 3):                                                                         # 他の fold の保存した得点を壊す
        directory = ss.stream_dir(folder, "current", "S128", 1, "sobol", fold)
        rows = ss.read_records(os.path.join(directory, "evaluations.jsonl"))
        os.remove(os.path.join(directory, "evaluations.jsonl"))
        for r in rows:
            r["j"], r["j_beta"] = float(rng.random()), list(rng.random(N_BETA))
            ss.append_record(os.path.join(directory, "evaluations.jsonl"), r)
        shutil.rmtree(ss.stream_dir(folder, "current", "S128", 1, "tpe", fold))
        ss.run_tpe_job(folder, "current", "S128", 1, fold, N_INIT, BUDGETS, voltage, log10_c)           # 壊した J を登録した別の study
    assert records(folder, "tpe", 0)[0]["params"] != records(base, "tpe", 0)[0]["params"]          # 壊したことの確認
    shutil.rmtree(ss.stream_dir(folder, "current", "S128", 1, "tpe", 1))
    ss.run_tpe_job(folder, "current", "S128", 1, 1, N_INIT, BUDGETS, voltage, log10_c)
    assert strip(records(folder, "tpe", 1)) == strip(records(base, "tpe", 1))
    assert strip(records(folder, "sobol", 1)) == strip(records(base, "sobol", 1))
    assert records(folder, "tpe", 1, name="selections.jsonl") == records(base, "tpe", 1, name="selections.jsonl")


def test_fold_record_receives_no_held_observation():
    """得点の関数は train3 の観測しか受け取らない：held の濃度の行を除いた観測を渡しても、渡さなくても同じ。"""
    voltage, log10_c = synthetic()
    held = CONCENTRATIONS[2]
    structure, params = "S128", dict(alpha=0.3, input_scale=0.4)
    states = ss.point_states(structure, params, CONCENTRATIONS)
    full = ss.fold_record(dict(series="current", method="sobol", structure=structure, rep=1, fold=2), 1, params, np.array([0.5, 0.5]), states, voltage, log10_c,
                          TEST_GRID, ns.grid_sha256(TEST_GRID), {})
    assert full["beta_grid_sha256"] == ns.grid_sha256(TEST_GRID) and len(full["j_beta"]) == N_BETA
    train3 = log10_c != held
    scores = ns.fold_scores(states, voltage[train3], log10_c[train3], TEST_GRID)
    assert np.array_equal(np.array(full["mse"]), scores["mse"])
    assert sorted(set(log10_c[train3])) == [c for c in CONCENTRATIONS if c != held]


# ---------------------------------------------------------------- 5・6. Sobol の登録と TPE
def test_sobol_points_registered_then_tpe_from_point_9(base):
    space = ns.search_space("single", "current")
    path = os.path.join(ss.stream_dir(str(base), "current", "S128", 1, "tpe", 0), "journal.log")
    study = optuna.load_study(study_name="current_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))
    trials = study.get_trials(deepcopy=False)
    sobol = records(base, "sobol", 0)
    assert len(trials) == BUDGETS[-1] and len(records(base, "tpe", 0)) == BUDGETS[-1] - N_INIT
    expected = {k: FloatDistribution(lo, hi, log=True) for k, (lo, hi) in space.items()}
    for trial, row in zip(trials[:N_INIT], sobol[:N_INIT]):
        assert trial.state == TrialState.COMPLETE and trial.value == row["j"] and trial.params == row["params"]
        assert trial.distributions == expected
    for trial, row in zip(trials[N_INIT:], records(base, "tpe", 0)):                              # 9 点目からは TPE の提案
        assert trial.params == row["params"] and trial.value == row["j"] and row["trial"] > N_INIT
    assert records(base, "tpe", 0)[0]["tpe_seed"] == ss.base_seed("current", "S128", 1, 0) + N_INIT + 1


def test_tpe_proposals_reproduce_with_same_seed(base):
    """journal を使わない別の study に、同じ J を登録しても、同じ seed で同じ提案になる。別の seed なら違う。"""
    space = ns.search_space("single", "current")
    sobol, tpe = records(base, "sobol", 0)[:N_INIT], records(base, "tpe", 0)
    seed0 = ss.base_seed("current", "S128", 1, 0)
    study = optuna.create_study(direction="minimize")
    ss.register_initial(study, sobol, space)
    for row in tpe[:3]:
        study.sampler = ss.make_sampler(seed0 + row["trial"])
        trial = study.ask()
        params = {k: trial.suggest_float(k, lo, hi, log=True) for k, (lo, hi) in space.items()}
        assert params == row["params"]
        study.tell(trial, row["j"])
    other = optuna.create_study(direction="minimize")
    ss.register_initial(other, sobol, space)
    other.sampler = ss.make_sampler(seed0 + 999)
    trial = other.ask()
    assert {k: trial.suggest_float(k, lo, hi, log=True) for k, (lo, hi) in space.items()} != tpe[0]["params"]


def test_sampler_settings_are_read_back():
    s = ss.sampler_settings(ss.make_sampler(1))
    assert (s["n_startup_trials"], s["n_ei_candidates"], s["multivariate"], s["group"], s["constant_liar"],
            s["warn_independent_sampling"]) == (0, 48, True, False, False, True)
    assert s["gamma_values"][1] == 1 and s["gamma_values"][128] == 26 and s["gamma_values"][300] == 50 and s["optuna"] == "4.3.0"
    assert [ss.tpe_gamma(n) for n in (10, 100, 250, 251, 512)] == [2, 20, 50, 50, 50]


# ---------------------------------------------------------------- 7. 状態の共有
def test_shared_states_give_same_scores_as_unshared(base):
    voltage, log10_c = synthetic()
    folder = search(base.parent / "unshared", voltage, log10_c, folds=(2,), tpe=False)
    shared = records(base, "sobol", 2)
    alone = records(folder, "sobol", 2)
    assert shared[0]["state_shared_folds"] == 4 and alone[0]["state_shared_folds"] == 1
    assert strip(shared) == strip(alone)


# ---------------------------------------------------------------- 8. 保存と再開
def test_resume_equals_uninterrupted(base, tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path)
    search(folder, voltage, log10_c, folds=(0, 1), budgets=[12])                                   # 12 評価で止める
    assert len(records(folder, "sobol", 0)) == 12 and len(records(folder, "tpe", 0)) == 4
    path = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "journal.log")
    study = optuna.load_study(study_name="current_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))
    study.ask()                                                                                    # 提案の後で評価の前に止まった孤立した試行
    search(folder, voltage, log10_c, folds=(0, 1), budgets=BUDGETS)                                # 同じ stream に続けて 16 評価まで
    for fold in (0, 1):
        for method in ("sobol", "tpe"):
            assert strip(records(folder, method, fold)) == strip(records(base, method, fold)), (method, fold)
            assert (records(folder, method, fold, name="selections.jsonl") == records(base, method, fold, name="selections.jsonl"))
    assert os.path.exists(os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "events.jsonl"))
    study = optuna.load_study(study_name="current_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))
    assert sum(t.state == TrialState.COMPLETE for t in study.get_trials(deepcopy=False)) == BUDGETS[-1]     # 登録を重ねていない


def test_resume_after_kill_removes_stale_journal_lock(base, tmp_path, monkeypatch):
    """KILL で optuna の journal のロック（相対パスの symlink）が残っても、再開が待ち続けず、止めずに走らせた場合と同じ結果になる。"""
    voltage, log10_c = synthetic()
    monkeypatch.chdir(tmp_path)
    folder = "relative_run"                                                                        # 相対パスの結果フォルダ（本実行と同じ形）
    search(folder, voltage, log10_c, folds=(0,), budgets=[12])
    directory = ss.stream_dir(folder, "current", "S128", 1, "tpe", 0)
    os.symlink(os.path.join(directory, "journal.log"), os.path.join(directory, "journal.log.lock"))   # KILL の後に残る形
    start = time.monotonic()
    search(folder, voltage, log10_c, folds=(0,), budgets=BUDGETS)
    assert time.monotonic() - start < 25                                                           # optuna の grace_period（30 s）を待っていない
    assert not os.path.lexists(os.path.join(directory, "journal.log.lock"))
    assert strip(records(folder, "tpe", 0)) == strip(records(base, "tpe", 0))
    events = [json.loads(line) for line in open(os.path.join(directory, "events.jsonl"))]
    assert events[0]["event"] == "残っていた journal のロックを消した"


def test_resume_stops_when_journal_and_records_disagree(base, tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "copy")
    shutil.copytree(base, folder)
    path = ss.stream_dir(folder, "current", "S128", 1, "tpe", 3)
    os.remove(os.path.join(path, "evaluations.jsonl"))                                              # journal は 16 評価、記録は 0
    with pytest.raises(ValueError, match="journal の完了数"):
        ss.run_tpe_job(folder, "current", "S128", 1, 3, N_INIT, BUDGETS, voltage, log10_c)


def test_tpe_stops_without_sobol(tmp_path):
    voltage, log10_c = synthetic()
    write_plan(str(tmp_path))
    with pytest.raises(ValueError, match="Sobol ジョブが未完了"):
        ss.run_tpe_job(str(tmp_path), "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)


# ---------------------------------------------------------------- 9. 系列（現行・広域）と範囲
def test_configuration_budgets_and_series():
    assert ss.N_INIT == 128 and list(ss.SERIES) == ["current", "wide"] and "C" not in ss.SERIES and "AB" not in ss.SERIES
    assert ss.SERIES["current"] == dict(range="current", scramble_offset=0, budgets=[256, 512], code=0)
    assert ss.SERIES["wide"] == dict(range="wide", scramble_offset=100, budgets=[256, 512], code=1)
    assert ss.scramble_seed("current", 2) == 2 and ss.scramble_seed("wide", 2) == 102
    assert list(ss.CONFIGURATIONS) == ["current_256", "current_512", "wide_256", "wide_512"]
    per_series = 512 + (512 - 128)                                                                    # Sobol 512 + TPE 384（512 は 256 の続き）
    assert 2 * per_series * 5 * 3 * 4 == collect.FULL_RUN_ROWS == 107_520
    seeds = {ss.base_seed(s, t, r, f) for s in ss.SERIES for t in STRUCTURES for r in ss.REPS for f in range(4)}
    assert len(seeds) == 2 * 5 * 3 * 4 and max(seeds) < 2 ** 32
    assert ss.base_seed("current", "S128", 1, 0) == 100_000_000 + (((0 * 5 + 0) * 10 + 1) * 10 + 0) * 1000
    assert ss.base_seed("wide", "T128", 2, 3) == 100_000_000 + (((1 * 5 + 3) * 10 + 2) * 10 + 3) * 1000
    assert not hasattr(ns, "LEAK") and not hasattr(ns, "INPUT_SCALE") and not hasattr(ns, "INTER_SCALE") and not hasattr(ns, "BETAS")


def test_search_space_ranges():
    assert ns.search_space("single", "current") == {"alpha": (0.01, 1.0), "input_scale": (0.01, 1.0)}
    assert ns.search_space("single", "wide") == {"alpha": (0.001, 1.0), "input_scale": (0.001, 10.0)}
    assert ns.search_space("two", "current") == {"alpha_s": (0.01, 1.0), "alpha_v": (0.01, 1.0), "input_scale": (0.01, 1.0), "inter_scale": (0.03, 1.0)}
    assert ns.search_space("two", "wide") == {"alpha_s": (0.001, 1.0), "alpha_v": (0.001, 1.0), "input_scale": (0.001, 10.0), "inter_scale": (0.001, 10.0)}
    assert list(ns.search_space("tied", "wide")) == ["alpha", "input_scale", "inter_scale"] and list(ns.search_space("both", "current")) == ["alpha_s", "alpha_v", "input_scale", "inter_scale"]
    assert ns.search_space("tied", "wide") == {"alpha": (0.001, 1.0), "input_scale": (0.001, 10.0), "inter_scale": (0.001, 10.0)}
    with pytest.raises(KeyError):
        ns.search_space("single", "extended")


def test_sobol_prefix_and_wide_series_is_separate_and_wider(base, tmp_path):
    voltage, log10_c = synthetic()
    assert np.array_equal(ns.sobol_unit(2, 1, 16)[:8], ns.sobol_unit(2, 1, 8))
    assert np.array_equal(np.array([r["z"] for r in records(base, "sobol", 0)]), ns.sobol_unit(2, 1, BUDGETS[-1]))
    folder = search(tmp_path, voltage, log10_c, series="wide", folds=(0,), budgets=[12])               # 広域：scramble seed 101、新しい study
    wide_rows = records(folder, "sobol", 0, series="wide")
    z_w = np.array([r["z"] for r in wide_rows])
    assert np.array_equal(z_w, ns.sobol_unit(2, 101, 12)) and not np.array_equal(z_w[:8], ns.sobol_unit(2, 1, 8))        # current と別の Sobol 系列
    space = ns.search_space("single", "wide")
    assert [r["params"] for r in wide_rows] == [ns.unit_to_params(z, space) for z in z_w]
    path = os.path.join(ss.stream_dir(folder, "wide", "S128", 1, "tpe", 0), "journal.log")
    study = optuna.load_study(study_name="wide_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))   # current とは別の study
    trials = study.get_trials(deepcopy=False)
    wide_params = [t.params for t in trials]
    current_params = [r["params"] for r in records(base, "sobol", 0)] + [r["params"] for r in records(base, "tpe", 0)]
    assert len(wide_params) == 12 and not any(p in current_params for p in wide_params)                 # current の試行を含まない
    assert wide_params[:N_INIT] == [r["params"] for r in wide_rows[:N_INIT]]
    assert all(0.001 <= p["alpha"] <= 1.0 and 0.001 <= p["input_scale"] <= 10.0 for p in wide_params)    # 広域の範囲の中
    sobol_params = [r["params"] for r in wide_rows]
    outside = [p for p in sobol_params if p["alpha"] < 0.01 or p["input_scale"] < 0.01 or p["input_scale"] > 1.0]
    assert outside                                                                                       # wide の Sobol 点に、current の範囲外の値が出る
    assert all(0.01 <= p["alpha"] <= 1.0 and 0.01 <= p["input_scale"] <= 1.0 for p in current_params[:BUDGETS[-1]])
    assert trials[0].distributions["input_scale"] == FloatDistribution(0.001, 10.0, log=True)
    assert trials[0].distributions["alpha"] == FloatDistribution(0.001, 1.0, log=True)
    assert records(folder, "sobol", 0, series="wide")[0]["beta_grid_sha256"] == ns.grid_sha256(TEST_GRID)


def test_run_jobs_checks_budgets_and_folds(tmp_path):
    voltage, log10_c = synthetic()
    write_plan(str(tmp_path))
    args = ss.parse_args(["--structures", "S128", "--reps", "1", "--folds", "0", "--n-init", str(N_INIT), "--budgets", "8", "--method", "sobol"])
    with pytest.raises(ValueError, match="budgets"):
        ss.run_jobs(str(tmp_path), args, voltage, log10_c)
    args = ss.parse_args(["--structures", "S128", "--reps", "1", "--folds", "4", "--n-init", str(N_INIT), "--budgets", "12"])
    with pytest.raises(ValueError, match="folds"):
        ss.run_jobs(str(tmp_path), args, voltage, log10_c)
    args = ss.parse_args(["--structures", "S128", "--reps", "1", "--folds", "0", "--n-init", str(N_INIT), "--budgets", "12"])
    assert args.series == ["current", "wide"]                                                       # 既定は両系列
    ss.run_jobs(str(tmp_path), args, voltage, log10_c)                                              # Sobol → TPE の順に通る
    assert len(records(tmp_path, "sobol", 0)) == 12 and len(records(tmp_path, "tpe", 0)) == 4
    assert len(records(tmp_path, "sobol", 0, series="wide")) == 12 and len(records(tmp_path, "tpe", 0, series="wide")) == 4


# ---------------------------------------------------------------- 10. 診断は実行の方針を変えない
def test_diagnostics_do_not_change_search(base, tmp_path, monkeypatch):
    voltage, log10_c = synthetic()
    monkeypatch.setattr(ns, "trace_ratio", lambda beta, width, trace: np.full(np.shape(trace), 123.0))
    monkeypatch.setattr(ns, "sd_ratio", lambda vhat_sd, obs_sd: np.full(np.shape(vhat_sd), np.nan))
    monkeypatch.setattr(ns, "undefined_reason", lambda trace, obs_sd: "診断を変えた")
    folder = search(tmp_path, voltage, log10_c, folds=(0,))
    for method in ("sobol", "tpe"):
        mine, expected = records(folder, method, 0), records(base, method, 0)
        assert [r["undefined_reason"] for r in mine] == ["診断を変えた"] * len(mine)
        keep = ("params", "z", "j_beta", "j", "beta", "beta_index", "mse", "trial")
        assert [{k: r[k] for k in keep} for r in mine] == [{k: r[k] for k in keep} for r in expected]
        assert records(folder, method, 0, name="selections.jsonl") == records(base, method, 0, name="selections.jsonl")


def test_diagnostic_definitions():
    assert np.isnan(ns.trace_ratio(1.0, 4, np.array([0.0, 2.0]))[0]) and ns.trace_ratio(1.0, 4, np.array([0.0, 2.0]))[1] == 2.0
    ratio = ns.sd_ratio(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0.0, 2.0]))
    assert np.isnan(ratio[:, 0]).all() and np.array_equal(ratio[:, 1], [1.0, 2.0])
    assert "SD = 0" in ns.undefined_reason(np.array([1.0]), np.array([0.0])) and ns.undefined_reason(np.array([1.0]), np.array([1.0])) == ""
    z = np.array([[0.99, 0.5], [0.96, 0.99], [0.5, 0.5], [0.97, 0.1]])
    counts = ns.boundary_count(z, np.array([4.0, 1.0, 2.0, 3.0]))
    assert list(counts["per_variable"]) == [3, 1] and counts["any_variable"] == 3 and counts["n_top"] == 4
    j = np.concatenate([np.linspace(1.0, 0.5, 64), np.full(64, 0.4)])
    assert np.isclose(ns.extension_gain(j), (0.5 - 0.4) / 0.5)
    with pytest.raises(ValueError):
        ns.extension_gain(np.ones(64))
    assert ns.near_tied(0.1, 0.1 * 10 ** 0.04) and not ns.near_tied(0.1, 0.1 * 10 ** 0.06)
    assert ns.state_magnitude((np.ones((600, 3)), np.zeros((600, 3)))) == [0.0, 0.0]


def test_collect_writes_tables_and_report(base, tmp_path):
    folder = str(tmp_path / "copy")
    shutil.copytree(base, folder)
    plan = dict(name="test", purpose="確認", n_init=N_INIT, structures=list(STRUCTURES), reps=[1, 2, 3], conditions="合成", plan=ss.PLAN, selection_seeds=ns.SELECTION_SEEDS, tie_rule="規則",
                betas=TEST_GRID, beta_grid_sha256=ns.grid_sha256(TEST_GRID), beta_grid_source="test_grid.json",
                tpe=dict(sampler=dict(optuna="4.3.0"), proposal_rule="試行ごとに新しい sampler"), spaces={s: {t: ns.search_space(k, v["range"]) for t, (k, _) in STRUCTURES.items()}
                                                                 for s, v in ss.SERIES.items()})
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"))
    json.dump(ss.record_manifest(N_INIT), open(os.path.join(folder, "manifest.json"), "w"))
    collect.collect(folder)
    evaluations = pd.read_csv(os.path.join(folder, "evaluations.csv"))
    assert len(evaluations) == 4 * (16 + 8) and {f"j_b{N_BETA - 1}", "trace_ratio_min", "sd_ratio_median", "n_low_variance"} <= set(evaluations.columns)
    assert f"j_b{N_BETA}" not in evaluations.columns
    selections = pd.read_csv(os.path.join(folder, "selections.csv"))
    assert sorted(selections.budget.unique()) == BUDGETS and len(selections) == 2 * 2 * 4
    budget_table = pd.read_csv(os.path.join(folder, "diagnostics_budget.csv"))
    assert len(budget_table) == len(selections) and {"boundary_upper_alpha", "boundary_lower_alpha", "boundary_lower_input_scale"} <= set(budget_table.columns)
    text = open(os.path.join(folder, "REPORT.md")).read()
    assert "外側 held の得点は計算も保存もしていない" in text and "tensorflow" in text
    assert text.splitlines()[0].startswith("# 短い確認（既定と違う予算・範囲）") and "107,520" in text and f"{N_BETA} 点" in text        # 既定と違う run は見出しで区別する
    states = pd.read_csv(os.path.join(folder, "stream_states.csv"))
    tpe = states[states.stream.str.contains("_tpe_")]
    assert (tpe.journal_complete == BUDGETS[-1]).all() and (tpe.journal_fail == 0).all() and states[states.stream.str.contains("_sobol_")].journal_complete.isna().all()


# ---------------------------------------------------------------- 12. 同点の規則
@pytest.mark.parametrize("betas", [LEGACY_BETAS, TEST_GRID])
def test_tie_rules(betas):
    mse = np.full((2, 3, len(betas)), 5.0)
    mse[:, :, 3] = mse[:, :, 7] = 1.0                                                              # β の 2 点が同値の最小
    j_beta, j, index = ns.objective(mse, betas)
    assert index == 7 and j == 1.0 and betas[index] == betas[7] > betas[3] and j_beta[3] == j_beta[7]   # 同値なら大きい β
    mse[:, :, 7] = 2.0
    assert ns.objective(mse, betas)[2] == 3                                                         # 最小は 1 点だけなら、その点
    assert ns.best_index(np.array([3.0, 1.0, 2.0, 1.0, 1.0])) == 1                                  # h は番号の小さい方
    rows = [dict(j=2.0, trial=1), dict(j=1.0, trial=2), dict(j=1.0, trial=3)]
    keys = dict(series="current", method="sobol", structure="S128", rep=1, fold=0, held_out=-9.0, logical_evaluation=1, params={}, z=[], beta_index=0, beta=1e-6, j_beta=[])
    assert ss.select_at([dict(r, **keys) for r in rows], 3)["trial"] == 2
    assert ss.select_at([dict(r, **keys) for r in rows], 1)["trial"] == 1
    with pytest.raises(ValueError):
        ns.objective(np.array([[[np.nan]]]), [1.0])


def test_json_nan_roundtrip(tmp_path):
    path = str(tmp_path / "x.jsonl")
    ss.append_record(path, dict(a=np.array([1.0, np.nan]), b=np.float64(2.0), c=np.int64(3)))
    row = ss.read_records(path)[0]
    assert row == dict(a=[1.0, None], b=2.0, c=3) and np.isnan(np.array(row["a"], dtype=float)[1])
    with pytest.raises(ValueError):
        ss.append_record(path, dict(a=np.inf))


# ---------------------------------------------------------------- 11. 外側の評価のコード（合成データ）
def w_known(n_nodes: int = 16) -> np.ndarray:
    """既知の読み出し（正の重み。V の peak が正になる）。"""
    return np.abs(np.random.default_rng(0).normal(size=n_nodes)) + 0.1


def known_readout_data(structure="S128", fold=1, delta=2.0, seed=20261114, params=None):
    """既知の読み出し w で作った V。held の濃度の観測だけに定数 delta を足す → held の V̂ との MSE は delta² になるはず。"""
    kind, n_nodes = STRUCTURES[structure]
    params = params or dict(alpha=0.5, input_scale=1.0)
    raw = ns.raw_states(kind, n_nodes, params, seed, CONCENTRATIONS)
    w = w_known(n_nodes)
    log10_c = np.repeat(CONCENTRATIONS, 3)
    voltage = np.array([ns.readout_features(kind, raw[c]) @ w for c in log10_c])
    voltage[log10_c == CONCENTRATIONS[fold]] += delta
    selection = dict(series="current", method="sobol", structure=structure, rep=1, fold=fold, budget=16, params=params, beta=1e-10)
    return selection, voltage, log10_c


def test_outer_evaluation_recovers_known_mse():
    selection, voltage, log10_c = known_readout_data()
    variant = dict(readout="single", beta=1e-10, beta_rule="selected")
    v_rows, ca_rows = outer.evaluate_fold(selection, variant, voltage, None, log10_c, [20261114])
    row = v_rows[0]
    assert ca_rows == [] and np.isclose(row["v_mse"], 4.0, rtol=1e-3) and np.isclose(row["v_pearson"], 1.0, atol=1e-3)
    held_mean = voltage[log10_c == CONCENTRATIONS[1]].mean(0)
    expected = ns.raw_states("single", 16, selection["params"], 20261114, CONCENTRATIONS)[CONCENTRATIONS[1]][0] @ w_known()
    assert np.isclose(row["v_peak_observed"], features(held_mean, "voltage")["peak"])
    assert np.isclose(row["v_peak_ratio"], features(expected, "voltage")["peak"] / features(held_mean, "voltage")["peak"], rtol=1e-3)
    assert row["held_out"] == CONCENTRATIONS[1] and row["v_pearson_undefined_reason"] == "" and row["v_peak_ratio_undefined_reason"] == ""
    assert row["state_sd_x"] > 0 and np.isnan(row["state_sd_xs"])


def test_outer_matches_independent_ridge_solution():
    """別の seed（評価用の 2 番目）でも、train3 の正規方程式を直接解いた V̂ の MSE と一致する。held の観測は評価にだけ使う。"""
    selection, voltage, log10_c = known_readout_data(fold=2)
    variant = dict(readout="single", beta=1e-3, beta_rule="selected")
    seed = ns.EVALUATION_SEEDS[1]
    row = outer.evaluate_fold(selection, variant, voltage, None, log10_c, [seed])[0][0]
    raw = ns.raw_states("single", 16, selection["params"], seed, CONCENTRATIONS)
    held = CONCENTRATIONS[2]
    x = np.vstack([np.tile(raw[c][0], (3, 1)) for c in CONCENTRATIONS if c != held])
    y = np.concatenate([voltage[log10_c == c].ravel() for c in CONCENTRATIONS if c != held])
    w = np.linalg.solve(x.T @ x + 1e-3 * np.eye(16), x.T @ y)
    assert np.isclose(row["v_mse"], np.mean((raw[held][0] @ w - voltage[log10_c == held].mean(0)) ** 2), rtol=1e-8)


def test_outer_variants_for_t128_and_beta_reselection():
    selection, voltage, log10_c = known_readout_data("T128", fold=0, params=dict(alpha_s=0.5, alpha_v=0.5, input_scale=1.0, inter_scale=0.5))
    selection["beta"] = 1e-3
    out = outer.variants(selection, voltage, log10_c, TEST_GRID)
    assert [(v["readout"], v["beta_rule"]) for v in out] == [("two", "selected"), ("both", "fixed_from_T128"), ("both", "reselected_inner")]
    assert out[1]["beta"] == 1e-3 and out[2]["beta"] in TEST_GRID
    selection["structure"] = "S128"
    assert len(outer.variants(selection, voltage, log10_c, TEST_GRID)) == 1
    changed = voltage.copy()
    changed[log10_c == CONCENTRATIONS[0]] += 7.0                                                  # held の観測を変えても β の選び直しは変わらない
    selection["structure"] = "T128"
    assert outer.reselect_beta(selection, changed, log10_c, TEST_GRID) == out[2]["beta"]


def test_outer_calcium_stage_on_synthetic_data():
    selection, voltage, log10_c = known_readout_data(delta=0.0)
    selection["params"] = dict(alpha=0.5, input_scale=1.0)
    truth = model.CalciumParams(theta=1.0, sigma=1.0, g0=5.0, tau_c=2.0)
    raw = ns.raw_states("single", 16, selection["params"], 20261114, CONCENTRATIONS)
    calcium = np.array([model.predict_calcium(np.maximum(ns.readout_features("single", raw[c]) @ np.random.default_rng(0).normal(size=16), 0), truth, 0.4)["calcium"]
                        for c in log10_c])
    bounds = json.load(open(outer.CONFIG))["calcium"]["bounds"]
    v_rows, ca_rows = outer.evaluate_fold(selection, dict(readout="single", beta=1e-3, beta_rule="selected"), voltage, calcium, log10_c, [20261114], bounds)
    assert len(ca_rows) == 1 and np.isfinite(ca_rows[0]["ca_mse"]) and "ca_coef_theta" in ca_rows[0] and ca_rows[0]["ca_status"] in (1, 2, 3, 4, 0)


def test_non_nested_s1_selection_and_fresh():
    selection, voltage, log10_c = known_readout_data(delta=0.0)
    candidates = [dict(alpha=a, input_scale=1.0) for a in (0.05, 0.5, 1.0)]
    chosen = outer.s1_select("single", 16, candidates, voltage, log10_c, TEST_GRID)
    scores = [ns.objective(ns.s1_scores("single", 16, p, ns.SELECTION_SEEDS, voltage, log10_c, TEST_GRID), TEST_GRID) for p in candidates]
    assert chosen["index"] == int(np.argmin([s[1] for s in scores])) and chosen["beta"] == TEST_GRID[scores[chosen["index"]][2]]
    assert outer.s1_fresh("single", 16, chosen["params"], chosen["beta"], voltage, log10_c).shape == (5, 4)


# ---------------------------------------------------------------- 構造ごとの状態
def test_states_match_existing_structure_features(monkeypatch):
    """5 つの読み出しの種類が、既存の構造比較の readout_features（100 ノード）と同じ状態を作る。"""
    import structure_compare as old
    monkeypatch.undo()
    cases = [("single", "S100", dict(alpha=0.2, input_scale=0.3)), ("two", "T100", dict(alpha_s=0.05, alpha_v=0.2, input_scale=0.1, inter_scale=0.3)),
             ("both", "T100-both", dict(alpha_s=0.05, alpha_v=0.2, input_scale=0.1, inter_scale=0.3)),
             ("tied", "T100-tied", dict(alpha=0.1, input_scale=0.1, inter_scale=0.3))]
    for kind, old_name, params in cases:
        mine = ns.readout_states(kind, 100, params, 20261109, [-6.0])[-6.0]
        assert np.array_equal(mine, old.readout_features(old_name, params, 20261109, [-6.0])[-6.0]) and mine.shape[1] == ns.readout_width(kind, 100)


def test_every_structure_runs_one_point():
    voltage, log10_c = synthetic()
    for structure, (kind, n_nodes) in STRUCTURES.items():
        for range_name in ns.RANGES:
            space = ns.search_space(kind, range_name)
            z = np.full(len(space), 0.5)
            params = ns.unit_to_params(z, space)
            states = ss.point_states(structure, params, CONCENTRATIONS)
            assert states[0][-6.0].shape == (600, ns.readout_width(kind, n_nodes))
            record = ss.fold_record(dict(series=range_name, method="sobol", structure=structure, rep=1, fold=0), 1, params, z, states, voltage, log10_c,
                                    TEST_GRID, ns.grid_sha256(TEST_GRID), {})
            assert np.array(record["mse"]).shape == (5, 3, N_BETA) and np.isfinite(record["j"])


# ---------------------------------------------------------------- 外側の V の指標の定義（waveform_features の規則）
def test_outer_v_metrics_follow_waveform_features_rules():
    t = np.arange(600)
    bump = ((t >= 200) & (t < 400)) * 2.0
    observed = np.tile(bump, (4, 1)) + np.random.default_rng(0).normal(0, 0.1, (4, 600))
    prediction = 0.5 * bump
    row = outer.v_metrics(prediction, observed)
    mean = observed.mean(0)
    assert np.isclose(row["v_mse"], np.mean((prediction - mean) ** 2))                                   # 全 600 フレーム
    assert np.isclose(row["v_pearson"], wf.pearson(prediction, mean)[0]) and row["v_pearson_undefined_reason"] == ""   # 10〜30 s
    assert np.isclose(row["v_peak_ratio"], 1.0 / features(mean, "voltage")["peak"])                       # 既存の peak（10〜14 s）の予測 ÷ 実測
    flat = outer.v_metrics(np.zeros(600), observed)                                                       # 予測が定数
    assert np.isnan(flat["v_pearson"]) and flat["v_pearson_undefined_reason"] == "zero_variance"
    low = outer.v_metrics(prediction, np.tile(0.01 * bump, (4, 1)) + np.random.default_rng(1).normal(0, 1.0, (4, 600)))   # 実測が低応答
    assert np.isnan(low["v_peak_ratio"]) and low["v_peak_ratio_undefined_reason"] == "low_response" and low["v_observed_low_response"]
    assert "v_corr" not in row and "v_amp_ratio" not in row                                               # 全 600 フレームの相関・SD の比は使わない


# ---------------------------------------------------------------- stream の排他ロック
@pytest.fixture(scope="module")
def sobol_only(tmp_path_factory):
    """Sobol だけを終えた結果フォルダ（S128、反復 1、全 fold、16 点）。TPE の準備に使う。"""
    original = dict(STRUCTURES)
    for name, n in SMALL.items():
        STRUCTURES[name] = (STRUCTURES[name][0], n)
    voltage, log10_c = synthetic()
    folder = tmp_path_factory.mktemp("sobol_only")
    search(folder, voltage, log10_c, tpe=False)
    STRUCTURES.update(original)
    return folder


def listing(directory) -> dict:
    return {f: os.path.getsize(os.path.join(directory, f)) for f in sorted(os.listdir(directory))}


def test_second_tpe_process_is_refused_before_any_write(sobol_only, tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    directory = ss.stream_dir(folder, "current", "S128", 1, "tpe", 0)
    with ss.stream_lock(directory):                                                              # 1 つ目のプロセスが扱っている
        before = listing(directory)
        with pytest.raises(ValueError, match="lock"):
            ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
        assert listing(directory) == before == {"lock": 0}                                       # journal・記録・stream.json・events は作られない
    ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)                  # ロックが解放されれば走る
    assert len(records(folder, "tpe", 0)) == BUDGETS[-1] - N_INIT


def test_second_sobol_process_is_refused_before_any_write(tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    search(folder, voltage, log10_c, folds=(0, 1), budgets=[12], tpe=False)
    sizes = {f: listing(ss.stream_dir(folder, "current", "S128", 1, "sobol", f)) for f in (0, 1)}
    with ss.stream_lock(ss.stream_dir(folder, "current", "S128", 1, "sobol", 1)):                     # fold 1 の stream を別のプロセスが扱っている
        with pytest.raises(ValueError, match="lock"):
            ss.run_sobol_job(folder, "current", "S128", 1, [0, 1], BUDGETS, voltage, log10_c)           # 全 fold のロックをまとめて取る。fold 0 にも書かない
    assert {f: listing(ss.stream_dir(folder, "current", "S128", 1, "sobol", f)) for f in (0, 1)} == sizes


def test_different_streams_run_concurrently(sobol_only, tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    with ss.stream_lock(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0)):                       # fold 0 を扱っている間に、fold 1 は走る
        ss.run_tpe_job(folder, "current", "S128", 1, 1, N_INIT, BUDGETS, voltage, log10_c)
        ss.run_sobol_job(folder, "current", "S128", 2, [0], [12], voltage, log10_c)                    # 別の反復の Sobol も走る
    assert len(records(folder, "tpe", 1)) == BUDGETS[-1] - N_INIT and len(records(folder, "sobol", 0, rep=2)) == 12


CHILD = """
import sys, time
import structure_search_128 as ss
from awa_vca.nested_selection import STRUCTURES
from test_structure_search_128 import synthetic, SMALL, N_INIT, BUDGETS
for name, n in SMALL.items():
    STRUCTURES[name] = (STRUCTURES[name][0], n)
folder, flag, k, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
voltage, log10_c = synthetic()
calls = [0]
def hang_after(function):
    def wrapped(*args, **kwargs):
        calls[0] += 1
        if calls[0] == k:                  # k 回目で止まって待つ（親が SIGKILL する）
            open(flag, 'w').write('hung')
            time.sleep(600)
        return function(*args, **kwargs)
    return wrapped
if mode == 'evaluate':                     # 提案の後・記録の前（評価の途中）
    ss.fold_record = hang_after(ss.fold_record)
else:                                      # 記録を追記して fsync した後・study.tell の前
    original_tell = ss.optuna.Study.tell
    def tell(self, *args, **kwargs):
        return hang_after(lambda: original_tell(self, *args, **kwargs))()
    ss.optuna.Study.tell = tell
ss.run_tpe_job(folder, 'current', 'S128', 1, 0, N_INIT, BUDGETS, voltage, log10_c)
"""


def test_killed_process_releases_lock_and_resume_matches_uninterrupted(base, sobol_only, tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    flag = str(tmp_path / "hung")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=f"{root}:{root / 'tests'}", PYTHONWARNINGS="ignore")
    child = subprocess.Popen([sys.executable, "-c", CHILD, folder, flag, "3", "evaluate"], env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if os.path.exists(flag) or child.poll() is not None:
                break
            time.sleep(0.2)
        assert os.path.exists(flag), "子プロセスが所定の位置に来なかった"
        directory = ss.stream_dir(folder, "current", "S128", 1, "tpe", 0)
        before = listing(directory)
        with pytest.raises(ValueError, match="lock"):                                          # 実行中の別プロセスのロックで、2 つ目は書き込み前に止まる
            ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
        assert listing(directory) == before
    finally:
        child.kill()                                                                           # 強制終了（SIGKILL）
        child.wait()
    assert len(records(folder, "tpe", 0)) == 2                                                  # 3 回目の評価の途中（孤立した試行が journal に残る）
    ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)               # ロックは終了で解放済み。再開
    assert strip(records(folder, "tpe", 0)) == strip(records(base, "tpe", 0))
    assert records(folder, "tpe", 0, name="selections.jsonl") == records(base, "tpe", 0, name="selections.jsonl")
    assert os.path.exists(os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "events.jsonl"))


# ---------------------------------------------------------------- TPE の seed 方式（論理評価番号・FAIL の扱い）
class SpyingSampler(optuna.samplers.TPESampler):
    """sample_relative が見る履歴（COMPLETE・PRUNED）の数を記録する。"""
    seen = []

    def sample_relative(self, study, trial, search_space):
        SpyingSampler.seen.append(len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED))))
        return super().sample_relative(study, trial, search_space)


REAL_MAKE_SAMPLER = ss.make_sampler


def spying_make_sampler(seed):
    sampler = REAL_MAKE_SAMPLER(seed)
    sampler.__class__ = SpyingSampler
    return sampler


def test_each_proposal_is_based_on_all_completed_history(base, sobol_only, tmp_path):
    """提案の直前の完了試行の数は n − 1（FAIL は数えない）。FAIL があると optuna の trial.number だけがずれ、論理評価番号・提案は同じ。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    SpyingSampler.seen = []
    with mock.patch.object(ss, "make_sampler", spying_make_sampler):
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, [12], voltage, log10_c)                 # 12 評価まで
        path = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "journal.log")
        study = optuna.load_study(study_name="current_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))
        study.ask()                                                                                # 孤立した試行（trial.number = 12）
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)               # 再開して 16 評価まで
    rows, expected = records(folder, "tpe", 0), records(base, "tpe", 0)
    assert SpyingSampler.seen == list(range(N_INIT, BUDGETS[-1]))                                    # n = 9..16 の提案の直前に n − 1 件
    assert [r["complete_before_ask"] for r in rows] == [r["trial"] - 1 for r in rows]
    assert [r["logical_evaluation"] for r in rows] == [r["trial"] for r in rows] == list(range(N_INIT + 1, BUDGETS[-1] + 1))
    assert [r["optuna_trial_number"] for r in expected] == [r["trial"] - 1 for r in expected]         # FAIL が無ければ trial.number = n − 1
    assert [r["optuna_trial_number"] for r in rows] == [r["trial"] - 1 for r in rows[:4]] + [r["trial"] for r in rows[4:]]   # 12 の後は FAIL 1 件ぶんずれる
    assert [r["params"] for r in rows] == [r["params"] for r in expected] and [r["j"] for r in rows] == [r["j"] for r in expected]
    study = optuna.load_study(study_name="current_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))
    states = [t.state for t in study.get_trials(deepcopy=False)]
    assert states.count(TrialState.COMPLETE) == BUDGETS[-1] and states.count(TrialState.FAIL) == 1
    assert records(folder, "tpe", 0, name="selections.jsonl")[-1]["budget"] == BUDGETS[-1]            # 予算は COMPLETE の数で数える（FAIL は数えない）
    assert records(folder, "tpe", 0, name="selections.jsonl") == records(base, "tpe", 0, name="selections.jsonl")


@pytest.mark.parametrize("where", ["first_proposal", "middle_evaluation", "after_record"])
def test_resume_from_different_interruption_points(base, sobol_only, tmp_path, where):
    """中断の位置（1 回目の評価の途中、4 回目の評価の途中、14 点目の記録の直後）を変えて再開しても、全部一致する。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    original_fold, original_append = ss.fold_record, ss.append_record
    calls = [0]

    def interrupted_fold(*args, **kwargs):
        calls[0] += 1
        if calls[0] == {"first_proposal": 1, "middle_evaluation": 4}.get(where):
            raise KeyboardInterrupt
        return original_fold(*args, **kwargs)

    def interrupted_append(path, record):
        original_append(path, record)
        if where == "after_record" and record.get("method") == "tpe" and "mse" in record and record["trial"] == 14:
            raise KeyboardInterrupt

    with mock.patch.object(ss, "fold_record", interrupted_fold), mock.patch.object(ss, "append_record", interrupted_append):
        with pytest.raises(KeyboardInterrupt):
            ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    rows, expected = records(folder, "tpe", 0), records(base, "tpe", 0)
    keys = ("params", "z", "j", "j_beta", "beta", "beta_index", "trial", "logical_evaluation", "complete_before_ask", "tpe_seed", "mse")
    assert [{k: r[k] for k in keys} for r in rows] == [{k: r[k] for k in keys} for r in expected]
    assert records(folder, "tpe", 0, name="selections.jsonl") == records(base, "tpe", 0, name="selections.jsonl")      # 最終の選択（h*・β*・J）
    assert [r["trial"] for r in rows] == list(range(N_INIT + 1, BUDGETS[-1] + 1))


def test_seed_scheme_is_documented_in_plan():
    scheme = ss.SEED_SCHEME
    assert {"formula", "logical_evaluation", "optuna_trial_number", "fail_handling", "history", "difference"} <= set(scheme)
    assert "基本 seed + n" in scheme["formula"] and "FAIL" in scheme["fail_handling"] and "標準" in scheme["difference"]
    assert "seed 方式" in ss.__doc__ and "排他" in ss.__doc__


# ---------------------------------------------------------------- 件数の manifest と REPORT の見出し
def test_record_manifest_counts():
    m = ss.record_manifest(128)
    assert m["total_records"] == collect.FULL_RUN_ROWS == 107_520
    names = ["current_256", "current_512", "wide_256", "wide_512"]
    assert [m[n]["per_structure_rep"]["records"] for n in names] == [1536, 2048, 1536, 2048]
    assert m["current_256"]["per_structure_rep"]["unique_h"] == 256 + 128 * 4 and m["current_512"]["per_structure_rep"]["unique_h"] == 256 + 256 * 4
    assert m["current_256"]["per_structure_rep"]["state_generations"] == m["current_256"]["per_structure_rep"]["unique_h"]
    assert m["wide_256"]["per_structure_rep"]["shared_initial_points"] == 128 and m["wide_512"]["per_structure_rep"]["shared_initial_points"] == 0
    assert m["current_256"]["total_records"] == 15 * 1536 and m["wide_512"]["per_structure_rep"]["series"] == "wide"


def test_report_heading_distinguishes_full_run_from_short_check():
    plan = dict(n_init=128, structures=list(STRUCTURES), reps=[1, 2, 3])
    streams = {i: [] for i in range(2 * 5 * 3 * 4 * 2)}
    selections = pd.DataFrame([dict(series=s, budget=b) for s in ("current", "wide") for b in (256, 512)])
    assert collect.run_kind(plan, streams, selections) == ("全探索の集約", [])
    heading, reasons = collect.run_kind(dict(plan, n_init=8), streams, selections)
    assert heading.startswith("短い確認") and "n_init = 8" in reasons[0]
    heading, reasons = collect.run_kind(plan, streams, selections[selections.budget != 512])
    assert heading.startswith("短い確認") and any("系列 current" in r for r in reasons)


# ---------------------------------------------------------------- 記録を先に追記し、その後に tell（止まっても元に戻る）
def run_killed_after_record(folder, tmp_path, voltage, log10_c):
    """実プロセスを、3 回目の評価の記録を追記（fsync）した直後・study.tell の前で SIGKILL する。"""
    flag = str(tmp_path / "hung_after_record")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=f"{root}:{root / 'tests'}", PYTHONWARNINGS="ignore")
    child = subprocess.Popen([sys.executable, "-c", CHILD, folder, flag, "3", "tell"], env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if os.path.exists(flag) or child.poll() is not None:
                break
            time.sleep(0.2)
        assert os.path.exists(flag), "子プロセスが所定の位置に来なかった"
        directory = ss.stream_dir(folder, "current", "S128", 1, "tpe", 0)
        before = listing(directory)
        with pytest.raises(ValueError, match="lock"):
            ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
        assert listing(directory) == before
    finally:
        child.kill()
        child.wait()


def journal_states(folder):
    path = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "journal.log")
    study = optuna.load_study(study_name="current_S128_rep1_fold0", storage=JournalStorage(JournalFileBackend(path)))
    return [t.state for t in study.get_trials(deepcopy=False)]


def test_killed_after_record_before_tell_resumes_to_uninterrupted(base, sobol_only, tmp_path):
    """記録あり・journal は RUNNING：実プロセスを記録の直後・tell の前で SIGKILL → 再開で記録の J を tell して COMPLETE に戻る。FAIL は出ない。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    run_killed_after_record(folder, tmp_path, voltage, log10_c)
    assert len(records(folder, "tpe", 0)) == 3 and journal_states(folder).count(TrialState.RUNNING) == 1   # 記録は 3 件、3 件目の試行は RUNNING のまま
    ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    rows, expected = records(folder, "tpe", 0), records(base, "tpe", 0)
    assert strip(rows) == strip(expected) and [r["optuna_trial_number"] for r in rows] == [r["optuna_trial_number"] for r in expected]   # trial.number もずれない
    assert records(folder, "tpe", 0, name="selections.jsonl") == records(base, "tpe", 0, name="selections.jsonl")
    states = journal_states(folder)
    assert states.count(TrialState.COMPLETE) == BUDGETS[-1] and states.count(TrialState.FAIL) == 0 and states.count(TrialState.RUNNING) == 0
    event = records(folder, "tpe", 0, name="events.jsonl")[0]
    assert event["completed_from_record"] == [N_INIT + 2] and event["failed_without_record"] == []


def test_running_without_record_is_failed_and_retried_to_uninterrupted(base, sobol_only, tmp_path):
    """記録なし・journal は RUNNING：実プロセスを評価の途中で SIGKILL → 再開で FAIL にし、同じ提案をやり直す（止めずに走らせた場合と同じ結果）。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    flag = str(tmp_path / "hung")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=f"{root}:{root / 'tests'}", PYTHONWARNINGS="ignore")
    child = subprocess.Popen([sys.executable, "-c", CHILD, folder, flag, "3", "evaluate"], env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if os.path.exists(flag) or child.poll() is not None:
                break
            time.sleep(0.2)
        assert os.path.exists(flag)
    finally:
        child.kill()
        child.wait()
    assert len(records(folder, "tpe", 0)) == 2 and journal_states(folder).count(TrialState.RUNNING) == 1
    ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    keys = ("params", "z", "j", "j_beta", "beta", "trial", "logical_evaluation", "complete_before_ask", "tpe_seed", "mse")
    assert [{k: r[k] for k in keys} for r in records(folder, "tpe", 0)] == [{k: r[k] for k in keys} for r in records(base, "tpe", 0)]
    assert journal_states(folder).count(TrialState.FAIL) == 1
    event = records(folder, "tpe", 0, name="events.jsonl")[0]
    assert event["failed_without_record"] == [N_INIT + 2] and event["completed_from_record"] == []


def test_record_params_must_match_journal(sobol_only, tmp_path):
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    original_tell = optuna.Study.tell
    calls = [0]

    def interrupted_tell(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt
        return original_tell(self, *args, **kwargs)

    with mock.patch.object(optuna.Study, "tell", interrupted_tell):
        with pytest.raises(KeyboardInterrupt):
            ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)           # 2 件目の記録の後・tell の前
    path = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "evaluations.jsonl")
    rows = ss.read_records(path)
    rows[-1]["params"]["alpha"] *= 1.01                                                             # 記録の params を書き換える
    os.remove(path)
    for r in rows:
        ss.append_record(path, r)
    with pytest.raises(ValueError, match="params が記録と違う"):
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)


def test_record_is_written_before_tell(sobol_only, tmp_path):
    """tell が呼ばれる時点で、その評価の記録がすでにファイルにある。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    path = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "evaluations.jsonl")
    original_tell, seen = optuna.Study.tell, []

    def spying_tell(self, trial, *args, **kwargs):
        seen.append((trial.number, [r["optuna_trial_number"] for r in ss.read_records(path)]))
        return original_tell(self, trial, *args, **kwargs)

    with mock.patch.object(optuna.Study, "tell", spying_tell):
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    assert len(seen) == BUDGETS[-1] - N_INIT and all(number in numbers for number, numbers in seen)


# ---------------------------------------------------------------- SVD の経路（train.design_matrix・ridge_svd）
def two_seed_states(structure="T128", params=None):
    """小さい構造の状態 {c: (600, d)}（選択用 seed の 1 つ目）と合成の観測。"""
    kind, n_nodes = STRUCTURES[structure]
    params = params or dict(alpha_s=0.1, alpha_v=0.2, input_scale=0.1, inter_scale=0.3)
    voltage, log10_c = synthetic()
    return ns.readout_states(kind, n_nodes, params, ns.SELECTION_SEEDS[0], CONCENTRATIONS), voltage, log10_c


def test_design_and_ridge_svd_are_bitwise_identical_to_solver_check():
    """train.design_matrix・ridge_svd は、solver_accuracy_check.design・svd_all と同じ演算：ビット単位で一致する。"""
    states, voltage, log10_c = two_seed_states()
    betas = LEGACY_BETAS + [1e-15, 1e-9] + TEST_GRID
    for members in ([-9.0, -8.0], [-8.0, -6.0, -5.0], CONCENTRATIONS):
        z, y = train.design_matrix(states, voltage, log10_c, members)
        z_ref, y_ref = sc.design(states, voltage, log10_c, members)
        assert np.array_equal(z, z_ref) and np.array_equal(y, y_ref)
        weights, reference = train.ridge_svd(z, y, betas), sc.svd_all(z_ref, y_ref, betas)[0]
        assert len(weights) == len(betas) and all(np.array_equal(w, r) for w, r in zip(weights, reference))
    terms = train.gram_terms(states, voltage, log10_c)                                                # ZᵀZ = Σ n_c XᵀX、Zᵀy = Σ Xᵀ Σ v
    z, y = train.design_matrix(states, voltage, log10_c, [-8.0, -5.0])
    assert np.allclose(z.T @ z, sum(terms[c][2] * terms[c][0] for c in (-8.0, -5.0)), rtol=1e-10)
    assert np.allclose(z.T @ y, sum(terms[c][1] for c in (-8.0, -5.0)), rtol=1e-10, atol=1e-10)


def test_loco_scores_match_solver_check_svd_path():
    """loco_scores の MSE・tr(G) は、solver_accuracy_check の svd 経路で同じ問題を解いた値と一致する。"""
    states, voltage, log10_c = two_seed_states("T128-both", dict(alpha_s=0.1, alpha_v=0.2, input_scale=0.1, inter_scale=0.3))
    states = {c: np.hstack([x, x ** 2]) for c, x in states.items()}                                    # 幅の違う状態でも同じ
    scores = ns.loco_scores(states, voltage, log10_c, TEST_GRID)
    assert scores["mse"].shape == (4, N_BETA) and scores["vhat_sd"].shape == (4, N_BETA) and scores["gram_trace"].shape == (4,)
    for f, held in enumerate(CONCENTRATIONS):
        rest = [c for c in CONCENTRATIONS if c != held]
        z, y = sc.design(states, voltage, log10_c, rest)
        mean = voltage[log10_c == held].mean(0)
        expected = [np.mean((states[held] @ w - mean) ** 2) for w in sc.svd_all(z, y, TEST_GRID)[0]]
        assert np.allclose(scores["mse"][f], expected, rtol=1e-12, atol=0), (f, scores["mse"][f] / expected - 1)
        n = {c: int((log10_c == c).sum()) for c in rest}
        assert np.isclose(scores["gram_trace"][f], sum(n[c] * np.sum(states[c] ** 2) for c in rest), rtol=1e-12)     # tr G = Σ n_c ‖X_c‖_F²
        assert np.isclose(scores["obs_sd"][f], ns.window_sd(mean))


def test_svd_is_computed_once_per_training_set():
    """SVD は学習の組ごとに 1 回（β の数に依らない）。train3 なら 3 回、train 4 濃度なら 4 回、選択用 seed 5 つなら 5 倍。"""
    states, voltage, log10_c = two_seed_states("S128", dict(alpha=0.3, input_scale=0.4))
    train3 = log10_c != CONCENTRATIONS[0]
    with mock.patch.object(np.linalg, "svd", wraps=np.linalg.svd) as svd:
        ns.loco_scores(states, voltage, log10_c, TEST_GRID)
        assert svd.call_count == 4
        svd.reset_mock()
        ns.loco_scores(states, voltage[train3], log10_c[train3], TEST_GRID)
        assert svd.call_count == 3
        svd.reset_mock()
        ns.loco_scores(states, voltage[train3], log10_c[train3], TEST_GRID[:2])
        assert svd.call_count == 3                                                                     # β の数を変えても同じ
        svd.reset_mock()
        record_states = ss.point_states("S128", dict(alpha=0.3, input_scale=0.4), CONCENTRATIONS)
        ss.fold_record(dict(series="current", method="sobol", structure="S128", rep=1, fold=0), 1, dict(alpha=0.3, input_scale=0.4), np.array([0.5, 0.5]),
                       record_states, voltage, log10_c, TEST_GRID, ns.grid_sha256(TEST_GRID), {})
        assert svd.call_count == len(ns.SELECTION_SEEDS) * 3


# ---------------------------------------------------------------- β の格子（設定ファイル・hash）
def test_load_beta_grid_reads_and_checks_the_file(tmp_path):
    path = str(tmp_path / "grid.json")
    write_beta_grid(path, TEST_GRID)
    betas, sha = ns.load_beta_grid(path)
    assert betas == TEST_GRID and sha == ns.grid_sha256(TEST_GRID) == hashlib.sha256(json.dumps(TEST_GRID).encode()).hexdigest()   # state_diagnostics と同じ計算
    write_beta_grid(path, LEGACY_BETAS)
    assert ns.load_beta_grid(path)[0] == LEGACY_BETAS
    cases = {"grid_sha256 が grid と合わない": dict(grid=TEST_GRID, grid_sha256="0" * 64),
             "昇順でない": dict(grid=[1.0, 0.5], grid_sha256=ns.grid_sha256([1.0, 0.5])),
             "同じ値がある": dict(grid=[1.0, 1.0], grid_sha256=ns.grid_sha256([1.0, 1.0])),
             "0 以下": dict(grid=[0.0, 1.0], grid_sha256=ns.grid_sha256([0.0, 1.0])),
             "有限でない": dict(grid=[1.0, float("inf")], grid_sha256=ns.grid_sha256([1.0, 1.0])),
             "grid が無い": dict(grid_sha256="x"), "grid_sha256 が無い": dict(grid=[1.0]), "list でない": dict(grid=1.0, grid_sha256="x")}
    for label, config in cases.items():
        json.dump(config, open(path, "w"))
        with pytest.raises(ValueError):
            ns.load_beta_grid(path)


def test_prepare_records_beta_grid_in_plan(tmp_path, monkeypatch):
    """prepare は格子を読んで plan.json に betas・beta_grid_sha256・beta_grid_source を書き、写しを beta_grid.json に置く（tmp にだけ書く）。"""
    monkeypatch.setattr(ss, "check_source_hashes", lambda recordings: pd.DataFrame(dict(file=[], sha256=[])))        # 実データのファイルは読まない
    grid_path = str(tmp_path / "my_grid.json")
    write_beta_grid(grid_path, TEST_GRID)
    folder = str(tmp_path / "run")
    os.makedirs(folder)
    ss.prepare(folder, "test", "確認", N_INIT, grid_path)
    plan = json.load(open(os.path.join(folder, "plan.json")))
    assert plan["betas"] == TEST_GRID and plan["beta_grid_sha256"] == ns.grid_sha256(TEST_GRID) and plan["beta_grid_source"] == grid_path
    assert open(os.path.join(folder, "beta_grid.json")).read() == open(grid_path).read()
    assert plan["plan"] == "docs/structure_search_128_revision_plan.md" == ss.PLAN
    assert list(plan["series"]) == ["current", "wide"] and plan["series"]["wide"]["range"] == "wide"
    assert plan["spaces"]["wide"]["T128"]["inter_scale"] == [0.001, 10.0] and plan["spaces"]["current"]["T128"]["inter_scale"] == [0.03, 1.0]
    assert ss.plan_betas(folder) == (TEST_GRID, ns.grid_sha256(TEST_GRID))
    assert set(os.listdir(folder)) >= {"plan.json", "beta_grid.json", "manifest.json", "tpe_seeds.csv", "streams"}
    bad = str(tmp_path / "bad_grid.json")
    write_beta_grid(bad, TEST_GRID, sha="0" * 64)
    other = str(tmp_path / "run2")
    os.makedirs(other)
    with pytest.raises(ValueError, match="grid_sha256"):
        ss.prepare(other, "test", "確認", N_INIT, bad)
    assert os.listdir(other) == []                                                                       # 格子が不正なら何も書かない


def test_main_requires_beta_grid_for_new_run_and_refuses_it_on_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                                                          # results/ は tmp の下（実データの結果には書かない）
    monkeypatch.setattr(sys, "argv", ["structure_search_128.py", "--name", "x"])
    with pytest.raises(ValueError, match="beta-grid"):
        ss.main()
    write_beta_grid("bad.json", TEST_GRID, sha="0" * 64)
    monkeypatch.setattr(sys, "argv", ["structure_search_128.py", "--name", "x", "--beta-grid", "bad.json"])
    with pytest.raises(ValueError, match="grid_sha256"):
        ss.main()
    assert not os.path.exists("results")                                                                 # 結果フォルダを作る前に止まる
    monkeypatch.setattr(sys, "argv", ["structure_search_128.py", "--resume", "somewhere", "--beta-grid", "bad.json"])
    with pytest.raises(ValueError, match="resume"):
        ss.main()


def test_job_stops_before_writing_when_plan_grid_is_changed(sobol_only, tmp_path):
    """plan.json の betas を書き換える（beta_grid_sha256 はそのまま）と、Sobol・TPE のジョブは何も書かずに ValueError。"""
    voltage, log10_c = synthetic()
    folder = str(tmp_path / "f")
    shutil.copytree(sobol_only, folder)
    plan = json.load(open(os.path.join(folder, "plan.json")))
    plan["betas"][0] *= 2
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"))
    before = snapshot(folder)
    with pytest.raises(ValueError, match="hash"):
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    with pytest.raises(ValueError, match="hash"):
        ss.run_sobol_job(folder, "current", "S128", 3, [0, 1], BUDGETS, voltage, log10_c)               # 新しい反復（stream が無い）でも何も作らない
    with pytest.raises(ValueError, match="hash"):
        ss.run_jobs(folder, ss.parse_args(["--structures", "S128", "--reps", "1", "--folds", "0", "--n-init", str(N_INIT), "--budgets", "12"]), voltage, log10_c)
    assert snapshot(folder) == dict(before, **{"invocations.jsonl": os.path.getsize(os.path.join(folder, "invocations.jsonl"))})   # run_jobs の引数の記録だけが増える
    assert not any(os.path.isdir(ss.stream_dir(folder, "current", "S128", 3, "sobol", f)) for f in (0, 1))


def test_resume_stops_when_existing_records_have_other_grid_hash(base, sobol_only, tmp_path):
    voltage, log10_c = synthetic()

    def rewrite(path, change):
        rows = ss.read_records(path)
        os.remove(path)
        for r in rows:
            ss.append_record(path, change(r))

    other = "0" * 64
    # (1) Sobol の記録の hash が違う：Sobol の再開も、それを登録する TPE も止まる
    folder = str(tmp_path / "sobol")
    shutil.copytree(sobol_only, folder)
    rewrite(os.path.join(ss.stream_dir(folder, "current", "S128", 1, "sobol", 0), "evaluations.jsonl"), lambda r: dict(r, beta_grid_sha256=other))
    with pytest.raises(ValueError, match="beta_grid_sha256"):
        ss.run_sobol_job(folder, "current", "S128", 1, [0], BUDGETS, voltage, log10_c)
    with pytest.raises(ValueError, match="beta_grid_sha256"):
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, BUDGETS, voltage, log10_c)
    assert not os.path.exists(os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "journal.log"))    # 何も書かない
    # (2) TPE の記録の hash が違う
    folder = str(tmp_path / "tpe_records")
    shutil.copytree(base, folder)
    path = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 0), "evaluations.jsonl")
    rewrite(path, lambda r: dict(r, beta_grid_sha256=other))
    before, content = snapshot(folder), open(path).read()
    with pytest.raises(ValueError, match="beta_grid_sha256"):
        ss.run_tpe_job(folder, "current", "S128", 1, 0, N_INIT, [12, 16, 20], voltage, log10_c)
    assert snapshot(folder) == before and open(path).read() == content                                   # 何も書き足さない
    # (3) stream.json の hash が違う（記録は plan と同じ）
    folder = str(tmp_path / "stream_json")
    shutil.copytree(base, folder)
    info = os.path.join(ss.stream_dir(folder, "current", "S128", 1, "tpe", 2), "stream.json")
    saved = json.load(open(info))
    assert saved["beta_grid_sha256"] == ns.grid_sha256(TEST_GRID)
    json.dump(dict(saved, beta_grid_sha256=other), open(info, "w"))
    before = snapshot(folder)
    with pytest.raises(ValueError, match="beta_grid_sha256"):
        ss.run_tpe_job(folder, "current", "S128", 1, 2, N_INIT, BUDGETS, voltage, log10_c)
    assert snapshot(folder) == before
    # (4) Sobol の再開：hash が合う記録なら、止めずに走らせた場合と同じ
    folder = str(tmp_path / "ok")
    search(folder, voltage, log10_c, folds=(0,), budgets=[12], tpe=False)
    search(folder, voltage, log10_c, folds=(0,), budgets=BUDGETS, tpe=False)
    assert strip(records(folder, "sobol", 0)) == strip(records(base, "sobol", 0))
