"""record_cv_outer_refit.py・record_cv_outer_score.py・awa_vca/record_cv_outer.py のテスト。合成データだけ（tmp_path。小さい上流 n = 8、U = 4 点、U_D = 2 点、β 3 点、B_D 1 点）。

実データの再学習・採点はしない（configs/record_cv_outer.json は、内側の config との一致と作業の件数を、ファイルを読んで確かめるだけで、CLI を走らせない）。
結果フォルダは check_folder.RESULTS を tmp に差し替えて作る。作業のプロセスは、spawn（processes = 2）の実行を 1 回、他は同期の実行器（作業をその場で実行）。
- 内側の選択（selection.json）の sha256 の照合（読む前）、内側の config・コードとの照合、φ の検査
- 作業の一覧（実 config の件数、D の連鎖の共有、D2 の前提の D1 は D2 の φ で作る）
- 外側学習 48 ペアの列だけを読むこと、評価ペアの値を変えても第 1 段の出力（凍結）が変わらないこと
- 凍結の条件（完了・異常なし）、第 2 段が凍結の検査の前に評価の列を読まないこと
- 主の代表解と感度の代表解の分離、採点不能（次点に切り替えない）、推定の未達は記録して続ける、非有限値・共有状態の不一致は停止
- 採点式を手計算と照合、E から分母・平均予測を作らないこと
- 保存と再開（完了済みの再利用、凍結が通しの実行と同じ、科学的な仕様の変更で拒否、limit_seconds の延長は再利用）、内側の tasks/ を開かないこと
"""
import builtins
import contextlib
import glob
import inspect
import json
import os
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest
import threadpoolctl

import record_cv_inner as ri
import record_cv_outer_refit as refit
import record_cv_outer_score as score
from awa_vca import check_folder, data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_outer as rco
from awa_vca import record_cv_scoring as rs
from awa_vca import record_cv_tasks as rct
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf
from tests import record_cv_fixtures as fx

CONCENTRATIONS = [-9, -8, -7, -6, -5]
DEFAULT_CHOICES = dict(A=dict(h=2, beta_index=1), A_aux=dict(h=1, beta_index=0), B=dict(h=3, beta_index=2), C=dict(h=2, tau_index=1, beta_index=1),
                       C_aux=dict(h=1, tau_index=2, beta_index=0), E=dict(beta_index=1), D1=dict(h=1, beta_index=0), D1_sens=dict(h=0, beta_index=0),
                       D2=dict(h=0, beta_index=0), D2_sens=dict(h=0, beta_index=0))


# ---------------------------------------------------------------- 準備
@contextlib.contextmanager
def results_in(path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check_folder, "RESULTS", str(path))
        yield


class SyncExecutor:
    """submit したその場で実行する（プロセスを作らない）。"""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    def shutdown(self, *args, **kwargs):
        pass


@contextlib.contextmanager
def inprocess():
    """作業をこのプロセスで実行する（BLAS は 1 スレッド）。返り値：MonkeyPatch（偽の作業の本体などを差し替える）。"""
    with pytest.MonkeyPatch.context() as mp, threadpoolctl.threadpool_limits(limits=1):
        mp.setattr(refit, "ProcessPoolExecutor", SyncExecutor)
        yield mp


def read(path):
    with open(path) as f:
        return f.read()


def selection_of(cfg: dict, choices: dict) -> dict:
    """selection.json と同じ形（models[モデル] = status・phi）。φ の座標は候補集合の点から作る。"""
    u, u_b = ri.candidate_points(cfg)
    c, models = cfg["candidates"], {}
    for model, choice in choices.items():
        grid = c["beta_main" if model in refit.MAIN_GRID else "beta_d"]
        phi = dict(h=choice.get("h"), alpha=None, input_scale=None, alpha_s=None, alpha_v=None, inter_scale=None, tau_index=choice.get("tau_index"), tau_v=None,
                   beta_index=choice["beta_index"], beta=grid[choice["beta_index"]])
        if model == "B":
            phi.update(alpha_s=float(u_b[phi["h"], 0]), alpha_v=float(u_b[phi["h"], 1]), input_scale=float(u_b[phi["h"], 2]), inter_scale=float(u_b[phi["h"], 3]))
        elif model != "E":
            phi.update(alpha=float(u[phi["h"], 0]), input_scale=float(u[phi["h"], 1]))
        if phi["tau_index"] is not None:
            phi["tau_v"] = c["g_v"][phi["tau_index"]]
        models[model] = dict(status="選択", model=model, phi=phi)
    return dict(split=cfg["split"], models=models, references={})


def make_outer(world_config: str, root: str, name: str = "outer", choices: dict = DEFAULT_CHOICES, **changes) -> str:
    """内側の結果フォルダ（config.json・meta.json・selection.json）と、外側の config を作る。返り値：外側の config のパス。"""
    base = json.load(open(world_config))
    inner = os.path.join(root, f"{name}_inner")
    os.makedirs(inner)
    with open(os.path.join(inner, "config.json"), "w") as f:
        json.dump(dict(base, n_inner=3), f)
    with open(os.path.join(inner, "meta.json"), "w") as f:
        json.dump(dict(code={f_: data.file_sha256(f_) for f_ in refit.CODE_FILES if f_.startswith("awa_vca/") or f_ == "v_metrics.py"}), f)
    selection_path = os.path.join(inner, "selection.json")
    with open(selection_path, "w") as f:
        json.dump(selection_of(base, choices), f)
    cfg = {k: base[k] for k in refit.SAME_AS_INNER}
    cfg.update(selection=dict(path=selection_path, sha256=data.file_sha256(selection_path)), inner_run=inner, processes=1, limit_seconds=3600)
    cfg.update(changes)
    path = os.path.join(root, f"{name}_config.json")
    with open(path, "w") as f:
        json.dump(cfg, f)
    return path


def run_dirs(results) -> list:
    return sorted(d for d in glob.glob(os.path.join(str(results), "*", "record_cv_outer_refit", "*")) if os.path.isdir(d))


def run_refit(config: str, results, resume=None) -> tuple:
    """spawn のワーカーでの実行。返り値：(終了コード, 実行フォルダ)。"""
    with results_in(results):
        code = refit.main(config, resume)
    return code, resume or run_dirs(results)[-1]


def run_refit_here(config: str, results, resume=None, setup=None) -> tuple:
    """同期の実行器での実行。setup(mp) で偽の作業の本体などを差し替える。"""
    with results_in(results), inprocess() as mp:
        if setup:
            setup(mp)
        code = refit.main(config, resume)
    return code, resume or run_dirs(results)[-1]


def frozen_files(folder: str) -> dict:
    return ri.read_json(os.path.join(folder, "freeze_manifest.json"))["files"]


def eval_pairs(world_config: str) -> tuple:
    cfg = json.load(open(world_config))
    split = rd.select_split(rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv")), 1, 1)
    return cfg, sorted(split[split.role == rd.OUTER_EVAL].pair_id), sorted(split[split.role == rd.OUTER_TRAIN].pair_id)


def perturb_eval(world_config: str) -> None:
    """評価ペアの V の列の値だけを変える（学習ペアの列は変えない）。"""
    cfg, evaluation, _ = eval_pairs(world_config)
    rows = rd.pair_table(cfg["recordings"]).set_index("recording_id").loc[evaluation]
    for path, group in rows.groupby("v_file"):
        frame = pd.read_csv(path, header=None)
        for column in group.v_column:
            frame[int(column)] = frame[int(column)] * 1.7 + 0.3
        frame.to_csv(path, header=False, index=False)


@pytest.fixture(scope="module")
def garbage_world(tmp_path_factory):
    """評価ペアの列が数値でない文字列の世界（読めば止まる）。"""
    return fx.make_world(str(tmp_path_factory.mktemp("garbage_world")))


@pytest.fixture(scope="module")
def clean_world(tmp_path_factory):
    return fx.make_world(str(tmp_path_factory.mktemp("clean_world")), garbage_eval=False)


@pytest.fixture(scope="module")
def perturbed_world(tmp_path_factory):
    path = fx.make_world(str(tmp_path_factory.mktemp("perturbed_world")), garbage_eval=False)
    perturb_eval(path)
    return path


@pytest.fixture(scope="module")
def spawned(clean_world, tmp_path_factory):
    """clean の世界での、spawn（processes = 2）の完全な第 1 段。返り値：(config, 結果フォルダ)。"""
    root = tmp_path_factory.mktemp("spawned")
    config = make_outer(clean_world, str(root), processes=2)
    code, folder = run_refit(config, root / "results")
    assert code == 0
    return config, folder


@pytest.fixture(scope="module")
def garbage_run(garbage_world, tmp_path_factory):
    """評価ペアの列が文字列の世界での、同期の実行の完全な第 1 段（評価の列を読めば止まる）。返り値：(config, 結果フォルダ)。"""
    root = tmp_path_factory.mktemp("garbage_run")
    config = make_outer(garbage_world, str(root))
    code, folder = run_refit_here(config, root / "results")
    assert code == 0
    return config, folder


@pytest.fixture(scope="module")
def straight(clean_world, tmp_path_factory):
    """clean の世界での、同期の実行の完全な第 1 段。返り値：(config, 結果フォルダ)。"""
    root = tmp_path_factory.mktemp("straight")
    config = make_outer(clean_world, str(root))
    code, folder = run_refit_here(config, root / "results")
    assert code == 0
    return config, folder


@pytest.fixture(scope="module")
def perturbed(perturbed_world, tmp_path_factory):
    root = tmp_path_factory.mktemp("perturbed")
    code, folder = run_refit_here(make_outer(perturbed_world, str(root)), root / "results")
    assert code == 0
    return folder


def sha_of(folder: str) -> str:
    return data.file_sha256(os.path.join(folder, "freeze_manifest.json"))


# ---------------------------------------------------------------- selection・内側との照合・φ の検査
def test_selection_sha_mismatch_stops_before_reading_selection(garbage_world, tmp_path, monkeypatch):
    config = make_outer(garbage_world, str(tmp_path))
    cfg = json.load(open(config))
    for name, changes in (("wrong", dict(selection=dict(cfg["selection"], sha256="0" * 64))), ("short", dict(selection=dict(cfg["selection"], sha256="abc")))):
        path = os.path.join(str(tmp_path), f"{name}.json")
        json.dump(dict(cfg, **changes), open(path, "w"))
        reads = []
        real = ri.read_json
        monkeypatch.setattr(ri, "read_json", lambda p: reads.append(p) or real(p))
        with results_in(tmp_path / "results"), pytest.raises(ValueError, match="sha256"):
            refit.main(path)
        assert not [p for p in reads if p.endswith("selection.json")]                         # 読む前に止まる
        monkeypatch.undo()
    assert not os.path.exists(tmp_path / "results")                                           # 結果フォルダも作らない
    with open(cfg["selection"]["path"], "a") as f:                                            # 内容が変わっても、完全な sha256 の照合で止まる
        f.write(" ")
    with results_in(tmp_path / "results"), pytest.raises(ValueError, match="selection.json の sha256 が config の記録と違う"):
        refit.main(config)


def test_config_and_inner_run_must_agree(garbage_world, tmp_path):
    base = json.load(open(garbage_world))
    changed = make_outer(garbage_world, str(tmp_path), "objective", objective=dict(base["objective"], eps_rel=1e-8))
    with results_in(tmp_path / "results"), pytest.raises(ValueError, match="内側の config.json と違う.*objective"):
        refit.main(changed)
    fit = make_outer(garbage_world, str(tmp_path), "fit", fit=dict(base["fit"], max_nfev=base["fit"]["max_nfev"] + 1))
    with results_in(tmp_path / "results"), pytest.raises(ValueError, match="内側の config.json と違う.*fit"):
        refit.main(fit)
    seed = make_outer(garbage_world, str(tmp_path), "seed", upstream=dict(base["upstream"], matrix_seed=1))
    with results_in(tmp_path / "results"), pytest.raises(ValueError, match="内側の config.json と違う.*upstream"):
        refit.main(seed)
    tampered = make_outer(garbage_world, str(tmp_path), "code")
    meta_path = os.path.join(json.load(open(tampered))["inner_run"], "meta.json")
    meta = json.load(open(meta_path))
    meta["code"]["awa_vca/voltage_fit.py"] = "0" * 64
    json.dump(meta, open(meta_path, "w"))
    with results_in(tmp_path / "results"), pytest.raises(ValueError, match="モデル本体・推定のコードが変わっている.*voltage_fit"):
        refit.main(tampered)
    assert not os.path.exists(tmp_path / "results")


def test_phi_checks_stop_without_fallback(garbage_world, tmp_path):
    cfg = json.load(open(garbage_world))
    u, u_b = ri.candidate_points(cfg)
    selection = selection_of(cfg, DEFAULT_CHOICES)
    assert set(refit.phis_from_selection(selection, cfg, u, u_b)) == set(refit.agg.SELECTING)
    unselected = json.loads(json.dumps(selection))
    unselected["models"]["D2"].update(status="選択不能", reasons={"採点できる代表解が無い fold がある": 5})
    assert "D2" not in refit.phis_from_selection(unselected, cfg, u, u_b)                 # 選択失敗はそのモデルだけ（次点・代替は使わない。展開の計画 7 節）
    assert list(refit.selection_failures(unselected)) == ["D2"] and refit.selection_failures(selection) == {}
    broken = json.loads(json.dumps(selection))
    broken["models"]["D2"]["status"] = "不明"
    with pytest.raises(ValueError, match="status が「選択」「選択不能」でない"):
        refit.phis_from_selection(broken, cfg, u, u_b)
    moved = json.loads(json.dumps(selection))
    moved["models"]["A"]["phi"]["alpha"] += 1e-9
    with pytest.raises(ValueError, match="A: 上流の点が候補集合"):
        refit.phis_from_selection(moved, cfg, u, u_b)
    off_grid = json.loads(json.dumps(selection))
    off_grid["models"]["C"]["phi"]["tau_v"] *= 1.0001
    with pytest.raises(ValueError, match="C: τ_v が格子と違う"):
        refit.phis_from_selection(off_grid, cfg, u, u_b)
    outside = json.loads(json.dumps(selection))
    outside["models"]["D1"]["phi"].update(h=2, alpha=float(u[2, 0]), input_scale=float(u[2, 1]))
    with pytest.raises(ValueError, match="D1: h = 2 が U_D の外"):
        refit.phis_from_selection(outside, cfg, u, u_b)
    missing = json.loads(json.dumps(selection))
    del missing["models"]["E"]
    with pytest.raises(ValueError, match="モデルが期待と違う"):
        refit.phis_from_selection(missing, cfg, u, u_b)


# ---------------------------------------------------------------- 作業の一覧
def real_phis_and_plan():
    with open("configs/record_cv_outer.json") as f:
        cfg = json.load(f)
    s = cfg["sobol"]
    u, u_b = rd.upstream_points(2, s["upstream_seed"], s["m"])[1], rd.upstream_points(4, s["two_stage_seed"], s["m"])[1]
    selection = ri.read_json(cfg["selection"]["path"])
    phis = refit.phis_from_selection(selection, cfg, u, u_b)
    return cfg, phis, refit.build_plan(cfg, phis, u)


def test_real_config_equals_inner_config_and_plan_counts():
    cfg, phis, plan = real_phis_and_plan()
    inner = ri.read_json(os.path.join(cfg["inner_run"], "config.json"))
    assert all(cfg[k] == inner[k] for k in refit.SAME_AS_INNER)                                           # 内側の config と同じ値
    assert data.file_sha256(cfg["selection"]["path"]) == cfg["selection"]["sha256"] == "a2881d2a25f2587bfe21d19da3d9143feca04d434d7343aed97999bda8f2ea85"
    assert cfg["processes"] == 4 and cfg["limit_seconds"] == 14400 and cfg["record_cv"]["manifest_sha256"].startswith("b22d30e2")
    assert ri.plan_counts(plan) == dict(d_prep=3, d1_fit=9, d1_select=3, d2c_fit=1, d2ab_fit=2, d2_select=1, ac=4, b=1, e=1) and len(plan) == 25
    assert refit.d_chains(phis) == {(1, 0): False, (0, 0): False, (0, 2): True}                           # D1 (h1, 1e-8)、D1_sens (h0, 1e-8)、D2・D2_sens (h0, 1e-4)
    by_id = {t["id"]: t for t in plan}
    assert by_id["d_prep:h0:b2"]["beta"] == 1e-4 and by_id["d_prep:h1:b0"]["beta"] == 1e-8 and by_id["d_prep:h0:b0"]["beta"] == 1e-8
    assert by_id["d2_select:h0:b2"]["d1_select"] == "d1_select:h0:b2" and not any(i.startswith("d2") for i in by_id if i.endswith(":h1:b0") or i.endswith(":h0:b0"))
    assert [refit.select_id(m, phis[m]) for m in refit.D_MODELS] == ["d1_select:h1:b0", "d1_select:h0:b0", "d2_select:h0:b2", "d2_select:h0:b2"]


def test_d_chains_share_only_the_same_h_and_beta(garbage_world):
    cfg = json.load(open(garbage_world))
    cfg["candidates"] = dict(cfg["candidates"], beta_d=[1e-2, 1.0])
    u, u_b = ri.candidate_points(cfg)

    def plan_for(**d_choices):
        phis = refit.phis_from_selection(selection_of(cfg, dict(DEFAULT_CHOICES, **d_choices)), cfg, u, u_b)
        return refit.d_chains(phis), {t["id"]: t for t in refit.build_plan(cfg, phis, u)}
    same = dict(D1=dict(h=0, beta_index=1), D1_sens=dict(h=0, beta_index=1), D2=dict(h=0, beta_index=1), D2_sens=dict(h=0, beta_index=1))
    chains, by_id = plan_for(**same)
    assert chains == {(0, 1): True}                                                                       # D1 の作業を D2 の連鎖と共有する
    assert [t["kind"] for t in by_id.values()].count("d1_fit") == 3 and [t["kind"] for t in by_id.values()].count("d_prep") == 1
    chains, by_id = plan_for(**dict(same, D1=dict(h=0, beta_index=0), D1_sens=dict(h=0, beta_index=0)))
    assert chains == {(0, 0): False, (0, 1): True}                                                        # D1 の主の φ が違えば別の連鎖
    assert by_id["d_prep:h0:b1"]["beta"] == 1.0 and by_id["d_prep:h0:b0"]["beta"] == 1e-2                 # D2 の前提の D1 は D2 の β（1.0）で学習する
    assert by_id["d2_select:h0:b1"]["d1_select"] == "d1_select:h0:b1" and "d2_select:h0:b0" not in by_id
    assert all(by_id[d]["beta"] == 1.0 for d in by_id["d2_select:h0:b1"]["depends_on"])
    chains, by_id = plan_for(**dict(same, D1=dict(h=1, beta_index=1)))
    assert chains == {(1, 1): False, (0, 1): True} and [t["kind"] for t in by_id.values()].count("d_prep") == 2
    chains, _ = plan_for(**dict(same, D2_sens=dict(h=1, beta_index=1)))
    assert chains == {(0, 1): True, (1, 1): True}                                                         # D2_sens が別の φ なら別の連鎖


# ---------------------------------------------------------------- 第 1 段：読む列・前処理・凍結
def test_complete_refit_outputs_and_freeze(spawned):
    _, spawned = spawned
    names = set(os.listdir(spawned))
    assert {"frozen", "freeze_manifest.json", "freeze_sha256.txt", "tasks.csv", "REPORT.md", "meta.json", "code_sha256.csv", "environment.json", "plan.json", "attempts.jsonl",
            "progress.csv", "tasks_attempt1.csv", "shared_state_attempt1.json", "prepared", "config.json"} <= names
    assert sorted(os.listdir(os.path.join(spawned, "frozen"))) == ["coefficients.npz", "d_representatives.json", "models.json", "normalization_scales.csv", "predictions.npz",
                                                                   "preprocessing.npz"]
    manifest = ri.read_json(os.path.join(spawned, "freeze_manifest.json"))
    assert {n: data.file_sha256(os.path.join(spawned, n)) for n in manifest["files"]} == manifest["files"]
    assert read(os.path.join(spawned, "freeze_sha256.txt")).strip() == sha_of(spawned)
    assert manifest["selection"]["sha256"] == json.load(open(os.path.join(spawned, "config.json")))["selection"]["sha256"] and manifest["eval_columns_read"] == []
    tasks = pd.read_csv(os.path.join(spawned, "tasks.csv"))
    assert len(tasks) == 20 and set(tasks.state) <= {"完了", "作らない"}
    done = json.load(open(os.path.join(spawned, "tasks", "d1_fit:h0:b0:D1-a", "done.json")))
    assert all(t["num_threads"] == 1 for t in done["threads"]) and done["code_sha256"] == json.load(open(os.path.join(spawned, "meta.json")))["code"]
    assert "完了" in read(os.path.join(os.path.dirname(os.path.dirname(spawned)), "README.md"))


def test_refit_reads_only_the_48_outer_train_columns(garbage_run, garbage_world):
    """評価ペアの列は文字列にしてある。第 1 段が完了し、読んだ列に評価の列は無い。"""
    _, spawned = garbage_run
    cfg, evaluation, train = eval_pairs(garbage_world)
    columns = json.load(open(os.path.join(spawned, "prepared", "columns_read.json")))
    assert columns["ids"] == train and len(train) == 48 and sum(len(c) for c in columns["columns"].values()) == 48
    record = json.load(open(os.path.join(spawned, "prepared", "data_separation.json")))
    assert record["checks_passed"] and record["n_read"] == 48 and record["n_outer_eval"] == 16 and record["read_eval_id_overlap"] == [] and record["read_eval_column_overlap"] == []
    assert {r["pair_id"] for r in record["read"]}.isdisjoint(evaluation)


def test_refit_calls_read_voltage_only_for_train_ids(clean_world, tmp_path, monkeypatch):
    calls = []
    real = rd.read_voltage
    monkeypatch.setattr(rd, "read_voltage", lambda pairs, ids, allowed, forbidden: calls.append((list(ids), list(allowed), list(forbidden))) or real(pairs, ids, allowed, forbidden))
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results")
    _, evaluation, train = eval_pairs(clean_world)
    assert code == 0 and len(calls) == 1 and calls[0][0] == train and calls[0][1] == train and calls[0][2] == evaluation          # 評価の列は forbidden


def test_preprocessing_is_made_from_the_48_outer_train_records_only(spawned, clean_world):
    """prepared の尺度は、外側学習 48 ペアの記録から直接計算した値と一致する。前処理の関数は評価側の引数を持たない。"""
    assert list(inspect.signature(rco.prepare_outer_train).parameters) == ["records", "log10_c", "concentrations", "objective"]
    _, spawned = spawned
    cfg, _, train = eval_pairs(clean_world)
    split = rd.select_split(rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv")), 1, 1)
    outer = rd.read_outer_train(rd.pair_table(cfg["recordings"]), split)
    mean = np.array([outer["records"][outer["log10_c"] == c].mean(axis=0) for c in CONCENTRATIONS])
    a = np.sqrt((mean[:, 200:600] ** 2).mean(axis=1))
    a_floor = np.median(np.sqrt((mean[:, :200] ** 2).mean(axis=1)))
    arrays = ri.read_npz(os.path.join(spawned, "frozen", "preprocessing.npz"))
    np.testing.assert_allclose(arrays["mean"], mean, rtol=1e-12)
    np.testing.assert_allclose(arrays["a"], a, rtol=1e-12)
    np.testing.assert_allclose(arrays["d"], np.maximum(a, a_floor), rtol=1e-12)
    assert arrays["n"].tolist() == [6, 12, 12, 6, 12] and arrays["a_t"] == np.abs(mean[:, 200:600]).max()          # 48 ペア（外側学習の濃度別の数）
    rows = pd.read_csv(os.path.join(spawned, "frozen", "normalization_scales.csv"))
    assert len(rows) == 5 and set(rows.target) == {"外側学習 48 ペア"} and rows.n_train.sum() == 48
    assert {"a", "a_floor", "d", "floor_active", "omega", "omega_tilde", "h", "W1", "W2", "W3"} <= set(rows.columns)


def test_evaluation_values_do_not_change_the_refit_output(straight, perturbed, spawned):
    _, spawned = spawned
    """評価ペアの列の値（文字列・別の数値）が違っても、凍結の各ファイルの sha256 は同じ（spawn と同期の実行の間は、数値の一致だけを見る）。"""
    _, folder = straight
    assert frozen_files(folder) == frozen_files(perturbed)
    a, b = ri.read_npz(os.path.join(folder, "frozen", "predictions.npz")), ri.read_npz(os.path.join(spawned, "frozen", "predictions.npz"))
    assert a.keys() == b.keys() and all(np.allclose(a[k], b[k], rtol=1e-9, atol=1e-12) for k in a)


def direct_ridge(records, log10_c, x_by_c, beta):
    """設計 4.3 節の式を、48 ペアの記録から直接解く：(Σ_c ω_c X_cᵀX_c + βI) w = Σ_c ω_c X_cᵀ ȳ_c（窓 W の特徴）。"""
    mean = np.array([records[log10_c == c].mean(axis=0) for c in CONCENTRATIONS])
    a = np.sqrt((mean[:, 200:600] ** 2).mean(axis=1))
    d = np.maximum(a, np.median(np.sqrt((mean[:, :200] ** 2).mean(axis=1))))
    omega = 1.0 / (5 * 400 * d ** 2)
    lhs = beta * np.eye(x_by_c.shape[2]) + sum(w * x[200:600].T @ x[200:600] for w, x in zip(omega, x_by_c))
    rhs = sum(w * x[200:600].T @ m[200:600] for w, x, m in zip(omega, x_by_c, mean))
    w = np.linalg.solve(lhs, rhs)
    return x_by_c @ w, mean


def test_closed_form_predictions_match_the_design_formulas_and_references(straight, clean_world):
    config, folder = straight
    cfg = json.load(open(config))
    split = rd.select_split(rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv")), 1, 1)
    outer = rd.read_outer_train(rd.pair_table(cfg["recordings"]), split)
    phis = {m: e["phi"] for m, e in ri.read_json(cfg["selection"]["path"])["models"].items()}
    predictions = ri.read_npz(os.path.join(folder, "frozen", "predictions.npz"))
    up = cfg["upstream"]
    for model, tilde in (("A", False), ("A_aux", False), ("C", True)):
        phi = phis[model]
        x = rct.single_states(up["matrix_seed"], up["n"], up["density"], up["spectral_radius"], phi["alpha"], phi["input_scale"], CONCENTRATIONS)
        features = rct.filtered_states(x, [phi["tau_v"]])[0] if tilde else x
        expected, mean = direct_ridge(outer["records"], outer["log10_c"], features, phi["beta"])
        np.testing.assert_allclose(predictions[model], expected, rtol=1e-6, atol=1e-9)
    expected, mean = direct_ridge(outer["records"], outer["log10_c"], rct.delay_states(CONCENTRATIONS), phis["E"]["beta"])
    np.testing.assert_allclose(predictions["E"], expected, rtol=1e-6, atol=1e-9)
    assert np.array_equal(predictions["ref_zero"], np.zeros((5, 600))) and np.allclose(predictions["ref_train_mean"], mean, rtol=1e-12)     # 参照
    assert all(predictions[m].shape == (5, 600) for m in predictions) and np.isfinite(np.concatenate([p.ravel() for p in predictions.values()])).all()


def test_d_predictions_come_from_the_saved_parameters_and_main_and_sens_are_separate(straight):
    config, folder = straight
    cfg = json.load(open(config))
    models = ri.read_json(os.path.join(folder, "frozen", "models.json"))
    predictions, coefficients = ri.read_npz(os.path.join(folder, "frozen", "predictions.npz")), ri.read_npz(os.path.join(folder, "frozen", "coefficients.npz"))
    up, u = cfg["upstream"], ri.candidate_points(cfg)[0]
    for model, forward in (("D1", va.d1_forward), ("D1_sens", va.d1_forward), ("D2", va.d2_forward), ("D2_sens", va.d2_forward)):
        phi = models[model]["phi"]
        x = rct.single_states(up["matrix_seed"], up["n"], up["density"], up["spectral_radius"], u[phi["h"], 0], u[phi["h"], 1], CONCENTRATIONS)
        np.testing.assert_allclose(predictions[model], np.array([forward(coefficients[f"p_{model}"], x_c)[0] for x_c in x]), rtol=1e-12)
    assert models["D1"]["task"] == "d1_select:h1:b0" and models["D1_sens"]["task"] == "d1_select:h0:b0"                       # 主の φ と感度の φ は別の連鎖
    assert models["D2"]["task"] == models["D2_sens"]["task"] == "d2_select:h0:b0"                                           # D2・D2_sens は同じ当てはめ（作業）を再利用
    assert models["D2"]["role"] == "main" and models["D2_sens"]["role"] == "sens" and models["A_aux"]["role"] == "aux"
    arrays, result = ri.read_task(folder, "d2_select:h0:b0")
    assert result["scoreable_main"] and result["scoreable_sens"] and {"p_main", "prediction_main", "p_sens", "prediction_sens"} <= set(arrays)
    plan = json.load(open(os.path.join(folder, "plan.json")))
    by_id = {t["id"]: t for t in plan}
    assert by_id["d2_select:h0:b0"]["d1_select"] == "d1_select:h0:b0"                                                       # D2 の前提の D1 は D2 の φ の連鎖
    assert "d2_select:h1:b0" not in by_id and not any(t["id"].startswith("d2") and t["h"] == 1 for t in plan)                   # D1 の主の φ（h1）の連鎖に D2 は無い


def test_d_representatives_separate_main_and_sensitivity_and_never_fall_back():
    """主は有効な特殊解 S_C、感度は L_T の低い有効・未達の終点（別の座標・別の予測）。主が未達のみ・無効なら、主の予測は作らず、次点に切り替えない。"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 600, 3)) * 0.1
    w = rng.normal(size=3)
    p_special = va.d1_pack(w, 0.3, 0.3, 0.5, 0.25, 0.0)
    p_end = va.d1_pack(w * 1.5, 0.3, 0.3, 0.5, 0.25, 0.2)
    train = dict(k_t=0.1, scales=dict(concentrations=CONCENTRATIONS))
    objective = dict(eps_abs=1e-12, eps_rel=1e-9)

    def point(cost, valid, met):
        return dict(series="D1-a", stage="first", params=p_end, cost=cost, valid=valid, met_first_order=met)
    specials = {"S_C": dict(p=p_special, cost=1.0, valid=True, standard=("tau_m", "s", "m_rest"))}
    out = rco.d_representatives("D1", x, train, specials, {"D1-a": [point(0.2, True, False)]}, objective)
    assert out["label"] == "特殊解" and out["name"] == "S_C" and out["sensitivity_name"] == "D1-a" and out["scoreable_main"] and out["scoreable_sens"]
    assert np.array_equal(out["p_main"], p_special) and np.array_equal(out["p_sens"], p_end) and not np.array_equal(out["prediction_main"], out["prediction_sens"])
    np.testing.assert_allclose(out["prediction_main"], rco.d_prediction("D1", p_special, x))
    assert list(inspect.signature(rco.d_representatives).parameters) == ["model", "x", "train", "specials", "fits", "objective"]        # 評価側の引数は無い
    only_unmet = rco.d_representatives("D1", x, train, dict(specials, S_C=dict(specials["S_C"], valid=False)), {"D1-a": [point(0.2, True, False)]}, objective)
    assert only_unmet["label"] == "未達のみ" and not only_unmet["scoreable_main"] and only_unmet["p_main"] is None and only_unmet["prediction_main"] is None
    assert only_unmet["scoreable_sens"] and only_unmet["sensitivity_name"] == "D1-a"                                         # 次点（未達の終点）で主を代用しない
    none_valid = rco.d_representatives("D1", x, train, dict(specials, S_C=dict(specials["S_C"], valid=False)), {"D1-a": [point(0.2, False, False)]}, objective)
    assert none_valid["label"] == "無効" and not none_valid["scoreable_main"] and not none_valid["scoreable_sens"] and none_valid["prediction_sens"] is None
    nan_p = p_special.copy()
    nan_p[-1] = np.nan
    with pytest.raises(vf.NonFiniteError):
        rco.d_representatives("D1", x, train, dict(S_C=dict(specials["S_C"], p=nan_p)), {}, objective)                    # 予測の非有限値は止める


def test_write_npz_fixed_is_deterministic_and_loadable(tmp_path):
    arrays = dict(b=np.arange(6.0).reshape(2, 3), a=np.ones(4))
    refit.write_npz_fixed(str(tmp_path / "x.npz"), arrays)
    refit.write_npz_fixed(str(tmp_path / "y.npz"), dict(a=np.ones(4), b=np.arange(6.0).reshape(2, 3)))
    assert data.file_sha256(str(tmp_path / "x.npz")) == data.file_sha256(str(tmp_path / "y.npz"))
    loaded = ri.read_npz(str(tmp_path / "x.npz"))
    assert sorted(loaded) == ["a", "b"] and np.array_equal(loaded["b"], arrays["b"])


# ---------------------------------------------------------------- 採点不能・未達・停止（偽の作業の本体で、スケジューラと凍結の規則を確かめる）
def strip_main(h: int):
    """D の選択の作業の本体を包み、その h の主の代表解を「未達のみ」（採点不能）にする（感度の代表解は残す）。"""
    real = refit.BODIES["d1_select"]

    def body(task, ctx):
        arrays, result = real(task, ctx)
        if task["h"] == h:
            for name in ("p_main", "prediction_main"):
                arrays.pop(name, None)
            result.update(label="未達のみ", scoreable_main=False)
        return arrays, result
    return body


def test_unscoreable_main_is_recorded_and_does_not_fall_back_to_the_sensitivity_solution(clean_world, tmp_path):
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results", setup=lambda mp: mp.setitem(refit.BODIES, "d1_select", strip_main(1)))
    assert code == 0 and os.path.exists(os.path.join(folder, "freeze_manifest.json"))                                        # 推定の未達は記録して続ける（凍結する）
    models = ri.read_json(os.path.join(folder, "frozen", "models.json"))
    assert not models["D1"]["scoreable"] and models["D1"]["label"] == "未達のみ" and "未達のみ" in models["D1"]["reason"] and models["D1"]["prediction"] is None
    predictions, coefficients = ri.read_npz(os.path.join(folder, "frozen", "predictions.npz")), ri.read_npz(os.path.join(folder, "frozen", "coefficients.npz"))
    assert "D1" not in predictions and "p_D1" not in coefficients and "D1_sens" in predictions                                # 次点（感度）に切り替えない
    assert models["D1_sens"]["scoreable"] and all(models[m]["scoreable"] for m in ("A", "B", "C", "E", "D2", "D2_sens"))


def test_d2_ab_are_not_created_when_the_d1_representative_is_not_passed(clean_world, tmp_path):
    real = refit.BODIES["d1_select"]

    def not_passed(task, ctx):
        arrays, result = real(task, ctx)
        arrays.pop("rep_p", None)
        result.update(passed_to_d2=False, rep_standard=None)
        return arrays, result
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results", setup=lambda mp: mp.setitem(refit.BODIES, "d1_select", not_passed))
    assert code == 0
    tasks = pd.read_csv(os.path.join(folder, "tasks.csv")).set_index("id")
    assert tasks.loc["d2ab_fit:h0:b0:D2-a", "state"] == "作らない" and tasks.loc["d2ab_fit:h0:b0:D2-b", "state"] == "作らない"
    assert "最適化解・特殊解でない" in tasks.loc["d2ab_fit:h0:b0:D2-a", "note"] and not glob.glob(os.path.join(folder, "tasks", "d2ab_fit*"))
    assert tasks.loc["d2c_fit:h0:b0", "state"] == "完了" and tasks.loc["d2_select:h0:b0", "state"] == "完了"                  # D2-c と D2 の選択は続ける
    assert {c["name"] for c in ri.read_task(folder, "d2_select:h0:b0")[1]["candidates"]} >= {"S_C", "D2-c"} and "S_D1" not in {
        c["name"] for c in ri.read_task(folder, "d2_select:h0:b0")[1]["candidates"]}                                         # S_D1 も作らない


def test_nonfinite_value_stops_and_does_not_freeze(clean_world, tmp_path):
    def raise_nonfinite(task, ctx):
        raise vf.NonFiniteError(task["start"], 7, np.zeros(3), -9, 250, "v")
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results", setup=lambda mp: mp.setitem(refit.BODIES, "d1_fit", raise_nonfinite))
    assert code == 1 and not os.path.exists(os.path.join(folder, "frozen")) and not os.path.exists(os.path.join(folder, "freeze_manifest.json"))
    states = pd.read_csv(os.path.join(folder, "tasks_attempt1.csv")).set_index("id").state
    assert (states == "非有限値で停止").sum() == 1 and "未着手" in set(states)                                                 # 新しい作業は渡さない。完了済みは残る
    failed = json.load(open(os.path.join(folder, "tasks", "d1_fit:h1:b0:D1-a", "failed.json")))
    assert failed["kind"] == "nonfinite" and (failed["start"], failed["concentration"], failed["frame"]) == ("D1-a", -9, 250)
    assert "非有限値で停止" in read(os.path.join(os.path.dirname(os.path.dirname(folder)), "README.md"))


def test_shared_state_mismatch_stops_and_does_not_freeze(clean_world, tmp_path):
    real = refit.BODIES["d1_fit"]

    def changed(task, ctx):
        arrays, result = real(task, ctx)
        if task["h"] == 0 and task["start"] == "D1-b":
            result["state_sha256"] = "other"
        return arrays, result
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results", setup=lambda mp: mp.setitem(refit.BODIES, "d1_fit", changed))
    assert code == 1 and not os.path.exists(os.path.join(folder, "frozen")) and not os.path.exists(os.path.join(folder, "freeze_manifest.json"))
    shared = json.load(open(os.path.join(folder, "shared_state_attempt1.json")))
    assert not shared["consistent"] and shared["outcome"] == "共有状態の不一致で停止" and shared["by_h"]["0"]["mismatches"][0]["task"] == "d1_fit:h0:b0:D1-b"
    assert read(os.path.join(os.path.dirname(os.path.dirname(folder)), "README.md")).count("共有状態の不一致で停止") >= 1


def test_freeze_function_refuses_mismatched_states(straight, tmp_path):
    """凍結の関数も、直接呼ばれて同じ h の状態が違えば止まり、frozen/ を作らない。"""
    import shutil
    config, source = straight
    folder = os.path.join(str(tmp_path), "copy")
    shutil.copytree(source, folder)
    shutil.rmtree(os.path.join(folder, "frozen"))
    for name in ("freeze_manifest.json", "freeze_sha256.txt"):
        os.remove(os.path.join(folder, name))
    path = os.path.join(folder, "tasks", "d1_select:h0:b0", "result.json")
    result = json.load(open(path))
    result["state_sha256"] = "0" * 64
    json.dump(result, open(path, "w"))
    cfg, plan = json.load(open(config)), json.load(open(os.path.join(folder, "plan.json")))
    states = {t["id"]: (ri.DONE if os.path.exists(os.path.join(folder, "tasks", t["id"], "done.json")) else ri.NOT_CREATED) for t in plan}
    phis = {m: e["phi"] for m, e in ri.read_json(cfg["selection"]["path"])["models"].items()}
    with pytest.raises(ValueError, match="上流の状態が作業の間で違う"):
        refit.freeze(folder, config, cfg, plan, states, phis, {}, ri.read_json(os.path.join(folder, "meta.json")))
    assert not os.path.exists(os.path.join(folder, "frozen")) and not os.path.exists(os.path.join(folder, "freeze_manifest.json"))


def test_failed_task_blocks_dependents_and_does_not_freeze(clean_world, tmp_path):
    real = refit.BODIES["d_prep"]

    def failing(task, ctx):
        if task["h"] == 1:
            raise ValueError("意図した失敗")
        return real(task, ctx)
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results", setup=lambda mp: mp.setitem(refit.BODIES, "d_prep", failing))
    assert code == 1 and not os.path.exists(os.path.join(folder, "frozen"))
    states = pd.read_csv(os.path.join(folder, "tasks_attempt1.csv")).set_index("id").state
    assert states["d_prep:h1:b0"] == "失敗" and states["d1_select:h1:b0"] == "前提の失敗で未着手" and states["d1_select:h0:b0"] == "完了"
    assert json.load(open(os.path.join(folder, "tasks", "d_prep:h1:b0", "failed.json")))["message"] == "意図した失敗"


# ---------------------------------------------------------------- 保存と再開
def stop_after(n: int):
    """n 個の作業が完了したら、時間上限として止める（偽の stop_reason）。"""
    state = dict(done=0)
    real = refit.run_task

    def setup(mp):
        def counting(task, ctx):
            out = real(task, ctx)
            state["done"] += 1
            return out
        mp.setattr(refit, "run_task", counting)
        mp.setattr(ri, "stop_reason", lambda stop, started, before, limit: ri.TIMED_OUT if state["done"] >= n else None)
    return setup


def test_resume_after_interruption_reuses_completed_tasks_and_reproduces_the_freeze(straight, clean_world, tmp_path):
    straight_config, straight_folder = straight
    config = make_outer(clean_world, str(tmp_path), "resume")
    code, folder = run_refit_here(config, tmp_path / "results", setup=stop_after(7))
    assert code == 1 and not os.path.exists(os.path.join(folder, "frozen")) and not os.path.exists(os.path.join(folder, "freeze_manifest.json"))
    first = pd.read_csv(os.path.join(folder, "tasks_attempt1.csv"))
    assert (first.state == "完了").sum() == 7 and (first.state == "未着手").sum() == 13 and "時間上限で未完了" in read(os.path.join(tmp_path / "results", os.listdir(tmp_path / "results")[0], "README.md"))
    unfinished = first[first.state == "未着手"].id.iloc[0]
    os.makedirs(os.path.join(folder, "tasks", unfinished), exist_ok=True)
    with open(os.path.join(folder, "tasks", unfinished, "arrays.npz.tmp"), "w") as f:
        f.write("partial")                                                                                                     # done の無い途中の結果
    kept = {i: data.file_sha256(os.path.join(folder, "tasks", i, "done.json")) for i in first[first.state == "完了"].id}
    code, _ = run_refit_here(config, tmp_path / "results", resume=folder)
    assert code == 0
    assert kept == {i: data.file_sha256(os.path.join(folder, "tasks", i, "done.json")) for i in kept}                           # 完了済みの作業は再利用（書き換えない）
    assert sorted(os.listdir(os.path.join(folder, "tasks", unfinished, "aborted_2"))) == ["arrays.npz.tmp"]                     # 消さずに移す
    attempts = [json.loads(line) for line in read(os.path.join(folder, "attempts.jsonl")).splitlines()]
    assert [a["event"] for a in attempts] == ["start", "end", "start", "end"] and attempts[2]["reused"] == 7 and attempts[3]["outcome"] == "完了"
    assert frozen_files(folder) == frozen_files(straight_folder)                                                               # 凍結の内容（sha256）が通しの実行と同じ


def test_resume_extended_limit_reuses_done_work_but_scientific_changes_are_refused(straight, clean_world, tmp_path):
    _, straight_folder = straight
    config = make_outer(clean_world, str(tmp_path), "budget", limit_seconds=0.0)
    code, folder = run_refit_here(config, tmp_path / "results")
    assert code == 1 and (pd.read_csv(os.path.join(folder, "tasks_attempt1.csv")).state == "未着手").all()                       # 時間上限：何も渡さない。凍結しない
    assert not os.path.exists(os.path.join(folder, "frozen")) and ri.read_json(os.path.join(folder, "meta.json"))["execution"] == dict(limit_seconds=0.0)
    cfg = json.load(open(config))
    refused = os.path.join(str(tmp_path), "refused.json")
    json.dump(dict(cfg, processes=3), open(refused, "w"))                                                                      # 科学的な仕様（processes）の変更
    with pytest.raises(ValueError, match="再開しない.*inputs:config_scientific"):
        run_refit_here(refused, tmp_path / "results", resume=folder)
    other_seed = os.path.join(str(tmp_path), "seed.json")
    json.dump(dict(cfg, upstream=dict(cfg["upstream"], matrix_seed=1)), open(other_seed, "w"))                                  # 内側の config との照合で先に止まる
    with pytest.raises(ValueError, match="内側の config.json と違う"):
        run_refit_here(other_seed, tmp_path / "results", resume=folder)
    meta_path = os.path.join(folder, "meta.json")
    original = read(meta_path)
    for group, name in (("code", "awa_vca/voltage_fit.py"), ("inputs", "splits"), ("versions", "scipy"), ("inputs", "selection")):
        tampered = json.loads(original)
        tampered[group][name] = "0" * 64 if group != "versions" else "0.0.0"
        with open(meta_path, "w") as f:
            json.dump(tampered, f)
        with pytest.raises(ValueError, match=f"再開しない.*{group}:{name}"):
            run_refit_here(config, tmp_path / "results", resume=folder)
    with open(meta_path, "w") as f:
        f.write(original)
    longer = os.path.join(str(tmp_path), "longer.json")
    json.dump(dict(cfg, limit_seconds=7200), open(longer, "w"))                                                                # 別に承認された延長（を模した config）
    code, _ = run_refit_here(longer, tmp_path / "results", resume=folder)
    assert code == 0 and frozen_files(folder) == frozen_files(straight_folder)
    starts = [json.loads(line) for line in read(os.path.join(folder, "attempts.jsonl")).splitlines() if '"start"' in line]
    assert [s["limit_seconds"] for s in starts] == [0.0, 7200]


def test_resume_of_a_frozen_run_does_not_overwrite_the_freeze(clean_world, tmp_path):
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results")
    before = frozen_files(folder)
    with pytest.raises(FileExistsError, match="frozen/ は既にある"):
        run_refit_here(config, tmp_path / "results", resume=folder)
    assert frozen_files(folder) == before and not os.path.exists(os.path.join(folder, "frozen.tmp"))


def test_resume_is_refused_when_a_done_record_does_not_match(clean_world, tmp_path):
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "results", setup=stop_after(3))
    done_path = os.path.join(folder, "tasks", "d_prep:h1:b0", "done.json")
    done = json.load(open(done_path))
    done["task_sha256"] = "0" * 64
    json.dump(done, open(done_path, "w"))
    with pytest.raises(ValueError, match="d_prep:h1:b0 の done.json が記録と一致しない.*作業の定義"):
        run_refit_here(config, tmp_path / "results", resume=folder)


def test_inner_run_tasks_folder_is_never_opened(clean_world, tmp_path, monkeypatch):
    config = make_outer(clean_world, str(tmp_path))
    inner_tasks = os.path.join(json.load(open(config))["inner_run"], "tasks")
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda file, *a, **k: opened.append(str(file)) or real_open(file, *a, **k))
    code, _ = run_refit_here(config, tmp_path / "results")
    monkeypatch.undo()
    assert code == 0 and not os.path.exists(inner_tasks)
    assert not [p for p in opened if p.startswith(inner_tasks)] and any(p.endswith("selection.json") for p in opened)           # 読んだのは selection・config・meta だけ


# ---------------------------------------------------------------- 採点の式（手計算）
def hand_inputs():
    rng = np.random.default_rng(3)
    log10_c = np.repeat(CONCENTRATIONS, [2, 4, 4, 2, 4]).astype(float)
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, np.where(t < 400, 1 - np.exp(-(t - 200) / 40.0), np.exp(-(t - 400) / 60.0)))
    records = (log10_c[:, None] + 10) * 0.2 * shape + 0.3 * rng.normal(size=(16, 600)) + 5.0 * (t < 200)                      # 窓の外は大きい値（使われれば結果が変わる）
    return records, log10_c, rng.normal(size=(5, 600)), dict(a=np.array([0.2, 1.0, 3.0, 0.5, 2.0]), a_floor=0.7)


def test_score_formulas_match_hand_calculation():
    records, log10_c, prediction, tr = hand_inputs()
    a, a_floor = tr["a"], tr["a_floor"]
    d = np.maximum(a, a_floor)
    mean = rs.concentration_means(records, log10_c, CONCENTRATIONS)
    sigma2 = rs.within_variance(records, log10_c, CONCENTRATIONS, mean)
    s = rco.score_prediction(prediction, dict(d=d, a=a, a_floor=a_floor), mean, sigma2)
    window, stim, post = range(200, 600), range(200, 400), range(400, 600)
    m = np.array([sum((prediction[c, t] - records[log10_c == CONCENTRATIONS[c]].mean(axis=0)[t]) ** 2 for t in window) / 400 for c in range(5)])
    rec = np.array([np.mean([sum((prediction[c, t] - y[t]) ** 2 for t in window) / 400 for y in records[log10_c == CONCENTRATIONS[c]]]) for c in range(5)])
    q = m / d ** 2
    np.testing.assert_allclose(s["m"], m, rtol=1e-12)
    np.testing.assert_allclose(s["q"], q, rtol=1e-12)
    np.testing.assert_allclose(s["n"], np.sqrt(m) / d, rtol=1e-12)
    np.testing.assert_allclose(s["m_rec"], rec, rtol=1e-12)                                                                    # M^rec = 記録ごとの MSE の平均 = M + σ²
    np.testing.assert_allclose(s["m_rec"], s["m"] + sigma2, rtol=1e-12)
    np.testing.assert_allclose(s["pi"], q / q.sum(), rtol=1e-12)
    assert s["pi"].sum() == pytest.approx(1.0) and s["j_out"] == pytest.approx(q.sum() / 5)
    np.testing.assert_allclose(s["m_stim"], [sum((prediction[c, t] - mean[c, t]) ** 2 for t in stim) / 200 for c in range(5)], rtol=1e-12)
    np.testing.assert_allclose(s["m_post"], [sum((prediction[c, t] - mean[c, t]) ** 2 for t in post) / 200 for c in range(5)], rtol=1e-12)
    np.testing.assert_allclose((s["m_stim"] + s["m_post"]) / 2, s["m"], rtol=1e-12)                                            # 窓 W は刺激中と刺激後の和
    expected = dict(raw=m.sum() / 5, half=(m / np.maximum(a, 0.5 * a_floor) ** 2).sum() / 5, double=(m / np.maximum(a, 2 * a_floor) ** 2).sum() / 5,
                    common=m.sum() / 5 / (np.sum(a ** 2) / 5))
    assert {k: s["sens_j"][k] for k in expected} == pytest.approx(expected, rel=1e-12)
    assert not np.allclose(np.maximum(a, 0.5 * a_floor), np.maximum(a, 2 * a_floor)) and s["sens_j"]["half"] != s["sens_j"]["double"]
    np.testing.assert_allclose(s["sens_q"]["common"], m / np.mean(a ** 2), rtol=1e-12)


def test_scoring_takes_only_prediction_scales_and_the_two_evaluation_quantities():
    """E から作るのは ȳ_c^E と σ²_c(E) だけ。分母・尺度・平均予測・係数は、凍結した T_out のもの。E を変えると M は変わるが、d・a と予測は変わらない。"""
    assert list(inspect.signature(rco.score_prediction).parameters) == ["prediction", "scales", "mean_e", "sigma2_e"]
    assert list(inspect.signature(score.score_models).parameters) == ["table", "predictions", "scales", "target"]
    records, log10_c, prediction, tr = hand_inputs()
    scales = dict(d=np.maximum(tr["a"], tr["a_floor"]), a=tr["a"], a_floor=tr["a_floor"])
    a = rco.score_prediction(prediction, scales, *(lambda mean: (mean, rs.within_variance(records, log10_c, CONCENTRATIONS, mean)))(
        rs.concentration_means(records, log10_c, CONCENTRATIONS)))
    other = records * 2.0 + 1.0
    mean_b = rs.concentration_means(other, log10_c, CONCENTRATIONS)
    b = rco.score_prediction(prediction, scales, mean_b, rs.within_variance(other, log10_c, CONCENTRATIONS, mean_b))
    assert not np.allclose(a["m"], b["m"]) and not np.allclose(a["q"], b["q"])
    np.testing.assert_allclose(a["q"] * scales["d"] ** 2, a["m"], rtol=1e-12)
    np.testing.assert_allclose(b["q"] * scales["d"] ** 2, b["m"], rtol=1e-12)                                                  # 分母は E に依らず d のまま
    with pytest.raises(ValueError, match="Q の和が 0 以下"):
        rco.contribution_shares(np.zeros(5))


# ---------------------------------------------------------------- 第 2 段：凍結の検査と、評価の列を読む順序
@pytest.fixture
def read_log(monkeypatch):
    """外側評価の列を読む関数（rd.read_voltage）の呼び出しの記録。"""
    calls = []
    real = rd.read_voltage
    monkeypatch.setattr(rd, "read_voltage", lambda pairs, ids, allowed, forbidden: calls.append((list(ids), list(allowed), list(forbidden))) or real(pairs, ids, allowed, forbidden))
    return calls


def score_dir(results) -> str:
    folders = [d for d in glob.glob(os.path.join(str(results), "*", "record_cv_outer_score", "*")) if os.path.isdir(d)]
    assert len(folders) == 1
    return folders[0]


def run_score(config: str, folder: str, sha: str, results):
    with results_in(results):
        return score.main(config, folder, sha)


def copy_frozen(source: str, tmp_path, name: str) -> str:
    import shutil
    destination = os.path.join(str(tmp_path), name)
    shutil.copytree(source, destination)
    return destination


def test_score_refuses_before_reading_evaluation_columns(straight, tmp_path, read_log):
    config, folder = straight
    sha = sha_of(folder)
    with pytest.raises(ValueError, match="sha256 が引数と違う"):                                                                # manifest の sha256 が違う
        run_score(config, folder, "0" * 64, tmp_path / "r1")
    with pytest.raises(ValueError, match="sha256 が不正"):
        run_score(config, folder, "abc", tmp_path / "r2")
    unfrozen = os.path.join(str(tmp_path), "unfrozen")                                                                          # 凍結が無い（第 1 段が凍結していない）
    os.makedirs(unfrozen)
    with pytest.raises(ValueError, match="凍結の manifest が無い"):
        run_score(config, unfrozen, sha, tmp_path / "r3")
    changed = copy_frozen(folder, tmp_path, "changed")                                                                          # 凍結のファイルが変えられた
    with open(os.path.join(changed, "frozen", "predictions.npz"), "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="凍結のファイルが manifest の記録と違う.*predictions.npz"):
        run_score(config, changed, sha, tmp_path / "r4")
    extra = copy_frozen(folder, tmp_path, "extra")
    open(os.path.join(extra, "frozen", "extra.txt"), "w").close()
    with pytest.raises(ValueError, match="frozen/ のファイルが manifest と違う"):
        run_score(config, extra, sha, tmp_path / "r5")
    other_sha = copy_frozen(folder, tmp_path, "other_sha")
    with open(os.path.join(other_sha, "freeze_sha256.txt"), "w") as f:
        f.write("0" * 64 + "\n")
    with pytest.raises(ValueError, match="freeze_sha256.txt が引数と違う"):
        run_score(config, other_sha, sha, tmp_path / "r6")
    cfg = json.load(open(config))
    other_config = os.path.join(str(tmp_path), "other_config.json")
    json.dump(dict(cfg, processes=3), open(other_config, "w"))
    with pytest.raises(ValueError, match="科学的な仕様が、凍結の manifest の記録と違う"):
        run_score(other_config, folder, sha, tmp_path / "r7")
    assert read_log == []                                                                                                       # どの場合も評価の列を読んでいない


def test_score_end_to_end_matches_direct_calculation(straight, tmp_path, read_log):
    config, folder = straight
    code = run_score(config, folder, sha_of(folder), tmp_path / "results")
    assert code == 0 and len(read_log) == 1
    cfg = json.load(open(config))
    split = rd.select_split(rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv")), 1, 1)
    evaluation, train = sorted(split[split.role == rd.OUTER_EVAL].pair_id), sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    assert read_log[0] == (evaluation, evaluation, train)                                                                       # allowed = 外側評価、forbidden = 外側学習
    out = score_dir(tmp_path / "results")
    assert {"scores.csv", "summary.csv", "summary.json", "REPORT.md", "config.json", "meta.json", "code_sha256.csv", "data_separation.json"} <= set(os.listdir(out))
    separation = json.load(open(os.path.join(out, "data_separation.json")))
    assert separation["id_overlap"] == [] and separation["read_for_scoring"]["ids"] == evaluation and sum(len(c) for c in separation["read_for_scoring"]["columns"].values()) == 16
    scores, summary = pd.read_csv(os.path.join(out, "scores.csv")), pd.read_csv(os.path.join(out, "summary.csv")).set_index("model")
    assert set(summary.index) == set(refit.CLOSED + refit.D_MODELS + ("ref_zero", "ref_train_mean")) and (summary.status == "採点").all()
    assert len(scores) == 12 * 5 and scores.groupby("model").n_eval.apply(lambda s: s.tolist()).iloc[0] == [2, 4, 4, 2, 4]
    # 直接計算：評価の記録を自分で読み、凍結の予測・T_out の尺度で採点する
    records, log10_c, _ = rd.read_voltage(rd.pair_table(cfg["recordings"]), evaluation, evaluation, train)
    mean = np.array([records[log10_c == c].mean(axis=0) for c in CONCENTRATIONS])
    predictions = ri.read_npz(os.path.join(folder, "frozen", "predictions.npz"))
    pre = ri.read_npz(os.path.join(folder, "frozen", "preprocessing.npz"))
    for model in summary.index:
        m = ((predictions[model][:, 200:600] - mean[:, 200:600]) ** 2).mean(axis=1)
        assert summary.loc[model, "j_out"] == pytest.approx(np.mean(m / pre["d"] ** 2), rel=1e-12)
        assert summary.loc[model, "mse"] == pytest.approx(np.mean(m), rel=1e-12) and summary.loc[model, "j_raw"] == pytest.approx(np.mean(m), rel=1e-12)
        assert summary.loc[model, "j_common"] == pytest.approx(np.mean(m) / np.mean(pre["a"] ** 2), rel=1e-12)
        assert summary.loc[model, "n_mean"] == pytest.approx(np.mean(np.sqrt(m) / pre["d"]), rel=1e-12)
        rows = scores[scores.model == model]
        np.testing.assert_allclose(rows.d, pre["d"], rtol=1e-12)                                                                # 分母は T_out のもの
        assert rows.pi.sum() == pytest.approx(1.0) and np.allclose(rows.m_rec, rows.m + rows.sigma2)
    zero = summary.loc["ref_zero", "j_out"]
    assert zero == pytest.approx(np.mean((mean[:, 200:600] ** 2).mean(axis=1) / pre["d"] ** 2), rel=1e-12)                         # 参照 0 の J_out
    report = read(os.path.join(out, "REPORT.md"))
    assert "4.1" in report and "4.4" in report and "4.5" in report and "採点不能" in report and sha_of(folder) in report
    assert "完了" in read(os.path.join(str(tmp_path), "results", os.listdir(tmp_path / "results")[0], "README.md"))


def test_score_marks_unscoreable_models_and_does_not_score_them(clean_world, tmp_path):
    config = make_outer(clean_world, str(tmp_path))
    code, folder = run_refit_here(config, tmp_path / "refit", setup=lambda mp: mp.setitem(refit.BODIES, "d1_select", strip_main(1)))
    assert code == 0
    assert run_score(config, folder, sha_of(folder), tmp_path / "results") == 0
    out = score_dir(tmp_path / "results")
    summary, scores = pd.read_csv(os.path.join(out, "summary.csv")).set_index("model"), pd.read_csv(os.path.join(out, "scores.csv"))
    assert summary.loc["D1", "status"] == "採点不能" and summary.loc["D1", "label"] == "未達のみ" and "未達のみ" in summary.loc["D1", "reason"] and pd.isna(summary.loc["D1", "j_out"])
    assert "D1" not in set(scores.model) and summary.loc["D1_sens", "status"] == "採点" and "D1_sens" in set(scores.model)         # 主の代わりに感度を採点しない
    report = read(os.path.join(out, "REPORT.md"))
    assert "D1（ラベル 未達のみ）" in report and "次点・感度の代表解に切り替えない" in report
    rows = json.load(open(os.path.join(out, "summary.json")))
    assert next(r for r in rows if r["model"] == "D1")["j_out"] is None


def test_score_reads_evaluation_columns_only_after_freeze_checks_even_if_they_are_garbage(garbage_run, tmp_path, read_log):
    """評価の列が文字列の世界では、凍結の検査を通った後、読んだ時点で止まる（読む順序の確認。採点の結果は残らない）。"""
    config, folder = garbage_run
    with pytest.raises(Exception) as error:
        run_score(config, folder, sha_of(folder), tmp_path / "results")
    assert len(read_log) == 1 and not isinstance(error.value, AssertionError) and "sha256" not in str(error.value)
    assert not glob.glob(os.path.join(str(tmp_path), "results", "*", "record_cv_outer_score", "*", "scores.csv"))
    assert "失敗" in read(os.path.join(str(tmp_path), "results", os.listdir(tmp_path / "results")[0], "README.md"))
