"""record_cv_inner.py・record_cv_aggregate.py・awa_vca/record_cv_tasks.py のテスト。合成データだけ（tmp_path。小さい上流 n = 8、U = 4 点、U_D = 2 点、β 3 点、B_D 1 点）。

実データの学習・採点はしない。結果フォルダは check_folder.RESULTS を tmp に差し替えて作る。
- 作業の一覧（実 config の件数・D1 → D2 の依存・ID の一意性・保存の衝突）
- 外側評価の列を読まないこと、fold ごとの前処理と固定の状態の分離
- processes = 1 と 4 の数値の完全一致
- 中断（SIGTERM）→ 再開、done の無い作業のやり直し、記録が違えば再開しない
- 失敗・非有限値・「作らない」の扱い（同期の実行器と偽の作業の本体でスケジューラだけを確かめる）
- 時間上限・中断の状態（作業の状態）と、当てはめのラベル（完了した作業の中）が別であること
"""
import contextlib
import glob
import inspect
import json
import os
import shutil
import signal
import threading
import time
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest

import record_cv_aggregate as agg
import record_cv_inner as ri
from awa_vca import check_folder, data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_tasks as rct
from awa_vca import voltage_fit as vf
from tests import record_cv_fixtures as fx


# ---------------------------------------------------------------- 準備
@contextlib.contextmanager
def results_in(path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check_folder, "RESULTS", str(path))
        yield


def variant_config(base_path: str, name: str, **changes) -> str:
    cfg = json.load(open(base_path))
    cfg.update(changes)
    path = os.path.join(os.path.dirname(base_path), name)
    with open(path, "w") as f:
        json.dump(cfg, f)
    return path


def run_folder_of(results) -> str:
    folders = [f for f in glob.glob(os.path.join(str(results), "*", "record_cv_inner", "*")) if os.path.isdir(f)]
    assert len(folders) == 1
    return folders[0]


def run_main(config_path: str, results, resume=None) -> tuple:
    with results_in(results):
        code = ri.main(config_path, resume)
    return code, resume or run_folder_of(results)


def read(path):
    with open(path) as f:
        return f.read()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return fx.make_world(str(tmp_path_factory.mktemp("world")))


@pytest.fixture(scope="module")
def sequential(world, tmp_path_factory):
    """processes = 1 の完全な実行。"""
    results = tmp_path_factory.mktemp("sequential")
    code, folder = run_main(variant_config(world, "config_p1.json", processes=1), results)
    assert code == 0
    return folder


@pytest.fixture(scope="module")
def parallel(world, tmp_path_factory):
    """processes = 4 の完全な実行。"""
    results = tmp_path_factory.mktemp("parallel")
    code, folder = run_main(variant_config(world, "config_p4.json", processes=4), results)
    assert code == 0
    return folder


def new_run(config_path: str, results):
    """main と同じ手順で、実行フォルダの作成と準備まで（作業はまだ実行しない）。返り値：folder、cfg、plan、meta、prepared。"""
    cfg = ri.load_config(config_path)
    ri.check_record_cv(cfg)
    u, u_b = ri.candidate_points(cfg)
    plan, meta = ri.build_plan(cfg, u, u_b), ri.current_meta(config_path, cfg)
    with results_in(results), check_folder.run_folder("record_cv_inner", ri.PURPOSE) as folder:
        prepared = ri.start_run(folder, config_path, cfg, plan, meta)
    return folder, cfg, plan, meta, prepared


def arrays_of(folder: str) -> dict:
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "tasks", "*", "arrays.npz"))):
        out[os.path.basename(os.path.dirname(path))] = ri.read_npz(path)
    return out


def assert_identical_numerics(a: str, b: str) -> None:
    x, y = arrays_of(a), arrays_of(b)
    assert x.keys() == y.keys() and len(x) > 0
    for task_id in x:
        assert x[task_id].keys() == y[task_id].keys()
        for name in x[task_id]:
            assert np.array_equal(x[task_id][name], y[task_id][name]), (task_id, name)
    for name in ("scores.csv", "d_labels.csv", "selection.json", "selection_sha256.txt"):
        assert read(os.path.join(a, name)) == read(os.path.join(b, name)), name


# ---------------------------------------------------------------- 作業の一覧
def real_plan():
    with open("configs/record_cv_inner.json") as f:
        cfg = json.load(f)
    s = cfg["sobol"]
    return cfg, ri.build_plan(cfg, rd.upstream_points(2, s["upstream_seed"], s["m"])[1], rd.upstream_points(4, s["two_stage_seed"], s["m"])[1])


def test_real_config_plan_counts_and_dependencies():
    cfg, plan = real_plan()
    assert ri.plan_counts(plan) == dict(d_prep=30, d1_fit=90, d1_select=30, d2c_fit=30, d2ab_fit=60, d2_select=30, e_ref=1, ac=128, b=128)
    assert len(plan) == 527 and cfg["processes"] == 4 and cfg["limit_seconds"] == 14400
    by_id = {t["id"]: t for t in plan}
    ab = by_id["d2ab_fit:k2:h1:b3:D2-b"]
    assert ab["depends_on"] == ["d_prep:k2:h1:b3", "d1_select:k2:h1:b3"] and ab["requires"] == dict(task="d1_select:k2:h1:b3", key="passed_to_d2")
    assert by_id["d2c_fit:k2:h1:b3"]["depends_on"] == ["d_prep:k2:h1:b3"] and "requires" not in by_id["d2c_fit:k2:h1:b3"]     # D2-c は D1 に依らない
    assert by_id["d1_select:k2:h1:b3"]["depends_on"] == ["d_prep:k2:h1:b3"] + [f"d1_fit:k2:h1:b3:D1-{s}" for s in "abc"]
    assert by_id["d2_select:k2:h1:b3"]["fits"] == {"D2-a": "d2ab_fit:k2:h1:b3:D2-a", "D2-b": "d2ab_fit:k2:h1:b3:D2-b", "D2-c": "d2c_fit:k2:h1:b3"}
    assert len(by_id["ac:h000"]["betas"]) == 40 and len(by_id["ac:h002"]["betas"]) == 35 and by_id["ac:h000"]["betas"][35:] == [1e-8, 1e-6, 1e-4, 1e-2, 1.0]
    assert len(by_id["b:h127"]["betas"]) == 35 and len(by_id["e_ref"]["betas"]) == 35


def test_task_ids_are_unique_and_collisions_are_refused(tmp_path):
    cfg, plan = real_plan()
    ids = [t["id"] for t in plan]
    assert len(set(ids)) == len(ids) and len({ri.digest(t) for t in plan}) == len(plan)
    changed = dict(plan[0], beta=plan[0]["beta"] * 1.0000001)
    assert ri.digest(plan[0]) != ri.digest(changed)                                  # 定義が違えば識別も違う
    ri.claim(str(tmp_path / "x"))
    open(tmp_path / "x" / "arrays.npz", "w").close()
    with pytest.raises(FileExistsError, match="既に中身がある"):
        ri.claim(str(tmp_path / "x"))                                                # 既に中身がある作業のフォルダは使わない
    ri.claim(str(tmp_path / "y"))
    os.makedirs(tmp_path / "y" / "aborted_1")
    ri.claim(str(tmp_path / "y"))                                                    # aborted_* だけなら使える


def test_placeholder_manifest_hash_refuses_to_run(world, tmp_path):
    path = variant_config(world, "config_placeholder.json", record_cv=dict(json.load(open(world))["record_cv"], manifest_sha256="PLACEHOLDER"))
    with pytest.raises(ValueError, match="manifest_sha256 が未記入"):
        ri.load_config(path)


def test_manifest_and_candidate_checks(world, tmp_path):
    cfg = ri.load_config(world)
    ri.check_record_cv(cfg)
    wrong_hash = dict(cfg, record_cv=dict(cfg["record_cv"], manifest_sha256="0" * 64))
    with pytest.raises(ValueError, match="manifest.json の sha256"):
        ri.check_record_cv(wrong_hash)
    changed = dict(cfg, candidates=dict(cfg["candidates"], beta_d=[1e-3]))
    with pytest.raises(ValueError, match="生成パラメータが違う"):
        ri.check_record_cv(changed)
    u, u_b = ri.candidate_points(cfg)
    assert u.shape == (4, 2) and u_b.shape == (4, 4)


# ---------------------------------------------------------------- 準備：外側評価の列・fold ごとの前処理・固定の状態
def test_prepare_reads_only_outer_train_columns_and_scales_use_only_inner_training(world, tmp_path):
    folder, cfg, plan, meta, prepared = new_run(world, tmp_path)
    columns = json.load(open(os.path.join(folder, "prepared", "columns_read.json")))
    splits = rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv"))
    split = rd.select_split(splits, 1, 1)
    pairs = rd.pair_table(cfg["recordings"]).set_index("recording_id")
    evaluation = pairs.loc[split[split.role == rd.OUTER_EVAL].pair_id]
    banned = {(r.v_file, int(r.v_column)) for r in evaluation.itertuples()}
    assert not any((path, c) in banned for path, cols in columns["columns"].items() for c in cols)
    assert columns["ids"] == sorted(split[split.role == rd.OUTER_TRAIN].pair_id) and len(columns["ids"]) == 48
    inner = rd.inner_assignment(split)
    outer = rd.read_outer_train(rd.pair_table(cfg["recordings"]), split)
    position = {i: n for n, i in enumerate(outer["ids"])}
    for k in (1, 2, 3):
        fold = rct.fold_from_arrays(ri.read_npz(os.path.join(folder, "prepared", f"fold{k}.npz")), cfg["log10_concentrations"])
        rows = [position[i] for i in inner[k]["train"]]
        expected = ro.denominators(outer["records"][rows], outer["log10_c"][rows], cfg["log10_concentrations"], 0.5, 100.0)
        for key in ("mean", "d", "omega", "omega_tilde", "n"):
            assert np.array_equal(fold["scales"][key], expected[key])                # T_k（32 ペア）だけから作った尺度
        assert fold["scales"]["n"].sum() == 32 and fold["val_n"].sum() == 16
        assert prepared[f"fold{k}.npz"] == data.file_sha256(os.path.join(folder, "prepared", f"fold{k}.npz"))
    scales = pd.read_csv(os.path.join(folder, "prepared", "normalization_scales.csv"))
    assert len(scales) == 15 and set(scales.fold) == {1, 2, 3}


def test_validation_records_do_not_change_training_scales():
    rng = np.random.default_rng(1)
    concentrations = [-9, -5]
    log10_c = np.repeat(concentrations, 6).astype(float)
    ids = [f"r{i}" for i in range(12)]
    records = rng.normal(size=(12, 600))
    objective = dict(w2_coefficient=0.5, w3_ratio=100.0)
    train, val = ids[:4] + ids[6:10], ids[4:6] + ids[10:]
    fold = rct.prepare_fold(records, log10_c, ids, train, val, concentrations, objective)
    perturbed = records.copy()
    perturbed[[4, 5, 10, 11]] += 7.0                                                 # 検証の記録だけを変える
    other = rct.prepare_fold(perturbed, log10_c, ids, train, val, concentrations, objective)
    for key in ("mean", "d", "omega", "n"):
        assert np.array_equal(fold["scales"][key], other["scales"][key])
    assert fold["a_t"] == other["a_t"] and fold["k_t"] == other["k_t"]
    assert not np.array_equal(fold["val_mean"], other["val_mean"])                   # 変わるのは検証側の採点の相手だけ
    with pytest.raises(ValueError, match="同じ記録"):
        rct.prepare_fold(records, log10_c, ids, train, train[:2], concentrations, objective)


def test_fixed_states_depend_only_on_hyperparameters_not_on_data_or_folds():
    """固定の状態の関数は、記録も fold も受け取らない。同じ入力なら同一（sha256）、学習の尺度が違っても状態は同じ。"""
    for function in (rct.single_states, rct.two_stage_states, rct.delay_states):
        assert not {"records", "fold", "folds", "scales", "log10_c"} & set(inspect.signature(function).parameters)
    a = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, [-9, -5])
    b = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, [-9, -5])
    assert rct.state_sha256(a) == rct.state_sha256(b) and a.shape == (2, 600, 8)
    assert np.all(a[:, :200] == 0.0)                                                 # u = 0 のとき x = 0（x₋₁ = 0 から始まり、刺激の前は 0）
    single = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, [-5])
    assert np.array_equal(single[0], a[1])                                           # 濃度ごとに独立（他の濃度の終状態を持ち越さない）
    two = rct.two_stage_states(20261201, fx.SMALL_CANDIDATES["two_stage"], 0.3, 0.2, 0.2, 0.1, [-9, -5])
    assert two.shape == (2, 600, 8) and np.array_equal(two[1], rct.two_stage_states(20261201, fx.SMALL_CANDIDATES["two_stage"], 0.3, 0.2, 0.2, 0.1, [-5])[0])
    assert rct.delay_states([-9, -5]).shape == (2, 600, 400)


def test_learned_quantities_change_with_training_set_but_states_do_not(world, tmp_path):
    """同じ状態に対して、別の学習集合（別の分割セット）では尺度・リッジの重みが変わる。"""
    clean = fx.make_world(str(tmp_path / "clean"), garbage_eval=False)
    cfg = ri.load_config(clean)
    pairs = rd.pair_table(cfg["recordings"])
    splits = rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv"))
    folds = []
    for split_set in (1, 2):
        split = rd.select_split(splits, split_set, 1)
        outer, inner = rd.read_outer_train(pairs, split), rd.inner_assignment(split)
        folds.append(rct.prepare_fold(outer["records"], outer["log10_c"], outer["ids"], inner[1]["train"], inner[1]["val"], cfg["log10_concentrations"], cfg["objective"]))
    x = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, cfg["log10_concentrations"])
    w = [ro.ridge_weights(x, fold["scales"], [1e-2])[0] for fold in folds]
    assert not np.array_equal(folds[0]["scales"]["d"], folds[1]["scales"]["d"]) and not np.array_equal(w[0], w[1])
    assert rct.state_sha256(x) == rct.state_sha256(rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, cfg["log10_concentrations"]))


# ---------------------------------------------------------------- 完全な実行
def test_complete_run_outputs_and_checks(sequential, world):
    names = set(os.listdir(sequential))
    assert {"scores.csv", "d_labels.csv", "d_series.csv", "selection.json", "selection_sha256.txt", "tasks.csv", "REPORT.md", "checks.json", "meta.json",
            "code_sha256.csv", "environment.json", "plan.json", "attempts.jsonl", "progress.csv", "tasks_attempt1.csv", "prepared"} <= names
    tasks = pd.read_csv(os.path.join(sequential, "tasks.csv"))
    assert len(tasks) == 63 and (tasks.state == "完了").all() and tasks.vm_hwm_kb.notna().sum() == 63
    assert data.file_sha256(os.path.join(sequential, "selection.json")) == read(os.path.join(sequential, "selection_sha256.txt")).strip()
    checks = json.load(open(os.path.join(sequential, "checks.json")))["state_sha256"]
    assert set(checks) == {"0", "1", "2", "3"} and all(v["identical"] for v in checks.values())
    assert [checks[h]["n_tasks"] for h in ("0", "1", "2", "3")] == [28, 28, 1, 1]        # A・C の作業と D の全作業で、h の状態が同一
    done = json.load(open(os.path.join(sequential, "tasks", "d1_fit:k1:h0:b0:D1-a", "done.json")))
    assert done["pid"] and all(t["num_threads"] == 1 for t in done["threads"]) and done["code_sha256"] == json.load(open(os.path.join(sequential, "meta.json")))["code"]
    progress = pd.read_csv(os.path.join(sequential, "progress.csv"))
    assert progress.n_running.max() == 1 and (progress.event == "start").sum() == 63
    selection = json.load(open(os.path.join(sequential, "selection.json")))
    assert set(selection["models"]) == set(agg.SELECTING) and set(selection["references"]) == {"ref_zero", "ref_train_mean"}
    assert all(e["status"] in ("選択", "選択不能") for e in selection["models"].values())
    assert "完了" in read(os.path.join(os.path.dirname(os.path.dirname(sequential)), "README.md"))


def test_scores_use_three_folds_and_five_concentrations(sequential):
    scores = pd.read_csv(os.path.join(sequential, "scores.csv"))
    a = scores[scores.model == "A"]
    assert set(a.fold) == {1, 2, 3} and len(a) == 12 * 3
    first = a[a["index"] == 0]
    q = first[[f"q_{c}" for c in (-9, -8, -7, -6, -5)]].to_numpy()
    assert q.shape == (3, 5) and np.isclose(first.j_sel.iloc[0], q.mean())          # J_sel = fold ごとの 5 濃度の平均 → 3 fold の平均
    assert np.allclose(first.fold_j, q.mean(axis=1))
    refs = scores[scores.model.isin(["ref_zero", "ref_train_mean"])]
    assert len(refs) == 6 and refs.eligible.all()


def test_completed_runs_have_estimation_failures_inside_tasks_not_as_task_states(sequential):
    """小さい max_nfev では一次最適性に届かない（未達）。それは完了した作業の中の記録で、作業の状態（未完了・未着手）とは別。"""
    series = pd.read_csv(os.path.join(sequential, "d_series.csv"))
    labels = pd.read_csv(os.path.join(sequential, "d_labels.csv"))
    assert (~series.met_first_order_first.astype(bool)).all() and series.continued.astype(bool).any()     # 第 1 段で未達 → 継続
    assert {"met_first_order_first", "solver_success_first", "met_first_order_cont", "solver_success_cont"} <= set(series.columns)
    assert set(labels.label) <= {"最適化解", "特殊解", "未達のみ", "無効"} and (labels.n_first_met == 0).all()
    tasks = pd.read_csv(os.path.join(sequential, "tasks.csv"))
    assert set(tasks.state) == {"完了"} and not set(tasks.state) & set(labels.label)


def test_sequential_and_parallel_results_are_identical(sequential, parallel):
    assert_identical_numerics(sequential, parallel)
    tasks = pd.read_csv(os.path.join(parallel, "tasks.csv"))
    progress = pd.read_csv(os.path.join(parallel, "progress.csv"))
    assert (tasks.state == "完了").all() and 1 <= progress.n_running.max() <= 4
    assert len({json.dumps(json.load(open(p))["threads"]) for p in glob.glob(os.path.join(parallel, "tasks", "*", "done.json"))}) == 1       # 実効スレッド数は全作業で 1


def test_evaluation_columns_were_never_needed(sequential):
    """評価の列は文字列にしてある。実行が完了し、読んだ列に評価の列は無い。"""
    columns = json.load(open(os.path.join(sequential, "prepared", "columns_read.json")))
    assert sum(len(c) for c in columns["columns"].values()) == 48


# ---------------------------------------------------------------- 再開
def copy_run(source: str, results, name: str) -> str:
    destination = os.path.join(str(results), "2026-11-23", "record_cv_inner", name)
    shutil.copytree(source, destination)
    return destination


def downstream(plan: list, roots: set) -> set:
    out = set(roots)
    for t in plan:
        if out & set(t["depends_on"]):
            out.add(t["id"])
    return out


def test_resume_reruns_unfinished_tasks_and_reproduces_results(sequential, world, tmp_path):
    """done の無い作業（と、それに依存する作業）を消して再開する。途中の結果は aborted_<試行>/ へ移して残り、最終の結果は元と同一。"""
    folder = copy_run(sequential, tmp_path, "999999")
    plan = json.load(open(os.path.join(folder, "plan.json")))
    killed = downstream(plan, {"d1_fit:k1:h0:b0:D1-b", "ac:h001"})
    for task_id in killed:
        os.remove(os.path.join(folder, "tasks", task_id, "done.json"))
    with open(os.path.join(folder, "tasks", "d1_fit:k1:h0:b0:D1-b", "arrays.npz.tmp"), "w") as f:
        f.write("partial")
    for name in ("scores.csv", "d_labels.csv", "d_series.csv", "selection.json", "selection_sha256.txt", "tasks.csv", "checks.json", "REPORT.md"):
        os.remove(os.path.join(folder, name))
    kept_before = {t: data.file_sha256(os.path.join(folder, "tasks", t, "done.json")) for t in (t["id"] for t in plan) if t not in killed}
    code, _ = run_main(variant_config(world, "config_p1.json", processes=1), tmp_path, resume=folder)
    assert code == 0
    assert_identical_numerics(sequential, folder)
    assert kept_before == {t: data.file_sha256(os.path.join(folder, "tasks", t, "done.json")) for t in kept_before}      # 完了済みの作業は再利用（書き換えない）
    aborted = os.path.join(folder, "tasks", "d1_fit:k1:h0:b0:D1-b", "aborted_2")
    assert sorted(os.listdir(aborted)) == ["arrays.npz", "arrays.npz.tmp", "result.json"]                                      # 消さずに移す
    attempts = [json.loads(line) for line in open(os.path.join(folder, "attempts.jsonl"))]
    assert [a["event"] for a in attempts] == ["start", "end", "start", "end"] and attempts[2]["reused"] == len(plan) - len(killed)
    assert attempts[3]["outcome"] == "完了" and os.path.exists(os.path.join(folder, "tasks_attempt2.csv"))


def test_resume_of_complete_run_does_not_overwrite_final_results(sequential, world, tmp_path):
    folder = copy_run(sequential, tmp_path, "999998")
    before = read(os.path.join(folder, "selection.json"))
    with pytest.raises(FileExistsError, match="上書きしない"):
        run_main(variant_config(world, "config_p1.json", processes=1), tmp_path, resume=folder)
    assert read(os.path.join(folder, "selection.json")) == before


def test_resume_is_refused_when_config_code_inputs_or_versions_differ(sequential, world, tmp_path):
    folder = copy_run(sequential, tmp_path, "999997")
    base = json.load(open(world))
    for name, changes in (("fit", dict(fit=dict(base["fit"], max_nfev=base["fit"]["max_nfev"] + 1))),          # 系列あたりの推定予算
                          ("objective", dict(objective=dict(base["objective"], eps_rel=1e-8))),                 # 採点・同値の規則
                          ("upstream", dict(upstream=dict(base["upstream"], matrix_seed=1)))):                  # seed
        with pytest.raises(ValueError, match="再開しない.*inputs:config_scientific"):
            run_main(variant_config(world, f"config_sci_{name}.json", processes=1, **changes), tmp_path, resume=folder)
    with pytest.raises(ValueError, match="生成パラメータが違う"):                                                       # 候補の変更は、manifest の照合で先に止まる
        run_main(variant_config(world, "config_sci_candidates.json", processes=1, candidates=dict(base["candidates"], beta_d=[1e-3])), tmp_path, resume=folder)
    meta_path = os.path.join(folder, "meta.json")
    original = read(meta_path)
    meta = json.loads(original)
    for group, name in (("code", "awa_vca/voltage_fit.py"), ("inputs", "splits"), ("versions", "scipy")):
        tampered = json.loads(original)
        tampered[group][name] = "0" * 64 if group != "versions" else "0.0.0"
        with open(meta_path, "w") as f:
            json.dump(tampered, f)
        with pytest.raises(ValueError, match=f"再開しない.*{group}:{name}"):
            run_main(variant_config(world, "config_p1.json", processes=1), tmp_path, resume=folder)
    with open(meta_path, "w") as f:
        f.write(original)
    assert meta["code"]["awa_vca/voltage_fit.py"] == data.file_sha256("awa_vca/voltage_fit.py")


def test_resume_is_refused_when_a_done_record_does_not_match(sequential, world, tmp_path):
    folder = copy_run(sequential, tmp_path, "999996")
    done_path = os.path.join(folder, "tasks", "ac:h000", "done.json")
    done = json.load(open(done_path))
    done["task_sha256"] = "0" * 64
    with open(done_path, "w") as f:
        json.dump(done, f)
    with pytest.raises(ValueError, match="ac:h000 の done.json が記録と一致しない.*作業の定義"):
        run_main(variant_config(world, "config_p1.json", processes=1), tmp_path, resume=folder)
    folder = copy_run(sequential, tmp_path, "999995")
    with open(os.path.join(folder, "tasks", "b:h001", "arrays.npz"), "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="b:h001 の done.json が記録と一致しない.*出力ファイル"):
        run_main(variant_config(world, "config_p1.json", processes=1), tmp_path, resume=folder)


def test_sigterm_marks_running_tasks_unfinished_and_resume_completes(sequential, world, tmp_path):
    results = tmp_path / "interrupted"
    config = variant_config(world, "config_p2.json", processes=2)

    def send_sigterm_after_first_dispatch():
        while not [p for p in glob.glob(os.path.join(str(results), "*", "record_cv_inner", "*", "progress.csv")) if ",start," in read(p)]:
            time.sleep(0.005)
        os.kill(os.getpid(), signal.SIGTERM)
    watcher = threading.Thread(target=send_sigterm_after_first_dispatch, daemon=True)
    watcher.start()
    code, folder = run_main(config, results)
    watcher.join()
    assert code == 1
    snapshot = pd.read_csv(os.path.join(folder, "tasks_attempt1.csv"))
    assert (snapshot.state == "中断で未完了").sum() >= 1 and (snapshot.state == "未着手").sum() >= 1
    assert set(snapshot.state) <= {"完了", "中断で未完了", "未着手"}                                                      # 当てはめのラベルは作業の状態に現れない
    assert not os.path.exists(os.path.join(folder, "selection.json")) and not os.path.exists(os.path.join(folder, "scores.csv"))
    assert "中断で未完了" in read(os.path.join(str(results), os.listdir(results)[0], "README.md"))
    code, _ = run_main(config, results, resume=folder)
    assert code == 0 and os.path.exists(os.path.join(folder, "selection.json"))
    assert_identical_numerics(sequential, folder)                                                                       # 中断 → 再開でも、完全な実行と同一


# ---------------------------------------------------------------- 時間上限
def test_time_limit_marks_unfinished_and_unstarted_and_writes_no_selection(world, tmp_path):
    config = variant_config(world, "config_limit.json", processes=2, limit_seconds=0.3)
    code, folder = run_main(config, tmp_path / "limit")
    assert code == 1
    snapshot = pd.read_csv(os.path.join(folder, "tasks_attempt1.csv"))
    assert (snapshot.state == "時間上限で未完了").sum() >= 1 and (snapshot.state == "未着手").sum() >= 1
    assert set(snapshot.state) <= {"完了", "時間上限で未完了", "未着手"}
    assert not os.path.exists(os.path.join(folder, "selection.json")) and not os.path.exists(os.path.join(folder, "REPORT.md"))
    assert "時間上限で未完了" in read(os.path.join(str(tmp_path / "limit"), os.listdir(tmp_path / "limit")[0], "README.md"))
    assert json.loads(read(os.path.join(folder, "attempts.jsonl")).splitlines()[-1])["outcome"] == "時間上限で未完了"


def test_cumulative_time_counts_earlier_attempts(tmp_path):
    folder = str(tmp_path)
    assert ri.previous_elapsed(folder) == 0.0
    lines = [dict(attempt=1, event="start", unix=1000.0), dict(attempt=1, event="end", unix=1100.0, elapsed=100.0),
             dict(attempt=2, event="start", unix=2000.0), dict(attempt=2, event="end", unix=2050.0, elapsed=50.0),
             dict(attempt=3, event="start", unix=3000.0)]                                    # 終了の記録が無い（強制終了）
    with open(tmp_path / "attempts.jsonl", "w") as f:
        f.write("\n".join(json.dumps(line) for line in lines) + "\n")
    with open(tmp_path / "progress.csv", "w") as f:
        f.write("attempt,unix,elapsed_s,event,task,n_running,n_done,n_total\n3,3010.0,10,start,a,1,0,1\n3,3030.0,30,done,a,0,1,1\n")
    assert ri.previous_elapsed(folder) == pytest.approx(100.0 + 50.0 + 30.0)
    started = time.time() - 500
    assert ri.stop_reason(dict(sigterm=False), started, 14000.0, 14400.0) == ri.TIMED_OUT
    assert ri.stop_reason(dict(sigterm=False), started, 100.0, 14400.0) is None
    assert ri.stop_reason(dict(sigterm=True), started, 0.0, 14400.0) == ri.INTERRUPTED


# ---------------------------------------------------------------- スケジューラ（同期の実行器と偽の作業の本体）
class SyncExecutor:
    """submit したその場で実行する（プロセスを作らない）。スケジューラの規則だけを確かめる。"""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    def shutdown(self, *args, **kwargs):
        pass


@pytest.fixture
def fake_run(world, tmp_path, monkeypatch):
    """準備だけを本物にし、作業の本体を偽物に差し替えた実行。偽の本体は結果の最小の形だけを返す。最終の集計は呼ばない。"""
    monkeypatch.setattr(ri, "ProcessPoolExecutor", SyncExecutor)
    calls = []
    monkeypatch.setattr(agg, "write_final", lambda *a, **k: calls.append(1))
    folder, cfg, plan, meta, prepared = new_run(world, tmp_path)
    ctx = dict(folder=folder, cfg=cfg, plan=plan, meta=meta, prepared=prepared, final_calls=calls)

    def fake_body(task, _):
        return {}, fake_result(task)
    for kind in list(ri.BODIES):
        monkeypatch.setitem(ri.BODIES, kind, fake_body)
    return ctx


def fake_result(task: dict, **changes) -> dict:
    """偽の本体の結果の最小の形。共有状態の検査のため、同じ h には同じ state_sha256 を返す。"""
    return dict(dict(label="未達のみ", passed_to_d2=False, state_sha256=f"state-h{task.get('h')}"), **changes)


def attempt_of(ctx: dict, config_path: str) -> str:
    return ri.execute(ctx["folder"], config_path, ctx["cfg"], ctx["plan"], ctx["meta"], ctx["prepared"])


def states_of(folder: str, attempt: int = 1) -> dict:
    snapshot = pd.read_csv(os.path.join(folder, f"tasks_attempt{attempt}.csv"))
    return dict(zip(snapshot.id, snapshot.state))


def test_d2_ab_are_not_created_when_d1_representative_is_not_passed(fake_run, world):
    """D1 の代表解が最適化解・特殊解でない（passed_to_d2 = False）なら、D2-a・b は「作らない」と記録し、D2-c と d2_select は実行する。"""
    assert attempt_of(fake_run, world) == ri.COMPLETE
    states = states_of(fake_run["folder"])
    ab = [i for i in states if i.startswith("d2ab_fit")]
    assert len(ab) == 12 and all(states[i] == "作らない" for i in ab)
    assert all(states[i] == "完了" for i in states if i not in ab) and len(fake_run["final_calls"]) == 1
    assert not glob.glob(os.path.join(fake_run["folder"], "tasks", "d2ab_fit*"))                     # 作らない作業のフォルダは作られない
    notes = pd.read_csv(os.path.join(fake_run["folder"], "tasks_attempt1.csv")).set_index("id").note
    assert "未達のみ" in notes["d2ab_fit:k1:h0:b0:D2-a"]


def test_d2_ab_are_created_after_d1_select_passes_a_representative(fake_run, world, monkeypatch):
    def d1_select(task, _):
        return {}, fake_result(task, label="特殊解", passed_to_d2=True)
    monkeypatch.setitem(ri.BODIES, "d1_select", d1_select)
    assert attempt_of(fake_run, world) == ri.COMPLETE
    states = states_of(fake_run["folder"])
    assert all(s == "完了" for s in states.values())
    order = list(pd.read_csv(os.path.join(fake_run["folder"], "progress.csv")).query("event == 'start'").task)
    key = "k1:h0:b0"
    assert order.index(f"d1_select:{key}") < order.index(f"d2ab_fit:{key}:D2-a") < order.index(f"d2_select:{key}")      # D2-a・b は D1 の代表解の後
    assert order.index(f"d_prep:{key}") < order.index(f"d1_fit:{key}:D1-a") < order.index(f"d1_select:{key}")


def test_failed_task_blocks_only_its_dependents(fake_run, world, monkeypatch):
    def d_prep(task, _):
        if task["k"] == 2 and task["h"] == 0:
            raise ValueError("意図した失敗")
        return {}, fake_result(task)
    monkeypatch.setitem(ri.BODIES, "d_prep", d_prep)
    assert attempt_of(fake_run, world) == "失敗の作業あり"
    states = states_of(fake_run["folder"])
    key = "k2:h0:b0"
    assert states[f"d_prep:{key}"] == "失敗"
    blocked = {i for i, s in states.items() if s == "前提の失敗で未着手"}
    assert blocked == {f"d1_fit:{key}:D1-{s}" for s in "abc"} | {f"d1_select:{key}", f"d2c_fit:{key}", f"d2_select:{key}"} | {f"d2ab_fit:{key}:D2-{s}" for s in "ab"}
    assert all(s in ("完了", "作らない") for i, s in states.items() if i not in blocked and i != f"d_prep:{key}")      # 他の作業は続ける
    failed = json.load(open(os.path.join(fake_run["folder"], "tasks", f"d_prep:{key}", "failed.json")))
    assert (failed["type"], failed["message"], failed["kind"]) == ("ValueError", "意図した失敗", "exception") and "Traceback" in failed["traceback"]
    assert fake_run["final_calls"] == []                                                                     # 失敗があれば最終の集計は無い


def test_nonfinite_value_stops_dispatching_and_records_location(fake_run, world, monkeypatch):
    def d1_fit(task, _):
        raise vf.NonFiniteError(task["start"], 7, np.zeros(3), -9, 250, "v")
    monkeypatch.setitem(ri.BODIES, "d1_fit", d1_fit)
    assert attempt_of(fake_run, world) == "非有限値で停止"
    states = states_of(fake_run["folder"])
    assert states["d1_fit:k1:h0:b0:D1-a"] == "非有限値で停止"
    assert sum(s == "非有限値で停止" for s in states.values()) == 1                                           # 新しい作業は渡さない（他の d1_fit は未着手のまま）
    assert states["d1_fit:k1:h0:b0:D1-b"] == "未着手" and fake_run["final_calls"] == []
    failed = json.load(open(os.path.join(fake_run["folder"], "tasks", "d1_fit:k1:h0:b0:D1-a", "failed.json")))
    assert failed["kind"] == "nonfinite" and (failed["start"], failed["evaluation"], failed["concentration"], failed["frame"], failed["quantity"]) == ("D1-a", 7, -9, 250, "v")


def test_failed_tasks_are_moved_aside_and_rerun_on_resume(fake_run, world, monkeypatch):
    flag = dict(fail=True)

    def flaky(task, _):
        if flag["fail"]:
            raise ValueError("一時的な失敗")
        return {}, fake_result(task)
    monkeypatch.setitem(ri.BODIES, "e_ref", flaky)
    assert attempt_of(fake_run, world) == "失敗の作業あり"
    flag["fail"] = False
    assert attempt_of(fake_run, world) == ri.COMPLETE
    directory = os.path.join(fake_run["folder"], "tasks", "e_ref")
    assert json.load(open(os.path.join(directory, "aborted_2", "failed.json")))["message"] == "一時的な失敗" and os.path.exists(os.path.join(directory, "done.json"))


def test_run_task_refuses_to_overwrite_an_existing_task_folder(fake_run):
    task = fake_run["plan"][0]
    ctx = dict(folder=fake_run["folder"], cfg=fake_run["cfg"], meta=fake_run["meta"], prepared_sha256=fake_run["prepared"])
    assert ri.run_task(task, ctx)["status"] == "done"
    with pytest.raises(FileExistsError):
        ri.run_task(task, ctx)                                                                               # 同じ作業 ID のフォルダには書かない


# ---------------------------------------------------------------- 式との照合（設計 4.3・4.4 節を、記録から直接計算し直す）
def direct_scores(records, log10_c, inner, k, concentrations, x_by_c, beta):
    """T_k の記録だけから ȳ^T・d^T・ω を作り、(Σ_c ω_c X_cᵀX_c + βI) w = Σ_c ω_c X_cᵀ ȳ_c を窓 W の特徴で解き、V_k の濃度別平均に対する Q_c を返す。"""
    position = {i: n for n, i in enumerate(inner["ids"])}
    train = [position[i] for i in inner[k]["train"]]
    val = [position[i] for i in inner[k]["val"]]
    mean = np.array([records[train][log10_c[train] == c].mean(axis=0) for c in concentrations])
    a = np.sqrt((mean[:, 200:600] ** 2).mean(axis=1))
    a_floor = np.median(np.sqrt((mean[:, :200] ** 2).mean(axis=1)))
    d = np.maximum(a, a_floor)
    omega = 1.0 / (5 * 400 * d ** 2)
    n = x_by_c.shape[2]
    lhs = beta * np.eye(n) + sum(w * x[200:600].T @ x[200:600] for w, x in zip(omega, x_by_c))
    rhs = sum(w * x[200:600].T @ m[200:600] for w, x, m in zip(omega, x_by_c, mean))
    weights = np.linalg.solve(lhs, rhs)
    val_mean = np.array([records[val][log10_c[val] == c].mean(axis=0) for c in concentrations])
    prediction = x_by_c @ weights
    m = ((prediction[:, 200:600] - val_mean[:, 200:600]) ** 2).mean(axis=1)
    return m / d ** 2, d, mean, val_mean


def test_closed_form_scores_match_the_design_formulas(sequential, world):
    cfg = ri.load_config(world)
    split = rd.select_split(rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv")), 1, 1)
    outer = rd.read_outer_train(rd.pair_table(cfg["recordings"]), split)
    inner = dict(rd.inner_assignment(split), ids=outer["ids"])
    u, _ = ri.candidate_points(cfg)
    concentrations = cfg["log10_concentrations"]
    x = rct.single_states(cfg["upstream"]["matrix_seed"], 8, 0.5, 0.9, u[0, 0], u[0, 1], concentrations)
    arrays, result = ri.read_task(sequential, "ac:h000")
    assert result["state_sha256"] == rct.state_sha256(x)
    betas = cfg["candidates"]["beta_main"] + cfg["candidates"]["beta_d"]
    tilde = rct.filtered_states(x, cfg["candidates"]["g_v"])
    for k in (1, 2, 3):
        for j in (0, 2, 3):                                                          # 主の β と、補助の B_D（正確な 1e-2）
            q, *_ = direct_scores(outer["records"], outer["log10_c"], inner, k, concentrations, x, betas[j])
            np.testing.assert_allclose(arrays["a_q"][k - 1, j], q, rtol=1e-6)
            q_c, *_ = direct_scores(outer["records"], outer["log10_c"], inner, k, concentrations, tilde[1], betas[j])
            np.testing.assert_allclose(arrays["c_q"][k - 1, 1, j], q_c, rtol=1e-6)
    ref = ri.read_task(sequential, "e_ref")[0]
    _, d, mean, val_mean = direct_scores(outer["records"], outer["log10_c"], inner, 1, concentrations, x, 1.0)
    np.testing.assert_allclose(ref["zero_q"][0], (val_mean[:, 200:600] ** 2).mean(axis=1) / d ** 2, rtol=1e-12)           # 予測 0
    np.testing.assert_allclose(ref["mean_q"][0], ((mean[:, 200:600] - val_mean[:, 200:600]) ** 2).mean(axis=1) / d ** 2, rtol=1e-12)   # T_k の濃度別平均
    scores = pd.read_csv(os.path.join(sequential, "scores.csv"))
    a0 = scores[(scores.model == "A") & (scores["index"] == 0)]
    assert np.isclose(a0.j_sel.iloc[0], arrays["a_q"][:, 0, :].mean(), rtol=1e-12)
    two = ri.read_task(sequential, "b:h000")
    assert two[0]["b_q"].shape == (3, 3, 5) and two[1]["state_sha256"] != result["state_sha256"]
    assert ri.read_task(sequential, "e_ref")[0]["e_q"].shape == (3, 3, 5)


def test_d_scores_equal_forward_prediction_of_the_selected_representative(sequential, world):
    """D1 の主の代表解の Q_c を、保存した d_prep・d1_fit の解から直接予測して計算し直す。"""
    cfg = ri.load_config(world)
    u, _ = ri.candidate_points(cfg)
    split = rd.select_split(rd.load_splits(os.path.join(cfg["record_cv"]["folder"], "splits.csv")), 1, 1)
    key = "k1:h0:b0"
    arrays, result = ri.read_task(sequential, f"d1_select:{key}")
    prep_arrays, prep_result = ri.read_task(sequential, f"d_prep:{key}")
    fold = rct.fold_from_arrays(ri.read_npz(os.path.join(sequential, "prepared", "fold1.npz")), cfg["log10_concentrations"])
    x = rct.single_states(cfg["upstream"]["matrix_seed"], 8, 0.5, 0.9, u[0, 0], u[0, 1], cfg["log10_concentrations"])
    if result["name"] == "S_C":
        p = prep_arrays["special_p"]
    else:
        stage = "first" if not result["name"].endswith("+cont") else "continued"
        p = ri.read_task(sequential, f"d1_fit:{key}:{result['name'].split('+')[0]}")[0][f"params_{stage}"]
    from awa_vca import voltage_amplification as va
    prediction = np.array([va.d1_forward(p, x_c)[0] for x_c in x])
    m = ((prediction[:, 200:600] - fold["val_mean"][:, 200:600]) ** 2).mean(axis=1)
    np.testing.assert_allclose(arrays["q_main"], m / fold["d"] ** 2, rtol=1e-12)
    assert split is not None and prep_result["special"]["name"] == "S_C"


def test_worker_crash_marks_running_tasks_as_abnormal_stop(tmp_path):
    """ワーカーが異常終了すると（BrokenProcessPool）、実行中の作業は「異常終了で中断」。当てはめのラベルや作業の失敗とは別。"""
    from concurrent.futures.process import BrokenProcessPool

    class Crashed(Future):
        def result(self, timeout=None):
            raise BrokenProcessPool("worker died")
    states, notes = {"a": ri.RUNNING, "b": ri.RUNNING}, {}
    (tmp_path / "progress.csv").write_text("")
    progress = ri.Progress(str(tmp_path), 1, states)
    inflight = {Crashed(): "a"}
    assert ri.collect(set(inflight), inflight, states, notes, progress, str(tmp_path), {}, {}) == ri.CRASHED
    assert states == {"a": ri.CRASHED, "b": ri.RUNNING} and inflight == {}


# ---------------------------------------------------------------- 起動前の修正（2026-11-23）：共有状態の整合性
def test_state_hash_fixes_shape_dtype_and_order():
    x = np.arange(2 * 600 * 3, dtype=float).reshape(2, 600, 3)
    assert rct.state_sha256(x) == rct.state_sha256(x.copy())
    same_bytes_other_shape = x.reshape(3, 600, 2)
    assert rct.state_sha256(x) != rct.state_sha256(same_bytes_other_shape)                    # 同じ bytes でも形が違えば別
    assert rct.state_sha256(np.asfortranarray(x)) == rct.state_sha256(x)                      # 比べるのは C の順の値
    with pytest.raises(ValueError, match="dtype"):
        rct.state_sha256(x.astype(np.float32))
    with pytest.raises(ValueError, match="形"):
        rct.state_sha256(x[:, :10])


def test_shared_states_match_across_a_c_and_d_tasks_in_a_real_run(sequential):
    checks = json.load(open(os.path.join(sequential, "checks.json")))
    assert checks["all_identical"] and all(e["identical"] for e in checks["state_sha256"].values())
    assert checks["state_sha256"]["0"]["n_tasks"] > 1                                          # U_D の h は A・C と D の多数の作業で比べた
    shared = json.load(open(os.path.join(sequential, "shared_state_attempt1.json")))
    assert shared["consistent"] and shared["outcome"] == "完了" and all(not e["mismatches"] for e in shared["by_h"].values())


def test_shared_state_mismatch_stops_keeps_results_and_writes_no_selection(fake_run, world, monkeypatch):
    def d1_fit(task, _):
        changed = task["k"] == 2 and task["h"] == 0 and task["start"] == "D1-b"
        return {}, fake_result(task, state_sha256="other" if changed else f"state-h{task['h']}")
    monkeypatch.setitem(ri.BODIES, "d1_fit", d1_fit)
    assert attempt_of(fake_run, world) == ri.INCONSISTENT
    states = states_of(fake_run["folder"])
    assert states["d1_fit:k2:h0:b0:D1-b"] == "完了"                                           # 作業の状態は完了（当てはめの未達・無効でもない）
    assert any(s == "未着手" for s in states.values()) and fake_run["final_calls"] == []       # 新しい作業を渡さず、最終の集計は無い
    shared = json.load(open(os.path.join(fake_run["folder"], "shared_state_attempt1.json")))
    assert not shared["consistent"] and shared["by_h"]["0"]["mismatches"][0]["task"] == "d1_fit:k2:h0:b0:D1-b"
    assert os.path.exists(os.path.join(fake_run["folder"], "tasks", "d1_fit:k2:h0:b0:D1-b", "done.json"))   # 完了済みの結果は残る
    monkeypatch.setitem(ri.BODIES, "d1_fit", lambda task, _: ({}, fake_result(task)))
    assert attempt_of(fake_run, world) == ri.INCONSISTENT                                     # 再開しても、残った不一致で何も渡さずに止まる
    assert json.loads(read(os.path.join(fake_run["folder"], "attempts.jsonl")).splitlines()[-2])["shared_state_problems"]
    assert fake_run["final_calls"] == []


def test_missing_state_hash_is_an_integrity_error(fake_run, world, monkeypatch):
    monkeypatch.setitem(ri.BODIES, "ac", lambda task, _: ({}, dict(label="未達のみ", passed_to_d2=False)))
    assert attempt_of(fake_run, world) == ri.INCONSISTENT


def test_final_aggregation_refuses_mismatched_states(sequential, tmp_path):
    folder = copy_run(sequential, tmp_path, "999990")
    for name in ("scores.csv", "d_labels.csv", "d_series.csv", "selection.json", "selection_sha256.txt", "tasks.csv", "checks.json", "REPORT.md"):
        os.remove(os.path.join(folder, name))
    path = os.path.join(folder, "tasks", "d2_select:k3:h1:b0", "result.json")
    result = json.load(open(path))
    result["state_sha256"] = "0" * 64
    with open(path, "w") as f:
        json.dump(result, f)
    cfg = json.load(open(os.path.join(folder, "config.json")))
    plan = json.load(open(os.path.join(folder, "plan.json")))
    states = {t["id"]: ("作らない" if not os.path.exists(os.path.join(folder, "tasks", t["id"], "done.json")) else "完了") for t in plan}
    u, u_b = ri.candidate_points(cfg)
    with pytest.raises(ValueError, match="上流の状態が作業の間で違う"):
        agg.write_final(folder, cfg, plan, states, {}, u, u_b, json.load(open(os.path.join(folder, "meta.json"))))
    assert not os.path.exists(os.path.join(folder, "selection.json"))


# ---------------------------------------------------------------- 起動前の修正：全体の壁時計の予算と再開
def test_wall_budget_is_execution_setting_and_extension_reuses_completed_tasks(sequential, world, tmp_path):
    results = tmp_path / "budget"
    short = variant_config(world, "config_budget_short.json", processes=2, limit_seconds=0.3)
    code, folder = run_main(short, results)
    assert code == 1 and not os.path.exists(os.path.join(folder, "selection.json"))
    done_first = {i for i, s in states_of(folder, 1).items() if s == "完了"}
    code, _ = run_main(short, results, resume=folder)                                          # 同じ予算：累計で既に超えている → 何も渡さず止まる
    assert code == 1 and states_of(folder, 2) == {i: ("完了" if i in done_first else "未着手") for i in states_of(folder, 2)}
    assert not os.path.exists(os.path.join(folder, "selection.json"))
    longer = variant_config(world, "config_budget_long.json", processes=2, limit_seconds=600)   # 別に承認された延長（を模した config）
    code, _ = run_main(longer, results, resume=folder)
    assert code == 0 and os.path.exists(os.path.join(folder, "selection.json"))
    attempts = [json.loads(line) for line in read(os.path.join(folder, "attempts.jsonl")).splitlines()]
    starts = [a for a in attempts if a["event"] == "start"]
    assert [a["limit_seconds"] for a in starts] == [0.3, 0.3, 600] and starts[2]["reused"] == len(done_first)
    for task_id in done_first:                                                                 # 完了済みの作業は再利用（やり直していない）
        assert not glob.glob(os.path.join(folder, "tasks", task_id, "aborted_*"))
    assert_identical_numerics(sequential, folder)


def test_scientific_config_excludes_only_the_wall_budget(world):
    cfg = json.load(open(world))
    assert set(cfg) - set(ri.scientific_config(cfg)) == {"limit_seconds"}
    assert ri.current_meta(world, cfg)["inputs"]["config_scientific"] == ri.current_meta(world, dict(cfg, limit_seconds=1.0))["inputs"]["config_scientific"]
    assert ri.current_meta(world, cfg)["inputs"]["config_scientific"] != ri.current_meta(world, dict(cfg, processes=3))["inputs"]["config_scientific"]


# ---------------------------------------------------------------- 準備のデータ分離の記録
def test_prepare_records_data_separation(sequential):
    record = json.load(open(os.path.join(sequential, "prepared", "data_separation.json")))
    assert record["checks_passed"] and record["n_read"] == 48 and record["n_outer_eval"] == 16
    assert record["read_eval_id_overlap"] == [] and record["read_eval_column_overlap"] == []
    assert {k: (f["n_train"], f["n_val"], f["train_val_overlap"], f["union_is_outer_train"]) for k, f in record["folds"].items()} == \
        {str(k): (32, 16, [], True) for k in (1, 2, 3)}
    assert {r["pair_id"] for r in record["read"]}.isdisjoint(record["outer_eval_ids"])


def test_data_separation_stops_on_overlap(world):
    cfg = json.load(open(world))
    pairs = rd.pair_table(cfg["recordings"])
    split = rd.select_split(rd.load_splits(ri.record_cv_paths(cfg)["splits"]), 1, 1)
    inner = rd.inner_assignment(split)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    fake_outer = dict(ids=train[:-1] + evaluation[:1], columns={})
    with pytest.raises(ValueError, match="外側評価と重なる"):
        ri.data_separation(pairs, split, fake_outer, inner)


# ---------------------------------------------------------------- 感度の版（各 fold で R ∪ 有効・未達の終点から選び直す）
def test_sensitivity_reselects_from_candidates_including_unmet_points():
    special = vf.special_candidate("S_C", 2.0, True)
    unmet = dict(name="D1-a:first", kind="end", loss=1.0, valid=True, met=False, series="D1-a", stage="first")
    invalid = dict(name="D1-b:first", kind="end", loss=0.5, valid=False, met=True, series="D1-b", stage="first")
    main = vf.select_representative([special, unmet, invalid], 1e-12, 1e-9)
    sens = vf.sensitivity_representative([special, unmet, invalid], 1e-12, 1e-9)
    assert main["name"] == "S_C" and main["label"] == "special"                               # 主：未達の点は R に入らない
    assert sens["name"] == "D1-a:first"                                                       # 感度：有効・未達の点も加えて選び直す（無効は入らない）


def test_main_and_sensitivity_are_selected_and_scored_separately():
    cfg = dict(candidates=dict(beta_d=[1.0]), n_inner=3, sobol=dict(n_d_points=1))
    q_main, q_sens = np.full(5, 1.0), np.full(5, 3.0)

    def select(label, scored_sens=True):
        return dict(q_main=q_main, q_sens=q_sens), dict(label=label, scored_main=True, scored_sens=scored_sens)
    results = {f"{m}_select:k{k}:h0:b0": select("未達のみ" if (m, k) == ("d1", 2) else "特殊解") for m in ("d1", "d2") for k in (1, 2, 3)}
    cands = {c["model"]: agg.evaluate(c) for c in agg.d_candidates(cfg, np.array([[0.1, 0.2]]), results)}
    assert not cands["D1"]["eligible"] and "fold 2 = 未達のみ" in cands["D1"]["reason"] and cands["D1"]["j_sel"] is None   # 主は対象外（2 fold で平均しない）
    assert cands["D1_sens"]["eligible"] and cands["D1_sens"]["j_sel"] == pytest.approx(3.0)                                   # 感度は自分の代表解の Q
    assert cands["D2"]["eligible"] and cands["D2"]["j_sel"] == pytest.approx(1.0) and cands["D2_sens"]["j_sel"] == pytest.approx(3.0)
