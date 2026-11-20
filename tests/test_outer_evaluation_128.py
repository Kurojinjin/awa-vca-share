"""外側の評価（outer_evaluation_128.py）と小さい β の限定確認（small_beta_check.py）の検証。合成データ・小さなノード数だけを使い、
実データの held の性能は計算しない。結果フォルダには書かない（tmp_path に書く）。複製環境で実行する。"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

import outer_evaluation_128 as oe
import small_beta_check as sb
from awa_vca import nested_selection as ns
from awa_vca.nested_selection import EVALUATION_SEEDS, STRUCTURES

GRID = [10 ** (j / 2) for j in range(-30, 5)]                 # 1e−15〜1e2
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]
SMALL = {"S128": 16, "S256": 24, "T128-tied": 16, "T128": 16, "T128-both": 16}
PLAN_STRUCTURES = ["S128", "T128"]
BUDGETS = [12, 16]
N_INIT = 8


@pytest.fixture(autouse=True)
def small_structures(monkeypatch):
    for name, n in SMALL.items():
        monkeypatch.setitem(STRUCTURES, name, (STRUCTURES[name][0], n))


def params_for(structure: str, value: float) -> dict:
    if STRUCTURES[structure][0] == "single":
        return dict(alpha=0.2, input_scale=value)
    return dict(alpha_s=0.2, alpha_v=0.3, input_scale=value, inter_scale=0.5)


def synthetic(seed: int = 0, per=(2, 4, 2, 4)) -> tuple:
    """濃度ごとの記録数は実データと同じく不均等（2・4・2・4）。n_c の重みを通した照合になる。"""
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    bump = ((t >= 200) & (t < 400)) * (1 - np.exp(-(t - 200).clip(0) / 15)) * np.exp(-(t - 200).clip(0) / 120)
    log10_c = np.repeat(CONCENTRATIONS, per)
    return ((log10_c + 10) * 0.5)[:, None] * bump[None] + 0.05 * rng.standard_normal((len(log10_c), 600)), log10_c


def make_search(folder) -> str:
    """plan.json と、全 stream の selections.jsonl だけの合成の探索フォルダ。TPE の fold 0 は h* が共有の初期点（記録の方法の欄は sobol）。"""
    folder = str(folder)
    plan = dict(series={"current": dict(budgets=BUDGETS)}, structures={s: {} for s in PLAN_STRUCTURES}, reps=[1], n_init=N_INIT,
                betas=GRID, beta_grid_sha256=ns.grid_sha256(GRID))
    os.makedirs(os.path.join(folder, "streams"))
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"))
    for name, (series, structure, rep, method, fold, budgets) in oe.expected_streams(plan).items():
        os.makedirs(os.path.join(folder, "streams", name))
        with open(os.path.join(folder, "streams", name, "selections.jsonl"), "w") as f:
            for b in budgets:
                trial = 3 if (method == "sobol" or fold == 0) else 10
                index = 5 + fold + (b == 16)
                record = dict(budget=b, series=series, method="sobol" if trial <= N_INIT else method, structure=structure, rep=rep, fold=fold,
                              trial=trial, params=params_for(structure, 0.1 + 0.01 * fold), beta_index=index, beta=GRID[index], j=0.1)
                f.write(json.dumps(record) + "\n")
    return folder


def tree_hash(folder) -> dict:
    out = {}
    for d, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(d, name)
            out[os.path.relpath(path, folder)] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return out


# ---------------------------------------------------------------- snapshot の抽出
def test_load_snapshots_complete_and_keyed_by_stream(tmp_path):
    folder = make_search(tmp_path / "s")
    snapshots = oe.load_snapshots(folder)
    keys = [(s["series"], s["structure"], s["rep"], s["search_method"], s["fold"], s["budget"]) for s in snapshots]
    assert len(snapshots) == 1 * 2 * 1 * 2 * 4 * 2 and len(set(keys)) == len(keys)
    assert all("method" not in s for s in snapshots)                                   # 紛らわしい記録の欄は search_method と h_source_method に分ける
    tpe0 = [s for s in snapshots if s["search_method"] == "tpe" and s["fold"] == 0]
    assert all(s["h_source_method"] == "sobol" and s["trial"] <= N_INIT for s in tpe0)    # 共有の初期点からの選択だけ許す
    other = [s for s in snapshots if not (s["search_method"] == "tpe" and s["fold"] == 0)]
    assert all(s["h_source_method"] == s["search_method"] for s in other)
    assert sum(s["search_method"] == "tpe" for s in snapshots) == sum(s["search_method"] == "sobol" for s in snapshots)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "extra_stream", "label", "beta"])
def test_load_snapshots_stops_on_damage(tmp_path, damage):
    folder = make_search(tmp_path / "s")
    path = os.path.join(folder, "streams", "current_T128_rep1_tpe_fold2", "selections.jsonl")
    lines = open(path).read().splitlines()
    if damage == "missing":
        open(path, "w").write(lines[0] + "\n")
    elif damage == "duplicate":
        open(path, "w").write("\n".join(lines + [lines[0]]) + "\n")
    elif damage == "extra_stream":
        os.makedirs(os.path.join(folder, "streams", "current_S256_rep1_tpe_fold0"))
    elif damage == "label":                                                               # 試行 > n_init なのに方法の欄が sobol
        record = json.loads(lines[0]); record["method"] = "sobol"
        open(path, "w").write("\n".join([json.dumps(record)] + lines[1:]) + "\n")
    else:
        record = json.loads(lines[0]); record["beta"] = record["beta"] * 1.0001
        open(path, "w").write("\n".join([json.dumps(record)] + lines[1:]) + "\n")
    with pytest.raises(ValueError):
        oe.load_snapshots(folder)


def test_small_beta_targets_merge_identical_problems():
    base = dict(series="current", structure="T128", rep=1, fold=1, params=params_for("T128", 0.001), beta=GRID[1], trial=5)
    snapshots = [dict(base, search_method="sobol", budget=12), dict(base, search_method="sobol", budget=16), dict(base, search_method="tpe", budget=12),
                 dict(base, search_method="tpe", budget=16, fold=2), dict(base, search_method="tpe", budget=16, beta=GRID[2]),
                 dict(base, search_method="sobol", budget=12, rep=2, beta=1e-10)]                 # 1e−10 は対象外（<）
    targets = sb.small_beta_targets(snapshots, 1e-10)
    assert sorted(len(t["snapshots"]) for t in targets) == [1, 1, 3]
    assert sum(len(t["snapshots"]) for t in targets) == 5


# ---------------------------------------------------------------- 再適合と held の分離
def test_predict_held_uses_saved_params_and_beta():
    voltage, log10_c = synthetic()
    voltage3, log10_c3, held = oe.train3_only(voltage, log10_c, 2)
    params, beta, seed = params_for("S128", 0.3), GRID[30], EVALUATION_SEEDS[1]
    vhat = oe.predict_held("S128", params, beta, seed, voltage3, log10_c3, held)
    raw = ns.readout_states("single", 16, params, seed, CONCENTRATIONS)
    train = [c for c in CONCENTRATIONS if c != held]
    x = np.vstack([np.tile(raw[c], ((log10_c == c).sum(), 1)) for c in train])
    y = np.concatenate([voltage[log10_c == c].ravel() for c in train])
    w = np.linalg.solve(x.T @ x + beta * np.eye(16), x.T @ y)
    assert np.allclose(vhat, raw[held] @ w, rtol=1e-8, atol=1e-12)
    assert not np.allclose(vhat, oe.predict_held("S128", params, GRID[34], seed, voltage3, log10_c3, held))


def test_train3_path_ignores_held_observations():
    voltage, log10_c = synthetic()
    changed = voltage.copy()
    changed[log10_c == CONCENTRATIONS[1]] = np.nan                                    # held の観測を壊しても結果は同じ
    a = oe.predict_held("T128", params_for("T128", 0.2), GRID[18], EVALUATION_SEEDS[0], *oe.train3_only(voltage, log10_c, 1))
    b = oe.predict_held("T128", params_for("T128", 0.2), GRID[18], EVALUATION_SEEDS[0], *oe.train3_only(changed, log10_c, 1))
    assert np.array_equal(a, b) and np.isfinite(a).all()
    with pytest.raises(ValueError):
        oe.predict_held("T128", params_for("T128", 0.2), GRID[18], EVALUATION_SEEDS[0], voltage, log10_c, CONCENTRATIONS[1])


def test_small_beta_refit_uses_no_held_observation():
    voltage, log10_c = synthetic()
    voltage[log10_c == CONCENTRATIONS[1]] = np.nan
    target = dict(structure="S128", fold=1, params=params_for("S128", 0.001), beta=GRID[1])
    row = sb.refit_problem((target, EVALUATION_SEEDS[0], *oe.train3_only(voltage, log10_c, 1)))
    assert row["wave_rel_svd"] <= sb.TOLERANCE and not any("mse" in k for k in row)
    with pytest.raises(ValueError):
        sb.refit_problem((target, EVALUATION_SEEDS[0], voltage, log10_c, CONCENTRATIONS[1]))
    voltage3, log10_c3, held = oe.train3_only(synthetic()[0], log10_c, 1)
    inner = sb.inner_problem((target, ns.SELECTION_SEEDS[0], CONCENTRATIONS[0], voltage3, log10_c3, held, 0.0))
    assert inner["target"] != held and inner["mse_rel_svd"] <= sb.TOLERANCE


# ---------------------------------------------------------------- 評価用 seed と MSE の定義
def test_evaluate_applies_evaluation_seeds_and_does_not_touch_search(tmp_path):
    folder = make_search(tmp_path / "s")
    before = tree_hash(folder)
    snapshots = oe.load_snapshots(folder)[:3]
    voltage, log10_c = synthetic()
    rows, predictions = oe.evaluate(snapshots, voltage, log10_c, workers=2)
    assert list(rows.eval_seed) == EVALUATION_SEEDS * 3 and predictions.shape == (3, 5, 600)
    assert not np.allclose(predictions[0, 0], predictions[0, 1])                       # seed ごとに違う状態
    held = CONCENTRATIONS[snapshots[0]["fold"]]
    assert np.allclose(rows.mse_all[:5], np.mean((predictions[0] - voltage[log10_c == held].mean(0)) ** 2, axis=1))
    assert set(rows.search_method) <= {"sobol", "tpe"} and "h_source_method" in rows
    assert tree_hash(folder) == before


def test_mse_is_per_seed_then_mean_and_intervals_add_up():
    observed = np.zeros(600)
    predictions = np.stack([np.ones(600), -np.ones(600)])
    mse = oe.interval_mse(predictions, observed)
    assert np.allclose(mse["all"], [1.0, 1.0]) and mse["all"].mean() == 1.0
    assert np.mean((predictions.mean(0) - observed) ** 2) == 0.0                        # 平均した予測の MSE とは違う
    rng = np.random.default_rng(3)
    mse = oe.interval_mse(rng.normal(size=(4, 600)), rng.normal(size=600))
    assert np.allclose(mse["all"], (mse["pre"] + mse["stim"] + mse["post"]) / 3)


# ---------------------------------------------------------------- 構造の差と集約
def rows_table(values: dict, method: str = "tpe", budget: int = 512) -> pd.DataFrame:
    """values：{(structure, rep, fold): MSE}（各 seed で同じ値に seed の番号 × 0.01 を足す。区間は全部同じ値）。"""
    out = []
    for (structure, rep, fold), v in values.items():
        for i, seed in enumerate(EVALUATION_SEEDS):
            m = v + 0.01 * i
            out.append(dict(series="current", search_method=method, budget=budget, structure=structure, rep=rep, fold=fold, eval_seed=seed,
                            mse_all=m, mse_pre=m, mse_stim=m, mse_post=m))
    return pd.DataFrame(out)


def full_values(f, structures=("S128", "T128")) -> dict:
    return {(s, r, fold): f(s, r, fold) for s in structures for r in [1, 2, 3] for fold in range(4)}


def test_fold_mean_over_reps_and_seeds_then_delta_and_relative():
    rows = rows_table(full_values(lambda s, r, f: 2.0 if s == "S128" else 2.0 + [-1.0, -0.5, 0.5, 3.0][f] + 0.1 * r))
    folds = oe.fold_table(rows, "mse_all")
    t128 = folds[folds.structure == "T128"].sort_values("fold")
    assert np.allclose(t128["mean"], 2.0 + np.array([-1.0, -0.5, 0.5, 3.0]) + 0.2 + 0.02)        # 反復 3 × seed 5 の平均
    assert np.allclose(t128.rep_min, 2.0 + np.array([-1.0, -0.5, 0.5, 3.0]) + 0.1 + 0.02)
    d = oe.fold_deltas(folds, [("S128", "T128")]).sort_values("fold")
    assert np.allclose(d.delta, np.array([-0.8, -0.3, 0.7, 3.2]))
    assert np.allclose(d.relative, np.array([-0.8, -0.3, 0.7, 3.2]) / 2.02)                       # 平均の後の比
    assert list(d.fold_type) == ["extrapolation", "interpolation", "interpolation", "extrapolation"]
    summary = oe.delta_summary(d).iloc[0]
    assert (summary.n_negative, summary.n_positive, summary.n_zero) == (2, 2, 0) and summary.phrase == "fold により向きが異なる"
    assert np.isclose(summary.equal_weight_mean, np.mean([-0.8, -0.3, 0.7, 3.2]))
    assert np.isclose(summary.interpolation_mean, np.mean([-0.3, 0.7])) and np.isclose(summary.extrapolation_mean, np.mean([-0.8, 3.2]))
    with pytest.raises(ValueError):                                                     # seed の欠け
        oe.fold_table(rows.iloc[1:], "mse_all")
    with pytest.raises(ValueError):                                                     # 反復の欠け
        oe.fold_table(rows[rows.rep != 3], "mse_all")
    with pytest.raises(ValueError):                                                     # 対応しない fold
        oe.fold_deltas(folds.iloc[1:], [("S128", "T128")])


def test_relative_undefined_when_base_is_zero():
    rows = rows_table(full_values(lambda s, r, f: 0.0 if s == "S128" else 1.0))
    rows.loc[rows.structure == "S128", ["mse_all"]] = 0.0
    d = oe.fold_deltas(oe.fold_table(rows, "mse_all"), [("S128", "T128")])
    assert d.relative_undefined.all() and d.relative.isna().all() and np.isfinite(d.delta).all()


def test_fold_phrase_is_fixed():
    assert oe.fold_phrase(4, 0) == "4 fold すべてで誤差が小さい"
    assert oe.fold_phrase(3, 1) == "4 fold 中 3 fold で小さいが、例外がある"
    assert oe.fold_phrase(2, 2) == "fold により向きが異なる"
    assert oe.fold_phrase(0, 4) == "4 fold すべてで誤差が大きい"


def test_baselines_equal_concentration_weight_and_no_duplicated_counts():
    voltage, log10_c = synthetic()
    voltage3, log10_c3, held = oe.train3_only(voltage, log10_c, 0)
    wave = oe.train3_mean_wave(voltage3, log10_c3)
    assert np.allclose(wave, np.mean([voltage[log10_c == c].mean(0) for c in CONCENTRATIONS[1:]], axis=0))
    assert not np.allclose(wave, voltage3.mean(0))                                      # 記録数の重み（2・4・2・4）ではない
    base = oe.baseline_table(voltage, log10_c)
    assert len(base) == 8 and sorted(base.baseline.unique()) == ["train3_mean", "zero"]
    zero = base[(base.baseline == "zero") & (base.fold == 0)].iloc[0]
    assert np.isclose(zero.mse_all, np.mean(voltage[log10_c == held].mean(0) ** 2))


def test_aggregate_tables_inner_agreement_and_overview():
    structures = ["S128", "T128"]
    rows = pd.concat([rows_table(full_values(lambda s, r, f: 2.0 if s == "S128" else 1.0 + (f == 3) * 2, structures), m, b)
                      for m in ["sobol", "tpe"] for b in [256, 512]], ignore_index=True)
    voltage, log10_c = synthetic()
    keys = oe.CONDITION + ["structure_a", "structure_b", "fold"]
    inner = rows[["series", "search_method", "budget"]].drop_duplicates().merge(pd.DataFrame(dict(fold=range(4))), how="cross")
    inner = inner.assign(structure_a="S128", structure_b="T128", delta_inner=-1.0)[keys + ["delta_inner"]]
    tables = oe.aggregate(rows, structures, oe.baseline_table(voltage, log10_c), inner)
    agree = tables["inner_outer_agreement"]
    assert len(agree) == 16 and agree.agree.sum() == 12                                # fold 3 だけ外側の符号が逆
    summary = tables["delta_summary"]
    assert set(summary.role) == {"primary", "sensitivity"} and len(summary[summary.role == "primary"]) == 1
    assert (summary.phrase == "4 fold 中 3 fold で小さいが、例外がある").all()
    assert tables["condition_overview"].shape == (1, 5)
    assert len(tables["baseline_compare"]) == len(tables["fold_mse"])
    assert set(tables["fold_delta_intervals"].interval) == {"all", "pre", "stim", "post"}
    with pytest.raises(ValueError):                                                     # 内側の表の欠け
        oe.aggregate(rows, structures, oe.baseline_table(voltage, log10_c), inner.iloc[1:])
    assert oe.structure_pairs(["S128", "S256", "T128"]) == [("S128", "S256"), ("S128", "T128"), ("S256", "T128")]


def test_inner_fold_deltas_from_snapshots(tmp_path):
    import inner_fold_deltas as ifd
    snapshots = oe.load_snapshots(make_search(tmp_path / "s"))
    snapshots = [dict(s, rep=r, j=s["j"] + 0.1 * (s["structure"] == "T128") + 0.01 * r) for s in snapshots for r in [1, 2, 3]]
    table = ifd.inner_deltas(snapshots)
    assert np.allclose(table.delta_inner, 0.1) and len(table) == 2 * 2 * 4


# ---------------------------------------------------------------- 凍結との照合
def test_train_data_guard():
    oe.check_train_data(np.repeat(CONCENTRATIONS, [8, 16, 8, 16]))
    with pytest.raises(ValueError):
        oe.check_train_data(np.repeat(CONCENTRATIONS, [8, 16, 16, 8]))


def test_verify_manifest_stops_on_mismatch(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x")
    manifest = tmp_path / "m.csv"
    pd.DataFrame([dict(file=str(path), sha256=hashlib.sha256(b"x").hexdigest())]).to_csv(manifest, index=False)
    oe.verify_manifest(str(manifest), [str(path)])
    path.write_text("y")
    with pytest.raises(ValueError):
        oe.verify_manifest(str(manifest), [str(path)])
    with pytest.raises(ValueError):
        oe.verify_manifest(str(manifest), [str(tmp_path / "other.txt")])
    oe.check_manifest_sha256(str(manifest), hashlib.sha256(open(manifest, "rb").read()).hexdigest())
    with pytest.raises(ValueError):
        oe.check_manifest_sha256(str(manifest), "0" * 64)
