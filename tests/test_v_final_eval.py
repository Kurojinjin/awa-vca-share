"""v_final_eval.py のテスト（docs/v_final_eval_plan.md 第 3 版 7 節）。合成データだけを使う（実データ・10⁻⁷ を読まない）。"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import v_final_eval as fe
import v_metrics as vm
from awa_vca.nested_selection import STRUCTURES, readout_states

TRAIN_COUNTS = [2, 3, 2, 3]
SEEDS = [20261114, 20261115]


def synthetic_train(seed: int = 0) -> tuple:
    """train 4 濃度（記録数 2・3・2・3）の合成の V (10, 600) と log10_c (10,)。"""
    rng = np.random.default_rng(seed)
    log10_c = np.repeat(fe.TRAIN_C, TRAIN_COUNTS)
    t = np.arange(600) / 20
    response = np.where((t >= 10) & (t < 20), 1 - np.exp(-(t - 10) / 0.5), 0.0)
    voltage = np.array([(c + 10) * 0.2 * response + rng.normal(size=600).cumsum() * 0.02 + rng.normal() for c in log10_c])
    return voltage, log10_c


def synthetic_test(scale: float = 1.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(600) / 20
    response = np.where((t >= 10) & (t < 20), 1.0, 0.0)
    return np.array([scale * response + rng.normal(size=600) * 0.05 + rng.normal() for _ in range(4)])


def candidate(structure: str = "S128", beta: float = 3.0, series: str = "current") -> dict:
    params = dict(alpha=0.1, input_scale=0.3) if STRUCTURES[structure][0] == "single" else \
        dict(alpha_s=0.05, alpha_v=0.2, input_scale=0.3, inter_scale=0.5) if structure in ("T128", "T128-both") else \
        dict(alpha=0.1, input_scale=0.3, inter_scale=0.5)
    return dict(series=series, structure=structure, rep=1, method="tpe", trial=200, j=0.6, beta=beta, params=params)


# ---------------------------------------------------------------- 読み出し・予測
def test_readout_matches_record_sum_ridge():
    """train 4 濃度の総和型リッジ：w = (Σ_c n_c X_cᵀX_c + βI)⁻¹ Σ_c X_cᵀ Σ_{i∈c} v′_i を正規方程式で独立に解いた予測と一致する。"""
    voltage, log10_c = synthetic_train()
    c = candidate()
    kind, n = STRUCTURES[c["structure"]]
    states = readout_states(kind, n, c["params"], SEEDS[0], fe.ALL_C)
    corrected = vm.baseline_correct(voltage)
    a = sum((log10_c == k).sum() * states[k].T @ states[k] for k in fe.TRAIN_C)
    b = sum(states[k].T @ corrected[log10_c == k].sum(0) for k in fe.TRAIN_C)
    for beta in (3.0, 4.0):
        w = np.linalg.solve(a + beta * np.eye(a.shape[0]), b)
        got = fe.readout_predictions(states, voltage, log10_c, [beta])[0]
        assert np.allclose(got, states[fe.TEST_C] @ w, rtol=1e-6, atol=1e-8)


def test_arms_are_beta_star_and_four_thirds():
    assert fe.arm_betas(3.0) == [3.0, 3.0 * 4.0 / 3.0]
    assert list(fe.ARMS) == ["main", "sensitivity"]


def test_states_of_train_concentrations_do_not_depend_on_including_minus7():
    """5 濃度で作った状態の train 濃度の部分は、探索と同じ 4 濃度で作った状態と同じ（濃度ごとに独立に走らせる）。"""
    for structure in ("S128", "T128-both"):
        c = candidate(structure)
        kind, n = STRUCTURES[structure]
        four = readout_states(kind, n, c["params"], SEEDS[0], fe.TRAIN_C)
        five = readout_states(kind, n, c["params"], SEEDS[0], fe.ALL_C)
        for k in fe.TRAIN_C:
            assert np.array_equal(four[k], five[k])


def test_candidate_predictions_shape_and_determinism():
    voltage, log10_c = synthetic_train()
    p1 = fe.candidate_predictions(candidate(), voltage, log10_c, SEEDS)
    p2 = fe.candidate_predictions(candidate(), voltage, log10_c, SEEDS)
    assert p1.shape == (2, 2, 600) and np.array_equal(p1, p2) and np.isfinite(p1).all()


# ---------------------------------------------------------------- 対照
def test_references_use_per_concentration_means_with_equal_weights():
    """隣接 2 濃度・train4 の平均は、濃度ごとの個体平均を等しい重みで平均（記録数の重みの平均とは違う）。"""
    voltage, log10_c = synthetic_train()
    refs = fe.reference_predictions(voltage, log10_c)
    corrected = vm.baseline_correct(voltage)
    m = {k: corrected[log10_c == k].mean(0) for k in fe.TRAIN_C}
    assert np.allclose(refs["adjacent_mean"], (m[-8.0] + m[-6.0]) / 2)
    assert np.allclose(refs["train4_mean"], np.mean([m[k] for k in fe.TRAIN_C], axis=0))
    pooled = corrected[(log10_c == -8.0) | (log10_c == -6.0)].mean(0)       # 記録数 3・2 なので等重みと違う
    assert not np.allclose(refs["adjacent_mean"], pooled)
    assert np.array_equal(refs["zero"], np.zeros(600))


# ---------------------------------------------------------------- 採点
def test_score_matches_frozen_nrmse_and_floor_is_frozen_value():
    test = synthetic_test()
    a_floor = 0.1
    target, d = fe.test_target(test, a_floor)
    pred = np.linspace(0, 1, 600)
    s = fe.score(pred, target, d)
    assert s["nrmse"] == pytest.approx(float(vm.nrmse(pred, target, 0.0, a_floor)), rel=1e-12)
    assert s["m0"] == pytest.approx(float(vm.squared_error(pred, target, 0.0)), rel=1e-12)
    small_target, d_small = fe.test_target(synthetic_test(scale=0.0) * 1e-3, a_floor)   # 応答が小さい：下限（凍結値）が効く
    assert d_small == a_floor


def test_test_target_is_baseline_corrected_mean():
    test = synthetic_test()
    target, _ = fe.test_target(test, 0.1)
    assert np.allclose(target, (test - test[:, :200].mean(1, keepdims=True)).mean(0))
    assert abs(target[:200].mean()) < 1e-12


def test_control_cases_labels():
    scores = pd.DataFrame(dict(arm=["main"] * 3, j=[0.5, 0.6, 0.7]))
    refs = pd.DataFrame(dict(reference=["a", "b", "c", "d"], nrmse=[0.9, 0.4, 0.65, 0.6]))
    cases = fe.control_cases(scores, refs).set_index("reference").case
    assert cases["a"] == "全候補で小さい" and cases["b"] == "全候補で大きい" and cases["c"] == "候補によって分かれる" and cases["d"] == "同値を含む"


def test_structure_diffs_and_sign_counts():
    rows = []
    for structure, values in [("S128", [0.6, 0.7]), ("S256", [0.5, 0.8]), ("T128-tied", [0.6, 0.7]), ("T128", [0.4, 0.5]), ("T128-both", [0.45, 0.4])]:
        for seed, v in zip(SEEDS, values):
            rows.append(dict(series="current", arm="main", structure=structure, seed=seed, nrmse=v))
    d = fe.structure_diffs(pd.DataFrame(rows)).set_index("comparison")
    assert d.loc["T128 − S128"].j_diff == pytest.approx(-0.2) and d.loc["T128 − S128"].n_seed_negative == 2
    assert d.loc["S256 − S128"].n_seed_negative == 1 and d.loc["S256 − S128"].n_seed_positive == 1
    assert d.loc["T128-tied − S128"].n_seed_equal == 2
    assert d.loc["T128-both − T128"].a_min == 0.4 and d.loc["T128-both − T128"].b_max == 0.5


# ---------------------------------------------------------------- 事前の確認
def test_pick_representative_tie_rule():
    rows = [dict(j=0.5, rep=2, method="sobol", trial=3), dict(j=0.5, rep=1, method="tpe", trial=200), dict(j=0.5, rep=1, method="sobol", trial=9),
            dict(j=0.6, rep=1, method="sobol", trial=1)]
    assert fe.pick_representative(rows) == rows[2]


def test_reproduction_check_passes_on_exact_and_stops_on_mismatch():
    voltage, log10_c = synthetic_train()
    plan = dict(a_floor=0.1, selection_seeds=SEEDS)
    c = candidate()
    c["j"] = fe.loco_j(c, voltage, log10_c, 0.1, SEEDS)
    assert fe.check_reproduction([c], voltage, log10_c, plan).rel_diff.iloc[0] <= fe.REPRO_RTOL
    with pytest.raises(ValueError, match="再現しない"):
        fe.check_reproduction([dict(c, j=c["j"] * (1 + 1e-9))], voltage, log10_c, plan)
    with pytest.raises(ValueError, match="正でない"):
        fe.check_reproduction([dict(c, j=0.0)], voltage, log10_c, plan)


def test_check_seeds_requires_final_evaluation_seeds():
    assert fe.check_seeds(dict(final_evaluation_seeds=list(range(20261114, 20261119)))) == list(range(20261114, 20261119))
    with pytest.raises(ValueError):
        fe.check_seeds(dict(final_evaluation_seeds=[20261109, 20261110, 20261111, 20261112, 20261113]))


def test_check_manifest_detects_changes(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([dict(file=str(f), sha256=fe.file_sha256(str(f)))]).to_csv(manifest, index=False)
    sha = fe.file_sha256(str(manifest))
    fe.check_manifest(str(manifest), sha)
    with pytest.raises(ValueError, match="manifest の sha256"):
        fe.check_manifest(str(manifest), "0" * 64)
    f.write_text("y")
    with pytest.raises(ValueError, match="変わった"):
        fe.check_manifest(str(manifest), sha)


# ---------------------------------------------------------------- 順序：予測を保存してから 10⁻⁷ を読む
def test_predictions_saved_and_hashed_before_test_is_loaded(tmp_path):
    voltage, log10_c = synthetic_train()
    out = str(tmp_path)
    json.dump(dict(), open(os.path.join(out, "config.json"), "w"))
    candidates = [candidate(s, series=series) for series in fe.SERIES_ORDER for s in fe.STRUCTURE_ORDER]
    rescore = pd.DataFrame([dict(series=c["series"], structure=c["structure"], rank_select=1, rep=c["rep"], method=c["method"], trial=c["trial"],
                                 j_rescore=0.6 + 0.01 * k) for k, c in enumerate(candidates)])
    seen = {}

    def fake_load_test():
        config = json.load(open(os.path.join(out, "config.json")))
        seen["hash_recorded"] = config.get("predictions_sha256") == fe.file_sha256(os.path.join(out, "predictions.npz"))
        seen["predictions"] = np.load(os.path.join(out, "predictions.npz"))["predictions"].copy()
        return synthetic_test()

    tables = fe.predict_then_score(out, candidates, voltage, log10_c, SEEDS, 0.1, rescore, fake_load_test)
    assert seen["hash_recorded"]
    assert seen["predictions"].shape == (10, 2, 2, 600)
    saved = np.load(os.path.join(out, "predictions.npz"))
    for name in fe.REFERENCES:
        assert f"reference_{name}" in saved.files
    assert len(tables["scores"]) == 20 and len(tables["structure_diffs"]) == 2 * 2 * 5 and len(tables["sign_agreement"]) == 10
    assert list(tables["references"].reference) == fe.REFERENCES
    assert "test_loaded" in json.load(open(os.path.join(out, "config.json")))


def test_predictions_do_not_depend_on_test_observations(tmp_path):
    """10⁻⁷ の観測を変えても、保存される予測は同じ（予測は train だけで決まる）。"""
    voltage, log10_c = synthetic_train()
    candidates = [candidate(s, series=series) for series in fe.SERIES_ORDER for s in fe.STRUCTURE_ORDER]
    rescore = pd.DataFrame([dict(series=c["series"], structure=c["structure"], rank_select=1, rep=c["rep"], method=c["method"], trial=c["trial"],
                                 j_rescore=0.6) for c in candidates])
    saved = []
    for k, scale in enumerate((1.0, 5.0)):
        out = tmp_path / f"run{k}"
        out.mkdir()
        json.dump(dict(), open(out / "config.json", "w"))
        fe.predict_then_score(str(out), candidates, voltage, log10_c, SEEDS[:1], 0.1, rescore, lambda: synthetic_test(scale=scale))
        saved.append(np.load(out / "predictions.npz")["predictions"])
    assert np.array_equal(saved[0], saved[1])


# ---------------------------------------------------------------- 回帰：CSV の β の読み込み（2026-11-13 の check の停止）
BETA_TEXTS = ["31.622776601683793", "316.22776601683796", "3.1622776601683795", "1.0", "100.0"]


def synthetic_search_folder(tmp_path, betas: list) -> str:
    """全 60 stream に 1 件ずつの記録と、representatives.csv を持つ合成の探索フォルダ。β は範囲・構造ごとに betas から順に使う。"""
    import v_search as vs
    folder = tmp_path / "search"
    reps = []
    k = 0
    for series in fe.SERIES_ORDER:
        for structure in fe.STRUCTURE_ORDER:
            beta = betas[k % len(betas)]
            k += 1
            for rep in vs.REPS:
                for method in vs.METHODS:
                    d = vs.stream_dir(str(folder), series, structure, rep, method)
                    os.makedirs(d)
                    j = 0.5 if (rep, method) == (2, "tpe") else 0.7
                    record = dict(series=series, structure=structure, rep=rep, method=method, trial=300, j=j, beta=beta, params={})
                    open(os.path.join(d, "evaluations.jsonl"), "w").write(json.dumps(record) + "\n")
            reps.append(dict(series=series, structure=structure, rep=2, method="tpe", trial=300, j=0.5, beta=beta))
    pd.DataFrame(reps).to_csv(folder / "representatives.csv", index=False)
    return str(folder)


def test_round_trip_reads_problem_beta_values_exactly(tmp_path):
    path = tmp_path / "b.csv"
    path.write_text("beta\n" + "\n".join(BETA_TEXTS) + "\n")
    got = pd.read_csv(path, float_precision="round_trip").beta.tolist()
    assert got == [float(t) for t in BETA_TEXTS]


def test_representative_check_passes_with_exact_equality_on_problem_betas(tmp_path):
    betas = [float(t) for t in BETA_TEXTS]
    folder = synthetic_search_folder(tmp_path, betas)
    text = open(os.path.join(folder, "representatives.csv")).read()
    assert "31.622776601683793" in text and "316.22776601683796" in text      # CSV に問題の文字列そのものが書かれている
    candidates = fe.representative_candidates(folder)
    assert len(candidates) == 10 and all(c["rep"] == 2 and c["method"] == "tpe" for c in candidates)
    assert [c["beta"] for c in candidates] == [betas[k % len(betas)] for k in range(10)]


def test_representative_check_still_stops_on_real_differences(tmp_path):
    folder = synthetic_search_folder(tmp_path, [float(t) for t in BETA_TEXTS])
    path = os.path.join(folder, "representatives.csv")
    original = pd.read_csv(path, float_precision="round_trip")
    for column, value in [("beta", 31.622776601683796), ("trial", 301), ("rep", 1), ("j", 0.5000000000000001)]:
        changed = original.copy()
        changed.loc[0, column] = value
        changed.to_csv(path, index=False)
        with pytest.raises(ValueError, match="再現しない"):
            fe.representative_candidates(folder)
    original.to_csv(path, index=False)
    fe.representative_candidates(folder)


# ---------------------------------------------------------------- 監査フック（合成の一時ファイルだけ）
def test_audit_hook_records_opens_and_check_stops_on_forbidden(tmp_path):
    source = tmp_path / "data" / "source"
    source.mkdir(parents=True)
    allowed, forbidden = source / "train.csv", source / "minus7.csv"
    allowed.write_text("1\n")
    forbidden.write_text("2\n")
    opened = fe.watch_source_opens()
    pd.read_csv(allowed, header=None)
    assert os.path.normpath(str(allowed)) in opened
    assert fe.check_not_opened(opened, {str(forbidden)}) == []
    open(forbidden).read()
    with pytest.raises(ValueError, match="開かれた"):
        fe.check_not_opened(opened, {str(forbidden)})
