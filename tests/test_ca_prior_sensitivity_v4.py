"""ca_prior_sensitivity_v4.py・awa_vca/ca_power_synthesis.py・awa_vca/direct_ca_inner.py（段階 0.5 第 4.0 版）のテスト。合成の入力だけ（実データは読まない）。

確かめること：雑音の模型（半正定値・共分散の再現・学習側と評価側の独立・組の数に依らない乱数）、振幅・遅れの推定と端の検出、直接 Ca の β の内側選択、
別の真の点の選び方、開く条件の閾値（15 %・80 %・11）、Clopper–Pearson の値、計画書の sha256 の不一致で止まること、組の数の下限で止まること、
Ca を読む関数に外側学習の記録だけが渡ること、状態の sha256 の照合、境界の一時フォルダ経由の書き出し、小さい設定での fold の処理・再開の決定性・集計と REPORT.md。
"""
import copy
import json
import os

import numpy as np
import pandas as pd
import pytest
import threadpoolctl

import ca_prior_sensitivity as run05
import ca_prior_sensitivity_v4 as script
from awa_vca import ca_data as cd
from awa_vca import ca_power_synthesis as ps
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import data
from awa_vca import direct_ca
from awa_vca import direct_ca_inner as dci
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_tasks as rct
from tests.test_ca_prior_sensitivity import synthetic_voltage, tables, world  # noqa: F401  （フィクスチャ）

CONCENTRATIONS = [-9, -8, -7, -6, -5]
COUNTS = [6, 12, 12, 6, 12]
EVAL_COUNTS = [2, 4, 4, 2, 4]
CONFIG_PATH = "configs/ca_prior_sensitivity_v4.json"


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    """小さい行列の計算で BLAS のスレッドが競合しないように、1 スレッドにする（実行のコードも 1 スレッドで動く）。"""
    with threadpoolctl.threadpool_limits(1):
        yield


# ---------------------------------------------------------------- 合成の入力
def ar_residuals(rng, n: int, t: int, phi: float = 0.8) -> np.ndarray:
    """AR(1) の残差 (n, t)：時刻ごとに標準偏差が違う（0.5 → 1.5）。記録の平均は引いてある。"""
    e = np.zeros((n, t))
    e[:, 0] = rng.standard_normal(n)
    for k in range(1, t):
        e[:, k] = phi * e[:, k - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(n)
    e *= np.linspace(0.5, 1.5, t)
    return e - e.mean(axis=0)


def small_config() -> dict:
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    config = copy.deepcopy(config)
    config["diagnosis"].update(n_true_points=2, n_realizations=2)
    config["starts"]["n_starts"] = 2
    config["fit"].update(max_nfev=8)
    config["fit"]["continuation"]["max_nfev"] = 8
    config["identification"].update(min_points=1, min_usable=2)
    config["timing"]["fits_per_candidate"] = 2
    config["equivalent"].update(n_points=16)
    config["power"].update(n_power_sets=1, n_false_positive_sets=1)
    # 本番の設定は付録 C1 で振幅・遅れの行を外した。行のコード（付録 B1）は、小さい合成データで有効にして確かめ続ける
    config["power"]["amplitude_delay"].update(enabled=True, false_positive=True)
    return config


def synthetic_fold(seed: int = 1, outer_fold: int = 1) -> dict:
    """fold の入力（小さい上流 P = 6）：Ca の記録 (48, 600)、内側 3 分割、状態 x (5, 600, 6)、β の格子 35 点。"""
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    log10_c = np.repeat(CONCENTRATIONS, COUNTS).astype(float)
    shape = np.where(t < 200, 0.0, 1 - np.exp(-(t - 200) / 50.0))
    noise = ar_residuals(rng, len(log10_c), 600)
    records = np.array([0.3 * (c + 10) * shape for c in log10_c]) + 0.05 * noise + 0.001 * rng.standard_normal((len(log10_c), 600))
    block = np.concatenate([np.arange(n) % 3 for n in COUNTS])
    inner = [dict(train=np.flatnonzero(block != k), val=np.flatnonzero(block == k)) for k in range(3)]
    baseline = {name: np.zeros(len(log10_c)) for name in cd.BASELINE_WINDOWS}
    x = rct.single_states(3, 6, 0.5, 0.9, 0.2, 0.1, CONCENTRATIONS)
    return dict(split_set=1, outer_fold=outer_fold, records=records, log10_c=log10_c, ids=[f"r{i}" for i in range(len(log10_c))], baseline=baseline,
                v_hat=synthetic_voltage(), v_arms={"A": synthetic_voltage(), "B": 1.2 * synthetic_voltage()}, n_eval=np.array(EVAL_COUNTS), inner=inner,
                x=x, betas=np.geomspace(1e-12, 1e5, 35).tolist())


def run_tiny_fold(config: dict, seed: int = 1, outer_fold: int = 1) -> dict:
    return script.collect(script.fold_steps(script.fold_context(synthetic_fold(seed, outer_fold), config)))


def drop_seconds(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns=[c for c in frame.columns if c == "seconds"])


def test_fixed_refit_uses_starts_of_the_free_dimension():
    """固定の測り直し（3.3 節）：識別されない係数を固定すると、開始点は自由な係数の次元で作る（2026-11-29 の full 203127 は次元の不一致で止まった）。"""
    config = small_config()
    ctx = script.fold_context(synthetic_fold(1, 1), config)
    names = ctx["regions"]["gated"].names
    unidentified = np.array([True] + [False] * (len(names) - 1))
    diag = script.diagnosis_unit(ctx, "gated", np.arange(len(names)), "free", [0], [0, 1])
    tables = script.fixing_unit(ctx, "gated", dict(unidentified=unidentified), diag)
    assert tables["fixing"][0]["refit"] and len(tables["diagnosis"]) == 2
    assert all(row["stage"] == "fixed" for row in tables["diagnosis"])
    assert all(row[f"u_{names[0]}"] == cps.FIXED_UNIT for row in tables["diagnosis"])


# ---------------------------------------------------------------- 雑音の模型
def test_noise_model_is_psd_and_reproduces_the_covariance():
    rng = np.random.default_rng(0)
    residuals = ar_residuals(rng, 3000, 40)
    model = ps.noise_model(residuals, 1e-10)
    assert model["min_eigenvalue_ratio"] > -1e-10
    covariance = ps.noise_covariance(model["s"], model["rho"])
    np.testing.assert_allclose(model["factor"] @ model["factor"].T, covariance, atol=1e-9)
    assert model["rho"][0] == pytest.approx(1.0)
    samples = ps.draw_noise(np.random.default_rng(1), model["factor"], 60000, 1.0)
    assert np.linalg.norm(np.cov(samples.T) - covariance) / np.linalg.norm(covariance) < 0.03          # 大きい標本で共分散を再現
    assert np.linalg.norm(covariance - np.cov(residuals.T)) / np.linalg.norm(covariance) < 0.1        # 模型が元の残差の共分散に近い
    scaled = ps.draw_noise(np.random.default_rng(1), model["factor"], 60000, 0.5)
    assert np.cov(scaled.T)[5, 5] == pytest.approx(0.25 * np.cov(samples.T)[5, 5], rel=1e-9)


def test_non_psd_covariance_stops_without_clipping():
    from scipy.linalg import toeplitz
    bad = toeplitz([1.0, 0.99, -0.99, 0.99, -0.99, 0.99])
    with pytest.raises(ValueError, match="半正定値でない"):
        ps.psd_factor(bad, 1e-10)
    assert np.linalg.eigvalsh(bad).min() < 0


def test_noise_model_stops_on_degenerate_residuals():
    with pytest.raises(ValueError, match="2 本未満"):
        ps.standard_deviation_path(np.ones((1, 10)))
    with pytest.raises(ValueError, match="0 の時刻"):
        ps.standard_deviation_path(np.zeros((4, 10)))


def test_train_and_evaluation_draws_are_independent_and_do_not_depend_on_the_number_of_sets():
    residuals = ar_residuals(np.random.default_rng(2), 40, 20)
    models = [ps.noise_model(residuals, 1e-10) for _ in CONCENTRATIONS]
    labels = np.repeat(CONCENTRATIONS, COUNTS).astype(float)

    def draw(index, second=False):
        rng = ps.set_rng(11, 1, 2, ps.PURPOSE["power_main"], index)
        return ps.draw_noise_set(rng, models, labels, EVAL_COUNTS, CONCENTRATIONS, 1.0, second)

    sets = [draw(i) for i in range(600)]
    train_mean = np.array([s["first"][labels == -7].mean(axis=0) for s in sets])
    evaluation = np.array([s["evaluation"][2] for s in sets])
    correlation = np.corrcoef(train_mean[:, 10], evaluation[:, 10])[0, 1]
    assert abs(correlation) < 0.12                                               # 600 組の標本相関の誤差（≈ 0.04）の 3 倍
    assert train_mean.shape == (600, 20) and sets[0]["first"].shape == (48, 20) and sets[0]["evaluation"].shape == (5, 20)
    np.testing.assert_array_equal(draw(5)["first"], sets[5]["first"])               # 組 5 は、組の総数に依らない
    with_second = draw(5, True)
    np.testing.assert_array_equal(with_second["first"], sets[5]["first"])           # second を足しても first・evaluation は変わらない
    np.testing.assert_array_equal(with_second["evaluation"], sets[5]["evaluation"])
    assert not np.allclose(with_second["second"], with_second["first"])
    other_fold = ps.draw_noise_set(ps.set_rng(11, 1, 3, ps.PURPOSE["power_main"], 5), models, labels, EVAL_COUNTS, CONCENTRATIONS, 1.0, False)
    assert not np.allclose(other_fold["first"], sets[5]["first"])


def test_synthetic_records_add_noise_to_the_concentration_truth():
    truth = np.arange(5)[:, None] * np.ones((5, 7))
    noise = np.zeros((48, 7))
    records = ps.synthetic_records(truth, noise, np.repeat(CONCENTRATIONS, COUNTS).astype(float), CONCENTRATIONS)
    assert records.shape == (48, 7) and (records[:6] == 0).all() and (records[-12:] == 4).all()


# ---------------------------------------------------------------- 振幅・遅れ（付録 B1）
def template_with_margin() -> np.ndarray:
    t = np.arange(600)
    return np.exp(-0.5 * ((t - 380) / 40.0) ** 2) + 0.4 * np.exp(-0.5 * ((t - 450) / 25.0) ** 2) + 0.1


WINDOW = slice(220, 580)


def test_shift_pads_zero_before_and_last_value_after():
    f = np.arange(1.0, 11.0)
    np.testing.assert_array_equal(ps.shift(f, 2), [0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(ps.shift(f, -2), [3, 4, 5, 6, 7, 8, 9, 10, 10, 10])
    np.testing.assert_array_equal(ps.shift(f, 0), f)
    np.testing.assert_array_equal(ps.shift(np.array([f, 2 * f]), 1)[1], [0, 2, 4, 6, 8, 10, 12, 14, 16, 18])        # 先頭の軸があってもよい
    assert not np.shares_memory(ps.shift(f, 0), f)


def test_estimation_window_never_uses_padded_values():
    ps.check_estimation_window(WINDOW, 20, 600)                                       # 220〜579 − δ（|δ| ≤ 20）は 200〜599 に入る
    with pytest.raises(ValueError, match="埋めた値"):
        ps.check_estimation_window(slice(200, 600), 20, 600)                          # 窓 W 全体では末尾で埋めた値を使う
    template = template_with_margin()
    rng = np.random.default_rng(0)
    records = np.array([a * ps.shift(template, d) for a, d in [(1.0, 3), (1.3, -4), (0.8, 0), (1.1, 6)]]) + 0.01 * rng.standard_normal((4, 600))
    labels = np.full(4, -9.0)
    base = ps.estimate_amplitude_delay(records, labels, [-9], WINDOW, 20)
    changed = records.copy()
    changed[:, :200] += 5.0                                                          # 窓の外（t < 200）を変えても、推定は変わらない
    again = ps.estimate_amplitude_delay(changed, labels, [-9], WINDOW, 20)
    np.testing.assert_array_equal(base["delta"], again["delta"])
    np.testing.assert_allclose(base["a"], again["a"], rtol=0, atol=1e-12)
    # 推定の目的関数が使うテンプレートの値は、すべて 200〜599 の実際の値
    for delta in (-20, 20):
        index = np.arange(WINDOW.start, WINDOW.stop) - delta
        assert index.min() >= 200 and index.max() <= 599


def test_known_shifts_and_amplitudes_are_recovered():
    template = template_with_margin()
    cases = [(1.0, 0), (1.5, 7), (0.6, -12), (2.0, 20), (1.2, -20), (0.9, 3)]
    for a, delta in cases:
        fit = ps.best_delay(a * ps.shift(template, delta), template, WINDOW, np.arange(-20, 21))
        assert fit["delta"] == delta and fit["a"] == pytest.approx(a, rel=1e-9) and fit["rss"] < 1e-12
    # 濃度の平均に当てる：振幅だけが違う記録は、平均に対する比が復元される
    scale = np.array([0.8, 1.0, 1.2])
    estimate = ps.estimate_amplitude_delay(scale[:, None] * template, np.full(3, -9.0), [-9], WINDOW, 20)
    np.testing.assert_array_equal(estimate["delta"], [0, 0, 0])
    np.testing.assert_allclose(estimate["a"], scale / scale.mean(), rtol=1e-9)
    np.testing.assert_allclose(estimate["residuals"], 0.0, atol=1e-12)
    # 遅れだけが違う記録は、遅れの順序が復元される
    records = np.array([ps.shift(template, d) for d in (-5, 0, 5)])
    order = ps.estimate_amplitude_delay(records, np.full(3, -9.0), [-9], WINDOW, 20)["delta"]
    assert order[0] < order[1] < order[2]


def test_edge_fraction_counts_the_search_range_limit():
    template = template_with_margin()
    assert ps.best_delay(ps.shift(template, 30), template, WINDOW, np.arange(-20, 21))["delta"] == 20          # 範囲外の遅れは端に当たる
    assert ps.best_delay(ps.shift(template, -30), template, WINDOW, np.arange(-20, 21))["delta"] == -20
    records = np.array([ps.shift(template, d) for d in (40, 0, 0, -40, 0, 0)])
    estimate = ps.estimate_amplitude_delay(records, np.full(6, -9.0), [-9], WINDOW, 20)
    assert estimate["fraction_at_edge"] == np.mean(np.abs(estimate["delta"]) == 20) and estimate["fraction_at_edge"] > 0
    with_edge = ps.estimate_amplitude_delay(np.array([ps.shift(template, 20), template]), np.full(2, -9.0), [-9], WINDOW, 20)
    assert with_edge["fraction_at_edge"] <= 1.0


def test_centering_and_rounding():
    centered = ps.center_amplitude_delay(np.log([1.0, 2.0, 4.0]), np.array([0.0, 3.0, 3.0]))
    assert centered["log_a"].mean() == pytest.approx(0.0, abs=1e-15)
    # δ の平均は 2、引くと [-2, 1, 1]（丸め不要）
    assert centered["delta"].tolist() == [-2, 1, 1] and (centered["rounding"] == 0).all()
    half = ps.center_amplitude_delay(np.zeros(2), np.array([0.0, 3.0]))              # 平均 1.5 → [-1.5, 1.5] → np.rint は偶数へ：[-2, 2]
    assert half["delta"].tolist() == [-2, 2] and half["rounding"].tolist() == [-0.5, 0.5]
    tie = ps.center_amplitude_delay(np.zeros(2), np.array([0.0, 1.0]))               # [-0.5, 0.5] → [0, 0]（0.5 は偶数へ）
    assert tie["delta"].tolist() == [0, 0] and tie["rounding"].tolist() == [0.5, -0.5] and tie["delta"].dtype.kind == "i"
    rounding = ps.center_amplitude_delay(np.zeros(5), np.array([0.0, 1.0, 2.0, 3.0, 5.0]))["rounding"]
    assert np.abs(rounding).max() <= 0.5


def test_non_positive_amplitude_stops_the_run():
    template = template_with_margin()
    records = np.array([template, template, -template])
    estimate = ps.estimate_amplitude_delay(records, np.full(3, -9.0), [-9], WINDOW, 20)          # 推定は止めない（表を先に書くため）
    assert (estimate["a"] <= 0).any()
    with pytest.raises(ValueError, match="fold 1-1: a ≤ 0"):
        ps.check_positive_amplitude(estimate["a"], "fold 1-1:")
    ps.check_positive_amplitude(np.array([0.1, 2.0]))


def test_amplitude_delay_precheck_runs_on_all_folds_and_stops_on_non_positive_a(world, monkeypatch, tmp_path):  # noqa: F811
    config = script.load_config(CONFIG_PATH)
    tasks = [(config, 1, 1, "unused"), (config, 1, 2, "unused")]
    pairs_table = rd.pair_table(os.path.join(world, "recordings.csv"))
    original = cd.read_outer_train_calcium
    rng = np.random.default_rng(0)

    def positive(pairs, split, flip=False):
        train = original(pairs, split)                                               # 外側学習の記録だけ（列の読み込みは本物の関数）
        amplitude = rng.uniform(0.7, 1.3, len(train["ids"]))
        train["records"] = amplitude[:, None] * template_with_margin() * (1 + 0.05 * (train["log10_c"][:, None] + 10))
        if flip:
            train["records"][np.flatnonzero(train["log10_c"] == -5)[0]] *= -1.0
        return train

    monkeypatch.setattr(cd, "read_outer_train_calcium", positive)
    table = script.precheck_amplitude_delay(config, tasks, str(tmp_path))
    by_concentration = pd.read_csv(tmp_path / "amplitude_precheck_by_concentration.csv")
    by_fold = pd.read_csv(tmp_path / "amplitude_precheck_by_fold.csv")
    assert set(table.outer_fold) == {1, 2} and len(table) == 96 and (table.a > 0).all() and {"delta", "at_edge", "delta_centered", "rounding"} <= set(table.columns)
    assert by_concentration.n_records.sum() == 96 and len(by_concentration) == 5 and len(by_fold) == 10 and {"a_min", "n_below_small", "n_nonpositive"} <= set(by_fold.columns)
    assert (by_concentration.n_nonpositive == 0).all()
    monkeypatch.setattr(cd, "read_outer_train_calcium", lambda pairs, split: positive(pairs, split, flip=True))
    stop = tmp_path / "stop"
    stop.mkdir()
    with pytest.raises(ValueError, match="a ≤ 0 の記録が 2 件（影響する fold 2/2）"):
        script.precheck_amplitude_delay(config, tasks, str(stop))
    assert (stop / "amplitude_precheck_by_concentration.csv").exists() and (stop / "amplitude_precheck_by_fold.csv").exists()          # 表は止める前に書く
    assert pd.read_csv(stop / "amplitude_precheck_by_concentration.csv").n_nonpositive.sum() == 2


def test_delay_synthesis_uses_resampled_pairs_and_the_padding_shift():
    t = np.arange(600)
    truth = np.array([(i + 1) * np.exp(-0.5 * ((t - 300) / 30.0) ** 2) for i in range(5)])
    labels = np.repeat(CONCENTRATIONS, COUNTS).astype(float)
    models = [ps.noise_model(ar_residuals(np.random.default_rng(i), 12, 600), 1e-10) for i in range(5)]
    pairs = dict(log_a=np.log(np.array([1.0, 2.0])).repeat(24), delta=np.array([0, 5]).repeat(24))
    draws = ps.draw_delay_set(np.random.default_rng(3), models, dict(log_a=pairs["log_a"] - np.log(2.0) / 2, delta=pairs["delta"]), labels, EVAL_COUNTS, CONCENTRATIONS, True)
    assert set(draws) == {"first", "evaluation", "second"} and draws["first"]["noise"].shape == (48, 600) and draws["evaluation"]["noise"].shape == (16, 600)
    assert draws["evaluation"]["labels"].tolist() == np.repeat(CONCENTRATIONS, EVAL_COUNTS).tolist() and draws["first"]["index"].max() < 48
    zero_noise = dict(noise=np.zeros((48, 600)), labels=labels, index=np.arange(48))
    centered = dict(log_a=np.zeros(48), delta=np.concatenate([np.zeros(24, int), np.full(24, 5)]))
    records = ps.delayed_set_records(truth, zero_noise, centered, CONCENTRATIONS)
    np.testing.assert_allclose(records[0], truth[0])                                   # δ = 0, a = 1
    np.testing.assert_allclose(records[47], ps.shift(truth[4], 5))                     # 濃度 −5 の枠、δ = 5（前を 0 で埋める）
    assert records[47][:5].max() == 0.0
    evaluation = ps.evaluation_mean(np.arange(16.0)[:, None] * np.ones((16, 3)), draws["evaluation"]["labels"], CONCENTRATIONS)
    assert evaluation.shape == (5, 3) and evaluation[0, 0] == 0.5
    again = ps.draw_delay_set(np.random.default_rng(3), models, dict(log_a=pairs["log_a"] - np.log(2.0) / 2, delta=pairs["delta"]), labels, EVAL_COUNTS, CONCENTRATIONS, False)
    np.testing.assert_array_equal(again["first"]["noise"], draws["first"]["noise"])    # second の有無で first・evaluation は変わらない
    np.testing.assert_array_equal(again["evaluation"]["index"], draws["evaluation"]["index"])


# ---------------------------------------------------------------- 直接 Ca の β の内側選択
def toy_direct_problem(noise_scale: float):
    rng = np.random.default_rng(5)
    t = np.arange(600)
    z_states = {c: np.column_stack([np.exp(-t / (30.0 * (k + 1))) * (c + 10) / 5 for k in range(4)] + [np.sin(t / (20.0 + 7 * j)) * (c + 10) / 5 for j in range(2)])
                for c in CONCENTRATIONS}
    w_true = np.array([1.0, -0.5, 0.8, 0.3, 0.2, -0.4])
    log10_c = np.repeat(CONCENTRATIONS, COUNTS).astype(float)
    records = np.array([z_states[int(c)] @ w_true for c in log10_c]) + noise_scale * rng.standard_normal((48, 600))
    block = np.concatenate([np.arange(n) % 3 for n in COUNTS])
    inner = [dict(train=np.flatnonzero(block != k), val=np.flatnonzero(block == k)) for k in range(3)]
    return z_states, records, log10_c, inner, w_true


def test_direct_beta_selection_on_a_toy_problem():
    z_states, records, log10_c, inner, w_true = toy_direct_problem(0.5)
    betas = np.geomspace(1e-12, 1e5, 35).tolist()
    objective = dict(w2_coefficient=0.5, w3_ratio=100.0)
    fit = dci.fit_direct(z_states, records, log10_c, inner, CONCENTRATIONS, betas, objective)
    assert fit["scores"].shape == (35,) and fit["inner_scores"].shape == (3, 35)
    assert fit["scores"][fit["index"]] == fit["scores"].min() and fit["beta"] == betas[fit["index"]]
    assert fit["beta"] < 1e3                                                          # 十分なデータでは、強すぎる罰則は選ばれない
    truth = dci.predict(z_states, w_true, CONCENTRATIONS)                              # 特徴が似ているので、係数ではなく予測を比べる
    assert np.sqrt(np.mean((fit["prediction"] - truth) ** 2)) < 0.15
    np.testing.assert_allclose(fit["prediction"], dci.predict(z_states, fit["w"], CONCENTRATIONS))
    # 読み出しは direct_ca の式（コレスキー）と同じ解（β が穏やかなとき）
    terms = direct_ca.gram_terms(z_states, records, log10_c)
    np.testing.assert_allclose(dci.readout_weights(z_states, records, log10_c, CONCENTRATIONS, [1e-3])[0], direct_ca.solve(terms, CONCENTRATIONS, 1e-3), rtol=1e-6)
    # K[x w] = Z w
    x = np.random.default_rng(0).standard_normal((600, 6))
    w = np.arange(6) / 6
    np.testing.assert_allclose(direct_ca.filter_states(x, 0.4) @ w, direct_ca.predict_calcium(x, w, 0.4), atol=1e-12)


def test_beta_ties_choose_the_larger_beta_and_inner_sets_must_be_disjoint():
    betas = [1e-3, 1.0, 10.0, 100.0]
    assert dci.choose_beta(betas, np.array([2.0, 1.0, 1.0, 3.0])) == 2
    assert dci.choose_beta(betas, np.array([1.0, 2.0, 3.0, 4.0])) == 0
    z_states, records, log10_c, inner, _ = toy_direct_problem(0.5)
    bad = [dict(train=np.arange(30), val=np.arange(20, 40))]
    with pytest.raises(ValueError, match="同じ記録"):
        dci.inner_scores(z_states, records, log10_c, bad, CONCENTRATIONS, betas, dict(w2_coefficient=0.5, w3_ratio=100.0))


def test_the_power_check_uses_the_shared_beta_selection(monkeypatch):
    calls = []
    original = dci.select_beta

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(dci, "select_beta", spy)
    ctx = script.fold_context(synthetic_fold(), small_config())
    fit = script.fit_model(ctx, "direct", ctx["records"])
    assert len(calls) == 1 and fit["met"] and fit["prediction"].shape == (5, 600) and fit["beta"] in ctx["betas"]


# ---------------------------------------------------------------- 別の真の点
def test_alternate_point_selection_rules():
    distance = np.array([0.0, 0.5, 0.1, 0.3, 0.2])
    linf = np.array([0.0, 0.9, 0.4, 0.6, 0.5])
    assert ps.alternate_index(distance, linf, 0.5) == 4                              # linf ≥ 0.5 の 1・3・4 のうち D 最小
    with pytest.raises(ValueError, match="点が無い"):
        ps.alternate_index(distance, linf, 0.95)
    betas = np.geomspace(1e-12, 1e5, 35).tolist()
    far = ps.alternate_beta_indices(betas, 1e-6, 8.5)
    assert np.log10(betas)[far].min() == pytest.approx(2.5) and len(far) == 6       # 10^2.5〜10^5（0.5 桁刻み）
    assert ps.alternate_beta_indices(betas, 1e-12, 8.5).tolist() == list(range(17, 35))      # β* = 格子の端でも候補が必ずある
    distances = np.linspace(0.0, 1.0, 35)
    assert ps.alternate_beta_index(distances, far, betas) == far[0]
    assert ps.alternate_beta_index(np.zeros(35), far, betas) == 34                   # 同値なら大きい β
    d = np.ones(5)
    report = ps.alternate_beta_report(betas, 12, 34, 0.2, 0.3, np.ones((5, 600)), d)
    assert report["at_grid_end"] and report["beta_alt_index"] == 34 and report["beta_alt"] == betas[34] and report["rms_over_d_0"] == pytest.approx(1.0)
    assert not ps.alternate_beta_report(betas, 12, 30, 0.2, 0.3, np.ones((5, 600)), d)["at_grid_end"]
    assert ps.alternate_beta_report(betas, 12, 0, 0.2, 0.3, np.ones((5, 600)), d)["at_grid_end"]


def test_distance_bins_and_distances():
    rng = np.random.default_rng(0)
    d = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    a, b = rng.standard_normal((5, 600)), rng.standard_normal((5, 600))
    assert ps.prediction_distances(np.array([a, b]), a, d)[0] == 0.0
    assert ps.prediction_distances(np.array([a]), b, d)[0] == pytest.approx(ps.prediction_distance(a, b, d))
    u = np.array([[0.0, 0.0], [0.3, 0.1], [0.6, 0.0], [1.0, 1.0]])
    distance = np.array([0.0, 0.2, 0.1, 0.4])
    rows = ps.distance_bin_rows(distance, ps.linf_distance(u, np.zeros(2)), u, [0.0, 0.25, 0.5, 0.75, 1.0])
    assert [r["n"] for r in rows] == [1, 1, 1, 1] and rows[2]["d_min"] == 0.1 and rows[3]["linf_at_min"] == 1.0
    empty = ps.distance_bin_rows(np.array([0.1]), np.array([0.1]), np.zeros((1, 2)), [0.0, 0.5, 1.0])
    assert empty[1]["n"] == 0 and empty[1]["d_min"] is None


# ---------------------------------------------------------------- 診断・識別
def test_identification_rules():
    u = np.array([[0.1, 0.5], [0.3, 0.5], [0.9, 0.5], [0.2, 0.5]])
    failed = np.array([False, False, True, False])
    ident = ps.point_identification(u, failed, 3)
    with pytest.raises(ValueError, match="2 未満"):
        ps.point_identification(u, failed, 1)                                         # sd（ddof = 1）が定義できない
    assert ident["determinable"] and ident["n_usable"] == 3 and ident["ranges"].tolist() == pytest.approx([0.2, 0.0])
    assert not ps.point_identification(u, np.array([True, True, False, False]), 3)["determinable"]
    points = [ps.point_identification(u, failed, 3), ps.point_identification(u, np.array([False] * 4), 3), ps.point_identification(u, np.array([True] * 4), 3)]
    flags = ps.unidentified_by_point(points, 0.5)
    assert flags.tolist() == [[False, False], [True, False], [False, False]]         # 範囲 0.8 ≥ 0.5 の点だけ。判定できない点は数えない
    assert ps.unidentified_by_point(points, 0.7)[1].tolist() == [True, False] and ps.unidentified_by_point(points, 0.9)[1].tolist() == [False, False]
    assert ps.unidentified_coefficients(np.array([[True, False]] * 16 + [[False, False]] * 16), 16).tolist() == [True, False]
    assert ps.unidentified_coefficients(np.array([[True, False]] * 15 + [[False, False]] * 17), 16).tolist() == [False, False]
    assert ps.at_bound_fraction(np.array([[0.0005, 0.5], [0.9995, 0.5], [0.5, 0.5]]), 1e-3).tolist() == pytest.approx([2 / 3, 0.0])
    assert ps.fixed_free_indices(np.array([True, True])).tolist() == [0, 1] and ps.fixed_free_indices(np.array([False, False])).tolist() == [0, 1]
    assert ps.fixed_free_indices(np.array([True, False, True])).tolist() == [1]


def test_failure_flags():
    assert ps.failure_flags(0.9, True, 1.0, 2.0, 1.0) == dict(fail_rho=False, fail_unmet=False, fail_loss=False)
    assert ps.failure_flags(1.01, False, 3.0, 2.0, 1.0) == dict(fail_rho=True, fail_unmet=True, fail_loss=True)


def test_bounds_rows_widen_theta_and_make_the_sensitivity_one_decade_wider():
    initial = {"gated": dict(theta_g=[-2.0, 6.0], s_g=[0.05, 5.0], g_g=[0.001, 1000.0], tau_c=[0.1, 30.0]), "exp": dict(log_a=[-40.0, 6.9], s_e=[0.05, 5.0], tau_c=[0.1, 30.0])}
    rows = {(r["candidate"], r["name"]): r for r in ps.bound_rows(initial, -0.8, 2.2)}
    theta = rows[("gated", "theta_g")]
    assert (theta["low"], theta["high"]) == (-2.0, 6.0) and not theta["widened_by_v_range"]
    assert (theta["sensitivity_low"], theta["sensitivity_high"]) == (-10.0, 14.0)         # 幅 8 を各端に足す
    wide = {(r["candidate"], r["name"]): r for r in ps.bound_rows(initial, -3.0, 7.0)}[("gated", "theta_g")]
    assert (wide["low"], wide["high"]) == (-3.0, 7.0) and wide["widened_by_v_range"] and (wide["sensitivity_low"], wide["sensitivity_high"]) == (-13.0, 17.0)
    s_g = rows[("gated", "s_g")]
    assert (s_g["low"], s_g["high"]) == (0.05, 5.0) and (s_g["sensitivity_low"], s_g["sensitivity_high"]) == pytest.approx((0.005, 50.0)) and not s_g["widened_by_v_range"]
    log_a = rows[("exp", "log_a")]
    assert (log_a["sensitivity_low"], log_a["sensitivity_high"]) == pytest.approx((-40.0 - 46.9, 6.9 + 46.9))
    assert ps.main_ranges(list(rows.values()))["gated"]["theta_g"] == [-2.0, 6.0]


# ---------------------------------------------------------------- 検出力・偽陽性・開く条件
def test_clopper_pearson_upper_values():
    assert ps.clopper_pearson_upper(0, 20) == pytest.approx(0.139, abs=5e-4)
    assert ps.clopper_pearson_upper(2, 20) == pytest.approx(0.283, abs=5e-4)
    assert ps.clopper_pearson_upper(1, 20) == pytest.approx(0.216, abs=1e-3)
    assert ps.clopper_pearson_upper(20, 20) == 1.0


def test_opening_condition_thresholds():
    assert not ps.false_positive_condition(dict(direct=0.0, linear=2 / 20, gated=0.1499), 0.15)
    assert ps.false_positive_condition(dict(direct=0.0, linear=3 / 20, gated=0.0), 0.15)          # 20 組なら 3 組
    assert ps.pair_has_power(0.8, 0.8, 0.8) and not ps.pair_has_power(0.8, 0.79, 0.8) and not ps.pair_has_power(1.0, 0.7, 0.8)
    assert not ps.no_diagnosis_condition(10, 11) and ps.no_diagnosis_condition(11, 11)
    assert ps.cost_condition(30.1, 30) and not ps.cost_condition(30.0, 30)
    assert ps.label_fraction([cps.FRONT_LOWER] * 8 + [cps.NO_DIRECTION] * 2, cps.FRONT_LOWER) == 0.8
    assert ps.directional_fraction([cps.FRONT_LOWER, cps.BACK_LOWER, cps.NO_DIRECTION, cps.NO_DIRECTION]) == 0.5
    none = dict(condition1=False, condition2=False, condition3=False, condition4=False)
    power = {pair: False for pair in ps.ALL_PAIRS}
    assert ps.opening_decision(none, power)["decision"] == ps.CLOSED
    assert ps.opening_decision(none, {**power, ("direct", "gated"): True})["decision"] == ps.OPEN
    assert ps.opening_decision(none, {**power, ("linear", "gated"): True})["decision"] == ps.MANUAL
    assert ps.opening_decision(dict(none, condition4=True), {pair: True for pair in ps.ALL_PAIRS})["decision"] == ps.CLOSED


def test_power_and_false_positive_tables_from_synthetic_rows():
    rows_power, rows_fp = [], []
    for s in range(2):
        for split_set, outer_fold in script.FOLDS:
            for truth in script.MODELS:
                for fitted in script.MODELS:
                    if fitted != truth:
                        lower = 1.0 if (truth, fitted) != ("linear", "gated") else 2.0         # 線形 → ゲートつきだけ、真の候補が高い（検出なし）
                        rows_power.append(dict(split_set=split_set, outer_fold=outer_fold, row="main", set=s, truth=truth, fitted=fitted,
                                               j_truth=lower, j_fitted=1.5, met_truth=True, met_fitted=True))
            for candidate in script.MODELS:
                rows_fp.append(dict(split_set=split_set, outer_fold=outer_fold, row="main", set=s, candidate=candidate, j_first=1.0, j_second=1.0 + 0.1 * (outer_fold - 2.5),
                                    met_first=True, met_second=True))
    directions, _, pairs = script.power_table(pd.DataFrame(rows_power), 0.8)
    assert directions.set_index(["truth", "fitted"]).power[("direct", "linear")] == 1.0 and directions.set_index(["truth", "fitted"]).power[("linear", "gated")] == 0.0
    has = pairs.set_index("pair").has_power
    assert has["direct-linear"] and has["direct-gated"] and not has["linear-gated"]
    fp, _ = script.false_positive_table(pd.DataFrame(rows_fp), 0.95)
    assert (fp.k == 0).all() and (fp.n_sets == 2).all() and fp.upper_95.iloc[0] == pytest.approx(ps.clopper_pearson_upper(0, 2))
    incomplete = pd.DataFrame(rows_fp[:-1])
    with pytest.raises(ValueError, match="20"):
        script.false_positive_table(incomplete, 0.95)


# ---------------------------------------------------------------- 計画書・設定・データ分離の境界
def test_plan_sha_mismatch_stops_the_run(tmp_path):
    config = script.load_config(CONFIG_PATH)
    record = script.plan_record(config)
    assert set(record) == {"v35", "v4", "appendix", "appendix_b", "appendix_c"} and all(len(r["sha256"]) == 64 for r in record.values())
    assert record["v4"]["sha256"] == "ebaca1ff70b7128bca9522ccf5c8230cbdbe13be49a52d9469d73285074401a6"
    assert record["appendix"]["sha256"] == "e09330dcb8e6c306ebdb81eb194ec864102421a0a8ac70206b7f149ee6551ebb"
    assert record["appendix_b"]["sha256"] == "88c15da2d0cb688d28e782b8043e563df20f41abed4dde415ef4fdc805b41b41"
    assert record["appendix_c"]["sha256"] == "9a0242f6469ec57df74d7d63556e0a205aece50046d38299953f26e7aebb4c97"
    altered = tmp_path / "plan.md"
    altered.write_text("変えた計画書")
    for name in ("v4", "appendix", "appendix_b", "appendix_c"):
        wrong = copy.deepcopy(config)
        wrong["plans"][name] = str(altered)
        with pytest.raises(ValueError, match="固定の値と違う"):
            script.plan_record(wrong)
        with pytest.raises(ValueError, match="固定の値と違う"):
            script.run_info(wrong, CONFIG_PATH)
    changed_v35 = copy.deepcopy(config)
    changed_v35["plans"]["v35"] = str(altered)
    assert script.plan_record(changed_v35)["v35"]["sha256"] == data.file_sha256(str(altered))        # 第 3.5 版は記録するだけ


def test_run_info_records_plans_seeds_counts_and_code():
    config = script.load_config(CONFIG_PATH)
    info = script.run_info(config, CONFIG_PATH)
    assert set(info["plans"]) == {"v35", "v4", "appendix", "appendix_b", "appendix_c"} and all(len(p["sha256"]) == 64 for p in info["plans"].values())
    assert info["seeds"]["v34"] == dict(true_points=20261128, noise=20261130, starts=20261129) and info["seeds"]["starts"] == 20261129
    assert set(info["seeds"]["new"]) == {"true_points", "diagnosis_noise", "equivalent", "power", "false_positive"}
    assert not set(info["seeds"]["new"].values()) & set(info["seeds"]["v34"].values())
    assert info["n_power_sets"] >= 10 and info["n_false_positive_sets"] >= 20 and info["amplitude_delay_row"] == dict(run=False, false_positive_run=False)          # 付録 C1
    assert set(script.CODE_FILES + [CONFIG_PATH]) <= set(info["sha256"]) and len(info["git"]["head"]) == 40
    assert info["max_nfev"] == 800


def test_set_counts_below_the_minimum_stop(tmp_path):
    config = script.load_config(CONFIG_PATH)
    for key, value in (("n_power_sets", 9), ("n_false_positive_sets", 19)):
        wrong = copy.deepcopy(config)
        wrong["power"][key] = value
        with pytest.raises(ValueError, match="下限未満"):
            script.check_config(wrong)
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="下限未満"):
            script.load_config(str(path))
        with pytest.raises(ValueError, match="下限未満"):
            script.run_full(wrong, CONFIG_PATH)
    assert config["power"]["n_power_sets"] == 20 and config["power"]["n_false_positive_sets"] == 40
    assert not config["power"]["amplitude_delay"]["enabled"] and not config["power"]["amplitude_delay"]["false_positive"]          # 付録 C1


def test_calcium_is_read_for_outer_train_indices_only(world, tables, monkeypatch):  # noqa: F811
    pairs, splits, split = tables
    config = script.load_config(CONFIG_PATH)
    calls = []
    original = cd.read_calcium_raw

    def spy(pairs_, ids, allowed, forbidden):
        calls.append(dict(ids=list(ids), allowed=list(allowed), forbidden=list(forbidden)))
        return original(pairs_, ids, allowed, forbidden)

    monkeypatch.setattr(cd, "read_calcium_raw", spy)
    monkeypatch.setattr(cd, "frozen_voltage", lambda *a, **k: dict(v_hat=synthetic_voltage(), path="p", sha256="s", refit_folder="r"))
    fold = run05.load_fold(config, pairs, splits, "unused", 1, 1)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    assert len(calls) == 1 and calls[0]["ids"] == calls[0]["allowed"] == train and calls[0]["forbidden"] == evaluation
    assert not set(calls[0]["ids"]) & set(evaluation) and fold["records"].shape == (48, 600)
    separation = script.data_separation(pairs, split, fold["ids"], fold["columns"])
    assert separation == dict(n_ids_read=48, n_outer_train=48, n_outer_eval_not_read=16, n_columns_read=48, eval_columns_read=0)
    # 外側評価の列を含めて読んだ記録は、記録の段階で止まる
    rows = pairs.set_index("recording_id")
    eval_row = rows.loc[evaluation[0]]
    with pytest.raises(ValueError, match="外側評価の記録の Ca の列を読んだ"):
        script.data_separation(pairs, split, fold["ids"], dict(fold["columns"], **{eval_row.ca_file: sorted(set(fold["columns"].get(eval_row.ca_file, [])) | {int(eval_row.ca_column)})}))
    with pytest.raises(ValueError, match="外側学習 48 と一致しない"):
        script.data_separation(pairs, split, fold["ids"][:-1], fold["columns"])
    with pytest.raises(ValueError, match="外側学習でない"):
        cd.read_calcium_raw(pairs, train + evaluation[:1], train, evaluation)       # 評価側の ID を渡すと、読む前に止まる
    inner = script.inner_positions(split, fold["ids"])
    assert all(set(i["train"]) | set(i["val"]) == set(range(48)) and len(i["val"]) == 16 and len(i["train"]) == 32 for i in inner)


def test_upstream_state_sha256_is_checked(tmp_path):
    folder = tmp_path / "refit"
    (folder / "frozen").mkdir(parents=True)
    (folder / "tasks" / "ac:A").mkdir(parents=True)
    phi = dict(h=0, alpha=0.2, input_scale=0.1)
    (folder / "frozen" / "models.json").write_text(json.dumps({"A": {"phi": phi}}))
    (folder / "freeze_manifest.json").write_text(json.dumps({"files": {"frozen/models.json": data.file_sha256(str(folder / "frozen" / "models.json"))}}))
    (folder / "config.json").write_text(json.dumps(dict(upstream=dict(matrix_seed=3, n=6, density=0.5, spectral_radius=0.9), log10_concentrations=CONCENTRATIONS,
                                                       candidates=dict(beta_main=np.geomspace(1e-12, 1e5, 35).tolist()))))
    right = rct.state_sha256(rct.single_states(3, 6, 0.5, 0.9, 0.2, 0.1, CONCENTRATIONS))
    (folder / "tasks" / "ac:A" / "result.json").write_text(json.dumps({"state_sha256": right}))
    states = script.upstream_states(str(folder), CONCENTRATIONS)
    assert states["x"].shape == (5, 600, 6) and states["state_sha256"] == right and len(states["betas"]) == 35
    (folder / "tasks" / "ac:A" / "result.json").write_text(json.dumps({"state_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="sha256 が記録と違う"):
        script.upstream_states(str(folder), CONCENTRATIONS)
    (folder / "tasks" / "ac:A" / "result.json").write_text(json.dumps({"state_sha256": right}))
    (folder / "frozen" / "models.json").write_text(json.dumps({"A": {"phi": dict(phi, alpha=0.21)}}))
    with pytest.raises(ValueError, match="凍結のファイルが manifest と違う"):
        script.upstream_states(str(folder), CONCENTRATIONS)


# ---------------------------------------------------------------- 境界の書き出し
def bounds_frame(config: dict) -> pd.DataFrame:
    rows = []
    for s, f in script.FOLDS:
        for r in ps.bound_rows({c: config["regions"][c] for c in cps.CANDIDATES}, -0.8, 2.2):
            rows.append(dict(split_set=s, outer_fold=f, **r))
    return pd.DataFrame(rows)


def test_bounds_are_written_through_a_temporary_folder(tmp_path):
    config = script.load_config(CONFIG_PATH)
    config["bounds"]["folder"] = str(tmp_path / "ca_bounds_v4")
    plans = script.plan_record(config)
    shas = script.write_bounds(config, bounds_frame(config), "results/test", plans)
    assert len(shas) == 20 and os.path.exists(config["bounds"]["folder"]) and not os.path.exists(config["bounds"]["folder"] + ".tmp")
    assert run05.bounds_intact(config["bounds"]["folder"]) == (True, [])
    first = json.load(open(os.path.join(config["bounds"]["folder"], "1-1.json")))
    assert first["candidates"]["gated"]["theta_g"]["main"] == [-2.0, 6.0] and first["candidates"]["gated"]["theta_g"]["sensitivity"] == [-10.0, 14.0]
    with pytest.raises(ValueError, match="実行の前に存在する"):
        script.write_bounds(config, bounds_frame(config), "results/test", plans)
    other = copy.deepcopy(config)
    other["bounds"]["folder"] = str(tmp_path / "second")
    os.makedirs(other["bounds"]["folder"] + ".tmp")
    with pytest.raises(ValueError, match="書きかけ"):
        script.write_bounds(other, bounds_frame(other), "results/test", plans)
    assert not os.path.exists(other["bounds"]["folder"])


# ---------------------------------------------------------------- 小さい設定での fold の処理
@pytest.fixture(scope="module")
def tiny():
    config = small_config()
    return config, run_tiny_fold(config)


def test_tiny_fold_produces_the_planned_tables(tiny):
    config, result = tiny
    t = {name: pd.DataFrame(rows) for name, rows in result["tables"].items()}
    diagnosis = t["diagnosis"]
    free = diagnosis[diagnosis.stage == "free"]
    assert len(free) == 3 * 2 * 2 and set(free.candidate) == set(cps.CANDIDATES)
    assert {"r", "r_noise", "rho", "fail_rho", "fail_unmet", "fail_loss", "failed", "r_le_threshold", "u_tau_c"} <= set(diagnosis.columns)
    np.testing.assert_allclose(free.rho, free.r / free.r_noise)
    assert (free.failed == (free.fail_rho | free.fail_unmet | free.fail_loss)).all()
    ident = t["identification"]
    assert {"unidentified_points_w0.3", "unidentified_w0.5", "unidentified_w0.7", "at_bound_fraction", "widened_by_v_range"} <= set(ident.columns)
    assert len(t["identification_points"]) >= 3 * 2 and set(t["bounds"].name) == {"a", "tau_c", "theta_g", "s_g", "g_g", "log_a", "s_e"}
    assert len(t["real_fits"]) == 3 and set(t["real_fits"].model) == set(script.MODELS)
    assert len(t["noise_model"]) == 5 and (t["noise_model"].min_eigenvalue_ratio > -1e-10).all()
    direct = t["direct_alternate"].iloc[0]
    assert abs(np.log10(direct.beta_alt) - np.log10(direct.beta_star)) >= 8.5 - 1e-9 and {"rms_over_d_0", "rms_over_d_4", "at_grid_end", "r_noise"} <= set(t["direct_alternate"].columns)
    assert set(t["alternate_points"].candidate) == {"linear", "gated"} and (t["alternate_points"].linf >= 0.5).all()
    assert set(t["equivalent_summary"].kind) <= {"sobol", "endpoint"} and (t["equivalent_summary"][t["equivalent_summary"].kind == "sobol"].n == 16).all()
    assert len(t["equivalent_bins"]) >= 3 * 2 * 4
    power = t["power"]
    assert set(power.row) == {"main", "noise_x0.5", "noise_x1.5", "alternate_truth", "amplitude_delay"} and len(power) == 5 * 6
    assert len(t["false_positive"]) == 2 * 3 and set(t["false_positive"].candidate) == set(script.MODELS) and set(t["false_positive"].row) == {"main", "amplitude_delay"}
    assert len(t["amplitude_delay"]) == 48 and (t["amplitude_delay"].a > 0).all()
    assert set(t["fixing"].candidate) == set(cps.CANDIDATES)
    # 直接 Ca を含まない真の候補でも、直接 Ca の β を内側で選んだ（beta_fitted）
    assert power[power.fitted == "direct"].beta_fitted.notna().all() and power[power.fitted != "direct"].beta_fitted.isna().all()


def test_fold_processing_is_deterministic(tiny):
    config, first = tiny
    second = run_tiny_fold(config)
    assert first["units"] == second["units"]
    for name in first["tables"]:
        pd.testing.assert_frame_equal(drop_seconds(pd.DataFrame(first["tables"][name])), drop_seconds(pd.DataFrame(second["tables"][name])))


def test_each_set_is_independent_of_the_number_of_sets():
    config = small_config()
    ctx = script.fold_context(synthetic_fold(), config)
    row = script.power_rows(config)[0]
    again = script.fold_context(synthetic_fold(), dict(config, power=dict(config["power"], n_power_sets=7)))
    ctx["real"] = ctx_real(ctx)
    again["real"] = ctx["real"]
    a, b = script.power_set(ctx, row, 3)["power"], script.power_set(again, row, 3)["power"]
    pd.testing.assert_frame_equal(drop_seconds(pd.DataFrame(a)), drop_seconds(pd.DataFrame(b)))
    c = script.power_set(ctx, row, 4)["power"]
    assert pd.DataFrame(a).j_truth.tolist() != pd.DataFrame(c).j_truth.tolist()


def ctx_real(ctx: dict) -> dict:
    script.real_fits(ctx)
    return ctx["real"]


def tiny_worker(task):
    """再開のテスト用：小さい fold を本物の処理で最後まで計算する。task = (config, split_set, outer_fold, score_folder)。"""
    config, split_set, outer_fold, _ = task
    result = run_tiny_fold(config, seed=10 + outer_fold, outer_fold=outer_fold)
    return dict(result, info=dict(split_set=split_set, outer_fold=outer_fold))


def test_resume_gives_identical_results_on_a_tiny_config(tmp_path):
    config = small_config()
    tasks = [(config, 1, f, "unused") for f in (1, 2, 3)]
    fresh, resumed = str(tmp_path / "fresh"), str(tmp_path / "resumed")
    os.makedirs(fresh)
    os.makedirs(resumed)
    guard = dict(after_folds=3, max_hours=100)
    run05.run_folds(tasks, fresh, tiny_worker, 2, guard)
    with open(run05.work_path(fresh, 1, 1), "rb") as handle:                          # 前の実行で fold 1-1 が終わっていた
        import pickle
        previous = pickle.load(handle)
    run05.write_atomic_pickle(run05.work_path(resumed, 1, 1), dict(previous, marker="previous"))
    run05.run_folds(tasks, resumed, tiny_worker, 2, guard)
    for f in (1, 2, 3):
        with open(run05.work_path(fresh, 1, f), "rb") as a, open(run05.work_path(resumed, 1, f), "rb") as b:
            x, y = pickle.load(a), pickle.load(b)
        assert x["units"] == y["units"] and (y.get("marker") == "previous") == (f == 1)         # 終わっていた fold は計算し直さない
        for name in x["tables"]:
            pd.testing.assert_frame_equal(drop_seconds(pd.DataFrame(x["tables"][name])), drop_seconds(pd.DataFrame(y["tables"][name])))


def test_timing_steps_cover_every_unit_and_the_projection_is_a_formula(tiny):
    config, _ = tiny
    box = {}
    units = []
    import time
    for name, function in script.timing_steps(box, config, synthetic_fold()):
        started = time.perf_counter()
        function()
        units.append(dict(unit=name, seconds=time.perf_counter() - started))
    table = pd.DataFrame(units)
    result = script.projection(table, config)
    assert {"power_set", "power_set_noise", "false_positive_set", "power_set_delay", "false_positive_set_delay", "diagnosis_fit:gated",
            "equivalent:exp", "setup"} <= set(table.unit)
    assert result["constants"]["t_power_delay"] > 0 and result["constants"]["t_false_positive_delay"] > 0
    examples = result["examples"]
    assert examples["n_power=20, n_fp=40, amp_delay=0"] > examples["n_power=10, n_fp=20, amp_delay=0"]
    assert examples["n_power=10, n_fp=20, amp_delay=1"] > examples["n_power=10, n_fp=20, amp_delay=0"]          # 振幅・遅れの行を含む
    assert result["wall_hours_now"] == pytest.approx(script.projection(table, config)["wall_hours_now"]) and result["wall_hours_now"] > 0
    assert "n_power" in script.FORMULA and "n_fp" in script.FORMULA and "t_power_delay" in script.FORMULA and "t_fp_delay" in script.FORMULA


# ---------------------------------------------------------------- 集計と REPORT.md
def relabeled(result: dict, split_set: int, outer_fold: int) -> dict:
    """同じ fold の結果を、別の fold の結果として使う（集計のテスト用。行の fold の列だけ書き換える）。"""
    tables = {name: [dict(row, **{k: v for k, v in (("split_set", split_set), ("outer_fold", outer_fold)) if k in row}) for row in rows]
              for name, rows in result["tables"].items()}
    info = dict(split_set=split_set, outer_fold=outer_fold, n_ca_records=48, separation=dict(eval_columns_read=0))
    return dict(result, tables=tables, info=info)


def test_finish_writes_bounds_report_and_conditions(tiny, tmp_path):
    config, result = tiny
    config = copy.deepcopy(config)
    config["bounds"]["folder"] = str(tmp_path / "configs" / "ca_bounds_v4")
    os.makedirs(tmp_path / "configs")
    out = tmp_path / "out"
    work = out / "work"
    os.makedirs(work)
    for s, f in script.FOLDS:
        run05.write_atomic_pickle(run05.work_path(str(work), s, f), relabeled(result, s, f))
    script.finish(config, CONFIG_PATH, str(out))
    report = (out / "REPORT.md").read_text()
    assert script.SENTENCE_OLD_RULE in report and "付録 A1" in report and "検出力の読み方" in report
    conditions = json.loads((out / "conditions.json").read_text())
    assert conditions["decision"]["decision"] in (ps.OPEN, ps.MANUAL, ps.CLOSED) and not conditions["condition1"]
    if conditions["decision"]["decision"] == ps.CLOSED:
        assert script.SENTENCE_CLOSED in report
    flagged = int(pd.read_csv(out / "direct_alternate.csv").at_grid_end.sum())
    assert (script.SENTENCE_DEGENERATE in report) == (flagged > 0)
    assert run05.bounds_intact(config["bounds"]["folder"]) == (True, [])
    for name in ("diagnosis_summary", "power_pairs", "false_positive_table", "identification", "equivalent_summary", "bounds", "inputs"):
        assert (out / f"{name}.csv").exists() or (out / f"{name}.json").exists()
    summary = pd.read_csv(out / "diagnosis_summary.csv")
    assert set(summary.stage) == {"free", "fixed"} or set(summary.stage) == {"free"}
    assert "確認済み" in report and "振幅・遅れの行（付録 B1" in report and "|δ| = 20" in report
    assert (out / "amplitude_delay.csv").exists() and "amplitude_delay" in set(pd.read_csv(out / "power_pairs.csv").row)
    assert "amplitude_delay" in set(pd.read_csv(out / "false_positive_table.csv").row)


def test_degenerate_beta_sentence_is_written_when_a_fold_is_flagged(tiny, tmp_path):
    config, result = tiny
    config = copy.deepcopy(config)
    config["bounds"]["folder"] = str(tmp_path / "configs" / "ca_bounds_v4")
    os.makedirs(tmp_path / "configs")
    flagged = copy.deepcopy(result)
    flagged["tables"]["direct_alternate"][0]["at_grid_end"] = True
    out = tmp_path / "out"
    os.makedirs(out / "work")
    for s, f in script.FOLDS:
        run05.write_atomic_pickle(run05.work_path(str(out / "work"), s, f), relabeled(flagged, s, f))
    script.finish(config, CONFIG_PATH, str(out))
    report = (out / "REPORT.md").read_text()
    assert script.SENTENCE_DEGENERATE in report
    pairs = pd.read_csv(out / "power_pairs.csv")
    assert (pairs[pairs.row == "alternate_truth"].beta_alt_at_grid_end_folds.astype(str) == "20").all()


def test_no_cholesky_direct_ca_solve_remains_in_the_new_code():
    """付録 B2：直接 Ca のリッジは direct_ca_inner（SVD）だけで解く。新しいコードに direct_ca.solve・direct_ca.gram_terms の呼び出しが無い。"""
    import ast
    for path in ("ca_prior_sensitivity_v4.py", "awa_vca/ca_power_synthesis.py", "awa_vca/direct_ca_inner.py"):
        with open(path) as f:
            tree = ast.parse(f.read())
        calls = [f"{n.func.value.id}.{n.func.attr}" for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)]
        assert "direct_ca.solve" not in calls and "direct_ca.gram_terms" not in calls and "direct_ca.select_beta" not in calls, path
    with open("ca_prior_sensitivity_v4.py") as f:
        assert "dci.fit_direct" in f.read()
