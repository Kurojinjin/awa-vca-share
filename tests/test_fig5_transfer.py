"""Fig5AB 転移の部品の単体検証（docs/fig5_transfer_plan.md 5・9・10 節）。解析解のある合成データで、定義どおりに動くことを確かめる。"""
import numpy as np
import pandas as pd
import pytest

from awa_vca import data
from awa_vca import waveform_features as wf
from ca_structure_compare import references as train_references
from ca_weight_compare import pooled_individual_references
from data.build_fig5_recordings import OUTPUTS, build_table
from fig5_n2_describe import CONCENTRATIONS, bootstrap_ratios, interval, log_range, log_ratio_range_table
from fig5_n2_transfer import compare, observed_summary, reference_waves
from run import check_source_hashes

N = data.N_FRAMES
T = np.arange(N) / data.FS


def flat(value: float = 0.0) -> np.ndarray:
    return np.full(N, value)


def with_values(trace: np.ndarray, first: int, last: int, value: float) -> np.ndarray:
    out = trace.copy()
    out[first:last] = value
    return out


# ---------------------------------------------------------------- 半減時間
def stepped(first_low: int, length: int = N) -> np.ndarray:
    """19〜20 s の平均 = 1（基準）。first_low から半分（0.5）に下がり、そのまま続く。"""
    return with_values(flat(1.0), first_low, length, 0.5)


def test_half_time_is_first_frame_that_stays_below_half_for_20_frames():
    value, reason = wf.half_decay_time(stepped(460))
    assert value == (460 - 400) / data.FS == 3.0 and reason == ""          # 半分ちょうどは「以下」に入る


def test_half_time_ignores_dips_shorter_than_20_frames():
    trace = with_values(stepped(460), 420, 439, 0.0)      # 19 フレームの谷
    assert wf.half_decay_time(trace) == (3.0, "")
    trace = with_values(stepped(460), 420, 440, 0.0)      # 20 フレームの谷は続けてとどまった
    assert wf.half_decay_time(trace) == (1.0, "")


def test_half_time_not_confirmed_when_stay_is_cut_by_the_end_of_recording():
    assert wf.half_decay_time(stepped(581))[1] == "not_confirmed_by_9s"            # 19 フレームしか残らない
    assert wf.half_decay_time(stepped(580)) == (9.0, "")                   # ちょうど 20 フレーム残る
    value, reason = wf.half_decay_time(flat(1.0))
    assert np.isnan(value) and reason == "not_confirmed_by_9s"


def test_half_time_start_after_frame_580_is_not_confirmed_by_9s():
    for first_low in (581, 590, 599):                                       # 続くかを確かめられない
        value, reason = wf.half_decay_time(stepped(first_low))
        assert np.isnan(value) and reason == "not_confirmed_by_9s"
    assert wf.half_decay_time(stepped(579)) == (8.95, "")


def test_half_time_undefined_when_reference_is_not_positive():
    for reference in (0.0, -1.0):
        value, reason = wf.half_decay_time(flat(reference))
        assert np.isnan(value) and reason == "nonpositive_reference"


# ---------------------------------------------------------------- 低応答と未定義
def pulse(height: float, first: int = 200, last: int = 400) -> np.ndarray:
    return with_values(flat(0.0), first, last, height)


def test_mean_sem_and_sampling_variation_match_closed_form():
    d = np.linspace(0.5, 2.0, N)                                           # n = 2：個体 m ± d_t、SD = √2 d_t、SEM = d_t
    individuals = np.array([1.0 + d, 1.0 - d])
    assert np.allclose(wf.sem_over_time(individuals), d)
    assert np.isclose(wf.mean_sem(individuals, (10, 20)), d[200:400].mean())
    assert np.isclose(wf.sampling_variation(individuals), np.mean(d ** 2))
    assert np.isclose(wf.sampling_variation(individuals, (10, 30)), np.mean(d[200:] ** 2))


def test_mean_waveform_low_response_threshold_is_three_sem():
    offsets = np.sqrt(3.0) * np.array([-1.0, 1.0, -1.0, 1.0])[:, None]      # n = 4：SD = 2a/√3、SEM = a/√3 = 1
    low = wf.mean_wave_features(pulse(2.9)[None] + offsets, "calcium")
    high = wf.mean_wave_features(pulse(3.1)[None] + offsets, "calcium")
    assert np.isclose(low["noise"], 1.0) and low["low_response"] and not high["low_response"]
    assert low["peak"] == 2.9                                               # 低応答でも peak 自体は記録する
    for name in ("peak_time", "sustain_ratio", "half_time"):
        assert np.isnan(low[name]) and low[f"{name}_undefined_reason"] == "low_response"
    assert high["peak_time"] == 10.0 and np.isclose(high["sustain_ratio"], 1.0) and high["peak_time_undefined_reason"] == ""


def test_individual_low_response_uses_own_baseline_sd():
    baseline = np.where(np.arange(N) % 2 == 0, 1.0, -1.0) * (np.arange(N) < 200)
    sd = np.sqrt(180 / 179)                                                 # 0.5〜9.5 s は 180 フレーム、±1 が同数
    assert np.isclose(wf.baseline_sd(baseline), sd)
    low = wf.individual_wave_features((baseline + pulse(2.99 * sd))[None], "calcium")[0]
    high = wf.individual_wave_features((baseline + pulse(3.01 * sd))[None], "calcium")[0]
    assert low["low_response"] and not high["low_response"]
    assert low["sustain_ratio_undefined_reason"] == "low_response"


def test_prediction_with_nonpositive_peak_is_low_response_even_without_noise():
    assert wf.wave_features(flat(0.0), "calcium", 0.0)["low_response"]
    assert not wf.wave_features(pulse(0.1), "calcium", 0.0)["low_response"]


def test_ratio_is_undefined_for_low_response_or_nonpositive_denominator():
    assert wf.ratio(3.0, 2.0, False) == (1.5, "")
    value, reason = wf.ratio(1.0, 2.0, True)
    assert np.isnan(value) and reason == "low_response"
    for denominator in (0.0, -2.0):
        value, reason = wf.ratio(1.0, denominator, False)
        assert np.isnan(value) and reason == "nonpositive_denominator"


def test_baseline_slope_is_per_second_least_squares_over_0_to_10_s():
    trace = 0.7 * T + 3.0                                                   # 傾き 0.7 /s（0〜10 s の外も同じ直線）
    assert np.isclose(wf.baseline_slope(trace), 0.7)
    assert np.isclose(wf.baseline_mean(trace), (0.7 * T + 3.0)[10:190].mean())
    assert np.isclose(wf.baseline_slope(np.stack([trace, -trace]))[1], -0.7)


# ---------------------------------------------------------------- 相関と MSE
def test_pearson_closed_form_window_and_zero_variance():
    a = np.sin(T)
    assert np.isclose(wf.pearson(a, 2 * a + 3)[0], 1.0)
    assert np.isclose(wf.pearson(a, -a)[0], -1.0)
    b = a.copy()
    b[:200] = 100.0                                                         # 10 s より前だけ違う
    assert np.isclose(wf.pearson(a, b)[0], 1.0)
    value, reason = wf.pearson(a, flat(0.0))
    assert np.isnan(value) and reason == "zero_variance"


def test_pearson_is_undefined_when_either_side_is_constant_in_the_window():
    a = np.sin(T)
    for constant in (flat(0.0), flat(0.1), flat(-3.7)):                     # 0.1 などは平均を引いても 0 にならない浮動小数
        for first, second in ((a, constant), (constant, a), (constant, constant)):
            value, reason = wf.pearson(first, second)
            assert np.isnan(value) and reason == "zero_variance"
    b = flat(5.0)
    b[:200] = np.arange(200)                                                # 10 s より前だけ動く：窓の中では定数
    assert wf.pearson(a, b)[1] == "zero_variance"


def test_mse_windows():
    difference = with_values(flat(0.0), 200, 280, 1.0)                       # 10〜14 s だけ差 1
    row = wf.mse_columns(difference, flat(0.0))
    assert np.isclose(row["mse_all"], 80 / 600) and np.isclose(row["mse_10_30"], 80 / 400)
    assert row["mse_early"] == 1.0 and row["mse_pre"] == 0.0 and row["mse_late"] == 0.0 and row["mse_post"] == 0.0


# ---------------------------------------------------------------- 予測の比較
def test_compare_gives_ratio_and_marks_low_response_observation():
    rng = np.random.default_rng(0)
    big = np.array([pulse(10.0) + 0.1 * rng.standard_normal(N) for _ in range(6)])
    tiny = np.array([0.1 * rng.standard_normal(N) for _ in range(6)])
    for individuals, defined in ((big, True), (tiny, False)):
        observed = dict(mean=individuals.mean(0), features=wf.mean_wave_features(individuals, "calcium"))
        prediction = 2 * observed["mean"]
        predicted = wf.wave_features(prediction, "calcium", 0.0)
        row = compare(prediction, predicted, observed)
        assert np.isclose(row["pearson_10_30"], 1.0)
        assert np.isclose(row["mse_all"], np.mean(observed["mean"] ** 2))
        assert (row["ratio_peak_undefined_reason"] == "") == defined
        if defined:
            assert np.isclose(row["ratio_peak"], 2.0) and row["peak_time_lag"] == 0.0
        else:
            assert np.isnan(row["ratio_peak"]) and row["peak_time_lag_undefined_reason"] == "low_response"


def test_observed_summary_keys_and_sem():
    rng = np.random.default_rng(1)
    panels = {"P": dict(voltage=rng.standard_normal((8, N)), calcium=rng.standard_normal((8, N)), log10_c=np.repeat(CONCENTRATIONS, 2))}
    observed = observed_summary(panels)
    x = panels["P"]["calcium"][panels["P"]["log10_c"] == -8.0]
    assert np.allclose(observed[("P", "calcium", -8.0)]["sem"], x.std(0, ddof=1) / np.sqrt(2))


# ---------------------------------------------------------------- 参照（Fig1D の train3 だけから作る）
@pytest.fixture(scope="module")
def fig1d():
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    voltage, calcium, log10_c = data.load_traces(recordings)
    return dict(voltage=voltage, calcium=calcium, log10_c=log10_c)


def test_reference_waves_match_previous_stage_references(fig1d):
    saved = train_references(fig1d["calcium"], fig1d["log10_c"]).set_index(["held_out", "reference"]).ca_mse
    saved_individual = pooled_individual_references(fig1d["calcium"], fig1d["log10_c"]).set_index("held_out").ca_mse
    for held in CONCENTRATIONS:
        observed = fig1d["calcium"][fig1d["log10_c"] == held].mean(0)
        waves = reference_waves(fig1d, "calcium", held)
        for name in ("nearest", "pooled_train3", "interp"):
            if name in waves:
                assert np.isclose(wf.mse(waves[name], observed), saved[(held, name)], rtol=1e-12, atol=0)
        assert np.isclose(wf.mse(waves["pooled_train3_individual"], observed), saved_individual[held], rtol=1e-12, atol=0)
        assert ("interp" in waves) == (held in (-8.0, -6.0))               # 端の fold には内挿を作らない
        assert not waves["zero"].any()


# ---------------------------------------------------------------- bootstrap の部品
def test_interval_is_withheld_when_more_than_5_percent_undefined():
    values = np.arange(100.0)
    values[:5] = np.nan
    assert interval(values)["ci_status"] == "区間あり" and interval(values)["undefined_fraction"] == 0.05
    values[5] = np.nan
    result = interval(values)
    assert result["ci_status"] == "不安定" and np.isnan(result["ci_lo"]) and np.isclose(result["undefined_fraction"], 0.06)


def test_log_range_is_max_minus_min_of_logs_and_nan_if_any_nonpositive():
    ratios = np.array([[1.0, 1.0, 1.0], [np.e, 2.0, np.nan], [1 / np.e, 0.5, 3.0]])
    result = log_range(ratios)
    assert np.isclose(result[0], 2.0) and np.isclose(result[1], np.log(2.0) - np.log(0.5)) and np.isnan(result[2])
    assert np.isnan(log_range(np.array([[1.0], [-1.0]]))[0])


def synthetic_panels(scale: float) -> dict:
    """V = Ca の人工パネル：個体ごとに大きさ s_i の矩形（10〜14 s）。濃度ごとに 4 個体。"""
    log10_c = np.repeat(CONCENTRATIONS, 4)
    shape = pulse(1.0, 200, 280)
    sizes = scale * (1.0 + np.arange(len(log10_c)) % 4 * 0.5 + 0.1 * np.arange(len(log10_c)))
    x = sizes[:, None] * shape[None]
    return dict(voltage=x, calcium=x.copy(), log10_c=log10_c)


def test_bootstrap_is_reproducible_and_draws_voltage_and_calcium_together():
    panels = {"Fig1D": synthetic_panels(10.0), "Fig5AB": synthetic_panels(3.0)}
    first, second = bootstrap_ratios(panels, 30, 7), bootstrap_ratios(panels, 30, 7)
    other = bootstrap_ratios(panels, 30, 8)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert any(not np.array_equal(first[k], other[k], equal_nan=True) for k in first)
    for c in CONCENTRATIONS:
        for q in ("peak", "auc"):                                           # 同じ列を引くので V と Ca は同じ値
            np.testing.assert_array_equal(first[(c, "voltage", q)], first[(c, "calcium", q)])
    peak = first[(-8.0, "calcium", "peak")]                                  # 両パネルの大きさの比 3 / 10 の周り
    assert not np.isnan(peak).any() and 0.1 < peak.min() and peak.max() < 0.6


def test_log_ratio_range_uses_defined_concentrations_only_and_makes_no_verdict():
    table = pd.DataFrame([dict(channel=ch, quantity="peak", log10_c=c, ratio=r, ratio_undefined_reason=reason)
                          for ch in ("voltage", "calcium") for c, r, reason in
                          ((-9.0, np.nan, "low_response"), (-8.0, np.nan if ch == "calcium" else 0.2, "low_response" if ch == "calcium" else ""),
                           (-6.0, 0.5, ""), (-5.0, 0.4, ""))])
    boot = {(c, ch, "peak"): np.full(100, 0.5) for c in CONCENTRATIONS for ch in ("voltage", "calcium")}
    result = log_ratio_range_table(table, boot).set_index(["channel", "quantity"])
    ca, v = result.loc[("calcium", "peak")], result.loc[("voltage", "peak")]
    assert ca.concentrations == "-6 -5" and np.isclose(ca.log_ratio_range, np.log(0.5 / 0.4))
    assert v.concentrations == "-8 -6 -5" and np.isclose(v.log_ratio_range, np.log(0.5 / 0.2))
    assert ca.ci_status == "区間あり" and ca.undefined_fraction == 0.0
    assert result.loc[("calcium", "sustained")].undefined_reason == "fewer_than_2_concentrations"   # 比の表に無い量は使える濃度が 0
    assert not any("verdict" in c or "judg" in c for c in result.columns)


# ---------------------------------------------------------------- 単位と対応表
def test_to_percent_and_load_traces_convert_with_minus_one_times_100(tmp_path):
    rng = np.random.default_rng(2)
    values = 1.0 + 0.05 * rng.standard_normal((N, 3))
    v_file, ca_file = str(tmp_path / "v.csv"), str(tmp_path / "ca.csv")
    pd.DataFrame(values).to_csv(v_file, header=False, index=False)
    pd.DataFrame(values + 0.01).to_csv(ca_file, header=False, index=False)
    table = pd.DataFrame([dict(recording_id=f"r{j}", log10_concentration=-6.0, role="transfer", v_file=v_file, v_column=j, ca_file=ca_file,
                               ca_column=j, n_frames=N, dt_s=0.05) for j in (2, 0)])
    voltage, calcium, log10_c = data.load_traces(table)
    expected = (pd.read_csv(v_file, header=None).to_numpy(float).T[[2, 0]] - 1.0) * 100.0
    assert np.array_equal(voltage, expected)
    assert np.allclose(calcium - voltage, 1.0)
    assert data.to_percent(np.array([1.0, 1.05]))[0] == 0.0 and np.isclose(data.to_percent(np.array([1.05]))[0], 5.0)
    assert (log10_c == -6.0).all()


def test_fig5_table_has_expected_counts_columns_and_hashes():
    table = build_table((-9, -8, -6, -5), "transfer")
    assert table.groupby("log10_concentration").size().to_dict() == {-9: 18, -8: 30, -6: 29, -5: 19} and len(table) == 96
    assert list(table.columns) == list(pd.read_csv("data/recordings.csv").columns)
    assert (table.panel == "Fig5AB").all() and (table.genotype == "N2").all() and (table.promoter == "gpa-4p").all()
    assert (table.animal_id == "unknown").all() and (table.v_column == table.ca_column).all()
    assert table.recording_id.is_unique and (table.role == "transfer").all()
    assert set(table.log10_concentration) == {-9, -8, -6, -5}              # 10⁻⁷ と濃度 0 は入らない
    assert len(check_source_hashes(table)) == 8                             # 4 濃度 × V・Ca、台帳の hash と一致


def test_saved_fig5_tables_match_the_builder_and_are_read_only_through_fig5_loader():
    built = build_table((-9, -8, -6, -5), "transfer")
    saved = data.load_fig5_recordings(OUTPUTS["transfer"], "transfer")
    pd.testing.assert_frame_equal(saved, built, check_dtype=False)
    no_stimulus = data.load_fig5_recordings(OUTPUTS["no_stimulus"], "no_stimulus")
    assert len(no_stimulus) == 19 and no_stimulus.log10_concentration.isna().all() and (no_stimulus.role == "no_stimulus").all()
    assert len(check_source_hashes(no_stimulus)) == 2
    with pytest.raises(ValueError):
        data.load_recordings(OUTPUTS["transfer"])                           # 学習・評価の経路には入らない
    with pytest.raises(ValueError):
        data.load_fig5_recordings(OUTPUTS["no_stimulus"], "transfer")
    with pytest.raises(ValueError):
        data.stimulus(float("nan"))                                         # 濃度 0 に刺激は定義されない
    recordings = data.load_recordings("data/recordings.csv")
    assert not recordings.recording_id.isin(saved.recording_id).any()       # recordings.csv には足していない
