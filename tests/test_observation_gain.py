"""観測ゲインの較正の部品の単体検証（docs/fig5_gain_plan.md 8 節）。解析解のある合成データで、定義どおりに動くことを確かめる。"""
import numpy as np
import pytest

from awa_vca import data
from awa_vca import observation_gain as og
from awa_vca import waveform_features as wf
from ca_structure_compare import references as train_references
from ca_weight_compare import pooled_individual_references
from fig5_gain_calibration import calibrate_item, metric_columns
from fig5_n2_transfer import reference_waves

N = data.N_FRAMES
T = np.arange(N) / data.FS
CONCENTRATIONS = (-9.0, -8.0, -6.0, -5.0)


def pulse(height: float, first: int = 200, last: int = 400) -> np.ndarray:
    out = np.zeros(N)
    out[first:last] = height
    return out


def bump(scale: float, center: float = 14.0, width: float = 3.0) -> np.ndarray:
    """山の形の波形（10〜30 s で正の値を持つ）。"""
    return scale * np.exp(-0.5 * ((T - center) / width) ** 2) + 0.05 * scale * np.sin(T)


def three_predictions(rng: np.random.Generator) -> np.ndarray:
    return np.array([bump(s, c) for s, c in ((1.0, 13.0), (2.0, 15.0), (3.5, 17.0))]) + 0.01 * rng.standard_normal((3, N))


def entry_of(individuals: np.ndarray, channel: str = "calcium") -> dict:
    """observed_summary の項目と同じ形（mean と features）。individuals (n, T)。"""
    return dict(mean=individuals.mean(0), features=wf.mean_wave_features(individuals, channel))


# ---------------------------------------------------------------- 解析解
def test_gain_is_two_when_observation_is_twice_the_prediction():
    p = three_predictions(np.random.default_rng(0))
    cal = og.calibrate(p, 2 * p)
    assert np.isclose(cal["gain"], 2.0, rtol=1e-12) and cal["reason"] == ""
    assert np.isclose(cal["j_calibrated"], 0.0, atol=1e-20) and cal["j_unadjusted"] > 0


def test_gain_matches_closed_form_with_equal_weights_over_concentrations():
    rng = np.random.default_rng(1)
    p, y = three_predictions(rng), three_predictions(rng) * 1.5 + 0.1
    cal = og.calibrate(p, y)
    w = slice(200, 600)
    numerators = [np.mean(p[k, w] * y[k, w]) for k in range(3)]
    denominators = [np.mean(p[k, w] ** 2) for k in range(3)]
    assert np.allclose(cal["numerator_c"], numerators) and np.allclose(cal["denominator_c"], denominators)
    assert np.isclose(cal["numerator"], np.mean(numerators)) and np.isclose(cal["denominator"], np.mean(denominators))
    assert np.isclose(cal["gain"], np.mean(numerators) / np.mean(denominators))


def test_window_is_10_to_30_s_only():
    rng = np.random.default_rng(2)
    p, y = three_predictions(rng), three_predictions(rng)
    changed = y.copy()
    changed[:, :200] += 100.0                                                 # 10 s より前だけ変える
    assert og.calibrate(p, y)["gain"] == og.calibrate(p, changed)["gain"]


def test_equal_weights_do_not_depend_on_the_number_of_individuals():
    rng = np.random.default_rng(3)
    p = three_predictions(rng)
    means = three_predictions(rng)
    few = [np.repeat(m[None], n, axis=0) + 0.0 for m, n in zip(means, (1, 1, 1))]
    many = [np.repeat(m[None], n, axis=0) + 0.0 for m, n in zip(means, (8, 16, 16))]
    gain = lambda groups: og.calibrate(p, np.array([g.mean(0) for g in groups]))["gain"]
    assert gain(few) == gain(many)
    num, den = og.concentration_terms(p, means)
    assert og.equal_weight_terms(num, den) == (float(num.mean()), float(den.mean()))      # 濃度の平均（個体数を含まない）


def test_numerator_nonpositive_gives_zero_gain_as_boundary_solution():
    p = three_predictions(np.random.default_rng(4))
    cal = og.calibrate(p, -p)
    assert cal["gain"] == 0.0 and cal["reason"] == "nonpositive_numerator"
    assert np.isclose(cal["j_calibrated"], np.mean(window_square(-p)))          # g = 0 の予測は 0 で、J は ȳ² の平均
    assert cal["j_calibrated"] <= cal["j_unadjusted"]
    assert og.gain_from_terms(0.0, 1.0) == (0.0, "nonpositive_numerator")


def window_square(y: np.ndarray) -> np.ndarray:
    return (y[:, 200:] ** 2).mean(-1)


def test_zero_denominator_is_not_calibrated_and_not_filled():
    zero = np.zeros((3, N))
    cal = og.calibrate(zero, three_predictions(np.random.default_rng(5)))
    assert np.isnan(cal["gain"]) and cal["reason"] == "zero_denominator"
    assert np.isnan(cal["j_calibrated"]) and np.isnan(cal["mse_calibrated"]).all() and cal["j_unadjusted"] > 0
    value, reason = og.gain_from_terms(1.0, 0.0)
    assert np.isnan(value) and reason == "zero_denominator"


def test_inputs_are_checked_at_the_boundary():
    with pytest.raises(ValueError):
        og.gain_from_terms(1.0, -1.0)
    with pytest.raises(ValueError):
        og.gain_from_terms(float("nan"), 1.0)
    with pytest.raises(ValueError):
        og.concentration_terms(np.zeros((3, N)), np.zeros((2, N)))


def test_objective_minimum_on_a_grid_matches_the_analytic_gain():
    rng = np.random.default_rng(6)
    p, y = three_predictions(rng), 1.7 * three_predictions(rng) + 0.2
    cal = og.calibrate(p, y)
    grid = np.linspace(0, 5, 50001)
    values = np.array([og.objective(g, p, y) for g in grid])
    assert abs(grid[values.argmin()] - cal["gain"]) <= grid[1] - grid[0]
    assert np.isclose(values.min(), cal["j_calibrated"], rtol=1e-8)
    assert cal["j_calibrated"] <= og.objective_order_bound(cal["j_unadjusted"])
    assert np.isclose(og.objective(cal["gain"], p, y), cal["j_calibrated"])          # J = g² D − 2 g N + mean ȳ²
    assert np.isclose(cal["j_calibrated"], cal["gain"] ** 2 * cal["denominator"] - 2 * cal["gain"] * cal["numerator"] + np.mean((y[:, 200:] ** 2).mean(-1)))


def test_calibrated_objective_never_exceeds_unadjusted_for_random_data():
    rng = np.random.default_rng(7)
    for _ in range(20):
        p, y = rng.standard_normal((3, N)), rng.standard_normal((3, N)) + rng.standard_normal()
        cal = og.calibrate(p, y)
        assert cal["j_calibrated"] <= og.objective_order_bound(cal["j_unadjusted"])


def test_skill_is_zero_for_the_zero_prediction_and_one_for_a_perfect_one():
    y = bump(3.0)
    assert og.skill(float(np.mean(y ** 2)), y) == 0.0 and og.skill(0.0, y) == 1.0


# ---------------------------------------------------------------- 倍率によらない量
def test_scale_free_features_do_not_change_for_positive_gain():
    rng = np.random.default_rng(8)
    for gain in (0.01, 0.37, 1.0, 2.9, 250.0):
        prediction = bump(rng.uniform(0.5, 4)) + 0.02 * rng.standard_normal(N)
        observed = bump(2.0, 15.0) + 0.1 * rng.standard_normal(N)
        before = og.scale_free_after_gain(prediction, observed, "calcium", 1.0, "")
        after = og.scale_free_after_gain(prediction, observed, "calcium", gain, "")
        og.require_same_scale_free(before, after)
        assert before["pearson_10_30_reason"] == "" and before["peak_time_reason"] == ""


def test_low_response_mark_and_undefined_reasons_do_not_change_for_positive_gain():
    prediction = -bump(1.0)                                                     # ピーク ≤ 0 → 低応答の印、ピーク時刻・半減時間は未定義
    before = og.scale_free_after_gain(prediction, bump(2.0), "calcium", 1.0, "")
    after = og.scale_free_after_gain(prediction, bump(2.0), "calcium", 7.0, "")
    assert before["low_response"] == 1.0 and np.isnan(before["peak_time"]) and before["peak_time_reason"] == "low_response"
    og.require_same_scale_free(before, after)


def test_require_same_scale_free_raises_when_a_value_differs():
    before = og.scale_free_features(bump(1.0), bump(2.0), "calcium")
    for name, other in (("pearson_10_30", 0.5), ("peak_time", 99.0), ("low_response", 1.0 - before["low_response"]), ("half_time_reason", "changed")):
        with pytest.raises(ValueError):
            og.require_same_scale_free(before, {**before, name: other})


def test_gain_zero_makes_scale_free_features_undefined_with_zero_gain():
    after = og.scale_free_after_gain(bump(1.0), bump(2.0), "calcium", 0.0, "nonpositive_numerator")
    for name in ("pearson_10_30", "peak_time", "half_time", "low_response"):
        assert np.isnan(after[name])
    assert after["pearson_10_30_reason"] == after["peak_time_reason"] == after["half_time_reason"] == "zero_gain"


def test_gain_nan_keeps_its_own_reason_and_negative_gain_is_an_input_error():
    after = og.scale_free_after_gain(bump(1.0), bump(2.0), "calcium", float("nan"), "zero_denominator")
    assert np.isnan(after["pearson_10_30"]) and after["peak_time_reason"] == "zero_denominator"
    with pytest.raises(ValueError):
        og.scale_free_after_gain(bump(1.0), bump(2.0), "calcium", -1.0, "")


def test_metric_columns_for_positive_gain_keep_scale_free_values_and_scale_the_errors():
    rng = np.random.default_rng(9)
    entry = entry_of(np.array([bump(2.0, 15.0) + 0.05 * rng.standard_normal(N) for _ in range(6)]))
    prediction = bump(1.0, 14.0)
    row = metric_columns(prediction, 2.0, "", entry, "calcium")
    for name in ("pearson_10_30", "peak_time", "half_time", "low_response"):
        a, b = row[f"{name}_unadjusted"], row[f"{name}_calibrated"]
        assert (np.isnan(a) and np.isnan(b)) or np.isclose(a, b, rtol=0, atol=1e-12)
    assert np.isclose(row["mse_all_calibrated"], np.mean((2 * prediction - entry["mean"]) ** 2))
    assert np.isclose(row["mse_all_unadjusted"], np.mean((prediction - entry["mean"]) ** 2))
    assert np.isclose(row["mse_all_ratio"], row["mse_all_calibrated"] / row["mse_all_unadjusted"])
    assert np.isclose(row["skill_all_calibrated"], 1 - row["mse_all_calibrated"] / row["mse0_all"])
    assert np.isclose(row["ratio_peak_calibrated"], 2 * row["ratio_peak_unadjusted"])


def test_metric_columns_for_zero_gain_use_the_zero_prediction_and_undefined_scale_free_values():
    entry = entry_of(np.array([bump(2.0, 15.0), bump(2.2, 15.0)]))
    row = metric_columns(bump(1.0, 14.0), 0.0, "nonpositive_numerator", entry, "calcium")
    assert np.isclose(row["mse_all_calibrated"], row["mse0_all"]) and np.isclose(row["skill_all_calibrated"], 0.0)
    assert np.isnan(row["pearson_10_30_calibrated"]) and row["pearson_10_30_reason_calibrated"] == "zero_gain"
    assert row["peak_time_reason_calibrated"] == row["half_time_reason_calibrated"] == "zero_gain" and np.isnan(row["low_response_calibrated"])
    assert not np.isnan(row["pearson_10_30_unadjusted"])


def test_metric_columns_for_uncalibrated_rows_keep_the_reason():
    entry = entry_of(np.array([bump(2.0, 15.0), bump(2.2, 15.0)]))
    row = metric_columns(bump(1.0, 14.0), float("nan"), "not_calibrated", entry, "calcium")
    assert np.isnan(row["mse_all_calibrated"]) and row["ratio_peak_reason_calibrated"] == "not_calibrated"
    assert row["pearson_10_30_reason_calibrated"] == "not_calibrated" and not np.isnan(row["mse_all_unadjusted"])


# ---------------------------------------------------------------- held の観測は g に入らない
def observed_dict(rng: np.random.Generator) -> dict:
    return {("Fig5AB", "calcium", c): dict(mean=bump(rng.uniform(1, 3), 14 + k)) for k, c in enumerate(CONCENTRATIONS)}


def test_gain_does_not_change_when_the_held_observation_changes():
    rng = np.random.default_rng(10)
    waves = {c: bump(rng.uniform(1, 3), 13 + k) for k, c in enumerate(CONCENTRATIONS)}
    observed = observed_dict(rng)
    for held in CONCENTRATIONS:
        item = dict(setting=dict(held_out=held), channel="calcium", waves=waves)
        before = calibrate_item(item, observed)
        changed = dict(observed)
        changed[("Fig5AB", "calcium", held)] = dict(mean=observed[("Fig5AB", "calcium", held)]["mean"] * 100 + 5.0)
        assert calibrate_item(item, changed)["gain"] == before["gain"]
    other = dict(observed)                                                       # 逆に、train3 の濃度の観測を変えると g は変わる
    other[("Fig5AB", "calcium", -8.0)] = dict(mean=observed[("Fig5AB", "calcium", -8.0)]["mean"] * 3)
    item = dict(setting=dict(held_out=-9.0), channel="calcium", waves=waves)
    assert calibrate_item(item, other)["gain"] != calibrate_item(item, observed)["gain"]


def test_gain_does_not_change_when_the_held_prediction_changes():
    rng = np.random.default_rng(11)
    waves = {c: bump(rng.uniform(1, 3), 13 + k) for k, c in enumerate(CONCENTRATIONS)}
    observed = observed_dict(rng)
    item = dict(setting=dict(held_out=-6.0), channel="calcium", waves=waves)
    changed = dict(item, waves={**waves, -6.0: waves[-6.0] * 9})
    assert calibrate_item(changed, observed)["gain"] == calibrate_item(item, observed)["gain"]


# ---------------------------------------------------------------- 参照
def fig1d_like(rng: np.random.Generator) -> tuple:
    log10_c = np.repeat(CONCENTRATIONS, (8, 16, 8, 16))
    x = np.array([bump(1 + 0.3 * (c + 9), 14 + 0.5 * (c + 9)) for c in log10_c]) + 0.2 * rng.standard_normal((len(log10_c), N))
    return x, log10_c


def test_reference_rules_match_the_previous_stage_for_the_held_concentration():
    x, log10_c = fig1d_like(np.random.default_rng(12))
    table = train_references(x, log10_c).set_index(["held_out", "reference"])
    pooled = pooled_individual_references(x, log10_c).set_index("held_out")
    for held in CONCENTRATIONS:
        train3 = [c for c in CONCENTRATIONS if c != held]
        previous = reference_waves({"calcium": x, "log10_c": log10_c}, "calcium", held)
        for name in og.REFERENCES:
            wave = og.reference_wave(name, x, log10_c, train3, held)
            assert np.array_equal(wave, previous[name])
        assert np.isclose(wf.mse(og.reference_wave("nearest", x, log10_c, train3, held), x[log10_c == held].mean(0)), table.loc[(held, "nearest")].ca_mse)
        assert np.isclose(wf.mse(og.reference_wave("pooled_train3_individual", x, log10_c, train3, held), x[log10_c == held].mean(0)),
                          pooled.loc[held].ca_mse)


def test_reference_prediction_for_c_prime_does_not_use_c_prime_itself():
    x, log10_c = fig1d_like(np.random.default_rng(13))
    train3 = [-9.0, -8.0, -5.0]                                                  # held = 10⁻⁶
    for name in og.REFERENCES:
        before = og.leave_one_out_references(name, x, log10_c, train3)
        for k, c in enumerate(train3):
            changed = x.copy()
            changed[log10_c == c] += 1000.0                                      # c' の個体の値を変える
            after = og.leave_one_out_references(name, changed, log10_c, train3)
            assert np.array_equal(after[k], before[k])                           # c' の参照の予測は変わらない
            others = [j for j in range(3) if j != k]
            if name != "nearest":                                                 # nearest は、どの c' の最近傍にもならない濃度がある
                assert any(not np.array_equal(after[j], before[j]) for j in others)   # 他の濃度の予測には使われる
        held_changed = x.copy()
        held_changed[log10_c == -6.0] += 1000.0                                  # held の濃度は、どの参照の予測にも入らない
        assert np.array_equal(og.leave_one_out_references(name, held_changed, log10_c, train3), before)


def test_reference_gain_does_not_change_when_the_self_concentration_values_of_its_own_prediction_change():
    x, log10_c = fig1d_like(np.random.default_rng(14))
    y = three_predictions(np.random.default_rng(15))
    train3 = [-9.0, -8.0, -5.0]
    nearest = og.leave_one_out_references("nearest", x, log10_c, train3)
    # nearest：c' = 10⁻⁹ は 10⁻⁸、10⁻⁸ は 10⁻⁹、10⁻⁵ は 10⁻⁸ の平均を使う。10⁻⁵ の個体の値を変えても c' = 10⁻⁵ の予測は変わらない
    changed = x.copy()
    changed[log10_c == -5.0] += 50.0
    after = og.leave_one_out_references("nearest", changed, log10_c, train3)
    assert np.array_equal(after[2], nearest[2]) and np.array_equal(after[1], nearest[1])
    assert og.calibrate(after, y)["numerator_c"][2] == og.calibrate(nearest, y)["numerator_c"][2]


def test_reference_wave_refuses_a_source_list_that_contains_the_target():
    x, log10_c = fig1d_like(np.random.default_rng(16))
    with pytest.raises(ValueError):
        og.reference_wave("nearest", x, log10_c, [-9.0, -8.0], -8.0)
    with pytest.raises(ValueError):
        og.reference_wave("unknown", x, log10_c, [-9.0, -8.0], -6.0)


def test_nearest_tie_goes_to_the_smaller_concentration():
    x, log10_c = fig1d_like(np.random.default_rng(17))
    wave = og.reference_wave("nearest", x, log10_c, [-8.0, -5.0, -9.0], -6.5)        # -8 と -5 は 1.5 ずつ
    assert np.array_equal(wave, x[log10_c == -8.0].mean(0))
