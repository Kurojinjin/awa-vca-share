"""Fig5AB の N2 の平均波形に、パネル共通の非負の観測ゲイン g* を 1 つ掛ける較正（docs/fig5_gain_plan.md 2〜8 節）。

使い方（リポジトリの根から）:
    python fig5_gain_calibration.py --name fig5_gain_calibration                       # 全設定（T100 の探索 1〜3 × seed 5 と B1）
    python fig5_gain_calibration.py --searches 1 --seeds 0 --b1 --name fig5_gain_smoke  # 短い照合
内部モデル（V の読み出し、Ca の係数・β、τK、offset、遅れ）は変えない。新しい推定・β の選び直しはしない。
既存の解の再構成：保存済みの係数と β から、train3 の 3 濃度と held の予測 V̂・Ca（gated・direct × 個体等重み・濃度等重み）を作り直す。
  V̂：train3 で V の読み出しのリッジを保存した β で解く（前段と同じ）。gated：保存した係数。direct：保存した β でリッジの正規方程式を解き直す
  （個体等重みは direct_ca.solve、濃度等重みは solve_weighted_ridge とその fold の q）。解くのに使うのは Fig1D の train3 の観測だけ。
較正（外側の fold = held c ごと、設定ごと、V と Ca は別々）：g* = max(0, N / D)（awa_vca/observation_gain.py）。held の Fig5 は使わない。
  held の予測 g* · p_c を、held の Fig5 の平均波形と比べる。g_V は Ca の段の入力に戻さない。
参照（nearest・pooled_train3・pooled_train3_individual）にも固有のゲインを同じ式で決める。較正に使う参照の予測は、自己の濃度を除いた 2 濃度から作る。
Fig1D の読み込みは train の 48 記録（10⁻⁷ と濃度 0 は使わない）、Fig5AB は transfer の 96 記録。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import json
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from awa_vca import data, direct_ca, output, plot
from awa_vca import observation_gain as og
from awa_vca import waveform_features as wf
from awa_vca.data import file_sha256
from awa_vca.evaluate import features
from ca_pathway_compare import COEF_NAMES, CONFIG, KEY, N_FRESH, PREDICT, SEARCH_SET, STRUCTURE, fold_kind, readout_fold, relative_difference, sign_tags
from ca_structure_compare import TAU_K, V_CHECK_TOLERANCE
from ca_weight_compare import (CONCENTRATION, INDIVIDUAL, concentration_weights, iter_states, objective as train_objective, saved_candidate_row,
                               solve_weighted_ridge, train_counts, unit_weights)
from fig5_n2_describe import CONCENTRATIONS, environment, fmt, load_inputs, markdown_table, time_line
from fig5_n2_transfer import (ARMS, PREDICTIONS_FOLDER, PREVIOUS_FOLDER, SETTING, WAVE_COLUMNS, check_units, observed_summary, read_exact,
                              reference_waves, require_passed, select_predictions, spread)
from structure_compare import FRESH_SEEDS

PLAN = "docs/fig5_gain_plan.md"
TRANSFER_FOLDER = "results/2026-11-11/000301_fig5_n2_transfer"
WAVE_TOLERANCE = 1e-9                  # 再構成した波形・MSE と保存値の差
MSE_NAMES = ["mse_all", "mse_10_30", "mse_pre", "mse_early", "mse_late", "mse_post"]
RATIO_QUANTITIES = ("peak", "sustained", "post")
LABELS = ("unadjusted", "calibrated")
SUMMARY_METRICS = [f"{name}_{label}" for name in (*MSE_NAMES, "skill_all", "pearson_10_30", *[f"ratio_{q}" for q in RATIO_QUANTITIES])
                   for label in LABELS] + ["mse_all_ratio"]
CHECK_DEFINITIONS = dict(
    held_calcium=dict(rule="再構成した held の Ca の予測波形（全 600 フレーム）が 162034 の held_predictions.csv と一致", tolerance=WAVE_TOLERANCE,
                      difference="最大の |再構成 − 保存値| / 保存値の最大の絶対値"),
    train_mse=dict(rule="再構成した train3 の予測から計算した Fig1D の train の MSE が fits.csv の train_mse と一致（濃度等重みは train_mse_weighted も）",
                   tolerance=WAVE_TOLERANCE, difference="|再構成 / 保存値 − 1|（最大のもの）",
                   saved_values="個体等重みは 030740、濃度等重みは 162034 の fits.csv"),
    v_mse=dict(rule="再構成した held の V̂ の v_mse が 030740 の fold_metrics.csv と一致", tolerance=V_CHECK_TOLERANCE,
               difference="|再構成 / 保存値 − 1|（ca_structure_compare.V_CHECK_TOLERANCE）"),
    v_wave=dict(rule="再構成した held の V̂ の波形が 030740 の held_predictions.csv（kind = V）と一致", tolerance=WAVE_TOLERANCE,
                difference="最大の |再構成 − 保存値| / 保存値の最大の絶対値"),
    fig5_mse=dict(rule="再構成した held の予測の Fig5 の MSE（全 600、10〜30 s、局面ごと）が前段 transfer_metrics.csv と一致", tolerance=WAVE_TOLERANCE,
                  difference="|再構成 / 前段 − 1|（6 つの MSE の最大）"),
    weights=dict(rule="濃度等重みの q を concentration_weights で作り直したものが 162034 の weights.csv（kind = outer）と一致", tolerance=0,
                 difference="fold ごとの最大の |q の差|"),
    units=dict(rule="data.load_traces の %ΔF/F0 が、CSV からの (x − 1)·100 と一致（前段と同じ）", tolerance=0, difference="最大の |差|"),
    references=dict(rule="自己の濃度を除かない参照（外側の train3 の 3 濃度）の Fig5 の MSE（全 600）が前段 references_fig5.csv と一致",
                    tolerance=WAVE_TOLERANCE, difference="|再構成 / 前段 − 1|"),
    objective_order=dict(rule="J(g*) ≤ J(1)·(1 + 1e−12) + 1e−15（モデルと参照の全行）。D = 0（g が NaN）の行は適用外（記録する）",
                         tolerance=dict(relative=og.J_RELATIVE_TOLERANCE, absolute=og.J_ABSOLUTE_TOLERANCE), difference="J(g*) − 上限（0 以下で通る）"))
CODE_FILES = ["fig5_gain_calibration.py", "awa_vca/observation_gain.py", "tests/test_observation_gain.py", PLAN, "awa_vca/waveform_features.py",
              "awa_vca/direct_ca.py", "awa_vca/model.py", "awa_vca/data.py", "awa_vca/evaluate.py", "awa_vca/plot.py", "awa_vca/output.py",
              "fig5_n2_transfer.py", "fig5_n2_describe.py", "ca_weight_compare.py", "ca_pathway_compare.py", "ca_structure_compare.py",
              "structure_compare.py", "run.py", "data/recordings.csv", "data/fig5_recordings.csv", CONFIG, os.path.join(STRUCTURE, "selected.csv"),
              *[os.path.join(f, n) for f, names in ((PREDICTIONS_FOLDER, ("fits.csv", "held_predictions.csv", "weights.csv")),
                                                     (PREVIOUS_FOLDER, ("fits.csv", "held_predictions.csv", "fold_metrics.csv")),
                                                     (TRANSFER_FOLDER, ("transfer_metrics.csv", "references_fig5.csv"))) for n in names]]


# ---------------------------------------------------------------- 入力
def train3_of(held: float) -> list:
    """外側の train3（外した濃度を除く 3 濃度、昇順）。"""
    return [c for c in CONCENTRATIONS if c != held]


def read_saved() -> dict:
    """保存済みの表（round_trip で読む）。Ca の held の予測は使う候補・腕の行だけ（行数が違えば止める）。"""
    previous = read_exact(os.path.join(PREVIOUS_FOLDER, "held_predictions.csv"))
    return dict(individual_fits=read_exact(os.path.join(PREVIOUS_FOLDER, "fits.csv")),
                concentration_fits=read_exact(os.path.join(PREDICTIONS_FOLDER, "fits.csv")),
                ca_waves=select_predictions(read_exact(os.path.join(PREDICTIONS_FOLDER, "held_predictions.csv"))).set_index(SETTING)[WAVE_COLUMNS],
                v_waves=previous[previous.kind == "V"].set_index(KEY)[WAVE_COLUMNS],
                v_mse=read_exact(os.path.join(PREVIOUS_FOLDER, "fold_metrics.csv")).query("candidate == 'gated'").set_index(KEY).v_mse,
                weights=read_exact(os.path.join(PREDICTIONS_FOLDER, "weights.csv")),
                transfer=read_exact(os.path.join(TRANSFER_FOLDER, "transfer_metrics.csv")).set_index([*SETTING, "channel"]),
                references=read_exact(os.path.join(TRANSFER_FOLDER, "references_fig5.csv")).set_index(["reference", "held_out", "channel"]))


def write_provenance(folder: str, hashes: pd.DataFrame) -> str:
    """code_sha256.csv、data_sha256.csv（run.check_source_hashes と同じ照合）、environment.json、計画書の写しを保存する。返り値：計画書の SHA-256。"""
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    hashes.to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    json.dump(environment(), open(os.path.join(folder, "environment.json"), "w"), indent=1, ensure_ascii=False)
    shutil.copy(PLAN, os.path.join(folder, os.path.basename(PLAN)))
    return file_sha256(PLAN)


# ---------------------------------------------------------------- 既存の解の再構成と照合
def max_relative_wave_difference(value: np.ndarray, saved: np.ndarray) -> float:
    """最大の |value − saved| / max|saved|。"""
    return float(np.abs(value - saved).max() / np.abs(saved).max())


def rebuild_gated(vhat: dict, saved_fit: pd.Series) -> dict:
    """保存した係数で gated を 4 濃度に当てる（model.predict_calcium）。vhat {c: (T,)} → {c: (T,)}。"""
    coef = {k: float(saved_fit[k]) for k in COEF_NAMES["gated"]}
    return {c: PREDICT["gated"](vhat[c], coef) for c in CONCENTRATIONS}


def rebuild_direct(states: dict, w: np.ndarray) -> dict:
    """direct_ca.predict_calcium(xV_c, w, τK) を 4 濃度に当てる。states {c: (T, 100)}、w (100,) → {c: (T,)}。"""
    return {c: direct_ca.predict_calcium(states[c], w, TAU_K) for c in CONCENTRATIONS}


def train_mse_row(key: dict, arm: str, candidate: str, waves: dict, obs: np.ndarray, c3: np.ndarray, q: dict, saved_fit: pd.Series) -> dict:
    """train3 の予測から Fig1D の train の MSE を計算し直し、fits.csv の train_mse（濃度等重みは train_mse_weighted も）との相対差を返す。"""
    train_pred = {c: waves[c] for c in sorted(set(c3))}
    unweighted = train_objective(train_pred, obs, c3, unit_weights(q))["loss"]
    row = dict(weighting=arm, candidate=candidate, **key, saved_train_mse=float(saved_fit.train_mse), recomputed_train_mse=unweighted,
               rel_diff_train_mse=relative_difference(unweighted, saved_fit.train_mse), saved_train_mse_weighted=float("nan"),
               recomputed_train_mse_weighted=float("nan"), rel_diff_train_mse_weighted=float("nan"))
    if arm == CONCENTRATION:
        weighted = train_objective(train_pred, obs, c3, q)["loss"]
        row.update(saved_train_mse_weighted=float(saved_fit.train_mse_weighted), recomputed_train_mse_weighted=weighted,
                   rel_diff_train_mse_weighted=relative_difference(weighted, saved_fit.train_mse_weighted))
    row["difference"] = float(np.nanmax([row["rel_diff_train_mse"], row["rel_diff_train_mse_weighted"]]))
    row.update(tolerance=WAVE_TOLERANCE, passed=bool(row["difference"] <= WAVE_TOLERANCE))
    return row


def rebuild_fold(base: dict, states: dict, z_states: dict, beta: float, held: float, fig1d: dict, saved: dict) -> tuple:
    """1 fold（held）の 4 濃度の予測を再構成し、照合の行を返す。返り値：解 dict(key, vhat, ca)、照合の行 {名前: [行]}。

    ca {(腕, 候補): {c: (T,)}}。V̂ は train3 で保存した β のリッジ（readout_fold）、direct は保存した β のリッジの正規方程式を解き直す。
    """
    log10_c = fig1d["log10_c"]
    readout = readout_fold(states, beta, held, fig1d["voltage"], log10_c)
    train3, obs, c3 = readout["train3"], fig1d["calcium"][readout["mask"]], log10_c[readout["mask"]]
    key = dict(**base, held_out=held)
    vhat = {**readout["voltage_hat"], held: readout["v_held"]}
    q = concentration_weights(train_counts(c3))
    terms = direct_ca.gram_terms({c: z_states[c] for c in train3}, obs, c3)
    fits = {INDIVIDUAL: saved["individual_fits"], CONCENTRATION: saved["concentration_fits"]}
    saved_gated = {arm: saved_candidate_row(table, key, "gated") for arm, table in fits.items()}
    saved_direct = {arm: saved_candidate_row(table, key, "direct") for arm, table in fits.items()}
    w = {INDIVIDUAL: direct_ca.solve(terms, train3, float(saved_direct[INDIVIDUAL].beta)),
         CONCENTRATION: solve_weighted_ridge(terms, train3, q, float(saved_direct[CONCENTRATION].beta))}
    ca = {}
    for arm in ARMS:
        ca[(arm, "gated")] = rebuild_gated(vhat, saved_gated[arm])
        ca[(arm, "direct")] = rebuild_direct(states, w[arm])
    saved_fit = {"gated": saved_gated, "direct": saved_direct}
    saved_v = float(saved["v_mse"].loc[tuple(key.values())])
    saved_v_wave = saved["v_waves"].loc[tuple(key.values())].to_numpy(float)
    rows = dict(held_calcium=[], train_mse=[],
                v_mse=[dict(**key, v_mse_rebuilt=readout["v_mse"], v_mse_saved=saved_v, difference=relative_difference(readout["v_mse"], saved_v))],
                v_wave=[dict(**key, difference=max_relative_wave_difference(readout["v_held"], saved_v_wave))])
    for (arm, candidate), waves in ca.items():
        saved_wave = saved["ca_waves"].loc[(arm, candidate, *key.values())].to_numpy(float)
        rows["held_calcium"].append(dict(weighting=arm, candidate=candidate, **key, difference=max_relative_wave_difference(waves[held], saved_wave)))
        rows["train_mse"].append(train_mse_row(key, arm, candidate, waves, obs, c3, q, saved_fit[candidate][arm]))
    return dict(key=key, vhat=vhat, ca=ca), rows


def rebuild_all(searches: list, seeds: list, with_b1: bool, fig1d: dict, saved: dict) -> tuple:
    """全設定 × 4 fold の解を再構成する。返り値：解のリスト、照合の行 {名前: [行]}。"""
    config = json.load(open(CONFIG))
    selected = read_exact(os.path.join(STRUCTURE, "selected.csv"))
    solutions, rows = [], dict(held_calcium=[], train_mse=[], v_mse=[], v_wave=[])
    for base, states, beta in iter_states(searches, seeds, with_b1, selected, config, list(CONCENTRATIONS)):
        z_states = {c: direct_ca.filter_states(x, TAU_K) for c, x in states.items()}
        for held in CONCENTRATIONS:
            solution, fold_rows = rebuild_fold(base, states, z_states, beta, held, fig1d, saved)
            solutions.append(solution)
            for name, part in fold_rows.items():
                rows[name] += part
    return solutions, rows


def solution_items(solution: dict) -> list:
    """1 つの解を、較正の単位（チャネル × 腕 × 候補）の項目にする。waves {c: (T,)}（4 濃度）、setting は SETTING の列。V̂ は腕・候補によらず 1 つ。"""
    key = solution["key"]
    items = [dict(setting=dict(weighting="none", candidate="none", **key), channel="voltage", waves=solution["vhat"])]
    items += [dict(setting=dict(weighting=arm, candidate=candidate, **key), channel="calcium", waves=waves) for (arm, candidate), waves in solution["ca"].items()]
    return items


def finish_check(table: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """difference と tolerance から passed を付ける。"""
    return table.assign(tolerance=tolerance, passed=table.difference <= tolerance)


def check_fig5_mse(items: list, observed: dict, transfer: pd.DataFrame) -> pd.DataFrame:
    """再構成した held の予測の Fig5 の MSE（6 つ）と、前段 transfer_metrics.csv の値の相対差（最大）。"""
    rows = []
    for item in items:
        s, held = item["setting"], item["setting"]["held_out"]
        rebuilt = wf.mse_columns(item["waves"][held], observed[("Fig5AB", item["channel"], held)]["mean"])
        previous = transfer.loc[(*s.values(), item["channel"])]
        rows.append(dict(**s, channel=item["channel"],
                         difference=max(relative_difference(rebuilt[n], float(previous[f"fig5_{n}"])) for n in MSE_NAMES)))
    return finish_check(pd.DataFrame(rows), WAVE_TOLERANCE)


def check_weights(log10_c: np.ndarray, weights: pd.DataFrame) -> pd.DataFrame:
    """濃度等重みの q を作り直して、weights.csv（kind = outer）と比べる。fold ごとの最大の差。"""
    rows = []
    for held in CONCENTRATIONS:
        q = concentration_weights(train_counts(log10_c[log10_c != held]))
        saved = weights[(weights.kind == "outer") & (weights.held_out == held)].set_index("concentration").q
        rows.append(dict(held_out=held, difference=max(abs(q[c] - float(saved.loc[c])) for c in q)))
    return finish_check(pd.DataFrame(rows), 0)


def check_references(panels: dict, observed: dict, saved: pd.DataFrame) -> pd.DataFrame:
    """自己の濃度を除かない参照（外側の train3 の 3 濃度）の Fig5 の MSE（全 600）を、前段 references_fig5.csv と比べる。"""
    rows = []
    for name in og.REFERENCES:
        for channel in ("voltage", "calcium"):
            for held in CONCENTRATIONS:
                wave = og.reference_wave(name, panels["Fig1D"][channel], panels["Fig1D"]["log10_c"], train3_of(held), held)
                mse = wf.mse(wave, observed[("Fig5AB", channel, held)]["mean"])
                rows.append(dict(reference=name, channel=channel, held_out=held,
                                 difference=relative_difference(mse, float(saved.loc[(name, held, channel)].fig5_mse_all))))
    return finish_check(pd.DataFrame(rows), WAVE_TOLERANCE)


def save_checks(folder: str, checks: dict, expected: dict) -> None:
    """check_<名前>.csv に保存してから、行数が期待と違うもの・通らないものがあれば止める。"""
    for name, table in checks.items():
        table.to_csv(os.path.join(folder, f"check_{name}.csv"), index=False)
    for name, table in checks.items():
        if len(table) != expected[name]:
            raise ValueError(f"照合 {name} の行数 {len(table)} ≠ 期待 {expected[name]}")
        require_passed(table, name)


def expected_rows(n_settings: int) -> dict:
    """照合の行数。Ca は 腕 2 × 候補 2 × 設定 × fold 4、V は 設定 × fold 4、参照は 3 × チャネル 2 × fold 4。"""
    n_ca, n_v = 16 * n_settings, 4 * n_settings
    return dict(held_calcium=n_ca, train_mse=n_ca, v_mse=n_v, v_wave=n_v, fig5_mse=n_ca + n_v, weights=len(CONCENTRATIONS), units=4,
                references=24, objective_order=n_ca + n_v + 24)


# ---------------------------------------------------------------- 較正
def calibrate_item(item: dict, observed: dict) -> dict:
    """項目の外側の train3 の 3 濃度で、g* を決める（held の Fig5 は使わない）。"""
    train3 = train3_of(item["setting"]["held_out"])
    predictions = np.array([item["waves"][c] for c in train3])
    y = np.array([observed[("Fig5AB", item["channel"], c)]["mean"] for c in train3])
    return og.calibrate(predictions, y)


def low_response_marks(observed: dict, channel: str, concentrations: list) -> list:
    """Fig5 の平均波形に低応答の印が付いた濃度（前段 waveform_features の規則）。"""
    return [c for c in concentrations if observed[("Fig5AB", channel, c)]["features"]["low_response"]]


def gain_row(item: dict, calibration: dict, observed: dict) -> dict:
    """gains.csv の 1 行：N、D、g*、理由、J(1)、J(g*)、低応答の印が付いた濃度が train3 に入るか。"""
    s, channel = item["setting"], item["channel"]
    marked = low_response_marks(observed, channel, train3_of(s["held_out"]))
    return dict(**s, channel=channel, fold_kind=fold_kind(s["held_out"], list(CONCENTRATIONS)), numerator=calibration["numerator"],
                denominator=calibration["denominator"], gain=calibration["gain"], reason=calibration["reason"], j_unadjusted=calibration["j_unadjusted"],
                j_calibrated=calibration["j_calibrated"], train3_has_low_response=bool(marked),
                train3_low_response_concentrations=";".join(f"{c:g}" for c in marked))


def concentration_rows(head: dict, calibration: dict, train3: list, low: list) -> list:
    """濃度 c' ごとの N_c'、D_c'、10〜30 s の MSE（g = 1 と g*）、Fig5 の低応答の印。head は行の先頭の列。"""
    return [dict(**head, train_concentration=c, numerator_c=float(calibration["numerator_c"][i]), denominator_c=float(calibration["denominator_c"][i]),
                 mse_10_30_unadjusted=float(calibration["mse_unadjusted"][i]), mse_10_30_calibrated=float(calibration["mse_calibrated"][i]),
                 fig5_low_response=c in low) for i, c in enumerate(train3)]


def objective_order_row(head: dict, calibration: dict) -> dict:
    """J(g*) ≤ J(1)·(1 + 1e−12) + 1e−15 の 1 行。g が NaN（D = 0）なら適用外（記録する）。"""
    bound = og.objective_order_bound(calibration["j_unadjusted"])
    applicable = not np.isnan(calibration["gain"])
    difference = calibration["j_calibrated"] - bound if applicable else float("nan")
    return dict(**head, j_unadjusted=calibration["j_unadjusted"], j_calibrated=calibration["j_calibrated"], bound=bound, applicable=applicable,
                difference=difference, passed=bool(difference <= 0) if applicable else True)


# ---------------------------------------------------------------- held の評価
def scale_dependent(scaled: np.ndarray, entry: dict, channel: str) -> dict:
    """倍率で変わる量：MSE（全 600、10〜30 s、局面）、1 − MSE/MSE_0、peak・sustained・post の予測 ÷ 実測の比（前段と同じ未定義の規則）。"""
    mean, f = entry["mean"], entry["features"]
    row = wf.mse_columns(scaled, mean)
    row["skill_all"] = og.skill(row["mse_all"], mean)
    values = features(scaled, channel)
    for q in RATIO_QUANTITIES:
        row[f"ratio_{q}"], row[f"ratio_{q}_reason"] = wf.ratio(values[q], f[q], f["low_response"])
    return row


def undefined_scale_dependent(reason: str) -> dict:
    """較正できない（g が NaN）ときの、倍率で変わる量。"""
    row = {name: float("nan") for name in (*MSE_NAMES, "skill_all")}
    for q in RATIO_QUANTITIES:
        row[f"ratio_{q}"], row[f"ratio_{q}_reason"] = float("nan"), reason
    return row


def metric_columns(prediction: np.ndarray, gain: float, reason: str, entry: dict, channel: str) -> dict:
    """held の予測 (T,) の指標。無調整（g = 1）と較正後（g）を同じ行に並べる（接尾辞 _unadjusted・_calibrated）。

    g > 0 では、倍率によらない量（相関・ピーク時刻・低応答の印・半減時間）が前後で一致することを確かめ、違えば止める。
    g = 0 ではそれらを未定義（zero_gain）にする。entry は observed_summary の項目（Fig5 の平均波形）。
    """
    mean, f = entry["mean"], entry["features"]
    scaled_after = undefined_scale_dependent(reason) if np.isnan(gain) else scale_dependent(gain * prediction, entry, channel)
    scaled = (scale_dependent(prediction, entry, channel), scaled_after)
    free = (og.scale_free_after_gain(prediction, mean, channel, 1.0, ""), og.scale_free_after_gain(prediction, mean, channel, gain, reason))
    if gain > 0:
        og.require_same_scale_free(*free)
    row = dict(gain=gain, gain_reason=reason, mse0_all=wf.mse(np.zeros_like(mean), mean), peak_observed=f["peak"],
               low_response_observed=float(f["low_response"]), peak_time_observed=f["peak_time"], peak_time_observed_reason=f["peak_time_undefined_reason"],
               half_time_observed=f["half_time"], half_time_observed_reason=f["half_time_undefined_reason"])
    for label, a, b in zip(LABELS, scaled, free):
        row.update({f"{name}_{label}": value for name, value in {**a, **b}.items()})
    row["mse_all_ratio"] = scaled[1]["mse_all"] / scaled[0]["mse_all"]
    return row


def held_row(item: dict, calibration: dict, observed: dict) -> dict:
    """held_metrics.csv の 1 行：held の濃度の Fig5 の平均波形に対する、無調整と較正後の予測の指標。"""
    s, held = item["setting"], item["setting"]["held_out"]
    return dict(**s, channel=item["channel"], fold_kind=fold_kind(held, list(CONCENTRATIONS)),
                **metric_columns(item["waves"][held], calibration["gain"], calibration["reason"], observed[("Fig5AB", item["channel"], held)], item["channel"]))


# ---------------------------------------------------------------- 参照とパネル尺度の対照
def reference_tables(panels: dict, observed: dict) -> tuple:
    """参照ごとのゲインと held の指標（references_calibrated）、濃度 c' ごとの N_c'・D_c'（references_by_concentration）、J の照合の行。

    nearest・pooled_train3・pooled_train3_individual：ゲインは外側の train3 の 3 濃度 c' で決め、c' の参照の予測は c' を除いた 2 濃度から作る。
    held の予測は外側の train3 の 3 濃度から作る（前段と同じ）。interp と zero は未較正（理由 not_calibrated）。
    """
    fig1d = panels["Fig1D"]
    rows, by_concentration, order = [], [], []
    for channel in ("voltage", "calcium"):
        for held in CONCENTRATIONS:
            train3, entry = train3_of(held), observed[("Fig5AB", channel, held)]
            head_kind = dict(channel=channel, held_out=held, fold_kind=fold_kind(held, list(CONCENTRATIONS)))
            y = np.array([observed[("Fig5AB", channel, c)]["mean"] for c in train3])
            for name in og.REFERENCES:
                calibration = og.calibrate(og.leave_one_out_references(name, fig1d[channel], fig1d["log10_c"], train3), y)
                wave = og.reference_wave(name, fig1d[channel], fig1d["log10_c"], train3, held)
                rows.append(dict(reference=name, **head_kind, numerator=calibration["numerator"], denominator=calibration["denominator"],
                                 j_unadjusted=calibration["j_unadjusted"], j_calibrated=calibration["j_calibrated"],
                                 **metric_columns(wave, calibration["gain"], calibration["reason"], entry, channel)))
                by_concentration += concentration_rows(dict(reference=name, channel=channel, held_out=held), calibration, train3,
                                                       low_response_marks(observed, channel, train3))
                order.append(objective_order_row(dict(source="reference", name=name, channel=channel, held_out=held), calibration))
            for name, wave in reference_waves(fig1d, channel, held).items():
                if name in og.REFERENCES:
                    continue
                rows.append(dict(reference=name, **head_kind, **metric_columns(wave, float("nan"), "not_calibrated", entry, channel)))
    return pd.DataFrame(rows), pd.DataFrame(by_concentration), order


def panel_scale_table(panels: dict, observed: dict) -> pd.DataFrame:
    """g_obs（観測どうしのパネル尺度）：外側の train3 の 3 濃度で Fig1D の平均波形を Fig5 の平均波形に合わせる。モデルには見えない値（参照ではない）。

    fold のキー（held_out、channel）で gains.csv と並べる。Fig1D の held の濃度の実測の平均に g_obs を掛けて、Fig5 の held に当てた MSE と比も出す。
    """
    rows = []
    for channel in ("voltage", "calcium"):
        for held in CONCENTRATIONS:
            train3 = train3_of(held)
            p, y = (np.array([observed[(panel, channel, c)]["mean"] for c in train3]) for panel in ("Fig1D", "Fig5AB"))
            calibration = og.calibrate(p, y)
            row = dict(channel=channel, held_out=held, fold_kind=fold_kind(held, list(CONCENTRATIONS)), numerator=calibration["numerator"],
                       denominator=calibration["denominator"], j_unadjusted=calibration["j_unadjusted"], j_calibrated=calibration["j_calibrated"],
                       **metric_columns(observed[("Fig1D", channel, held)]["mean"], calibration["gain"], calibration["reason"],
                                        observed[("Fig5AB", channel, held)], channel))
            row["g_obs"] = row.pop("gain")
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 集計
def scopes_of(g: pd.DataFrame) -> dict:
    """T100 全設定、探索ごと、B1（空の範囲は作らない）。設定の数は n_settings の列に書く。"""
    t100 = g[g.model == "T100"]
    scopes = {"T100 全設定": t100, **{f"T100 探索 {s}": t100[t100.search == s] for s in sorted(set(t100.search))}, "B1": g[g.model == "B1"]}
    return {name: h for name, h in scopes.items() if len(h)}


GROUP = ["weighting", "candidate", "channel", "held_out"]


def gain_summary(gains: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × チャネル × held ごとに、設定の分布の g*（最小・中央値・最大）、g = 0 の数、較正できない数。"""
    rows = []
    for key, g in gains.groupby(GROUP, sort=False):
        for scope, h in scopes_of(g).items():
            rows.append(dict(zip(GROUP, key), scope=scope, n_settings=len(h), **spread(h.gain, "gain"),
                             n_zero_gain=int((h.reason == "nonpositive_numerator").sum()), n_not_calibrated=int(h.gain.isna().sum()),
                             n_train3_has_low_response=int(h.train3_has_low_response.sum())))
    return pd.DataFrame(rows)


def gain_across_folds(gains: pd.DataFrame) -> pd.DataFrame:
    """設定ごとに、外側の 4 fold の g*（fold ごとの値、中央値・最小・最大、g = 0 の fold の数）。"""
    index = ["weighting", "candidate", "channel", "model", "search", "fresh_seed"]
    wide = gains.pivot(index=index, columns="held_out", values="gain")
    table = wide.rename(columns=lambda c: f"gain_held{c:g}").assign(gain_fold_median=wide.median(axis=1), gain_fold_min=wide.min(axis=1),
                                                                      gain_fold_max=wide.max(axis=1), n_folds_defined=wide.notna().sum(axis=1))
    zero = gains.assign(zero=gains.reason == "nonpositive_numerator").groupby(index).zero.sum().rename("n_folds_zero_gain")
    return table.join(zero).reset_index()


def held_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × チャネル × held ごとに、無調整と較正後の指標の設定の分布。較正後の MSE（全 600）が無調整より増えた行の数も数える。"""
    rows = []
    for key, g in metrics.groupby(GROUP, sort=False):
        for scope, h in scopes_of(g).items():
            row = dict(zip(GROUP, key), scope=scope, n_settings=len(h), n_increased=int((h.mse_all_calibrated > h.mse_all_unadjusted).sum()),
                       n_decreased=int((h.mse_all_calibrated < h.mse_all_unadjusted).sum()), n_calibrated_defined=int(h.mse_all_calibrated.notna().sum()))
            for name in SUMMARY_METRICS:
                row.update(spread(h[name], name))
            rows.append(row)
    return pd.DataFrame(rows)


def pathway_differences(metrics: pd.DataFrame) -> pd.DataFrame:
    """経路差 direct − gated（設定ごと）：MSE（全 600、10〜30 s）の差を、無調整と較正後で並べる。"""
    ca = metrics[metrics.channel == "calcium"]
    keys = ["weighting", "model", "search", "fresh_seed", "held_out"]
    columns = [f"{name}_{label}" for name in ("mse_all", "mse_10_30") for label in LABELS]
    gated, direct = (ca[ca.candidate == name].set_index(keys)[columns] for name in ("gated", "direct"))
    delta = (direct - gated).rename(columns=lambda c: "delta_" + c).reset_index()
    return delta.assign(fold_kind=[fold_kind(h, list(CONCENTRATIONS)) for h in delta.held_out])


def pathway_summary(differences: pd.DataFrame) -> pd.DataFrame:
    """経路差の大きさ：腕 × held × 範囲ごとの分布（最小・中央値・最大）。"""
    columns = [c for c in differences.columns if c.startswith("delta_")]
    rows = []
    for (arm, held), g in differences.groupby(["weighting", "held_out"], sort=False):
        for scope, h in scopes_of(g).items():
            row = dict(weighting=arm, held_out=held, scope=scope, n_settings=len(h))
            for name in columns:
                row.update(spread(h[name], name))
            rows.append(row)
    return pd.DataFrame(rows)


def pathway_signs(differences: pd.DataFrame) -> pd.DataFrame:
    """符号タグ（前段 ca_pathway_compare.sign_tags と同じ定義）。腕 × {無調整、較正後} の direct − gated の MSE（全 600）。符号の記述だけに使う。"""
    frames = []
    for arm in ARMS:
        d = differences[differences.weighting == arm]
        for label in LABELS:
            frames.append(d.assign(pair=f"direct − gated（{arm}、{label}）", role="主", delta=d[f"delta_mse_all_{label}"]))
    return sign_tags(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------- 図
def plot_calibrated(path: str, records: list, observed: dict, channel: str, title: str) -> None:
    """濃度ごとに、Fig5 の平均 ± SEM（黒、灰の帯）、無調整の予測（青）、較正後の予測（赤）。T100 は細線、B1 は破線。records [(項目, 較正)]。"""
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(1, len(CONCENTRATIONS), figsize=(3.6 * len(CONCENTRATIONS), 3.4), sharex=True)
    for ax, c in zip(axes, CONCENTRATIONS):
        entry = observed[("Fig5AB", channel, c)]
        ax.fill_between(t, entry["mean"] - entry["sem"], entry["mean"] + entry["sem"], color="0.7", alpha=0.6, lw=0)
        ax.plot(t, entry["mean"], color="k", lw=1.5, label=f"Fig5AB 平均 ± SEM（n = {entry['n']}）")
        for item, calibration in records:
            if item["setting"]["held_out"] != c:
                continue
            b1 = item["setting"]["model"] == "B1"
            style = dict(lw=1.0 if b1 else 0.5, ls="--" if b1 else "-", alpha=1.0 if b1 else 0.5)
            ax.plot(t, item["waves"][c], color="#2a78d6", **style)
            if not np.isnan(calibration["gain"]):
                ax.plot(t, calibration["gain"] * item["waves"][c], color="#d62728", **style)
        ax.axvspan(10, 20, color="y", alpha=0.1, lw=0)
        ax.set_title(f"10^{c:g}")
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel(f"{channel} %ΔF/F0")
    axes[0].legend(fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- REPORT
def settings_cell(row: pd.Series, name: str) -> str:
    return f"{fmt(row[name + '_median'])} [{fmt(row[name + '_min'])}, {fmt(row[name + '_max'])}]"


def scope_table(summary: pd.DataFrame, scope: str) -> pd.DataFrame:
    return summary[summary.scope == scope]


def b1_value(summary: pd.DataFrame, key: tuple, name: str) -> str:
    """B1 の行の中央値（1 設定なので値そのもの）。B1 が無ければ「—」。"""
    rows = summary[(summary.scope == "B1") & (summary[GROUP[0]] == key[0]) & (summary[GROUP[1]] == key[1]) & (summary[GROUP[2]] == key[2])
                   & (summary[GROUP[3]] == key[3])]
    return fmt(rows.iloc[0][name + "_median"]) if len(rows) else "—"


def report_text(context: dict) -> str:
    plan_sha, checks, expected, flags = context["plan_sha"], context["checks"], context["expected"], context["flags"]
    gains, gain_sum, held_sum = context["gains"], context["gain_summary"], context["held_summary"]
    lines = ["# Fig5AB への、パネル共通の観測ゲインの較正", "",
             f"スクリプト：`fig5_gain_calibration.py`。計画：`{PLAN}`（SHA-256 {plan_sha[:12]}…、写しを同じフォルダに保存）。この REPORT は条件・照合・数値の表だけを書く。", "",
             "## 1. 条件", "",
             f"- 引数：探索 {flags['searches']}、seed 添字 {flags['seed_indices']}、B1 {flags['with_b1']}。設定の数 {flags['n_settings']}。"
             + ("全設定（T100 の探索 1〜3 × seed 5 と B1）。" if flags["full"] else "**全設定ではない**（15 設定を前提とする表、符号タグは出していない）。"),
             "- 既存の解の再構成：保存済みの係数・β から作り直した（新しい推定・β の選び直しは無い）。モデルの内部（V の読み出し・Ca の係数・τK・offset・遅れ）は変えていない。",
             "- ゲイン：g* = max(0, N / D)。N・D は外側の train3 の 3 濃度の N_c'・D_c'（10〜30 s、400 フレーム）の等しい重みの平均。V と Ca は別々。held の Fig5 は使っていない。",
             "- 評価：held の濃度の Fig5AB の平均波形に対する MSE（全 600 フレームが主）。単位 (%ΔF/F0)²。`1 − MSE/MSE_0` は 0 の予測の MSE に対する比の記述で、判定には使わない。",
             "- 括弧の外が T100 の設定の中央値、括弧内が [最小, 最大]。設定は独立でない（主の単位は fold）。B1 は別の列。",
             "- 低応答の印は、特徴量を安定に記述できるかを決める操作上の規則で、応答の有無の判定ではない。Fig1D の 4.5 Hz の成分は補正も除外もしていない。", "",
             "## 2. 照合", ""]
    rows = [[name, str(len(t)), str(expected[name]), str(int(t.passed.sum())), "通過" if t.passed.all() else "不通過", fmt(float(t.difference.max())),
             fmt(t.tolerance.iloc[0])] for name, t in checks.items()]
    lines += markdown_table(["照合", "行数", "期待", "通過した行数", "結果", "最大の差", "許容"], rows)
    n_na = int((~checks["objective_order"].applicable).sum())
    lines += ["", f"- J の順序の照合で適用外（D = 0）の行：{n_na}。許容の数値と差の定義は plan.json。", "",
              "## 3. Fig5 の平均波形の低応答の印と、train3 に印の濃度が入る fold", ""]
    obs = context["observed"]
    rows = [[channel, f"{c:g}", fmt(obs[("Fig5AB", channel, c)]["features"]["peak"]), "印あり" if obs[("Fig5AB", channel, c)]["features"]["low_response"] else "なし"]
            for channel in ("voltage", "calcium") for c in CONCENTRATIONS]
    lines += markdown_table(["チャネル", "log10 c", "Fig5 の peak", "低応答の印"], rows)
    marks = gains.drop_duplicates(["channel", "held_out"])
    rows = [[r.channel, f"{r.held_out:g}", "あり" if r.train3_has_low_response else "なし", r.train3_low_response_concentrations or "—"] for r in marks.itertuples()]
    lines += ["", *markdown_table(["チャネル", "held の log10 c", "train3 に印の濃度が入る", "その濃度"], rows)]

    lines += ["", "## 4. ゲイン g*（設定の分布）", ""]
    t = scope_table(gain_sum, "T100 全設定")
    rows = [[r.weighting, r.candidate, r.channel, f"{r.held_out:g}", settings_cell(r, "gain"), b1_value(gain_sum, (r.weighting, r.candidate, r.channel, r.held_out), "gain"),
             f"{r.n_zero_gain}/{r.n_settings}", str(r.n_not_calibrated)] for _, r in t.iterrows()]
    lines += markdown_table(["重み", "候補", "チャネル", "log10 c", "g*（中央値 [最小, 最大]）", "B1 の g*", "g* = 0 の設定数", "較正できない設定数"], rows)

    lines += ["", "## 5. held の MSE（全 600 フレーム）：無調整 → 較正後", ""]
    t = scope_table(held_sum, "T100 全設定")
    rows = [[r.weighting, r.candidate, r.channel, f"{r.held_out:g}", settings_cell(r, "mse_all_unadjusted"), settings_cell(r, "mse_all_calibrated"),
             f"{r.n_increased}/{r.n_settings}", settings_cell(r, "mse_all_ratio"), settings_cell(r, "skill_all_unadjusted"), settings_cell(r, "skill_all_calibrated"),
             b1_value(held_sum, (r.weighting, r.candidate, r.channel, r.held_out), "mse_all_unadjusted"),
             b1_value(held_sum, (r.weighting, r.candidate, r.channel, r.held_out), "mse_all_calibrated")] for _, r in t.iterrows()]
    lines += markdown_table(["重み", "候補", "チャネル", "log10 c", "無調整 MSE", "較正後 MSE", "増えた設定数", "較正後 / 無調整", "1 − MSE/MSE_0（無調整）",
                             "1 − MSE/MSE_0（較正後）", "B1 無調整", "B1 較正後"], rows)

    lines += ["", "## 6. 10〜30 s と局面ごとの MSE の中央値：無調整 → 較正後（T100 全設定）", ""]
    rows = [[r.weighting, r.candidate, r.channel, f"{r.held_out:g}", *[f"{fmt(r[f'{n}_unadjusted_median'])} → {fmt(r[f'{n}_calibrated_median'])}"
                                                                        for n in ("mse_10_30", "mse_pre", "mse_early", "mse_late", "mse_post")]]
            for _, r in t.iterrows()]
    lines += markdown_table(["重み", "候補", "チャネル", "log10 c", "10〜30 s", "pre", "early", "late", "post"], rows)

    lines += ["", "## 7. 倍率によらない量と、倍率で変わる量（T100 全設定の中央値）", ""]
    rows = [[r.weighting, r.candidate, r.channel, f"{r.held_out:g}", fmt(r.pearson_10_30_unadjusted_median), fmt(r.pearson_10_30_calibrated_median),
             f"{r.pearson_10_30_unadjusted_n_defined}/{r.pearson_10_30_calibrated_n_defined}", fmt(r.ratio_peak_unadjusted_median), fmt(r.ratio_peak_calibrated_median),
             fmt(r.ratio_sustained_unadjusted_median), fmt(r.ratio_sustained_calibrated_median), fmt(r.ratio_post_unadjusted_median), fmt(r.ratio_post_calibrated_median)]
            for _, r in t.iterrows()]
    lines += markdown_table(["重み", "候補", "チャネル", "log10 c", "相関（無調整）", "相関（較正後）", "定義された数（前/後）", "peak 比（無調整）", "peak 比（較正後）",
                             "sustained 比（無調整）", "sustained 比（較正後）", "post 比（無調整）", "post 比（較正後）"], rows)
    lines += ["", "g = 0 の設定では、相関・ピーク時刻・半減時間・低応答の印は未定義（zero_gain）で、定義された数に入らない。"
              "比は予測 ÷ 実測（実測が低応答か 0 以下なら未定義）。", ""]

    lines += ["## 8. g* の fold の間の違い（設定ごとの fold の最小・中央値・最大の、T100 設定での中央値）", ""]
    across = context["across"]
    t100 = across[across.model == "T100"]
    rows = []
    for key, g in t100.groupby(["weighting", "candidate", "channel"], sort=False):
        rows.append([*key, fmt(float(g.gain_fold_min.median())), fmt(float(g.gain_fold_median.median())), fmt(float(g.gain_fold_max.median())),
                     fmt(float(g.gain_fold_min.min())), fmt(float(g.gain_fold_max.max())), str(int(g.n_folds_zero_gain.sum()))])
    lines += markdown_table(["重み", "候補", "チャネル", "fold の最小（設定の中央値）", "fold の中央値（設定の中央値）", "fold の最大（設定の中央値）",
                             "全設定・fold の最小", "全設定・fold の最大", "g = 0 の（設定 × fold）数"], rows)

    lines += ["", "## 9. 参照（nearest・pooled・pooled_individual は固有のゲインを較正。interp・zero は未較正）", ""]
    ref = context["references"]
    rows = [[r.reference, r.channel, f"{r.held_out:g}", fmt(r.gain, r.gain_reason), fmt(r.numerator), fmt(r.denominator), fmt(r.mse_all_unadjusted), fmt(r.mse_all_calibrated),
             fmt(r.skill_all_unadjusted), fmt(r.skill_all_calibrated)] for r in ref.itertuples()]
    lines += markdown_table(["参照", "チャネル", "log10 c", "g", "N", "D", "MSE（無調整）", "MSE（較正後）", "1 − MSE/MSE_0（無調整）", "1 − MSE/MSE_0（較正後）"], rows)

    lines += ["", "## 10. 観測どうしのパネル尺度 g_obs（Fig1D の平均 → Fig5 の平均。モデルには見えない値。参照ではない）", ""]
    rows = [[r.channel, f"{r.held_out:g}", fmt(r.g_obs, r.gain_reason), fmt(r.mse_all_unadjusted), fmt(r.mse_all_calibrated), fmt(r.mse_all_ratio)]
            for r in context["panel_scale"].itertuples()]
    lines += markdown_table(["チャネル", "log10 c", "g_obs", "Fig1D の held の平均 × 1 の MSE", "× g_obs の MSE", "比"], rows)

    lines += ["", "## 11. 経路差 direct − gated：MSE（全 600）の差、無調整 → 較正後（T100 全設定の中央値 [最小, 最大]）", ""]
    ps = scope_table(context["pathway_summary"], "T100 全設定")
    rows = [[r.weighting, f"{r.held_out:g}", f"{settings_cell(r, 'delta_mse_all_unadjusted')} → {settings_cell(r, 'delta_mse_all_calibrated')}"] for _, r in ps.iterrows()]
    lines += markdown_table(["重み", "log10 c", "Δ MSE"], rows)
    if context["signs"] is None:
        lines += ["", "符号タグは、全設定でないので出していない。"]
    else:
        lines += ["", "符号タグ（前段と同じ定義。記述だけ）：", ""]
        rows = [[r.pair, f"{r.held_out:g}", str(r.n_negative), str(r.n_positive), r.tag] for r in context["signs"].itertuples()]
        lines += markdown_table(["対", "log10 c", "負の数", "正の数", "タグ"], rows)

    lines += ["", "## 12. 限定", "",
              "- offset を推定しないので、Fig5 の 10〜30 s の基線のずれも g* に吸収されうる。",
              "- nearest の参照の予測は、自己の濃度を除くと最も近い濃度が遠くなる場合がある。",
              "- Fig5 の train3 を較正に使うので、held の評価は Fig5 の中でも濃度を外した評価である。ただし Fig5 は、旧リポジトリで記述統計を見ている。",
              "- 設定の分布は推定の不確かさではない。g* の区間（bootstrap）、held を使った最良のゲイン、濃度ごとのゲインは出していない。", "",
              "ファイル：plan.json、check_*.csv、gains.csv、calibration_by_concentration.csv、held_metrics.csv、references_calibrated.csv、references_by_concentration.csv、"
              "panel_scale_control.csv、summary_gain.csv、summary_gain_across_folds.csv、summary_held.csv、pathway_differences.csv、summary_pathway.csv、"
              "（全設定のとき）pathway_signs.csv、train3_predictions.npz、figures/、code_sha256.csv、data_sha256.csv、environment.json。"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 実行
def write_plan(folder: str, plan_sha: str, started: datetime, ended, flags: dict) -> None:
    json.dump(dict(plan=PLAN, plan_sha256=plan_sha, started_jst=started.strftime("%Y-%m-%d %H:%M:%S"),
                   ended_jst=None if ended is None else ended.strftime("%Y-%m-%d %H:%M:%S"), arguments=flags,
                   gain="g* = max(0, N / D)、N = mean_c' mean_W(p ȳ)、D = mean_c' mean_W(p²)、c' ∈ 外側の train3（3 濃度、等しい重み）、W = 10〜30 s",
                   reasons=dict(zero_denominator="D = 0。g は NaN", nonpositive_numerator="N ≤ 0。g = 0", zero_gain="g = 0 の予測は 0 で、倍率によらない量は未定義"),
                   channels="V と Ca は別々のゲイン。g_V は Ca の段の入力に戻さない", references=list(og.REFERENCES),
                   reference_prediction="較正に使う参照の予測は、外側の train3 から自己の濃度 c' を除いた 2 濃度から作る。held の参照の予測は外側の train3 の 3 濃度",
                   uncalibrated_references=["interp", "zero"], scale_free_tolerance=og.SCALE_FREE_TOLERANCE,
                   scale_free_rule="g > 0 の前後で、相関は絶対差 ≤ 許容、ピーク時刻・半減時間・低応答の印・理由は完全一致。違えば止める",
                   checks=CHECK_DEFINITIONS, concentrations=list(CONCENTRATIONS), fresh_seeds=list(FRESH_SEEDS), threads=1,
                   not_done="oracle のゲイン（held で決める）、濃度ごとのゲイン、g の bootstrap、offset・遅れ・τK・内部係数の変更、10⁻⁷ と濃度 0 の使用", test_read=False),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--searches", type=int, nargs="+", default=list(SEARCH_SET))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(N_FRESH)), help="FRESH_SEEDS の添字")
    parser.add_argument("--b1", action=argparse.BooleanOptionalAction, default=True, help="B1 補助を含めるか")
    parser.add_argument("--name", default="fig5_gain_calibration")
    args = parser.parse_args()
    purpose = f"Fig5AB へのパネル共通の観測ゲインの較正（T100 探索 {args.searches}、seed 添字 {args.seeds}、B1 {args.b1}）"
    with output.run_folder(args.name, purpose) as folder:
        build(folder, args.searches, [FRESH_SEEDS[i] for i in args.seeds], args.seeds, args.b1)


def reconstruction_checks(rows: dict, items: list, observed: dict, saved: dict, tables: dict, panels: dict) -> dict:
    """5 節の照合のうち、再構成の直後にできるもの（目的の順序以外）。"""
    return dict(held_calcium=finish_check(pd.DataFrame(rows["held_calcium"]), WAVE_TOLERANCE), train_mse=pd.DataFrame(rows["train_mse"]),
                v_mse=finish_check(pd.DataFrame(rows["v_mse"]), V_CHECK_TOLERANCE), v_wave=finish_check(pd.DataFrame(rows["v_wave"]), WAVE_TOLERANCE),
                fig5_mse=check_fig5_mse(items, observed, saved["transfer"]), weights=check_weights(panels["Fig1D"]["log10_c"], saved["weights"]),
                units=check_units(tables, panels).rename(columns={"max_abs_diff": "difference"}).assign(tolerance=0),
                references=check_references(panels, observed, saved["references"]))


def model_objective_rows(items: list, calibrations: list) -> list:
    """モデルの全項目の、J の順序の照合の行。"""
    return [objective_order_row(dict(source="model", name=f"{i['setting']['weighting']}/{i['setting']['candidate']}", channel=i["channel"],
                                     model=i["setting"]["model"], search=i["setting"]["search"], fresh_seed=i["setting"]["fresh_seed"],
                                     held_out=i["setting"]["held_out"]), c) for i, c in zip(items, calibrations)]


def concentration_table(items: list, calibrations: list, observed: dict) -> pd.DataFrame:
    """calibration_by_concentration.csv：項目ごと × c' ∈ train3。"""
    rows = []
    for item, calibration in zip(items, calibrations):
        train3 = train3_of(item["setting"]["held_out"])
        rows += concentration_rows(dict(**item["setting"], channel=item["channel"]), calibration, train3, low_response_marks(observed, item["channel"], train3))
    return pd.DataFrame(rows)


def save_predictions(folder: str, items: list) -> None:
    """train3_predictions.npz：再構成した 4 濃度（CONCENTRATIONS の順）の予測 (4, T)。V̂ と Ca。"""
    arrays = {"_".join([i["channel"], *[f"{v:g}" if k == "held_out" else str(v) for k, v in i["setting"].items()]]): np.array([i["waves"][c] for c in CONCENTRATIONS])
              for i in items}
    np.savez_compressed(os.path.join(folder, "train3_predictions.npz"), concentrations=np.array(CONCENTRATIONS), **arrays)


def save_figures(folder: str, items: list, calibrations: list, observed: dict) -> None:
    """チャネル × 腕 × 候補ごとに 1 枚（濃度ごとの Fig5 の平均 ± SEM と、無調整・較正後の予測）。"""
    os.makedirs(os.path.join(folder, "figures"))
    labels = pd.DataFrame([dict(weighting=i["setting"]["weighting"], candidate=i["setting"]["candidate"], channel=i["channel"]) for i in items])
    for (channel, weighting, candidate), group in labels.groupby(["channel", "weighting", "candidate"]):
        records = [(items[n], calibrations[n]) for n in group.index]
        plot_calibrated(os.path.join(folder, "figures", f"{channel}_{weighting}_{candidate}.png"), records, observed, channel,
                        f"{channel}：{weighting}・{candidate}（黒 = Fig5AB 平均 ± SEM、青 = 無調整、赤 = 較正後、細線 = T100 設定、破線 = B1）")


def build(folder: str, searches: list, seeds: list, seed_indices: list, with_b1: bool) -> None:
    started = datetime.now(output.JST)
    n_settings = len(searches) * len(seeds) + int(with_b1)
    full_t100 = sorted(searches) == list(SEARCH_SET) and sorted(seed_indices) == list(range(N_FRESH))
    flags = dict(searches=searches, seed_indices=seed_indices, fresh_seeds=seeds, with_b1=with_b1, n_settings=n_settings, full=full_t100 and with_b1,
                 command=" ".join(["python"] + sys.argv))
    tables, panels, hashes = load_inputs()
    plan_sha = write_provenance(folder, hashes)
    write_plan(folder, plan_sha, started, None, flags)
    observed, saved, expected = observed_summary(panels), read_saved(), expected_rows(n_settings)

    solutions, rows = rebuild_all(searches, seeds, with_b1, panels["Fig1D"], saved)
    items = [item for solution in solutions for item in solution_items(solution)]
    checks = reconstruction_checks(rows, items, observed, saved, tables, panels)
    save_checks(folder, checks, expected)

    calibrations = [calibrate_item(item, observed) for item in items]
    references, references_by_concentration, reference_order = reference_tables(panels, observed)
    checks["objective_order"] = pd.DataFrame(model_objective_rows(items, calibrations) + reference_order).assign(tolerance=og.J_RELATIVE_TOLERANCE)
    save_checks(folder, {"objective_order": checks["objective_order"]}, expected)

    gains = pd.DataFrame([gain_row(i, c, observed) for i, c in zip(items, calibrations)])
    metrics = pd.DataFrame([held_row(i, c, observed) for i, c in zip(items, calibrations)])
    panel_scale, differences = panel_scale_table(panels, observed), pathway_differences(metrics)
    gain_sum, across, held_sum, path_sum = gain_summary(gains), gain_across_folds(gains), held_summary(metrics), pathway_summary(differences)
    signs = pathway_signs(differences) if full_t100 else None
    for name, table in (("gains", gains), ("calibration_by_concentration", concentration_table(items, calibrations, observed)), ("held_metrics", metrics),
                        ("references_calibrated", references), ("references_by_concentration", references_by_concentration),
                        ("panel_scale_control", panel_scale), ("summary_gain", gain_sum), ("summary_gain_across_folds", across),
                        ("summary_held", held_sum), ("pathway_differences", differences), ("summary_pathway", path_sum)):
        table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
    if signs is not None:
        signs.to_csv(os.path.join(folder, "pathway_signs.csv"), index=False)
    save_predictions(folder, items)
    save_figures(folder, items, calibrations, observed)

    write_plan(folder, plan_sha, started, datetime.now(output.JST), flags)
    context = dict(plan_sha=plan_sha, checks=checks, expected=expected, flags=flags, gains=gains, gain_summary=gain_sum, held_summary=held_sum, observed=observed,
                   across=across, references=references, panel_scale=panel_scale, pathway_summary=path_sum, signs=signs)
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(context) + time_line(started))
    print(folder)


if __name__ == "__main__":
    main()
