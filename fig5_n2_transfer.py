"""Fig1D で学習した無調整の予測を Fig5AB の N2 の平均波形と比べる（docs/fig5_transfer_plan.md 5・7・9・10 節）。

使い方（リポジトリの根から）:  python fig5_n2_transfer.py
新しい推定はしない（係数・scale・offset・遅れの調整、共同学習、10⁻⁷ の評価はしない）。モデルの入力は刺激（濃度と時刻）だけなので、
濃度 c の held の予測波形は評価するデータによらない。保存済みの予測（162034_ca_weight_compare/held_predictions.csv）を読み、Fig5AB の濃度 c の平均波形と比べる。
Ca：重み（individual・concentration）× 候補（gated・direct）× T100（3 探索 × 5 seed）と B1。設定は選ばない（全部残す）。
V：固定した V の段（β* 固定のリッジ、train3 で学習）から held の V̂ を作り直す。学習は V の読み出しのリッジだけで、保存済み設定と同じ。
  V̂ は腕・候補によらないので、設定 × held ごとに 1 行。
照合（外れたら、照合の表を保存してから止める）：
  a. 162034 の individual の予測波形が 030740 の保存値と完全一致
  b. 保存した予測から作り直した Fig1D の held の Ca の MSE が fold_metrics.csv の ca_mse と相対 1e−9 で一致
  c. 単位：data.load_traces の %ΔF/F0 が、CSV を pandas で読んで (x − 1)·100 にした値と一致（差 0）。Fig5AB と Fig1D
  d. 作り直した V̂ の held の MSE が 030740 の fold_metrics.csv の v_mse と V_CHECK_TOLERANCE で一致（T100 と B1）
指標：Fig5AB の平均波形に対する MSE（全 600 フレームが主、10〜30 s、局面ごと）、10〜30 s の Pearson の相関、peak・sustained・post の比、ピーク時刻の遅れ。
  同じ指標を Fig1D の held の平均に対しても出す。
参照：train3（Fig1D の外した濃度を除く 3 濃度）だけから作る interp（内側の fold）・nearest・pooled_train3・pooled_train3_individual と、0 の予測。
  パネル差の対照 = Fig1D の同濃度の実測平均（モデルには見えない値。別の表）。標本変動の目安 = Fig5AB の平均波形の SEM² の時間平均（別の表）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from awa_vca import data, output, plot
from awa_vca import waveform_features as wf
from awa_vca.evaluate import PEAK_WINDOW
from ca_pathway_compare import CONFIG, KEY, SEARCH_SET, STRUCTURE, fold_kind, readout_fold, relative_difference, sign_tags
from ca_structure_compare import V_CHECK_TOLERANCE
from ca_weight_compare import CONCENTRATION, INDIVIDUAL, iter_states
from fig5_n2_describe import (CHANNELS, CONCENTRATIONS, FIG1D_TABLE, FIG5_TABLE, PLAN, fmt, load_inputs, markdown_table, time_line,
                              traces, write_provenance)
from structure_compare import FRESH_SEEDS

PREDICTIONS_FOLDER = "results/2026-11-10/162034_ca_weight_compare"
PREVIOUS_FOLDER = "results/2026-11-10/030740_ca_pathway_compare"
ARMS = (INDIVIDUAL, CONCENTRATION)
USED_CANDIDATES = ("gated", "direct")
MSE_TOLERANCE = 1e-9
WAVE_COLUMNS = [f"t{k}" for k in range(data.N_FRAMES)]
SETTING = ["weighting", "candidate", *KEY]
PANEL_PREFIX = {"Fig5AB": "fig5_", "Fig1D": "fig1d_"}
SUMMARY_METRICS = ["fig5_mse_all", "fig5_mse_10_30", "fig5_pearson_10_30", "fig1d_mse_all", "fig1d_mse_10_30", "fig1d_pearson_10_30"]
RATIO_QUANTITIES = ("peak", "sustained", "post")
N_SETTINGS_T100 = len(SEARCH_SET) * len(FRESH_SEEDS)
CHECK_DEFINITIONS = dict(
    individual_arm=dict(rule="162034 の individual の Ca の予測波形（全候補、全フレーム）が 030740 の同じキーの行と完全一致", tolerance=0,
                        difference="最大の |162034 の値 − 030740 の値|"),
    saved_mse=dict(rule="保存した予測と Fig1D の held の個体平均から作り直した Ca の MSE が fold_metrics.csv の ca_mse と一致", tolerance=MSE_TOLERANCE,
                   difference="|作り直した値 / 保存値 − 1|", saved_values="individual は 030740、concentration は 162034 の fold_metrics.csv"),
    units=dict(rule="data.load_traces の %ΔF/F0 が、CSV を pandas で読んで (x − 1)·100 とした値と一致（Fig5AB と Fig1D）", tolerance=0,
               difference="最大の |読み込んだ値 − 独立に換算した値|（pandas の既定の読み込み。round_trip の読み込みでの差は参考の列）"),
    voltage=dict(rule="作り直した Fig1D の held の V の MSE が 030740 の fold_metrics.csv の v_mse と一致（T100 と B1）", tolerance=V_CHECK_TOLERANCE,
                 difference="|作り直した値 / 保存値 − 1|（ca_structure_compare.V_CHECK_TOLERANCE）"))
CODE_FILES = ["fig5_n2_transfer.py", "fig5_n2_describe.py", "awa_vca/waveform_features.py", "awa_vca/data.py", "awa_vca/evaluate.py",
              "awa_vca/plot.py", "tests/test_fig5_transfer.py", "data/build_fig5_recordings.py", PLAN, FIG1D_TABLE, FIG5_TABLE, CONFIG,
              "ca_weight_compare.py", "ca_pathway_compare.py", "ca_structure_compare.py", "structure_compare.py", "run.py",
              os.path.join(STRUCTURE, "selected.csv"),
              *[os.path.join(f, n) for f in (PREDICTIONS_FOLDER, PREVIOUS_FOLDER) for n in ("held_predictions.csv", "fold_metrics.csv")]]


# ---------------------------------------------------------------- 入力
def read_exact(path: str) -> pd.DataFrame:
    """保存した 17 桁を 1 ulp もずらさずに読む。"""
    return pd.read_csv(path, float_precision="round_trip")


def select_predictions(table: pd.DataFrame) -> pd.DataFrame:
    """held_predictions.csv の Ca の行のうち、使う候補（gated・direct）。行数が違えば止める。"""
    rows = table[(table.kind == "Ca") & table.candidate.isin(USED_CANDIDATES)].reset_index(drop=True)
    expected = len(ARMS) * len(USED_CANDIDATES) * (N_SETTINGS_T100 + 1) * len(CONCENTRATIONS)
    if len(rows) != expected or set(rows.weighting) != set(ARMS):
        raise ValueError(f"held_predictions.csv の行数 {len(rows)} ≠ {expected}、または weighting が {ARMS} でない")
    return rows


# ---------------------------------------------------------------- 観測の要約
def observed_summary(panels: dict) -> dict:
    """{(panel, channel, c): dict(mean (T,)、sem (T,)、features（平均波形、低応答の印つき）、n)}。"""
    out = {}
    for panel, p in panels.items():
        for channel in CHANNELS:
            for c in CONCENTRATIONS:
                x = traces(p, channel, c)
                out[(panel, channel, c)] = dict(mean=x.mean(0), sem=wf.sem_over_time(x), features=wf.mean_wave_features(x, channel), n=len(x))
    return out


def sampling_variation_table(panels: dict) -> pd.DataFrame:
    """標本変動の目安：平均波形の SEM² の時間平均（全 600 フレームと 10〜30 s）。個体が独立なら、平均が母平均からずれる大きさの目安。"""
    rows = []
    for panel, p in panels.items():
        for channel in CHANNELS:
            for c in CONCENTRATIONS:
                x = traces(p, channel, c)
                rows.append(dict(panel=panel, channel=channel, held_out=c, n=len(x), sampling_variation_all=wf.sampling_variation(x),
                                 sampling_variation_10_30=wf.sampling_variation(x, wf.PEARSON_WINDOW)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 照合
def require_passed(table: pd.DataFrame, name: str) -> None:
    """表（保存済み）の passed が全部 True でなければ止める。"""
    failed = table[~table.passed]
    if len(failed):
        raise ValueError(f"照合 {name} が通らない：{len(failed)} 行（check_{name}.csv）")


def check_individual_arm(weights: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    """a. 162034 の individual の Ca の予測波形（全候補）が、030740 の同じキーの行と完全一致（差 0）。候補ごとの最大の絶対差。"""
    new = weights[(weights.kind == "Ca") & (weights.weighting == INDIVIDUAL)].set_index(["candidate", *KEY])[WAVE_COLUMNS].sort_index()
    old = previous[previous.kind == "Ca"].set_index(["candidate", *KEY])[WAVE_COLUMNS].sort_index()
    if not new.index.equals(old.index):
        raise ValueError("162034 の individual と 030740 のキーが一致しない")
    diff = pd.Series(np.abs(new.to_numpy() - old.to_numpy()).max(1), index=new.index)
    rows = [dict(candidate=name, n_rows=len(g), max_abs_diff=float(g.max()), passed=bool(g.max() == 0)) for name, g in diff.groupby(level="candidate")]
    return pd.DataFrame(rows)


def check_saved_mse(predictions: pd.DataFrame, observed: dict, saved_individual: pd.DataFrame, saved_concentration: pd.DataFrame) -> pd.DataFrame:
    """b. 保存した予測と Fig1D の held の個体平均から作り直した Ca の MSE と、fold_metrics.csv の ca_mse（individual は 030740、concentration は 162034）。"""
    saved = pd.concat([saved_individual.assign(weighting=INDIVIDUAL), saved_concentration], ignore_index=True)[[*SETTING, "ca_mse"]]
    mse = [wf.mse(r[WAVE_COLUMNS].to_numpy(float), observed[("Fig1D", "calcium", r.held_out)]["mean"]) for _, r in predictions.iterrows()]
    table = predictions[SETTING].assign(recomputed_ca_mse=mse).merge(saved, on=SETTING, how="left", validate="one_to_one")
    if table.ca_mse.isna().any():
        raise ValueError("fold_metrics.csv に対応しない行がある")
    table = table.rename(columns={"ca_mse": "saved_ca_mse"})
    table["rel_diff"] = [relative_difference(a, b) for a, b in zip(table.recomputed_ca_mse, table.saved_ca_mse)]
    table["passed"] = table.rel_diff <= MSE_TOLERANCE
    return table


def percent_from_csv(path: str, column: int, **read_options) -> np.ndarray:
    """CSV を pandas で読み、列を (x − 1)·100 にする (T,)。"""
    return (pd.read_csv(path, header=None, **read_options).to_numpy(float)[:, column] - 1.0) * 100.0


def check_units(tables: dict, panels: dict) -> pd.DataFrame:
    """c. data.load_traces の %ΔF/F0 が、CSV からの (x − 1)·100 と一致（差 0）。パネル × チャネルの最大の絶対差。

    pandas の既定の読み込みで比べる（data.load_traces と同じ読み方で、換算だけを確かめる）。float_precision="round_trip" で読んだときの差は
    参考として併記する（読み込みの最後の桁の違いで、換算の誤りではない。合否には使わない）。
    """
    rows = []
    for panel, table in tables.items():
        for channel, file_column, index_column in (("voltage", "v_file", "v_column"), ("calcium", "ca_file", "ca_column")):
            loaded = panels[panel][channel]
            diffs = [np.abs(loaded[i] - percent_from_csv(r[file_column], r[index_column])).max() for i, (_, r) in enumerate(table.iterrows())]
            exact = [np.abs(loaded[i] - percent_from_csv(r[file_column], r[index_column], float_precision="round_trip")).max()
                     for i, (_, r) in enumerate(table.iterrows())]
            rows.append(dict(panel=panel, channel=channel, n_recordings=len(table), max_abs_diff=float(max(diffs)),
                             max_abs_diff_round_trip_read=float(max(exact)), passed=bool(max(diffs) == 0)))
    return pd.DataFrame(rows)


def rebuild_voltage(voltage: np.ndarray, log10_c: np.ndarray, previous_metrics: pd.DataFrame, previous: pd.DataFrame) -> tuple:
    """d. 固定した V の段から held の V̂ を作り直す（学習は V の読み出しのリッジだけ。ca_weight_compare.iter_states と ca_pathway_compare.readout_fold）。

    返り値：V̂ {(model, search, fresh_seed, held_out): (T,)}、照合の表（030740 の fold_metrics.csv の v_mse との相対差が V_CHECK_TOLERANCE 以下か。
    030740 に保存した V の波形との最大相対差は参考として記録し、合否には使わない）。
    """
    selected = read_exact(os.path.join(STRUCTURE, "selected.csv"))
    config = json.load(open(CONFIG))
    saved_v = previous_metrics[previous_metrics.candidate == "gated"].set_index(KEY).v_mse
    saved_waves = previous[previous.kind == "V"].set_index(KEY)[WAVE_COLUMNS]
    concentrations = list(CONCENTRATIONS)
    vhat, rows = {}, []
    for base, states, beta in iter_states(list(SEARCH_SET), list(FRESH_SEEDS), True, selected, config, concentrations):
        for held in concentrations:
            readout = readout_fold(states, beta, held, voltage, log10_c)
            key = (*[base[k] for k in KEY[:3]], held)
            saved_wave = saved_waves.loc[key].to_numpy(float)
            vhat[key] = readout["v_held"]
            rel = relative_difference(readout["v_mse"], float(saved_v.loc[key]))
            rows.append(dict(zip(KEY, key), v_mse_rebuilt=readout["v_mse"], v_mse_saved=float(saved_v.loc[key]), rel_diff=rel,
                             max_rel_wave_diff_saved_wave=float(np.abs(readout["v_held"] - saved_wave).max() / np.abs(saved_wave).max()),
                             passed=bool(rel <= V_CHECK_TOLERANCE)))
    return vhat, pd.DataFrame(rows)


# ---------------------------------------------------------------- 指標
def peak_time_lag(predicted: dict, observed: dict) -> tuple:
    """ピーク時刻の遅れ = 予測 − 実測 [s]。どちらかが未定義なら (NaN, 理由)。"""
    if observed["peak_time_undefined_reason"]:
        return float("nan"), observed["peak_time_undefined_reason"]
    if predicted["peak_time_undefined_reason"]:
        return float("nan"), "predicted_" + predicted["peak_time_undefined_reason"]
    return predicted["peak_time"] - observed["peak_time"], ""


def compare(prediction: np.ndarray, predicted: dict, observed: dict) -> dict:
    """予測 (T,) と、あるパネルの平均波形（observed_summary の 1 項目）の比較。predicted は予測の wave_features。

    MSE（全 600 が主、10〜30 s、局面ごと）、10〜30 s の Pearson の相関、実測の peak・sustained・post、予測 ÷ 実測の比（実測が低応答か 0 以下なら未定義）、
    ピーク時刻の遅れ。
    """
    f = observed["features"]
    row = wf.mse_columns(prediction, observed["mean"])
    row["pearson_10_30"], row["pearson_undefined_reason"] = wf.pearson(prediction, observed["mean"])
    row.update(peak_observed=f["peak"], sustained_observed=f["sustained"], post_observed=f["post"], low_response_observed=f["low_response"],
               peak_time_observed=f["peak_time"])
    for q in RATIO_QUANTITIES:
        row[f"ratio_{q}"], row[f"ratio_{q}_undefined_reason"] = wf.ratio(predicted[q], f[q], f["low_response"])
    row["peak_time_lag"], row["peak_time_lag_undefined_reason"] = peak_time_lag(predicted, f)
    return row


def metric_row(key: dict, prediction: np.ndarray, channel: str, observed: dict, panels: tuple = tuple(PANEL_PREFIX)) -> dict:
    """1 つの予測波形の行。key には held_out を含める。予測の特徴量（pred_*、雑音 0）と、パネルごとの compare（fig5_・fig1d_ の接頭辞）。"""
    predicted = wf.wave_features(prediction, channel, 0.0)
    row = dict(**key, channel=channel, **{f"pred_{k}": predicted[k] for k in ("peak", "sustained", "post", "peak_time", "peak_time_undefined_reason")})
    for panel in panels:
        compared = compare(prediction, predicted, observed[(panel, channel, key["held_out"])])
        row.update({PANEL_PREFIX[panel] + k: v for k, v in compared.items()})
    return row


def model_rows(predictions: pd.DataFrame, vhat: dict, observed: dict) -> pd.DataFrame:
    """Ca（腕 × 候補 × 設定 × held）と V（設定 × held、腕・候補は none）の指標の表。"""
    rows = [metric_row({k: r[k] for k in SETTING}, r[WAVE_COLUMNS].to_numpy(float), "calcium", observed) for _, r in predictions.iterrows()]
    rows += [metric_row(dict(weighting="none", candidate="none", **dict(zip(KEY, key))), wave, "voltage", observed) for key, wave in vhat.items()]
    return pd.DataFrame(rows)


def reference_waves(panel: dict, channel: str, held: float) -> dict:
    """Fig1D の train3（外した濃度を除く 3 濃度）だけから作る参照波形 {名前: (T,)}。ca_structure_compare.references・ca_weight_compare.pooled_individual_references と同じ作り方。

    nearest：最も近い濃度の平均（同距離は小さい方）。pooled_train3：3 濃度の平均の平均。pooled_train3_individual：3 濃度の全個体の平均。
    interp：log 濃度で両隣の平均の内挿（外した濃度が内側のときだけ）。zero：0。
    """
    x, c = panel[channel], panel["log10_c"]
    rest = [k for k in CONCENTRATIONS if k != held]
    means = {k: x[c == k].mean(0) for k in rest}
    nearest = min(rest, key=lambda k: (abs(k - held), k))
    waves = {"nearest": means[nearest], "pooled_train3": np.mean([means[k] for k in rest], axis=0), "pooled_train3_individual": x[c != held].mean(0)}
    lower, upper = [k for k in rest if k < held], [k for k in rest if k > held]
    if lower and upper:
        a, b = max(lower), min(upper)
        w = (held - a) / (b - a)
        waves["interp"] = (1 - w) * means[a] + w * means[b]
    waves["zero"] = np.zeros(x.shape[1])
    return waves


def reference_rows(panels: dict, observed: dict) -> pd.DataFrame:
    """train3 の参照（V と Ca）× held の指標。Fig5AB と Fig1D の held の両方に当てる。"""
    rows = []
    for channel in CHANNELS:
        for held in CONCENTRATIONS:
            for name, wave in reference_waves(panels["Fig1D"], channel, held).items():
                rows.append(metric_row(dict(reference=name, held_out=held), wave, channel, observed))
    return pd.DataFrame(rows)


def panel_control_rows(observed: dict) -> pd.DataFrame:
    """パネル差の対照：Fig1D の同じ濃度の実測の平均を「予測」として、Fig5AB の平均波形と比べる。"""
    rows = [metric_row(dict(reference="fig1d_same_concentration_mean", held_out=c), observed[("Fig1D", channel, c)]["mean"], channel, observed,
                       panels=("Fig5AB",)) for channel in CHANNELS for c in CONCENTRATIONS]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 集計
def spread(values: pd.Series, name: str) -> dict:
    """最小・中央値・最大と、定義された個数（NaN は除く）。"""
    v = values.dropna()
    return {f"{name}_min": float(v.min()), f"{name}_median": float(v.median()), f"{name}_max": float(v.max()), f"{name}_n_defined": len(v)}


def scopes(g: pd.DataFrame) -> dict:
    """T100 の 15 設定、探索ごとの 5 設定、B1。"""
    t100 = g[g.model == "T100"]
    return {"T100 全 15 設定": t100, **{f"T100 探索 {s}": t100[t100.search == s] for s in SEARCH_SET}, "B1": g[g.model == "B1"]}


def settings_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × held × チャネルごとに、設定の分布（最小・中央値・最大）。T100 全体、探索ごと、B1 は別の行。"""
    rows = []
    group = ["weighting", "candidate", "held_out", "channel"]
    for key, g in metrics.groupby(group, sort=False):
        for scope, h in scopes(g).items():
            row = dict(zip(group, key), scope=scope, n_settings=len(h))
            for name in SUMMARY_METRICS:
                row.update(spread(h[name], name))
            rows.append(row)
    return pd.DataFrame(rows)


def versus_reference(metrics: pd.DataFrame, references: pd.DataFrame) -> pd.DataFrame:
    """参照より MSE（全 600）が小さい設定の数。探索ごとに層別（T100 全体と B1 も）。Fig5AB と Fig1D の held の両方。

    主の単位は fold（held）。設定は独立でない。interp は内側の fold だけ。
    """
    ref = references[["reference", "held_out", "channel", "fig5_mse_all", "fig1d_mse_all"]].rename(
        columns={"fig5_mse_all": "reference_fig5_mse_all", "fig1d_mse_all": "reference_fig1d_mse_all"})
    merged = metrics.merge(ref, on=["held_out", "channel"])
    merged = merged.assign(smaller_fig5=merged.fig5_mse_all < merged.reference_fig5_mse_all,
                           smaller_fig1d=merged.fig1d_mse_all < merged.reference_fig1d_mse_all)
    rows = []
    group = ["weighting", "candidate", "held_out", "channel", "reference"]
    for key, g in merged.groupby(group, sort=False):
        for scope, h in scopes(g).items():
            rows.append(dict(zip(group, key), scope=scope, n_settings=len(h), n_smaller_fig5=int(h.smaller_fig5.sum()),
                             n_smaller_fig1d=int(h.smaller_fig1d.sum())))
    return pd.DataFrame(rows)


def pathway_differences(metrics: pd.DataFrame, concentrations: list) -> pd.DataFrame:
    """経路差 direct − gated（設定ごと）：MSE（全 600）と 10〜30 s の Pearson の差を、Fig5AB と Fig1D の held で並べる。"""
    ca = metrics[metrics.channel == "calcium"]
    columns = ["fig5_mse_all", "fig5_pearson_10_30", "fig1d_mse_all", "fig1d_pearson_10_30"]
    keys = ["weighting", *KEY]
    gated = ca[ca.candidate == "gated"].set_index(keys)[columns]
    direct = ca[ca.candidate == "direct"].set_index(keys)[columns]
    delta = (direct - gated).rename(columns=lambda c: "delta_" + c).reset_index()
    delta["fold_kind"] = [fold_kind(h, concentrations) for h in delta.held_out]
    return delta


def pathway_signs(differences: pd.DataFrame) -> pd.DataFrame:
    """符号タグ（前段 ca_pathway_compare.sign_tags と同じ定義）。腕 × パネルごとの direct − gated の MSE（全 600）。符号の記述だけに使う。"""
    frames = []
    for weighting in ARMS:
        d = differences[differences.weighting == weighting]
        for panel, prefix in PANEL_PREFIX.items():
            frames.append(d.assign(pair=f"direct − gated（{weighting}、{panel}）", role="主", delta=d[f"delta_{prefix}mse_all"]))
    return sign_tags(pd.concat(frames, ignore_index=True))


def pathway_summary(differences: pd.DataFrame) -> pd.DataFrame:
    """経路差の大きさ：腕 × held ごとに、T100 15 設定の最小・中央値・最大と B1 の値（MSE と Pearson の差、Fig5AB と Fig1D）。"""
    columns = [c for c in differences.columns if c.startswith("delta_")]
    rows = []
    for (weighting, held), g in differences.groupby(["weighting", "held_out"], sort=False):
        row = dict(weighting=weighting, held_out=held)
        t100, b1 = g[g.model == "T100"], g[g.model == "B1"]
        for name in columns:
            row.update(spread(t100[name], name))
            row[f"{name}_B1"] = float(b1[name].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def distribution_row(label: str, g: pd.DataFrame, held: float, channel: str, extra: dict) -> dict:
    """予測 ÷ 実測の比の分布の 1 行：Fig5AB の peak・sustained・post。最小・中央値・最大（定義された値だけ）と、未定義の理由の内訳。"""
    row = dict(**extra, source=label, held_out=held, channel=channel, n=len(g))
    for q in RATIO_QUANTITIES:
        row.update(spread(g[f"fig5_ratio_{q}"], f"ratio_{q}"))
        row[f"ratio_{q}_undefined"] = json.dumps(dict(Counter(r for r in g[f"fig5_ratio_{q}_undefined_reason"] if r)))
    return row


def ratio_distribution(metrics: pd.DataFrame, references: pd.DataFrame) -> pd.DataFrame:
    """予測 ÷ 実測の比（Fig5AB）の、設定の分布（T100 15 設定、B1）と、train3 の参照の値。記述だけで、一定か依存かなどの判定には使わない。"""
    rows = []
    for (weighting, candidate, held, channel), g in metrics.groupby(["weighting", "candidate", "held_out", "channel"], sort=False):
        for scope in ("T100 全 15 設定", "B1"):
            rows.append(distribution_row(scope, scopes(g)[scope], held, channel, dict(weighting=weighting, candidate=candidate)))
    for (name, held, channel), g in references.groupby(["reference", "held_out", "channel"], sort=False):
        rows.append(distribution_row("train3 の参照", g, held, channel, dict(weighting="none", candidate=name)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def plot_predictions(path: str, waves: dict, observed: dict, channel: str, title: str) -> None:
    """濃度ごとに、Fig5AB の平均 ± SEM（黒、灰の帯）、Fig1D の held の平均（青）、T100 15 設定（赤の細線）、B1（橙の破線）。

    waves {(model, search, fresh_seed, held_out): (T,)}。
    """
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(1, len(CONCENTRATIONS), figsize=(3.6 * len(CONCENTRATIONS), 3.4), sharex=True)
    for ax, c in zip(axes, CONCENTRATIONS):
        sem = observed[("Fig5AB", channel, c)]["sem"]
        mean5 = observed[("Fig5AB", channel, c)]["mean"]
        ax.fill_between(t, mean5 - sem, mean5 + sem, color="0.7", alpha=0.6, lw=0)
        ax.plot(t, mean5, color="k", lw=1.5, label=f"Fig5AB 平均 ± SEM（n = {observed[('Fig5AB', channel, c)]['n']}）")
        ax.plot(t, observed[("Fig1D", channel, c)]["mean"], color="#2a78d6", lw=1.3, label="Fig1D の held の平均")
        for (model, search, seed, held), wave in waves.items():
            if held == c:
                ax.plot(t, wave, color="#d62728" if model == "T100" else "#ff7f0e", lw=0.5 if model == "T100" else 1.0,
                        ls="-" if model == "T100" else "--", alpha=0.5 if model == "T100" else 1.0)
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


def report_text(plan_sha: str, checks: dict, summary: pd.DataFrame, references: pd.DataFrame, control: pd.DataFrame, sampling: pd.DataFrame,
                versus: pd.DataFrame, signs: pd.DataFrame, path_summary: pd.DataFrame, distribution: pd.DataFrame, observed: dict) -> str:
    lines = ["# Fig1D で学習した無調整の予測と Fig5AB の N2 の平均波形の比較", "",
             f"スクリプト：`fig5_n2_transfer.py`。計画：`{PLAN}`（SHA-256 {plan_sha[:12]}…、写しを同じフォルダに保存）。この REPORT は条件と数値だけを書く。", "",
             "## 1. 条件", "",
             f"- 予測：`{PREDICTIONS_FOLDER}/held_predictions.csv`（重み individual・concentration、候補 gated・direct、T100 の 3 探索 × 5 seed と B1）。新しい推定はしていない。",
             "- Fig5AB：N2 の 10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵ の 96 記録（role = transfer）。10⁻⁷ と濃度 0 は使っていない。",
             "- MSE：全 600 フレームが主。10〜30 s と局面ごとは transfer_metrics.csv。形の記述：10〜30 s の Pearson の相関。単位 (%ΔF/F0)²。",
             "- 括弧の外が T100 15 設定の中央値、括弧内が [最小, 最大]。B1 は別の列。設定は独立でない（主の単位は fold）。",
             "- 低応答の印は、特徴量を安定に記述できるかを決める操作上の規則で、応答の有無の判定ではない。比（予測 ÷ 実測）は、実測が低応答の印か 0 以下なら未定義。Fig1D の 4.5 Hz の成分は補正も除外もしていない。", "",
             "## 2. 照合", ""]
    rows = [[name, str(len(t)), str(int(t.passed.sum())), "通過" if t.passed.all() else "不通過"] for name, t in checks.items()]
    lines += markdown_table(["照合", "行数", "通過した行数", "結果"], rows)
    lines += ["", f"- 単位の照合（最大の絶対差）：{checks['units'].max_abs_diff.max():.3g}。a の最大の絶対差：{checks['individual_arm'].max_abs_diff.max():.3g}。"
              f"b の最大の相対差：{checks['saved_mse'].rel_diff.max():.3g}。d の最大の相対差：{checks['voltage'].rel_diff.max():.3g}。", "",
              "## 3. Fig5AB と Fig1D の held の実測の平均", ""]
    rows = []
    for channel in CHANNELS:
        for c in CONCENTRATIONS:
            f5, f1 = observed[("Fig5AB", channel, c)]["features"], observed[("Fig1D", channel, c)]["features"]
            s = sampling[(sampling.panel == "Fig5AB") & (sampling.channel == channel) & (sampling.held_out == c)].iloc[0]
            rows.append([channel, f"{c:g}", str(f5["n"]), fmt(f5["peak"]), "低応答の印" if f5["low_response"] else "", str(f1["n"]), fmt(f1["peak"]),
                         "低応答の印" if f1["low_response"] else "", fmt(s.sampling_variation_all), fmt(s.sampling_variation_10_30)])
    lines += markdown_table(["チャネル", "log10 c", "Fig5 n", "Fig5 peak", "", "Fig1D n", "Fig1D peak", "", "標本変動（全 600）", "標本変動（10〜30 s）"], rows)
    for channel in ("calcium", "voltage"):
        lines += ["", f"## {'4' if channel == 'calcium' else '5'}. {channel}：設定の分布（T100 15 設定）と B1", ""]
        t = summary[(summary.channel == channel) & (summary.scope == "T100 全 15 設定")]
        b1 = summary[(summary.channel == channel) & (summary.scope == "B1")].set_index(["weighting", "candidate", "held_out"])
        rows = []
        for _, s in t.iterrows():
            bb = b1.loc[(s.weighting, s.candidate, s.held_out)]
            rows.append([s.weighting, s.candidate, f"{s.held_out:g}", settings_cell(s, "fig5_mse_all"), settings_cell(s, "fig1d_mse_all"),
                         settings_cell(s, "fig5_pearson_10_30"), settings_cell(s, "fig1d_pearson_10_30"), fmt(bb.fig5_mse_all_median),
                         fmt(bb.fig1d_mse_all_median)])
        lines += markdown_table(["重み", "候補", "log10 c", "Fig5 MSE（全 600）", "Fig1D held の MSE", "Fig5 Pearson", "Fig1D held の Pearson", "B1 Fig5 MSE", "B1 Fig1D MSE"], rows)
    lines += ["", "## 6. 参照・対照・標本変動（Fig5AB の平均波形に対する MSE（全 600）、Pearson）", ""]
    rows = []
    for table, label in ((references, "train3 の参照"), (control, "パネル差の対照")):
        for r in table.itertuples():
            rows.append([label, r.reference, r.channel, f"{r.held_out:g}", fmt(r.fig5_mse_all), fmt(r.fig5_pearson_10_30, r.fig5_pearson_undefined_reason),
                         fmt(r.fig1d_mse_all) if hasattr(r, "fig1d_mse_all") else "—"])
    lines += markdown_table(["種類", "名前", "チャネル", "log10 c", "Fig5 MSE", "Fig5 Pearson", "Fig1D held の MSE"], rows)
    lines += ["", "標本変動の目安（SEM² の時間平均）は表 3。", "", "## 7. 参照より MSE（全 600）が小さい設定の数（探索ごと、Fig5AB と Fig1D の held）", ""]
    v = versus[versus.scope.str.startswith("T100 探索") | (versus.scope == "B1")]
    rows = [[r.weighting, r.candidate, r.channel, f"{r.held_out:g}", r.reference, r.scope, f"{r.n_smaller_fig5}/{r.n_settings}", f"{r.n_smaller_fig1d}/{r.n_settings}"]
            for r in v.itertuples()]
    lines += markdown_table(["重み", "候補", "チャネル", "log10 c", "参照", "範囲", "Fig5 で小さい数", "Fig1D held で小さい数"], rows)
    lines += ["", "## 8. 予測 ÷ 実測の peak の比（Fig5AB）の分布", ""]
    d = distribution[(distribution.source != "B1")]
    rows = [[r.source, r.weighting, r.candidate, r.channel, f"{r.held_out:g}", str(r.n), str(r.ratio_peak_n_defined), fmt(r.ratio_peak_median),
             f"[{fmt(r.ratio_peak_min)}, {fmt(r.ratio_peak_max)}]", r.ratio_peak_undefined] for r in d.itertuples()]
    lines += markdown_table(["元", "重み", "候補（参照名）", "チャネル", "log10 c", "数", "定義された数", "中央値", "[最小, 最大]", "未定義の理由"], rows)
    lines += ["", "## 9. 経路差 direct − gated（T100 15 設定、符号タグ、大きさ）", ""]
    rows = []
    for r in path_summary.itertuples():
        rows.append([r.weighting, f"{r.held_out:g}", f"{fmt(r.delta_fig5_mse_all_median)} [{fmt(r.delta_fig5_mse_all_min)}, {fmt(r.delta_fig5_mse_all_max)}]",
                     f"{fmt(r.delta_fig1d_mse_all_median)} [{fmt(r.delta_fig1d_mse_all_min)}, {fmt(r.delta_fig1d_mse_all_max)}]",
                     f"{fmt(r.delta_fig5_pearson_10_30_median)} [{fmt(r.delta_fig5_pearson_10_30_min)}, {fmt(r.delta_fig5_pearson_10_30_max)}]",
                     f"{fmt(r.delta_fig1d_pearson_10_30_median)} [{fmt(r.delta_fig1d_pearson_10_30_min)}, {fmt(r.delta_fig1d_pearson_10_30_max)}]"])
    lines += markdown_table(["重み", "log10 c", "Δ MSE Fig5", "Δ MSE Fig1D held", "Δ Pearson Fig5", "Δ Pearson Fig1D held"], rows)
    lines += ["", "符号タグ（前段と同じ定義。記述だけ）：", ""]
    rows = [[r.pair, f"{r.held_out:g}", str(r.n_negative), str(r.n_positive), r.tag] for r in signs.itertuples()]
    lines += markdown_table(["対", "log10 c", "負の数", "正の数", "タグ"], rows)
    lines += ["", "## 10. 限定", "",
              "- 補助の検証（既存データでの間接比較）。Fig5AB の N2 は旧リポジトリで振幅の比などを見ており、前任者の学習用 JSON にも入っている。別パネル（別プロモータ、別の記録の組）である。",
              "- 列が個体に由来すること、V と Ca の列の対応は、配布物からは確定していない。使うのは `Figure5A,B` の元の時系列だけ。",
              "- 無調整の MSE は振幅の違いの影響を受ける。MSE の大小や順位は、形の良し悪しとは読まない。標本変動の目安（SEM² の時間平均）は、個体を独立と仮定したときの標本平均のばらつきの大きさの目安であり、予測誤差の基準ではない。",
              "", "ファイル：check_*.csv、transfer_metrics.csv、references_fig5.csv、panel_control_fig5.csv、sampling_variation.csv、summary_settings.csv、"
              "summary_versus_reference.csv、ratio_distribution.csv、pathway_differences.csv、pathway_summary.csv、pathway_signs.csv、v_held_predictions.csv、figures/、plan.json。"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 実行
def main() -> None:
    with output.run_folder("fig5_n2_transfer", "Fig1D で学習した無調整の予測と Fig5AB の N2 の平均波形の比較（保存済みの予測を読む。V̂ は作り直す）") as folder:
        build(folder)


def build(folder: str) -> None:
    started = datetime.now(output.JST)
    tables, panels, hashes = load_inputs()
    plan_sha = write_provenance(folder, hashes, CODE_FILES)
    fig1d = panels["Fig1D"]
    concentrations = list(CONCENTRATIONS)
    observed = observed_summary(panels)
    weights, previous = read_exact(os.path.join(PREDICTIONS_FOLDER, "held_predictions.csv")), read_exact(os.path.join(PREVIOUS_FOLDER, "held_predictions.csv"))
    predictions = select_predictions(weights)
    previous_metrics = read_exact(os.path.join(PREVIOUS_FOLDER, "fold_metrics.csv"))
    weights_metrics = read_exact(os.path.join(PREDICTIONS_FOLDER, "fold_metrics.csv"))

    checks = dict(individual_arm=check_individual_arm(weights, previous),
                  saved_mse=check_saved_mse(predictions, observed, previous_metrics, weights_metrics),
                  units=check_units(tables, panels))
    vhat, checks["voltage"] = rebuild_voltage(fig1d["voltage"], fig1d["log10_c"], previous_metrics, previous)
    for name, table in checks.items():
        table.to_csv(os.path.join(folder, f"check_{name}.csv"), index=False)
    pd.DataFrame([dict(model=m, search=s, fresh_seed=seed, held_out=h, kind="V", **dict(zip(WAVE_COLUMNS, w)))
                  for (m, s, seed, h), w in vhat.items()]).to_csv(os.path.join(folder, "v_held_predictions.csv"), index=False)
    for name, table in checks.items():
        require_passed(table, name)
    write_plan(folder, plan_sha, started)

    metrics = model_rows(predictions, vhat, observed)
    references, control = reference_rows(panels, observed), panel_control_rows(observed)
    sampling = sampling_variation_table(panels)
    metrics.to_csv(os.path.join(folder, "transfer_metrics.csv"), index=False)
    references.to_csv(os.path.join(folder, "references_fig5.csv"), index=False)
    control.to_csv(os.path.join(folder, "panel_control_fig5.csv"), index=False)
    sampling.to_csv(os.path.join(folder, "sampling_variation.csv"), index=False)
    summary, versus = settings_summary(metrics), versus_reference(metrics, references)
    distribution = ratio_distribution(metrics, references)
    differences = pathway_differences(metrics, concentrations)
    signs, path_summary = pathway_signs(differences), pathway_summary(differences)
    for name, table in (("summary_settings", summary), ("summary_versus_reference", versus), ("ratio_distribution", distribution),
                        ("pathway_differences", differences), ("pathway_summary", path_summary), ("pathway_signs", signs)):
        table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)

    os.makedirs(os.path.join(folder, "figures"))
    waves = {(r.weighting, r.candidate): {} for r in predictions.drop_duplicates(["weighting", "candidate"]).itertuples()}
    for _, r in predictions.iterrows():
        waves[(r.weighting, r.candidate)][(r.model, r.search, r.fresh_seed, r.held_out)] = r[WAVE_COLUMNS].to_numpy(float)
    for (weighting, candidate), w in waves.items():
        plot_predictions(os.path.join(folder, "figures", f"calcium_{weighting}_{candidate}.png"), w, observed, "calcium",
                         f"Ca：{weighting}・{candidate}（黒 = Fig5AB 平均 ± SEM、青 = Fig1D held の平均、赤 = T100 15 設定、橙破線 = B1）")
    plot_predictions(os.path.join(folder, "figures", "voltage_rebuilt.png"), vhat, observed, "voltage",
                     "V̂（作り直し）：黒 = Fig5AB 平均 ± SEM、青 = Fig1D held の平均、赤 = T100 15 設定、橙破線 = B1")
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(plan_sha, checks, summary, references, control, sampling, versus, signs, path_summary, distribution, observed) + time_line(started))
    print(folder)


def write_plan(folder: str, plan_sha: str, started: datetime) -> None:
    json.dump(dict(plan=PLAN, plan_sha256=plan_sha, started_jst=started.strftime("%Y-%m-%d %H:%M:%S"), predictions=PREDICTIONS_FOLDER + "/held_predictions.csv", previous=PREVIOUS_FOLDER,
                   arms=list(ARMS), candidates=list(USED_CANDIDATES), searches=list(SEARCH_SET), fresh_seeds=list(FRESH_SEEDS), with_b1=True,
                   concentrations=list(CONCENTRATIONS), main_metric="mse_all（全 600 フレーム）", shape_metric="pearson_10_30（10〜30 s）",
                   windows=dict(peak=PEAK_WINDOW, pearson=wf.PEARSON_WINDOW, reference=wf.REFERENCE_WINDOW),
                   low_response=f"ピーク < {wf.LOW_RESPONSE_FACTOR} × 雑音（平均波形は SEM の時間平均、個体は刺激前の SD、予測は雑音 0）。ピーク ≤ 0 も低応答",
                   ratio="予測 ÷ 実測（実測が低応答か 0 以下なら未定義）、理由の列つき", checks=CHECK_DEFINITIONS,
                   voltage="held の V̂ は iter_states と readout_fold で作り直す（学習は V の読み出しのリッジだけ。新しい探索はしない）",
                   references=["interp（内側の fold だけ）", "nearest", "pooled_train3", "pooled_train3_individual", "zero"],
                   panel_control="Fig1D の同濃度の実測平均（別の表）", sampling_variation="Fig5AB の平均波形の SEM² の時間平均（別の表）",
                   not_done="新しい係数の推定、scale・offset・遅れの調整、共同学習、10⁻⁷ の評価、exp・linear の評価", test_read=False),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
