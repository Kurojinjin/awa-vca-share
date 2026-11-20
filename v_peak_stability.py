"""10⁻⁶ の初期の山の安定性と、固定予測の誤差の記述（学習なし。計画：docs/v_peak_stability_plan.md）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_peak_stability.py

読むもの：Fig1D の N2 の 5 濃度（train 4 濃度の 48 記録列と、test の 10⁻⁷ の 16 記録列。V だけを使う）と、保存済みの予測。
  - train 4 濃度の予測：段階 A の代表候補 10 件の LOCO 予測（その濃度を外して学習、行列 seed 10 個）
  - 10⁻⁷ の予測：同じ候補を train 4 濃度で解き直した段階 C の予測（主条件 β*、行列 seed 5 個）
10⁻⁷ を含めるのは利用者の指示（2026-11-17）。計画の 13 節。
すること：
  A  濃度内で記録列を復元抽出した平均波形の特徴の分布、1 記録除外、8 本にそろえた全組合せ
  B  記録列ごとの特徴
  C  濃度平均の波形の差（元の尺度、正規化）、他の濃度の混合での表現、山の時刻をそろえた平均
  D  固定予測と観測平均の局面別 RMSE、U_W、復元抽出した観測平均に対する RMSE、参照予測との差
配列：波形は (記録列, 600) か (再標本, 600)。単位は %ΔF/F0、時刻は記録の先頭を 0 s（フレーム k ↔ k / 20 s）。
図の文字は英語（利用者の指示）。
"""
import itertools
import json
import os
import platform
import sys

import numpy as np
import pandas as pd

import v_metrics as vm
from awa_vca import data, output, plot
from run import check_source_hashes

STAGE_A_FOLDER = "results/2026-11-17/021459_v_stage_a_waveforms"
STAGE_C_FOLDER = "results/2026-11-17/021645_v_stage_c_waveforms"
BREAKDOWN = "results/2026-11-16/233202_v_stage_a_breakdown/breakdown.csv"
PEAK_SUMMARY = "results/2026-11-09/220438_peak_description/peak_summary.csv"

FS = 20.0
TRAIN = [-9.0, -8.0, -6.0, -5.0]
TEST = -7.0
CONCENTRATIONS = [-9.0, -8.0, -7.0, -6.0, -5.0]
N_RECORDS = {-9.0: 8, -8.0: 16, -7.0: 16, -6.0: 8, -5.0: 16}
TARGET, PRIMARY_OTHER = -6.0, -5.0
PEAK = slice(200, 280)          # 山の窓：10.00〜13.95 s（evaluate.PEAK_WINDOW の V）
NULL = slice(100, 180)          # 帰無の窓：刺激前の同じ長さ（5.00〜8.95 s）
PRE = slice(0, 200)
STIM_START, LAST = 200, 599
PHASES = {"early": slice(200, 280), "late": slice(280, 400), "post": slice(400, 600), "stim": slice(200, 400), "window": slice(200, 600)}
PHASE_LABEL = {"early": "early 10-14 s", "late": "late 14-20 s", "post": "post 20-30 s"}
N_BOOT = 10000
SEED = 20261117
QUANTILES = (0.025, 0.5, 0.975)
FEATURES = ["height", "time", "half_width", "area", "null_height"]
SERIES = ["current", "wide"]
STRUCTURES = ["S128", "S256", "T128-tied", "T128", "T128-both"]
COLOR = {-9.0: "#7f7f7f", -8.0: "#2a78d6", -7.0: "#8e44ad", -6.0: "#d62728", -5.0: "#2ca02c"}
LABEL = {c: f"$10^{{{c:g}}}$" for c in CONCENTRATIONS}


# ---------------------------------------------------------------- 読み込みと検査
def watch_source_opens() -> list:
    """data/source の下で開かれたファイルの一覧（Python の open の監査イベント）。"""
    opened = []

    def hook(event, args):
        if event == "open" and isinstance(args[0], str) and "data/source" in args[0]:
            opened.append(os.path.normpath(args[0]))
    sys.addaudithook(hook)
    return opened


def load_records() -> tuple:
    """対応表の 64 記録列（train 48、test 16）。返り値：voltage (64, 600) %ΔF/F0、log10_c (64,)、hash の表。"""
    recordings = data.load_recordings("data/recordings.csv")
    hashes = check_source_hashes(recordings)
    voltage, _, log10_c = data.load_traces(recordings)
    counts = {c: int((log10_c == c).sum()) for c in sorted(set(log10_c.tolist()))}
    if counts != N_RECORDS:
        raise ValueError(f"濃度ごとの記録数が想定と違う: {counts}")
    roles = recordings.groupby("log10_concentration").role.agg(lambda r: "/".join(sorted(set(r)))).to_dict()
    if roles != {c: ("test" if c == TEST else "train") for c in CONCENTRATIONS}:
        raise ValueError(f"濃度と role の対応が想定と違う: {roles}")
    for path, rows in recordings.groupby("v_file"):
        n_columns = pd.read_csv(path, header=None).shape[1]
        if n_columns != len(rows) or sorted(rows.v_column) != list(range(n_columns)):
            raise ValueError(f"{path}: 列数 {n_columns} と対応表の行 {len(rows)} が合わない")
    return voltage, log10_c, hashes


def check_prediction_table(table: pd.DataFrame, keys: list, n_rows: int, name: str) -> None:
    if len(table) != n_rows or table.duplicated(keys).any() or not np.isfinite(table.prediction).all():
        raise ValueError(f"{name} の行数・重複・有限性が想定と違う")
    if sorted(table.frame.unique()) != list(range(600)) or not np.allclose(table.time_s, table.frame / FS - 10.0):
        raise ValueError(f"{name} のフレーム・時刻が想定と違う")
    if sorted(set(zip(table.series, table.structure))) != sorted((s, t) for s in SERIES for t in STRUCTURES):
        raise ValueError(f"{name} の候補が 2 範囲 × 5 構造でない")


def check_saved_mean(saved: pd.DataFrame, mean: np.ndarray, name: str) -> None:
    if not np.allclose(saved.sort_values("frame")["mean"].to_numpy(), mean, rtol=1e-12, atol=1e-12):
        raise ValueError(f"{name} の観測平均が今回の平均と違う")


def load_predictions(means: dict) -> dict:
    """保存済みの予測。返り値：{(series, structure): {濃度: (seed, 600)}}。train は LOCO（10 seed）、10⁻⁷ は 4 濃度で学習（5 seed、主条件）。"""
    loco = pd.read_csv(os.path.join(STAGE_A_FOLDER, "predictions.csv"))
    check_prediction_table(loco, ["series", "structure", "concentration", "seed", "frame"], 10 * 10 * 4 * 600, "段階 A の predictions.csv")
    if sorted(loco.concentration.unique()) != TRAIN or loco.seed.nunique() != 10:
        raise ValueError("段階 A の predictions.csv の濃度・seed が想定と違う")
    final = pd.read_csv(os.path.join(STAGE_C_FOLDER, "predictions_minus7.csv"))
    final = final[(final.arm == "main") & final.series.isin(SERIES)]
    check_prediction_table(final, ["series", "structure", "seed", "frame"], 10 * 5 * 600, "段階 C の predictions_minus7.csv（主条件）")
    if final.seed.nunique() != 5:
        raise ValueError("段階 C の predictions_minus7.csv の seed が 5 個でない")
    out = {}
    for key, part in loco.groupby(["series", "structure"]):
        out[key] = {c: rows.sort_values(["seed", "frame"]).prediction.to_numpy().reshape(10, 600) for c, rows in part.groupby("concentration")}
    for key, part in final.groupby(["series", "structure"]):
        out[key][TEST] = part.sort_values(["seed", "frame"]).prediction.to_numpy().reshape(5, 600)
    observed = pd.read_csv(os.path.join(STAGE_A_FOLDER, "observed.csv"))
    for c in TRAIN:
        check_saved_mean(observed[observed.concentration == c], means[c], f"段階 A の observed.csv（{c:g}）")
    check_saved_mean(pd.read_csv(os.path.join(STAGE_C_FOLDER, "observed_minus7.csv")), means[TEST], "段階 C の observed_minus7.csv")
    return out


# ---------------------------------------------------------------- 特徴
def half_width(trace: np.ndarray, top: int) -> tuple:
    """山の高さの半分を超えている、山を含む連続区間の長さ [s]。返り値：(値, 算出不能の理由, 右端が山の窓を越えたか)。"""
    if not trace[top] > 0:
        return np.nan, "not_positive", False
    above = trace > trace[top] / 2
    left, right = top, top
    while left > 0 and above[left - 1]:
        left -= 1
    while right < len(trace) - 1 and above[right + 1]:
        right += 1
    if left < STIM_START:
        return np.nan, "starts_before_stimulus", False
    if right == LAST:
        return np.nan, "reaches_record_end", False
    return (right - left + 1) / FS, "", right >= PEAK.stop


def features(waves: np.ndarray) -> pd.DataFrame:
    """波形 (m, 600) → 特徴の表（m 行）。山の高さ・時刻・半値幅・面積・帰無の窓の最大。"""
    top = PEAK.start + np.argmax(waves[:, PEAK], axis=1)
    widths = [half_width(w, k) for w, k in zip(waves, top)]
    return pd.DataFrame(dict(
        height=waves[np.arange(len(waves)), top], time=top / FS, peak_frame=top,
        half_width=[w[0] for w in widths], half_width_reason=[w[1] for w in widths], half_width_beyond_window=[w[2] for w in widths],
        area=waves[:, PEAK].sum(axis=1) / FS, peak_at_window_edge=(top == PEAK.start) | (top == PEAK.stop - 1),
        null_height=waves[:, NULL].max(axis=1)))


def record_features(traces: dict) -> pd.DataFrame:
    """B：記録列ごとの特徴。比は分子・分母と一緒に持つ。刺激前の SD が 0 なら比は算出不能（NaN、理由を記録）。"""
    parts = []
    for c in CONCENTRATIONS:
        table = features(traces[c])
        table.insert(0, "record", np.arange(len(table)))
        table.insert(0, "concentration", c)
        table["pre_sd"] = traces[c][:, PRE].std(axis=1, ddof=1)
        table["ratio_reason"] = np.where(table.pre_sd > 0, "", "pre_sd_zero")
        denominator = table.pre_sd.where(table.pre_sd > 0)
        table["height_over_pre_sd"] = table.height / denominator
        table["area_over_pre_sd_s"] = table.area / denominator
        table["null_height_over_pre_sd"] = table.null_height / denominator
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def quantile_row(values: np.ndarray) -> dict:
    """分布の要約（NaN は除き、その割合を残す）。"""
    values = np.asarray(values, float)
    ok = values[np.isfinite(values)]
    if len(ok) == 0:
        return dict(q025=np.nan, median=np.nan, q975=np.nan, minimum=np.nan, maximum=np.nan, share_uncomputable=1.0)
    lo, mid, hi = np.quantile(ok, QUANTILES)
    return dict(q025=lo, median=mid, q975=hi, minimum=ok.min(), maximum=ok.max(), share_uncomputable=1 - len(ok) / len(values))


# ---------------------------------------------------------------- A：平均波形の安定性
def bootstrap_means(records: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """記録列 (n, 600) を n 本ずつ復元抽出した平均波形 (N_BOOT, 600)。"""
    index = rng.integers(0, len(records), (N_BOOT, len(records)))
    return np.concatenate([records[chunk].mean(axis=1) for chunk in np.array_split(index, 20)])


def leave_one_out(records: np.ndarray) -> np.ndarray:
    """1 本ずつ除いた平均波形 (n, 600)。"""
    return (records.sum(axis=0) - records) / (len(records) - 1)


def subset_means(records: np.ndarray, size: int) -> np.ndarray:
    """size 本を選ぶ全組合せの平均波形 (組合せ数, 600)。"""
    index = np.array(list(itertools.combinations(range(len(records)), size)))
    return np.concatenate([records[chunk].mean(axis=1) for chunk in np.array_split(index, 20)])


def mean_summary(traces: dict, boot_features: dict, loo_features: dict, records: pd.DataFrame) -> pd.DataFrame:
    """濃度 × 特徴：全記録列の平均波形の値、中央値の波形の値、復元抽出の分布、1 記録除外の範囲、記録列ごとの値の範囲。"""
    rows = []
    for c in CONCENTRATIONS:
        full = features(traces[c].mean(axis=0)[None]).iloc[0]
        median_wave = features(np.median(traces[c], axis=0)[None]).iloc[0]
        per_record = records[records.concentration == c]
        for name in FEATURES:
            boot = quantile_row(boot_features[c][name])
            loo = quantile_row(loo_features[c][name])
            rec = quantile_row(per_record[name])
            rows.append(dict(concentration=c, n_records=len(traces[c]), feature=name, mean_waveform=full[name], median_waveform=median_wave[name],
                             boot_q025=boot["q025"], boot_median=boot["median"], boot_q975=boot["q975"],
                             boot_share_uncomputable=boot["share_uncomputable"],
                             leave_one_out_min=loo["minimum"], leave_one_out_max=loo["maximum"], leave_one_out_uncomputable=loo["share_uncomputable"],
                             records_min=rec["minimum"], records_median=rec["median"], records_max=rec["maximum"],
                             records_share_uncomputable=rec["share_uncomputable"]))
        for name in ["peak_at_window_edge", "half_width_beyond_window"]:
            rows.append(dict(concentration=c, n_records=len(traces[c]), feature="share_" + name, mean_waveform=float(full[name]),
                             boot_median=boot_features[c][name].mean(), records_median=per_record[name].mean()))
    return pd.DataFrame(rows)


def subset_summary(subset_features: dict) -> pd.DataFrame:
    """8 本にそろえたときの分布（区間ではない）。"""
    rows = []
    for c, table in subset_features.items():
        for name in FEATURES:
            rows.append(dict(concentration=c, feature=name, n_combinations=len(table), **quantile_row(table[name])))
    return pd.DataFrame(rows)


def concentration_differences(traces: dict, boot_features: dict, loo_features: dict, subset_features: dict) -> pd.DataFrame:
    """問い 3：10⁻⁶ − 他の濃度の、平均波形の特徴の差。全記録列の復元抽出（主）、8 本にそろえた感度、10⁻⁶ の 1 記録除外。"""
    full = {c: features(traces[c].mean(axis=0)[None]).iloc[0] for c in CONCENTRATIONS}
    rows = []
    for other in [c for c in CONCENTRATIONS if c != TARGET]:
        role = "重点（事前指定）" if other == PRIMARY_OTHER else "補助"
        for name in FEATURES:
            base = dict(target=TARGET, other=other, role=role, feature=name, full_difference=full[TARGET][name] - full[other][name])
            diff = boot_features[TARGET][name].to_numpy() - boot_features[other][name].to_numpy()
            rows.append(dict(base, kind="bootstrap_all_records", n=N_BOOT, share_positive=float(np.mean(diff[np.isfinite(diff)] > 0)),
                             **quantile_row(diff)))
            loo = loo_features[TARGET][name].to_numpy() - full[other][name]
            rows.append(dict(base, kind="leave_one_out_of_target", n=len(loo), **quantile_row(loo)))
            if other in subset_features:
                sub = full[TARGET][name] - subset_features[other][name].to_numpy()
                rows.append(dict(base, kind="subset8_of_other", n=len(sub), share_positive=float(np.mean(sub[np.isfinite(sub)] > 0)),
                                 **quantile_row(sub)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C：振幅と形状
def rms(x: np.ndarray, window: slice) -> np.ndarray:
    return np.sqrt(np.mean(x[..., window] ** 2, axis=-1))


def normalize(waves: np.ndarray, how: str) -> np.ndarray:
    """波形 (m, 600) の振幅をそろえる。none：そのまま、rms_window：評価窓の RMS で割る、peak_height：山の高さで割る（≤ 0 は NaN）。"""
    if how == "none":
        return waves
    if how == "rms_window":
        scale = rms(waves, PHASES["window"])
        if (scale == 0).any():
            raise ValueError("評価窓の RMS が 0 の波形がある")
        return waves / scale[:, None]
    if how == "peak_height":
        scale = waves[:, PEAK].max(axis=1)
        return waves / np.where(scale > 0, scale, np.nan)[:, None]
    raise ValueError(f"知らない正規化: {how}")


def shape_differences(traces: dict, boot: dict, a_floor: float) -> pd.DataFrame:
    """10⁻⁶ − 他の濃度の平均波形の差の RMS（局面別）。元の尺度と 2 種類の正規化。復元抽出は 2 濃度を独立に行う。"""
    means = {c: traces[c].mean(axis=0)[None] for c in CONCENTRATIONS}
    u = {c: traces[c].var(axis=0, ddof=1) / len(traces[c]) for c in CONCENTRATIONS}
    rows = []
    for how in ["none", "rms_window", "peak_height"]:
        for other in [c for c in CONCENTRATIONS if c != TARGET]:
            full = normalize(means[TARGET], how) - normalize(means[other], how)
            resampled = normalize(boot[TARGET], how) - normalize(boot[other], how)
            for phase, window in PHASES.items():
                row = dict(normalization=how, target=TARGET, other=other, phase=phase, full_rms_difference=float(rms(full, window)[0]),
                           other_rms_window=float(rms(means[other], PHASES["window"])[0]),
                           other_rms_below_a_floor=bool(rms(means[other], PHASES["window"])[0] < a_floor))
                if how == "none":
                    row["sampling_only_reference"] = float(np.sqrt(np.mean(u[TARGET][window] + u[other][window])))
                rows.append(dict(row, **{"boot_" + k: v for k, v in quantile_row(rms(resampled, window)).items()}))
    return pd.DataFrame(rows)


def simplex_fit(basis: np.ndarray, target: np.ndarray) -> np.ndarray:
    """min ‖target − basis·a‖²、a ≥ 0、Σa = 1。使う列の組を列挙し、総和 1 の最小二乗が非負になるものの中で誤差が最小のもの。"""
    best, best_error = None, np.inf
    k = basis.shape[1]
    for size in range(1, k + 1):
        for support in itertools.combinations(range(k), size):
            b = basis[:, support]
            kkt = np.block([[2 * b.T @ b, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])
            a = np.linalg.solve(kkt, np.append(2 * b.T @ target, 1.0))[:size]
            error = float(np.sum((target - b @ a) ** 2))
            if (a >= 0).all() and error < best_error:
                best, best_error = np.zeros(k), error
                best[list(support)] = a
    if best is None:
        raise ValueError("単体の上の解が見つからない")
    return best


def mixture_coefficients(means: dict, others: list) -> dict:
    """10⁻⁶ の平均を、others の濃度の平均で近似する係数（評価窓、切片なし）。{方式: 係数}"""
    window = PHASES["window"]
    basis = np.column_stack([means[c][window] for c in others])
    target = means[TARGET][window]
    return dict(simplex=simplex_fit(basis, target), free=np.linalg.lstsq(basis, target, rcond=None)[0])


def mixture_tables(traces: dict) -> tuple:
    """混合の係数・誤差の表と、再構成・残差の波形の表。

    基底は 2 通り：train3（10⁻⁹・10⁻⁸・10⁻⁵。LOCO で使える濃度）と all4（10⁻⁷ を加えたもの）。10⁻⁶ を 1 本ずつ除いたときの係数も入れる。
    """
    means = {c: traces[c].mean(axis=0) for c in CONCENTRATIONS}
    bases = dict(train3=[c for c in TRAIN if c != TARGET], all4=[c for c in CONCENTRATIONS if c != TARGET])
    cases = [("all_records", means)] + [(f"without_record_{i}", {**means, TARGET: wave}) for i, wave in enumerate(leave_one_out(traces[TARGET]))]
    rows, waves = [], [pd.DataFrame(dict(frame=np.arange(600), time_s=np.arange(600) / FS, observed_target=means[TARGET]))]
    for basis_name, others in bases.items():
        basis_all = np.column_stack([means[c] for c in others])
        condition = float(np.linalg.cond(basis_all[PHASES["window"]]))
        for case, case_means in cases:
            for method, a in mixture_coefficients(case_means, others).items():
                fitted = basis_all @ a
                residual = case_means[TARGET] - fitted
                row = dict(basis=basis_name, case=case, method=method, basis_condition_number=condition, sum_coefficients=float(a.sum()),
                           sum_abs_coefficients=float(np.abs(a).sum()))
                row.update({f"coef_c{c:g}": float(v) for c, v in zip(others, a)})
                row.update({f"rmse_{phase}": float(rms(residual, window)) for phase, window in PHASES.items()})
                row.update({f"target_rms_{phase}": float(rms(case_means[TARGET], window)) for phase, window in PHASES.items()})
                row["fitted_peak_height"] = float(fitted[PEAK].max())
                row["target_peak_height"] = float(case_means[TARGET][PEAK].max())
                rows.append(row)
                if case == "all_records":
                    waves.append(pd.DataFrame({f"fitted_{method}_{basis_name}": fitted, f"residual_{method}_{basis_name}": residual}))
    return pd.DataFrame(rows), pd.concat(waves, axis=1)


def aligned_mean(records: np.ndarray, window: slice) -> tuple:
    """各記録列の window の中の最大のフレームを、その中央値（切り捨て）へ整数フレームずらして平均する。

    返り値：そろえた平均 (600,)（全記録列がそろわないフレームは NaN）、移動量 (n,)。
    """
    top = window.start + np.argmax(records[:, window], axis=1)
    shift = int(np.floor(np.median(top))) - top
    shifted = np.full(records.shape, np.nan)
    for i, s in enumerate(shift):
        if s >= 0:
            shifted[i, s:] = records[i, :600 - s]
        else:
            shifted[i, :600 + s] = records[i, -s:]
    return np.where(np.isfinite(shifted).all(axis=0), shifted.mean(axis=0), np.nan), shift


def alignment_tables(traces: dict) -> tuple:
    """C 補助 2：山の窓と、帰無の窓（刺激前）で、同じ時刻合わせをしたときの平均の最大。"""
    rows, shifts, waves = [], [], {}
    for c in CONCENTRATIONS:
        plain = traces[c].mean(axis=0)
        for name, window in [("peak_window", PEAK), ("null_window", NULL)]:
            aligned, shift = aligned_mean(traces[c], window)
            valid = np.flatnonzero(np.isfinite(aligned))
            top_plain = window.start + int(np.argmax(plain[window]))
            top_aligned = window.start + int(np.argmax(aligned[window]))
            row = dict(concentration=c, window=name, n_records=len(traces[c]), unaligned_height=plain[top_plain], aligned_height=aligned[top_aligned],
                       height_gain=aligned[top_aligned] - plain[top_plain], shift_min_frames=int(shift.min()), shift_max_frames=int(shift.max()),
                       shift_sd_s=float(shift.std(ddof=1) / FS), valid_first_frame=int(valid.min()), valid_last_frame=int(valid.max()))
            if name == "peak_window":
                row["unaligned_half_width"], row["unaligned_half_width_reason"], _ = half_width(plain, top_plain)
                row["aligned_half_width"], row["aligned_half_width_reason"], _ = half_width(aligned, top_aligned)
                waves[c] = (plain, aligned)
            rows.append(row)
            shifts += [dict(concentration=c, window=name, record=i, shift_frames=int(s)) for i, s in enumerate(shift)]
    return pd.DataFrame(rows), pd.DataFrame(shifts), waves


# ---------------------------------------------------------------- D：固定予測の誤差
def other_train(c: float) -> list:
    """濃度 c の参照予測に使う濃度：c 以外の train の濃度（train なら 3 つ、10⁻⁷ なら 4 つ）。"""
    return [o for o in TRAIN if o != c]


def reference_waves(traces: dict, c: float) -> dict:
    """濃度 c を使わない参照予測 (600,)。10⁻⁷ には、隣の 2 濃度（10⁻⁸・10⁻⁶）の平均も加える（v_final_eval と同じ）。"""
    others = other_train(c)
    out = dict(zero=np.zeros(600), others_equal_weight=np.mean([traces[o].mean(axis=0) for o in others], axis=0),
               others_record_weight=np.concatenate([traces[o] for o in others]).mean(axis=0))
    if c == TEST:
        out["adjacent_equal_weight"] = (traces[-8.0].mean(axis=0) + traces[-6.0].mean(axis=0)) / 2
    return out


def phase_rmse(prediction: np.ndarray, target: np.ndarray) -> dict:
    """予測 (..., 600) と目標 (..., 600) の局面別 RMSE（先頭の軸はブロードキャスト）。"""
    squared = (prediction - target) ** 2
    return {phase: np.sqrt(squared[..., window].mean(axis=-1)) for phase, window in PHASES.items()}


def boot_rmse_seedwise(prediction: np.ndarray, boot_mean: np.ndarray) -> dict:
    """seed ごとの予測 (seed, 600) と、復元抽出した観測平均 (N_BOOT, 600) の RMSE を、seed で平均したもの。{局面: (N_BOOT,)}"""
    parts = [phase_rmse(prediction[None], chunk[:, None]) for chunk in np.array_split(boot_mean, 10)]
    return {phase: np.concatenate([p[phase].mean(axis=1) for p in parts]) for phase in PHASES}


def prediction_kind(c: float) -> str:
    return "trained_on_4_train_concentrations" if c == TEST else "loco_held_out"


def error_tables(traces: dict, boot: dict, predictions: dict) -> tuple:
    """D：予測者 × 濃度 × 局面の RMSE と、モデル − 参照の差。予測と参照は固定し、観測平均だけを復元抽出する。"""
    errors, differences = [], []
    for c in CONCENTRATIONS:
        mean = traces[c].mean(axis=0)
        u = {phase: float(np.sqrt(np.mean(traces[c].var(axis=0, ddof=1)[window] / len(traces[c])))) for phase, window in PHASES.items()}
        base = dict(concentration=c, n_records=len(traces[c]), prediction_kind=prediction_kind(c))
        references = reference_waves(traces, c)
        ref_full = {name: phase_rmse(wave, mean) for name, wave in references.items()}
        ref_boot = {name: phase_rmse(wave[None], boot[c]) for name, wave in references.items()}
        for name in references:
            for phase in PHASES:
                errors.append(dict(base, series="reference", structure=name, predictor=name, phase=phase, u_w=u[phase],
                                   rmse=float(ref_full[name][phase]), **{"boot_" + k: v for k, v in quantile_row(ref_boot[name][phase]).items()}))
        resampled_reference = phase_rmse(np.mean([boot[o] for o in other_train(c)], axis=0), boot[c])
        for phase in PHASES:
            errors.append(dict(base, series="reference", structure="others_equal_weight_resampled", predictor="others_equal_weight_resampled",
                               phase=phase, u_w=u[phase], **{"boot_" + k: v for k, v in quantile_row(resampled_reference[phase]).items()}))
        for (series, structure), by_concentration in predictions.items():
            waves = by_concentration[c]
            seedwise = {phase: float(v.mean()) for phase, v in phase_rmse(waves, mean).items()}
            seed_mean_wave = phase_rmse(waves.mean(axis=0), mean)
            model_boot = boot_rmse_seedwise(waves, boot[c])
            for phase in PHASES:
                errors.append(dict(base, series=series, structure=structure, predictor="model", n_seeds=len(waves), phase=phase, u_w=u[phase],
                                   rmse=seedwise[phase], rmse_of_seed_mean_waveform=float(seed_mean_wave[phase]),
                                   **{"boot_" + k: v for k, v in quantile_row(model_boot[phase]).items()}))
                for name in references:
                    diff = model_boot[phase] - ref_boot[name][phase]
                    row = quantile_row(diff)
                    differences.append(dict(base, series=series, structure=structure, reference=name, phase=phase,
                                            full_difference=seedwise[phase] - float(ref_full[name][phase]),
                                            boot_q025=row["q025"], boot_median=row["median"], boot_q975=row["q975"],
                                            share_model_smaller=float(np.mean(diff < 0))))
    return pd.DataFrame(errors), pd.DataFrame(differences)


def peak_differences(traces: dict, boot_features: dict, loo_features: dict, predictions: dict) -> pd.DataFrame:
    """問い 2：観測平均の山 − 固定予測の山（高さ・時刻）。観測は復元抽出、予測は固定。主は seed ごとの山の平均、補助は seed 平均の波形の山。"""
    rows = []
    for c in CONCENTRATIONS:
        observed = features(traces[c].mean(axis=0)[None]).iloc[0]
        for (series, structure), by_concentration in predictions.items():
            per_seed = features(by_concentration[c])
            of_mean_wave = features(by_concentration[c].mean(axis=0)[None]).iloc[0]
            for name in ["height", "time"]:
                predicted = float(per_seed[name].mean())
                boot = quantile_row(boot_features[c][name] - predicted)
                loo = quantile_row(loo_features[c][name] - predicted)
                rows.append(dict(series=series, structure=structure, concentration=c, n_records=len(traces[c]), prediction_kind=prediction_kind(c),
                                 feature=name, observed_mean_waveform=observed[name], predicted_seedwise_mean=predicted,
                                 predicted_seed_min=float(per_seed[name].min()), predicted_seed_max=float(per_seed[name].max()),
                                 predicted_of_seed_mean_waveform=float(of_mean_wave[name]),
                                 full_difference=observed[name] - predicted, boot_q025=boot["q025"], boot_median=boot["median"], boot_q975=boot["q975"],
                                 leave_one_out_min=loo["minimum"], leave_one_out_max=loo["maximum"],
                                 full_difference_seed_mean_waveform=observed[name] - float(of_mean_wave[name])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 既存の結果との照合
def reproduction_table(raw: dict, traces: dict, predictions: dict, errors: pd.DataFrame, a_floor: float) -> pd.DataFrame:
    """既存の値との照合。合わなければ止まる（相対差 1e-9）。raw：基準補正なしの記録列 {濃度: (n, 600)}。"""
    rows = []
    saved = pd.read_csv(PEAK_SUMMARY).set_index("log10_c")
    for c in TRAIN:
        loo = features(leave_one_out(raw[c]))
        mean = features(raw[c].mean(axis=0)[None]).iloc[0]
        for name, value in [("mean_peak", mean.height), ("mean_peak_time", mean.time), ("leave_one_out_peak_min", loo.height.min()),
                            ("leave_one_out_peak_max", loo.height.max())]:
            rows.append(dict(source="peak_summary.csv（基準補正なし）", concentration=c, quantity=name, saved=saved.loc[c, name], recomputed=value))
    denominators = {c: max(float(rms(traces[c].mean(axis=0), PHASES["window"])), a_floor) for c in CONCENTRATIONS}
    model = errors[(errors.predictor == "model") & (errors.phase == "window")].set_index(["series", "structure", "concentration"])
    for _, row in pd.read_csv(BREAKDOWN).iterrows():
        rmse = model.loc[(row.series, row.structure, row.concentration), "rmse"]
        source = f"breakdown.csv {row.series} {row.structure}"
        rows.append(dict(source=source, concentration=row.concentration, quantity="rmse", saved=row.rmse, recomputed=rmse))
        rows.append(dict(source=source, concentration=row.concentration, quantity="n0", saved=row.n0, recomputed=rmse / denominators[row.concentration]))
    final = pd.read_csv(os.path.join(STAGE_C_FOLDER, "reproduction.csv"))
    final = final[(final.kind == "model") & (final.arm == "main")].sort_values(["series", "structure", "seed"])
    for (series, structure), part in final.groupby(["series", "structure"]):
        per_seed = phase_rmse(predictions[(series, structure)][TEST], traces[TEST].mean(axis=0))["window"] / denominators[TEST]
        for seed, saved_n0, value in zip(part.seed, part.n0_recorded, per_seed):
            rows.append(dict(source=f"段階 C reproduction.csv {series} {structure} seed {seed}", concentration=TEST, quantity="n0",
                             saved=saved_n0, recomputed=value))
    table = pd.DataFrame(rows)
    table["relative_difference"] = (table.recomputed - table.saved).abs() / table.saved.abs().clip(lower=1e-12)
    if (table.relative_difference > 1e-9).any():
        raise ValueError(f"既存の値と合わない:\n{table[table.relative_difference > 1e-9]}")
    return table


# ---------------------------------------------------------------- 図（文字は英語）
def stimulus_band(ax):
    ax.axvspan(10, 20, color="#f2e6a6", alpha=0.35, lw=0)
    ax.axvspan(PEAK.start / FS, PEAK.stop / FS, color="#e0b0b0", alpha=0.25, lw=0)


def panel_title(c: float) -> str:
    return f"{LABEL[c]} (n = {N_RECORDS[c]} recordings{', test' if c == TEST else ''})"


def figure_records(plt, folder, traces):
    t = np.arange(600) / FS
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.4))
    for j, c in enumerate(CONCENTRATIONS):
        for row, limits in enumerate([(0, 30), (9, 15)]):
            ax = axes[row, j]
            stimulus_band(ax)
            ax.plot(t, traces[c].T, lw=0.5, alpha=0.6, color=COLOR[c])
            ax.plot(t, traces[c].mean(axis=0), color="k", lw=1.8, label="mean")
            ax.plot(t, np.median(traces[c], axis=0), color="k", lw=1.0, ls="--", label="median")
            ax.set_xlim(*limits)
            ax.set_xlabel("time [s]")
        axes[0, j].set_title(panel_title(c), fontsize=10)
    axes[0, 0].set_ylabel("V [%dF/F0], baseline-corrected")
    axes[1, 0].set_ylabel("V [%dF/F0], zoom 9-15 s")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Individual recordings (thin lines) with mean and median. Yellow: stimulus 10-20 s. Red: peak window 10-14 s. No smoothing.", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "records_waveforms.png"), dpi=150)
    plt.close(fig)


def figure_mean_stability(plt, folder, traces, boot_features, loo_features, subset_features, records):
    titles = dict(height="peak height [%dF/F0]", time="peak time [s]", half_width="half-width [s]", area="area 10-14 s [%dF/F0 s]",
                  null_height="max in null window (pre-stimulus 5-9 s) [%dF/F0]")
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.8))
    for ax, name in zip(axes, FEATURES):
        for j, c in enumerate(CONCENTRATIONS):
            boot = boot_features[c][name].dropna()
            if len(boot):
                part = ax.violinplot(boot, positions=[j - 0.2], widths=0.32, showextrema=False)
                part["bodies"][0].set(facecolor=COLOR[c], alpha=0.45)
            if c in subset_features:
                part = ax.violinplot(subset_features[c][name].dropna(), positions=[j + 0.2], widths=0.32, showextrema=False)
                part["bodies"][0].set(facecolor="none", edgecolor=COLOR[c], alpha=1.0, linestyle="--")
            loo = loo_features[c][name].dropna()
            ax.scatter(np.full(len(loo), j - 0.2), loo, s=14, color="k", zorder=3, marker="_")
            ax.scatter([j - 0.2], [features(traces[c].mean(axis=0)[None])[name].iloc[0]], s=40, color="k", zorder=4, marker="D")
            rec = records[records.concentration == c][name].dropna()
            ax.scatter(np.full(len(rec), j) + 0.42, rec, s=10, color=COLOR[c], alpha=0.8, zorder=3, marker="o", facecolors="none")
        ax.set_xticks(range(len(CONCENTRATIONS)), [LABEL[c] for c in CONCENTRATIONS])
        ax.set_title(titles[name], fontsize=9)
    fig.suptitle("Features of the mean waveform. Filled: bootstrap over recordings (10,000 resamples). Diamond: all recordings. Bars: leave-one-recording-out. "
                 "Dashed outline: all 8-of-16 subsets (not an interval).\nOpen circles: features of individual recordings (a different statistic).",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "mean_waveform_stability.png"), dpi=150)
    plt.close(fig)


def figure_record_features(plt, folder, records):
    columns = dict(height="peak height [%dF/F0]", null_height="max in null window [%dF/F0]", time="peak time [s]", half_width="half-width [s]",
                   area="area 10-14 s [%dF/F0 s]", pre_sd="pre-stimulus SD [%dF/F0]", height_over_pre_sd="peak height / pre-stimulus SD",
                   null_height_over_pre_sd="null-window max / pre-stimulus SD")
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8))
    for ax, (name, title) in zip(axes.ravel(), columns.items()):
        for j, c in enumerate(CONCENTRATIONS):
            values = np.sort(records[records.concentration == c][name].dropna().to_numpy())
            if len(values):
                ax.scatter(j + np.linspace(-0.18, 0.18, len(values)), values, s=16, color=COLOR[c])
                ax.plot([j - 0.25, j + 0.25], [np.median(values)] * 2, color="k", lw=1.2)
        ax.set_xticks(range(len(CONCENTRATIONS)), [LABEL[c] for c in CONCENTRATIONS])
        ax.set_title(title, fontsize=9)
    fig.suptitle("Features of individual recordings (dots) and their median (bar). Half-widths that could not be computed are not drawn (see CSV).", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "record_features.png"), dpi=150)
    plt.close(fig)


def figure_shapes(plt, folder, traces):
    t = np.arange(600) / FS
    means = {c: traces[c].mean(axis=0)[None] for c in CONCENTRATIONS}
    titles = dict(none="original scale (baseline-corrected)", rms_window="divided by RMS over evaluation window 10-30 s",
                  peak_height="divided by peak height (auxiliary)")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for j, how in enumerate(titles):
        for row, limits in enumerate([(8, 30), (9.5, 15)]):
            ax = axes[row, j]
            stimulus_band(ax)
            for c in CONCENTRATIONS:
                ax.plot(t, normalize(means[c], how)[0], color=COLOR[c], lw=1.3, label=LABEL[c], alpha=0.5 if c == -9.0 and how != "none" else 1)
            ax.set_xlim(*limits)
            ax.set_xlabel("time [s]")
        axes[0, j].set_title(titles[how], fontsize=10)
    for ax in axes[:, 1:].ravel():
        ax.set_ylim(-3, 6)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Mean waveform per concentration. {LABEL[-9.0]} has a small RMS, so normalization amplifies its fluctuations "
                 "(drawn faint; y-axis clipped to -3..6).", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "shape_comparison.png"), dpi=150)
    plt.close(fig)


def figure_mixture(plt, folder, waves, mixture):
    t = waves.time_s
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.8), sharex="col")
    styles = [("simplex", "train3", "#d98000", "-", "non-negative, sum 1 (3 train conc.)"), ("free", "train3", "#7a4fc0", "-", "unconstrained (3 train conc.)"),
              ("simplex", "all4", "#d98000", "--", f"non-negative, sum 1 (+ {LABEL[TEST]})"), ("free", "all4", "#7a4fc0", "--", f"unconstrained (+ {LABEL[TEST]})")]
    for j, limits in enumerate([(8, 30), (9.5, 15)]):
        for ax in axes[:, j]:
            stimulus_band(ax)
            ax.set_xlim(*limits)
        axes[0, j].plot(t, waves.observed_target, color="k", lw=1.6, label=f"observed mean, {LABEL[TARGET]}")
        for method, basis, color, line, name in styles:
            axes[0, j].plot(t, waves[f"fitted_{method}_{basis}"], color=color, ls=line, lw=1.2, label=name)
            axes[1, j].plot(t, waves[f"residual_{method}_{basis}"], color=color, ls=line, lw=1.0, label=name)
        axes[1, j].axhline(0, color="0.5", lw=0.6)
        axes[1, j].set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    axes[0, 0].set_ylabel("V [%dF/F0]")
    axes[1, 0].set_ylabel("observed - mixture")
    fig.suptitle(f"Mean waveform at {LABEL[TARGET]} approximated by a mixture of the mean waveforms of the other concentrations "
                 "(fit on 10-30 s, no intercept).\nPost-hoc descriptive diagnostic, not a prediction.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "mixture_fit.png"), dpi=150)
    plt.close(fig)


def figure_alignment(plt, folder, alignment_waves, alignment):
    t = np.arange(600) / FS
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.0))
    for ax, c in zip(axes, CONCENTRATIONS):
        plain, aligned = alignment_waves[c]
        stimulus_band(ax)
        ax.plot(t, plain, color="k", lw=1.4, label="mean, not aligned")
        ax.plot(t, aligned, color=COLOR[c], lw=1.4, label="mean after aligning peak times")
        rows = alignment[alignment.concentration == c].set_index("window")
        ax.set_title(f"{LABEL[c]}: peak gain {rows.loc['peak_window', 'height_gain']:+.2f}\n"
                     f"null (pre-stimulus window) gain {rows.loc['null_window', 'height_gain']:+.2f}", fontsize=9)
        ax.set_xlim(9, 16)
        ax.set_xlabel("time [s]")
    axes[0].legend(fontsize=7.5, frameon=False)
    axes[0].set_ylabel("V [%dF/F0]")
    fig.suptitle("Diagnostic only: mean after aligning each recording's peak time. Aligning noise maxima alone also raises the peak (null gain). "
                 "Sharpness after alignment is not evidence of reproducibility.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "peak_alignment.png"), dpi=150)
    plt.close(fig)


def figure_errors(plt, folder, errors, series):
    phases = list(PHASE_LABEL)
    references = [("zero", "x", "0.4", "zero prediction"), ("others_equal_weight", "s", "#d98000", "mean of other train conc. (equal weight per conc.)"),
                  ("others_record_weight", "^", "#2a9d8f", "mean of other train conc. (weighted by recordings)")]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.8))
    for ax, c in zip(axes, CONCENTRATIONS):
        part = errors[errors.concentration == c]
        for p, phase in enumerate(phases):
            rows = part[part.phase == phase]
            model = rows[(rows.series == series) & (rows.predictor == "model")].set_index("structure").loc[STRUCTURES]
            x = p + np.linspace(-0.3, 0.3, len(STRUCTURES))
            ax.errorbar(x, model.boot_median, yerr=[model.boot_median - model.boot_q025, model.boot_q975 - model.boot_median], fmt="none",
                        ecolor="#4b3f86", lw=1, zorder=2)
            ax.scatter(x, model.rmse, s=22, color="#4b3f86", zorder=3, label="model (5 structures)" if p == 0 else None)
            for name, marker, color, text in references:
                ax.scatter([p + 0.42], [rows[rows.predictor == name].rmse.iloc[0]], marker=marker, s=30, color=color, zorder=3, label=text if p == 0 else None)
            ax.plot([p - 0.45, p + 0.5], [rows.u_w.iloc[0]] * 2, color="k", lw=1.2, ls=":", label="U_W (reference scale only)" if p == 0 else None)
        ax.set_xticks(range(len(phases)), [PHASE_LABEL[p] for p in phases], fontsize=8)
        kind = "fit on 4 train conc., 5 seeds" if c == TEST else "held out (LOCO), 10 seeds"
        ax.set_title(f"{panel_title(c)}\n{kind}", fontsize=9)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("RMSE to observed mean [%dF/F0]")
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"RMSE of fixed predictions by phase (search range: {series}). Descriptive only: these concentrations were already used or seen, "
                 "so this is not an independent performance estimate.\nDots: RMSE to the mean of all recordings (per-seed RMSE, averaged over seeds). "
                 "Bars: 95% range over bootstrap resamples of recordings. Seeds do not count as recordings.", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"prediction_errors_{series}.png"), dpi=150)
    plt.close(fig)


def figure_peak_differences(plt, folder, peaks, series):
    part = peaks[(peaks.series == series) & (peaks.feature == "height")]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.1))
    for ax, c in zip(axes, CONCENTRATIONS):
        rows = part[part.concentration == c].set_index("structure").loc[STRUCTURES]
        x = np.arange(len(STRUCTURES))
        ax.errorbar(x, rows.boot_median, yerr=[rows.boot_median - rows.boot_q025, rows.boot_q975 - rows.boot_median], fmt="none", ecolor=COLOR[c], lw=1.4)
        ax.vlines(x + 0.18, rows.leave_one_out_min, rows.leave_one_out_max, color="k", lw=1.2)
        ax.scatter(x, rows.full_difference, s=28, color=COLOR[c], zorder=3)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_xticks(x, STRUCTURES, fontsize=7.5, rotation=20)
        ax.set_title(f"{panel_title(c)}\nobserved mean peak {rows.observed_mean_waveform.iloc[0]:.2f}", fontsize=9)
    axes[0].set_ylabel("observed mean peak - predicted peak [%dF/F0]")
    fig.suptitle(f"Peak height difference (search range: {series}). Dots: all recordings. Colored bars: 95% range over bootstrap resamples of recordings. "
                 "Black bars: leave-one-recording-out.\nPredictions are fixed (mean of per-seed peaks).", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"peak_height_difference_{series}.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def bootstrap_all(traces: dict) -> dict:
    """濃度ごとの復元抽出の平均波形。乱数は SeedSequence(SEED) の子を、train 4 濃度に 0〜3 番（前の実行と同じ）、10⁻⁷ に 4 番。"""
    children = np.random.SeedSequence(SEED).spawn(len(CONCENTRATIONS))
    order = TRAIN + [TEST]
    return {c: bootstrap_means(traces[c], np.random.default_rng(children[order.index(c)])) for c in CONCENTRATIONS}


def main():
    opened = watch_source_opens()
    with output.run_folder("v_peak_stability", "10⁻⁶ の初期の山の安定性と固定予測の誤差の記述（学習なし、10⁻⁷ を含む 5 濃度、図は英語）") as folder:
        figures = os.path.join(folder, "figures")
        os.makedirs(figures)
        voltage, log10_c, hashes = load_records()
        corrected = vm.baseline_correct(voltage)
        traces = {c: corrected[log10_c == c] for c in CONCENTRATIONS}
        raw = {c: voltage[log10_c == c] for c in CONCENTRATIONS}
        is_train = np.isin(log10_c, TRAIN)
        a_floor = vm.a_floor_from(voltage[is_train], log10_c[is_train])
        predictions = load_predictions({c: traces[c].mean(axis=0) for c in CONCENTRATIONS})

        boot = bootstrap_all(traces)
        boot_features = {c: features(boot[c]) for c in CONCENTRATIONS}
        loo_features = {c: features(leave_one_out(traces[c])) for c in CONCENTRATIONS}
        subset_features = {c: features(subset_means(traces[c], 8)) for c in CONCENTRATIONS if len(traces[c]) == 16}

        records = record_features(traces)
        records.to_csv(os.path.join(folder, "record_features.csv"), index=False)
        mean_summary(traces, boot_features, loo_features, records).to_csv(os.path.join(folder, "mean_bootstrap_summary.csv"), index=False)
        pd.concat([loo_features[c].assign(concentration=c, removed_record=np.arange(len(traces[c]))) for c in CONCENTRATIONS]).to_csv(
            os.path.join(folder, "leave_one_out.csv"), index=False)
        subset_summary(subset_features).to_csv(os.path.join(folder, "subset8_summary.csv"), index=False)
        concentration_differences(traces, boot_features, loo_features, subset_features).to_csv(
            os.path.join(folder, "concentration_differences.csv"), index=False)

        shape_differences(traces, boot, a_floor).to_csv(os.path.join(folder, "shape_differences.csv"), index=False)
        mixture, mixture_waves = mixture_tables(traces)
        mixture.to_csv(os.path.join(folder, "mixture_fit.csv"), index=False)
        mixture_waves.to_csv(os.path.join(folder, "mixture_waveforms.csv"), index=False)
        alignment, shifts, alignment_waves = alignment_tables(traces)
        alignment.to_csv(os.path.join(folder, "alignment.csv"), index=False)
        shifts.to_csv(os.path.join(folder, "alignment_shifts.csv"), index=False)

        errors, differences = error_tables(traces, boot, predictions)
        errors.to_csv(os.path.join(folder, "prediction_errors.csv"), index=False)
        differences.to_csv(os.path.join(folder, "prediction_error_differences.csv"), index=False)
        peaks = peak_differences(traces, boot_features, loo_features, predictions)
        peaks.to_csv(os.path.join(folder, "prediction_peak_differences.csv"), index=False)
        reproduction = reproduction_table(raw, traces, predictions, errors, a_floor)
        reproduction.to_csv(os.path.join(folder, "reproduction.csv"), index=False)

        plt = plot._pyplot()
        figure_records(plt, figures, traces)
        figure_mean_stability(plt, figures, traces, boot_features, loo_features, subset_features, records)
        figure_record_features(plt, figures, records)
        figure_shapes(plt, figures, traces)
        figure_mixture(plt, figures, mixture_waves, mixture)
        figure_alignment(plt, figures, alignment_waves, alignment)
        for series in SERIES:
            figure_errors(plt, figures, errors, series)
            figure_peak_differences(plt, figures, peaks, series)

        inputs = [os.path.join(STAGE_A_FOLDER, f) for f in ("predictions.csv", "observed.csv", "candidates_ledger.csv")] + [
            os.path.join(STAGE_C_FOLDER, f) for f in ("predictions_minus7.csv", "observed_minus7.csv", "reproduction.csv")] + [
            BREAKDOWN, PEAK_SUMMARY, "data/recordings.csv", "v_peak_stability.py", "v_metrics.py", "docs/v_peak_stability_plan.md"]
        info = dict(script="v_peak_stability.py", plan="docs/v_peak_stability_plan.md", seed=SEED, n_bootstrap=N_BOOT, bootstrap="percentile、記録列の復元抽出",
                    subset8_combinations={f"{c:g}": len(t) for c, t in subset_features.items()},
                    frames=dict(peak_window=[PEAK.start, PEAK.stop - 1], null_window=[NULL.start, NULL.stop - 1], pre=[0, 199],
                                phases={k: [v.start, v.stop - 1] for k, v in PHASES.items()}, time="frame / 20 s（記録の先頭が 0 s）"),
                    a_floor=a_floor, a_floor_from="train 4 濃度（10⁻⁷ は使わない）", n_records={f"{c:g}": len(traces[c]) for c in CONCENTRATIONS},
                    rms_window={f"{c:g}": float(rms(traces[c].mean(axis=0), PHASES["window"])) for c in CONCENTRATIONS},
                    predictions={"train": "段階 A の LOCO 予測（10 seed）", "-7": "段階 C の予測（train 4 濃度で学習、主条件、5 seed）"},
                    reproduction_max_relative_difference=float(reproduction.relative_difference.max()), reproduction_rows=len(reproduction),
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    input_sha256={p: data.file_sha256(p) for p in inputs}, source_sha256=hashes.to_dict("records"),
                    opened_source_files=sorted(set(opened)))
        with open(os.path.join(folder, "run_info.json"), "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print(folder)


if __name__ == "__main__":
    main()
