"""第 1 段：データに現れる性質の確認（docs/data_properties_plan.md 第 4 版、関門 2 承認 2026-12-07）。モデルを当てはめないデータの記述。

方針 C：分布の裾で「性質がある／ない」を判定しない。効果の大きさ・向き・参照の分布との関係・感度を記述する。
問い 1：応答の形の濃度依存（D₊ = 1 − cos）。問い 2：同じ濃度の中での V と Ca の記録間の共変動（列の対応を仮定した探索的な結果）。
問い 3：観測した信号の時間の前後関係（t50）。合成した変化に対する感度確認。設定は計画の 11 節。

読むもの：Fig1D の N2 64 記録（data/recordings.csv）、Fig5AB の N2 117 記録（data/fig5_refit_recordings.csv）。
配列：記録を束ねたものは (records, 600)、単位は %ΔF/F0。フレーム k の時刻は 0.05 k s。窓はすべて半開区間 [a, b)。

使い方（リポジトリの直下で）：
    python data_properties.py
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

import fig5_data
import v_ca_record_covariation as covariation
from awa_vca import data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder

FS = 20.0
N_FRAMES = 600
T = np.arange(N_FRAMES) / FS
PRE = slice(0, 200)
T_PRE = T[PRE].mean()
CONCENTRATIONS = [-9, -8, -7, -6, -5]
POOLED = [-8, -7, -6, -5]
PAIRS = [(-8, -7), (-7, -6), (-6, -5)]
PANEL_ORDER = ["Fig1D", "Fig5AB"]
SIGNALS = ["V", "Ca"]
BLEACH_MODES = ["median", "record"]          # Ca の褪色：パネルの傾きの中央値（主）／記録ごとの直線（感度）
STRENGTH_LIMITS = [2.0, 3.0, 5.0]
STRENGTH_MAIN = 3.0
SIGMAS = {"none": 0, "sigma0.1": 2, "sigma0.25": 5}   # フレーム
PEAK_SIGMA = 5
AMPLITUDE_FACTOR = 3.0
N_RESAMPLE = 2000
N_SYNTHETIC = 200
SEED_MAIN = 20261208
SEED_SYNTHETIC = 20261209
# 用途と子系列の対応（計画 11.4 節。spawn_key の先頭）。続く鍵は (パネルの番号, 信号の番号, 項目の番号…)。
STREAMS = {"shape_split": (SEED_MAIN, 0), "permutation": (SEED_MAIN, 1), "timing_halves": (SEED_MAIN, 2),
           "synthetic_peak": (SEED_SYNTHETIC, 0), "synthetic_scale": (SEED_SYNTHETIC, 1),
           "synthetic_common": (SEED_SYNTHETIC, 2), "synthetic_shift": (SEED_SYNTHETIC, 3)}

# 窓（s、半開区間）。問い 2 は (名前, 窓, 基線, 種類)。
SHAPE_WINDOW = (10.0, 30.0)
PEAK_WINDOW = (10.0, 15.0)
SUSTAINED_WINDOW = (15.0, 20.0)
POST_WINDOW = (20.0, 25.0)
COVARIATION_WINDOWS = [
    ("onset", (10.0, 13.0), (8.0, 10.0), "response"),
    ("sustained", (13.0, 20.0), (8.0, 10.0), "response"),
    ("fake_onset_1", (2.0, 5.0), (0.0, 2.0), "fake"),
    ("fake_onset_2", (4.0, 7.0), (2.0, 4.0), "fake"),
    ("fake_onset_3", (7.0, 10.0), (5.0, 7.0), "fake"),
    ("fake_sustained", (3.0, 10.0), (0.0, 2.0), "fake"),
]
BASELINE_MODES = ["local", "linear"]       # 直前 2 s の平均（主）／刺激前の直線の外挿（感度）
PEAK_LEVELS = [0.0, 0.25, 0.5, 1.0]
SCALE_LEVELS = [0.5, 2.0]
COMMON_LEVELS = [0.0, 0.1, 0.25, 0.5]
SHIFT_LEVELS = [0, 2, 6]
RESULT_NAME = "data_properties"


# ---------------------------------------------------------------- 基本
def frames(window: tuple) -> slice:
    """半開区間 [a, b) s → フレームの slice（a ≤ 0.05 k < b）。"""
    return slice(int(round(window[0] * FS)), int(round(window[1] * FS)))


def stream(name: str, *path: int) -> np.random.Generator:
    """用途 name の子系列から、path（パネル・信号・項目の番号）で決まる Generator。"""
    seed, index = STREAMS[name]
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index, *path)))


def smooth(x: np.ndarray, sigma: int) -> np.ndarray:
    """時間の軸（最後の軸）にガウス平滑化。sigma はフレーム、0 なら元のまま。"""
    if sigma == 0:
        return x.copy()
    return gaussian_filter1d(x, sigma, axis=-1, mode="nearest", truncate=4.0)


def pre_slopes(trace: np.ndarray) -> np.ndarray:
    """記録ごとの刺激前（フレーム 0〜199）の一次の傾き [%ΔF/F0 / s]。trace (records, 600) → (records,)。"""
    t = T[PRE] - T_PRE
    return (trace[:, PRE] * t).sum(axis=1) / np.sum(t ** 2)


def remove_bleach(ca: np.ndarray, mode: str) -> np.ndarray:
    """Ca′ (records, 600) から褪色の直線を除く。median：パネルの傾きの中央値 ρ で ρ(t − t̄_pre)。record：記録ごとの刺激前の直線。"""
    slopes = pre_slopes(ca)
    if mode == "median":
        return ca - np.median(slopes) * (T - T_PRE)
    if mode == "record":
        intercepts = ca[:, PRE].mean(axis=1)
        return ca - intercepts[:, None] - slopes[:, None] * (T - T_PRE)
    raise ValueError(f"褪色の扱いが不明: {mode}")


def load_panels() -> dict:
    """{パネル: dict(V, Ca′（褪色は除く前）, c, ids)}。読み込みは対応表だけ。"""
    loaded = {"Fig1D": covariation.load(), "Fig5AB": fig5_data.load("data/fig5_refit_recordings.csv")}
    panels = {}
    for name, (v, ca, log10_c, ids) in loaded.items():
        if v.shape != ca.shape or v.shape[1] != N_FRAMES:
            raise ValueError(f"{name}: 形が違う {v.shape} {ca.shape}")
        panels[name] = dict(V=v, Ca=ca, c=log10_c.astype(int), ids=list(ids))
    return panels


def signal_traces(panel: dict, signal: str, bleach: str) -> np.ndarray:
    """V はそのまま（著者の SSA で褪色補正済み）、Ca は褪色を除く。(records, 600)。"""
    return panel["V"] if signal == "V" else remove_bleach(panel["Ca"], bleach)


def variants(signal: str) -> list:
    """信号ごとの褪色の扱いの一覧（V は 1 つ）。"""
    return ["none"] if signal == "V" else BLEACH_MODES


def traces_for(panel: dict, signal: str, bleach: str) -> np.ndarray:
    return panel["V"] if bleach == "none" else signal_traces(panel, signal, bleach)


def quantiles(x: np.ndarray) -> dict:
    return dict(median=float(np.median(x)), q05=float(np.quantile(x, 0.05)), q95=float(np.quantile(x, 0.95)))


# ---------------------------------------------------------------- 問い 1：形
def d_plus(x: np.ndarray, y: np.ndarray) -> float:
    """D₊ = 1 − xᵀy / (‖x‖‖y‖)。正の倍数で 0、逆向きで 2。"""
    return float(1.0 - x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def r_plus(x: np.ndarray, y: np.ndarray) -> float:
    """正の倍率だけを許した残差 min_{a≥0}‖x − a y‖²/‖x‖² を、x と y を入れ替えて平均したもの。"""
    def one(a_vec, b_vec):
        a = max(a_vec @ b_vec / (b_vec @ b_vec), 0.0)
        return float(np.sum((a_vec - a * b_vec) ** 2) / np.sum(a_vec ** 2))
    return 0.5 * (one(x, y) + one(y, x))


def strength(mean: np.ndarray) -> float:
    """応答の大きさ S_c = （10〜30 s の RMS）/（0〜10 s の RMS）。mean (600,)。"""
    return float(np.sqrt(np.mean(mean[frames(SHAPE_WINDOW)] ** 2)) / np.sqrt(np.mean(mean[PRE] ** 2)))


def shape_of(records: np.ndarray) -> np.ndarray:
    """記録の平均の、形の窓（10〜30 s）の部分 (400,)。"""
    return records.mean(axis=0)[frames(SHAPE_WINDOW)]


def resampled_d(a: np.ndarray, b: np.ndarray, k: int, rng: np.random.Generator, n: int) -> np.ndarray:
    """a と b から k 本ずつ（重複なし）取った平均の D₊ を n 回。a is b なら、2k 本を k 本ずつに分ける。"""
    out = np.empty(n)
    for i in range(n):
        if a is b:
            pick = rng.choice(len(a), 2 * k, replace=False)
            out[i] = d_plus(shape_of(a[pick[:k]]), shape_of(a[pick[k:]]))
        else:
            out[i] = d_plus(shape_of(a[rng.choice(len(a), k, replace=False)]), shape_of(b[rng.choice(len(b), k, replace=False)]))
    return out


def leave_one_out_d(a: np.ndarray, b: np.ndarray) -> tuple:
    """2 つの濃度の記録から 1 本ずつ除いたときの、全記録の平均の D₊ の最小・最大。"""
    values = [d_plus(shape_of(np.delete(a, i, axis=0)), shape_of(b)) for i in range(len(a))]
    values += [d_plus(shape_of(a), shape_of(np.delete(b, i, axis=0))) for i in range(len(b))]
    return float(min(values)), float(max(values))


def shape_pairs(traces: np.ndarray, c: np.ndarray, key: tuple) -> list:
    """隣り合う濃度の組ごとの D₊（全記録、分割の分布、同じ濃度の中の分布、1 記録を除いた範囲）。"""
    rows = []
    strengths = {cc: strength(traces[c == cc].mean(axis=0)) for cc in CONCENTRATIONS}
    for j, (c1, c2) in enumerate(PAIRS):
        a, b = traces[c == c1], traces[c == c2]
        k = min(len(a), len(b)) // 2
        rng = stream("shape_split", *key, j)
        between = resampled_d(a, b, k, rng, N_RESAMPLE)
        within_1 = resampled_d(a, a, k, rng, N_RESAMPLE)
        within_2 = resampled_d(b, b, k, rng, N_RESAMPLE)
        reference = within_1 if np.median(within_1) >= np.median(within_2) else within_2
        loo = leave_one_out_d(a, b)
        row = dict(pair=f"{c1}/{c2}", k=k, n1=len(a), n2=len(b), d_plus_full=d_plus(shape_of(a), shape_of(b)),
                   r_plus_full=r_plus(shape_of(a), shape_of(b)), loo_min=loo[0], loo_max=loo[1],
                   reference=str(c1 if reference is within_1 else c2),
                   between_position=float(np.mean(reference <= np.median(between))))
        row.update({f"between_{q}": v for q, v in quantiles(between).items()})
        row.update({f"within1_{q}": v for q, v in quantiles(within_1).items()})
        row.update({f"within2_{q}": v for q, v in quantiles(within_2).items()})
        row.update({f"included_s{int(s)}": bool(min(strengths[c1], strengths[c2]) >= s) for s in STRENGTH_LIMITS})
        rows.append(row)
    return rows


def t50(y: np.ndarray, peak: float) -> tuple:
    """(t50 [s、刺激の開始から], 状態)。y (600,) は読み取る版の波形、peak は σ 0.25 s の波形の 10〜15 s の最大。

    状態：ok、no_peak（peak ≤ 0）、boundary（フレーム 200 ですでに 0.5 peak 以上。補間しない）、no_cross（299 までに届かない）。
    """
    if peak <= 0:
        return np.nan, "no_peak"
    level = 0.5 * peak
    if y[200] >= level:
        return np.nan, "boundary"
    above = np.nonzero(y[201:300] >= level)[0]
    if len(above) == 0:
        return np.nan, "no_cross"
    k = 201 + above[0]
    frame = (k - 1) + (level - y[k - 1]) / (y[k] - y[k - 1])
    return float(frame / FS - 10.0), "ok"


def peak_of(trace: np.ndarray) -> float:
    """σ 0.25 s で平滑化した波形の、10〜15 s の最大。"""
    return float(smooth(trace, PEAK_SIGMA)[frames(PEAK_WINDOW)].max())


def descriptors(mean: np.ndarray) -> dict:
    """平均波形 (600,) の形の読み取り（解釈用）：山の時刻、t50（σ 0.25 s）、山と持続の比、刺激後の残り。"""
    smoothed = smooth(mean, PEAK_SIGMA)
    window = smoothed[frames(PEAK_WINDOW)]
    sustained = mean[frames(SUSTAINED_WINDOW)].mean()
    return dict(t_peak=float(np.argmax(window) / FS), t50=t50(smoothed, float(window.max()))[0],
                peak_to_sustained=float(window.max() / sustained), post_to_sustained=float(mean[frames(POST_WINDOW)].mean() / sustained))


def descriptor_rows(traces: np.ndarray, c: np.ndarray, key: tuple) -> list:
    rows = []
    for j, cc in enumerate(CONCENTRATIONS):
        records = traces[c == cc]
        full = descriptors(records.mean(axis=0))
        rng = stream("shape_split", *key, 10 + j)
        half = len(records) // 2
        samples = pd.DataFrame([descriptors(records[rng.choice(len(records), half, replace=False)].mean(axis=0)) for _ in range(N_RESAMPLE)])
        for name, value in full.items():
            rows.append(dict(c=cc, descriptor=name, value=value, half_q05=float(samples[name].quantile(0.05)),
                             half_q95=float(samples[name].quantile(0.95)), half_nan=int(samples[name].isna().sum())))
    return rows


# ---------------------------------------------------------------- 問い 2：共変動
def window_feature(traces: np.ndarray, window: tuple, baseline: tuple, mode: str) -> np.ndarray:
    """記録ごとの応答の大きさ (records,) = 窓の平均 − 基線。local：基線の窓の平均。linear：窓より前の刺激前の直線を窓の中央へ外挿。"""
    value = traces[:, frames(window)].mean(axis=1)
    if mode == "local":
        return value - traces[:, frames(baseline)].mean(axis=1)
    if mode == "linear":
        fit = frames((0.0, min(window[0], 10.0)))
        t = T[fit]
        slope, intercept = np.polyfit(t, traces[:, fit].T, 1)
        return value - (intercept + slope * np.mean(window))
    raise ValueError(f"基線の扱いが不明: {mode}")


def within_rank(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """濃度の中の順位を (0, 1] に直したもの。"""
    out = np.empty(len(x))
    for cc in np.unique(c):
        mask = c == cc
        out[mask] = rankdata(x[mask]) / mask.sum()
    return out


def pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (n,) と b の各行 (m, n) の Pearson 相関 (m,)。"""
    a = a - a.mean()
    b = b - b.mean(axis=1, keepdims=True)
    return (b @ a) / (np.linalg.norm(b, axis=1) * np.linalg.norm(a))


def permutations_within(c: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """濃度の中だけで記録を並べ替える添字 (n, records)。記録の単位で入れ替え、濃度の構造は保つ。"""
    out = np.tile(np.arange(len(c)), (n, 1))
    for cc in np.unique(c):
        idx = np.nonzero(c == cc)[0]
        for i in range(n):
            out[i, idx] = rng.permutation(idx)
    return out


def spearman_within(fv: np.ndarray, fc: np.ndarray, c: np.ndarray) -> float:
    """濃度の中の順位をまとめた Spearman ρ（1 濃度なら通常の Spearman ρ）。"""
    rv, rc = rankdata(within_rank(fv, c)), rankdata(within_rank(fc, c))
    return float(pearson_rows(rv, rc[None, :])[0])


def spearman_with_permutation(fv: np.ndarray, fc: np.ndarray, c: np.ndarray, perms: np.ndarray) -> tuple:
    """spearman_within の値と、Ca の記録を濃度の中で入れ替えた ρ の分布 (len(perms),)。"""
    rv, rc = rankdata(within_rank(fv, c)), rankdata(within_rank(fc, c))
    return spearman_within(fv, fc, c), pearson_rows(rv, rc[perms])


def covariation_rows(v: np.ndarray, ca: np.ndarray, c: np.ndarray, key: tuple) -> tuple:
    """窓・基線の扱いごとに、濃度ごとの ρ と pooled ρ（入れ替えの分布、1 記録を除いた範囲）。記録ごとの値も返す。"""
    rows, features = [], []
    pooled = np.isin(c, POOLED)
    rng = stream("permutation", *key)
    perms_pooled = permutations_within(c[pooled], rng, N_RESAMPLE)
    perms_by_c = {cc: permutations_within(c[c == cc], rng, N_RESAMPLE) for cc in CONCENTRATIONS}
    for name, window, baseline, kind in COVARIATION_WINDOWS:
        for mode in BASELINE_MODES:
            fv, fc = window_feature(v, window, baseline, mode), window_feature(ca, window, baseline, mode)
            features.append(pd.DataFrame(dict(window=name, baseline_mode=mode, record=np.arange(len(c)), c=c, v_feature=fv, ca_feature=fc)))
            for cc in CONCENTRATIONS:
                mask = c == cc
                rho, null = spearman_with_permutation(fv[mask], fc[mask], c[mask], perms_by_c[cc])
                rows.append(dict(window=name, kind=kind, baseline_mode=mode, scope=str(cc), n=int(mask.sum()), rho=rho,
                                 perm_position=float(np.mean(null <= rho)), **{f"perm_{q}": v_ for q, v_ in quantiles(null).items()}))
            rho, null = spearman_with_permutation(fv[pooled], fc[pooled], c[pooled], perms_pooled)
            loo = [spearman_within(np.delete(fv[pooled], i), np.delete(fc[pooled], i), np.delete(c[pooled], i)) for i in range(pooled.sum())]
            rows.append(dict(window=name, kind=kind, baseline_mode=mode, scope="pooled_-8_to_-5", n=int(pooled.sum()), rho=rho,
                             perm_position=float(np.mean(null <= rho)), loo_min=float(min(loo)), loo_max=float(max(loo)),
                             **{f"perm_{q}": v_ for q, v_ in quantiles(null).items()}))
    return rows, pd.concat(features)


# ---------------------------------------------------------------- 問い 3：時間
def record_t50(traces: np.ndarray, version: str) -> pd.DataFrame:
    """記録ごとの t50（振幅の条件つき）。M は σ 0.25 s の波形から、SD は刺激前の平滑化しない値（ddof = 1）。"""
    smoothed = smooth(traces, SIGMAS[version])
    rows = []
    for r in range(len(traces)):
        peak = peak_of(traces[r])
        sd = float(traces[r, PRE].std(ddof=1))
        included = peak > AMPLITUDE_FACTOR * sd
        value, status = t50(smoothed[r], peak) if included else (np.nan, "low_amplitude")
        rows.append(dict(record=r, peak=peak, sd_pre=sd, included=bool(included), status=status, t50=value))
    return pd.DataFrame(rows)


def mean_t50(records: np.ndarray, version: str) -> tuple:
    mean = records.mean(axis=0)
    return t50(smooth(mean, SIGMAS[version]), peak_of(mean))


def timing_row(v: np.ndarray, ca: np.ndarray, version: str, rng: np.random.Generator) -> dict:
    """1 濃度・1 版の時間差。平均波形の差、各信号の採用集合の中央値の差、記録ごとの差の中央値（補助）、半分の再標本の範囲。"""
    tv, sv = mean_t50(v, version)
    tc, sc = mean_t50(ca, version)
    rv, rc = record_t50(v, version), record_t50(ca, version)
    ok_v, ok_c = rv.status == "ok", rc.status == "ok"
    both = ok_v & ok_c
    half_v, half_c = len(v) // 2, len(ca) // 2
    halves = []
    for _ in range(N_RESAMPLE):
        a = mean_t50(v[rng.choice(len(v), half_v, replace=False)], version)[0]
        b = mean_t50(ca[rng.choice(len(ca), half_c, replace=False)], version)[0]
        halves.append(b - a)
    halves = np.array(halves)
    finite = halves[np.isfinite(halves)]
    row = dict(t50_v_mean=tv, status_v_mean=sv, t50_ca_mean=tc, status_ca_mean=sc, dt_mean=tc - tv,
               median_v=float(rv.t50[ok_v].median()) if ok_v.any() else np.nan, n_v=int(ok_v.sum()),
               median_ca=float(rc.t50[ok_c].median()) if ok_c.any() else np.nan, n_ca=int(ok_c.sum()), n_both=int(both.sum()),
               dt_paired_median=float((rc.t50[both] - rv.t50[both]).median()) if both.any() else np.nan,
               half_q05=float(np.quantile(finite, 0.05)) if len(finite) else np.nan,
               half_q95=float(np.quantile(finite, 0.95)) if len(finite) else np.nan, half_undefined=int(len(halves) - len(finite)))
    row["dt_median_difference"] = row["median_ca"] - row["median_v"]
    for signal, table in (("v", rv), ("ca", rc)):
        for status in ["ok", "low_amplitude", "no_peak", "boundary", "no_cross"]:
            row[f"count_{signal}_{status}"] = int((table.status == status).sum())
    return row, rv, rc


def timing_rows(v: np.ndarray, ca: np.ndarray, c: np.ndarray, key: tuple, concentrations: list) -> tuple:
    rows, records = [], []
    for j, cc in enumerate(concentrations):
        mask = c == cc
        for m, version in enumerate(SIGMAS):
            row, rv, rc = timing_row(v[mask], ca[mask], version, stream("timing_halves", *key, j, m))
            rows.append(dict(c=cc, version=version, **row))
            for signal, table in (("V", rv), ("Ca", rc)):
                records.append(table.assign(c=cc, version=version, signal=signal, record=np.nonzero(mask)[0][table.record]))
    return rows, pd.concat(records) if records else pd.DataFrame()


# ---------------------------------------------------------------- 合成した変化
def taper() -> np.ndarray:
    """w(t)：10〜12 s（200〜239）で 1、12〜13 s（240〜259）で余弦で 0 へ、それ以外は 0。(600,)。"""
    w = np.zeros(N_FRAMES)
    w[200:240] = 1.0
    k = np.arange(240, 260)
    w[240:260] = 0.5 * (1 + np.cos(np.pi * (k - 240) / 20))
    return w


def split_signal(records: np.ndarray) -> tuple:
    """記録 = s_c + e_r。s_c は濃度の平均波形を σ 0.25 s で平滑化したもの (600,)、e_r は残差 (records, 600)。"""
    s = smooth(records.mean(axis=0), PEAK_SIGMA)
    return s, records - s


def synthetic_shape(records: np.ndarray, level: float, kind: str, rng: np.random.Generator) -> dict:
    """半分に分け、一方だけを変える。peak：k·s_c·w を足す。scale：a·s_c + e_r にする。半分どうしの D₊ を N_SYNTHETIC 回。"""
    s, e = split_signal(records)
    changed = records + level * s * taper() if kind == "peak" else level * s + e
    true = d_plus((s + level * s * taper())[frames(SHAPE_WINDOW)], s[frames(SHAPE_WINDOW)]) if kind == "peak" else 0.0
    half = len(records) // 2
    values = []
    for _ in range(N_SYNTHETIC):
        pick = rng.permutation(len(records))
        values.append(d_plus(shape_of(records[pick[:half]]), shape_of(changed[pick[half:2 * half]])))
    return dict(true_d_plus=true, **quantiles(np.array(values)))


def synthetic_common(v: np.ndarray, ca: np.ndarray, c: np.ndarray, level: float, rng: np.random.Generator) -> dict:
    """濃度ごとに g_r ~ N(0, s²) を V と Ca の両方に（それぞれの s_c の形で）足し、立ち上がり・持続の pooled ρ を N_SYNTHETIC 回。"""
    pooled = np.isin(c, POOLED)
    v, ca, c = v[pooled], ca[pooled], c[pooled]
    shapes = {cc: (split_signal(v[c == cc])[0], split_signal(ca[c == cc])[0]) for cc in POOLED}
    out = {}
    for name, window, baseline, _ in COVARIATION_WINDOWS[:2]:
        values = []
        for _ in range(N_SYNTHETIC):
            g = rng.normal(0.0, level, len(c))
            v_new = v + g[:, None] * np.array([shapes[cc][0] for cc in c])
            ca_new = ca + g[:, None] * np.array([shapes[cc][1] for cc in c])
            fv, fc = window_feature(v_new, window, baseline, "local"), window_feature(ca_new, window, baseline, "local")
            values.append(spearman_within(fv, fc, c))
        out.update({f"{name}_{q}": v_ for q, v_ in quantiles(np.array(values)).items()})
    return out


def shift_ca(ca: np.ndarray, delta: int) -> np.ndarray:
    """Ca を delta フレーム後ろへずらす。先頭は 0（前処理の基線）で埋め、末尾は捨てる。"""
    if delta == 0:
        return ca.copy()
    out = np.zeros_like(ca)
    out[:, delta:] = ca[:, :-delta]
    return out


def synthetic_shift(v: np.ndarray, ca: np.ndarray, delta: int, version: str, rng: np.random.Generator) -> dict:
    """Ca を delta だけずらしたときの、平均波形の差と中央値の差（決定的）と、平均波形の差の半分の再標本（N_SYNTHETIC 回）。"""
    shifted = shift_ca(ca, delta)
    tv, tc = mean_t50(v, version)[0], mean_t50(shifted, version)[0]
    rv, rc = record_t50(v, version), record_t50(shifted, version)
    med = float(rc.t50[rc.status == "ok"].median() - rv.t50[rv.status == "ok"].median())
    half = len(v) // 2
    halves = np.array([mean_t50(shifted[rng.choice(len(v), half, replace=False)], version)[0] - mean_t50(v[rng.choice(len(v), half, replace=False)], version)[0]
                       for _ in range(N_SYNTHETIC)])
    finite = halves[np.isfinite(halves)]
    return dict(dt_mean=tc - tv, dt_median_difference=med, half_median=float(np.median(finite)) if len(finite) else np.nan,
                half_q05=float(np.quantile(finite, 0.05)) if len(finite) else np.nan, half_q95=float(np.quantile(finite, 0.95)) if len(finite) else np.nan)


# ---------------------------------------------------------------- パネルごとの計算
def strength_rows(panel: dict) -> list:
    rows = []
    for signal in SIGNALS:
        for bleach in variants(signal):
            traces = traces_for(panel, signal, bleach)
            for cc in CONCENTRATIONS:
                rows.append(dict(signal=signal, bleach=bleach, c=cc, n=int((panel["c"] == cc).sum()), strength=strength(traces[panel["c"] == cc].mean(axis=0))))
    return rows


def eligible(strengths: pd.DataFrame, limit: float) -> list:
    """V と Ca（褪色は主の扱い）の両方で S_c ≥ limit の濃度。"""
    main = strengths[strengths.bleach.isin(["none", "median"])]
    ok = main.groupby("c").strength.min() >= limit
    return [int(cc) for cc in ok.index[ok]]


def analyze_panel(name: str, panel: dict, p: int) -> dict:
    c = panel["c"]
    out = dict(strength=pd.DataFrame(strength_rows(panel)).assign(panel=name))
    shape, desc = [], []
    for s, signal in enumerate(SIGNALS):
        for b, bleach in enumerate(variants(signal)):
            traces = traces_for(panel, signal, bleach)
            shape += [dict(signal=signal, bleach=bleach, **row) for row in shape_pairs(traces, c, (p, s, b))]
            desc += [dict(signal=signal, bleach=bleach, **row) for row in descriptor_rows(traces, c, (p, s, b))]
    out["shape"] = pd.DataFrame(shape).assign(panel=name)
    out["descriptors"] = pd.DataFrame(desc).assign(panel=name)
    cov, feat = [], []
    for b, bleach in enumerate(BLEACH_MODES):
        rows, features = covariation_rows(panel["V"], signal_traces(panel, "Ca", bleach), c, (p, b))
        cov += [dict(bleach=bleach, **row) for row in rows]
        feat.append(features.assign(bleach=bleach))
    out["covariation"] = pd.DataFrame(cov).assign(panel=name)
    out["features"] = pd.concat(feat).assign(panel=name)
    timing, records = [], []
    for b, bleach in enumerate(BLEACH_MODES):
        concentrations = eligible(out["strength"], min(STRENGTH_LIMITS))
        rows, recs = timing_rows(panel["V"], signal_traces(panel, "Ca", bleach), c, (p, b), concentrations)
        timing += [dict(bleach=bleach, **row) for row in rows]
        records.append(recs.assign(bleach=bleach))
    out["timing"] = pd.DataFrame(timing).assign(panel=name)
    out["t50_records"] = pd.concat(records).assign(panel=name, recording_id=lambda d: [panel["ids"][r] for r in d.record])
    for limit in STRENGTH_LIMITS:
        out["timing"][f"eligible_s{int(limit)}"] = out["timing"].c.isin(eligible(out["strength"], limit))
    out["synthetic"] = synthetic_panel(panel, p, eligible(out["strength"], STRENGTH_MAIN))
    return out


def synthetic_panel(panel: dict, p: int, concentrations: list) -> pd.DataFrame:
    """合成の感度確認（褪色は主の扱い、基線は local）。対象は S_c ≥ 3 の濃度。"""
    c = panel["c"]
    rows = []
    for s, signal in enumerate(SIGNALS):
        traces = signal_traces(panel, signal, "median")
        for j, cc in enumerate(concentrations):
            for i, level in enumerate(PEAK_LEVELS):
                rows.append(dict(kind="peak", signal=signal, c=cc, level=level, **synthetic_shape(traces[c == cc], level, "peak", stream("synthetic_peak", p, s, j, i))))
            for i, level in enumerate(SCALE_LEVELS):
                rows.append(dict(kind="scale", signal=signal, c=cc, level=level, **synthetic_shape(traces[c == cc], level, "scale", stream("synthetic_scale", p, s, j, i))))
    ca = signal_traces(panel, "Ca", "median")
    for i, level in enumerate(COMMON_LEVELS):
        rows.append(dict(kind="common", signal="V+Ca", c="pooled_-8_to_-5", level=level, **synthetic_common(panel["V"], ca, c, level, stream("synthetic_common", p, i))))
    for j, cc in enumerate(concentrations):
        mask = c == cc
        for m, version in enumerate(SIGMAS):
            for i, delta in enumerate(SHIFT_LEVELS):
                rows.append(dict(kind="shift", signal=version, c=cc, level=delta * 0.05,
                                 **synthetic_shift(panel["V"][mask], ca[mask], delta, version, stream("synthetic_shift", p, j, m, i))))
    return pd.DataFrame(rows).assign(panel=name_of(p))


def name_of(p: int) -> str:
    return PANEL_ORDER[p]


# ---------------------------------------------------------------- 図と保存
def shape_figure(panels: dict, path: str) -> None:
    """濃度ごとの平均波形を、10〜30 s の RMS で割って重ねる（V・Ca、パネル別）。"""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(CONCENTRATIONS)))
    for i, name in enumerate(PANEL_ORDER):
        panel = panels[name]
        for j, signal in enumerate(SIGNALS):
            ax = axes[j, i]
            traces = signal_traces(panel, signal, "median")
            for cc, color in zip(CONCENTRATIONS, colors):
                mean = traces[panel["c"] == cc].mean(axis=0)
                ax.plot(T, mean / np.sqrt(np.mean(mean[frames(SHAPE_WINDOW)] ** 2)), color=color, lw=0.8, label=f"10^{cc}")
            ax.axvspan(10, 20, color="0.9", zorder=0)
            ax.set_title(f"{name} {signal}: mean waveform / RMS(10-30 s)")
    axes[0, 0].legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def covariation_figure(results: dict, path: str) -> None:
    """立ち上がりの窓（local、褪色は主）の、濃度の中の順位の散布図（パネル別）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, name in zip(axes, PANEL_ORDER):
        f = results[name]["features"]
        f = f[(f.window == "onset") & (f.baseline_mode == "local") & (f.bleach == "median") & f.c.isin(POOLED)]
        ax.scatter(within_rank(f.v_feature.to_numpy(), f.c.to_numpy()), within_rank(f.ca_feature.to_numpy(), f.c.to_numpy()), c=f.c, s=14, cmap="viridis")
        ax.set_title(f"{name}: onset 10-13 s (baseline 8-10 s), within-concentration rank")
        ax.set_xlabel("V rank")
        ax.set_ylabel("Ca rank")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def code_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def settings() -> dict:
    return dict(plan="docs/data_properties_plan.md（第 4 版、11 節）", policy="C：採否のラベルを付けない", concentrations=CONCENTRATIONS, pooled=POOLED,
                pairs=PAIRS, shape_window=SHAPE_WINDOW, peak_window=PEAK_WINDOW, sustained_window=SUSTAINED_WINDOW, post_window=POST_WINDOW,
                covariation_windows=COVARIATION_WINDOWS, baseline_modes=BASELINE_MODES, bleach_modes=BLEACH_MODES,
                strength_limits=STRENGTH_LIMITS, strength_main=STRENGTH_MAIN, sigmas_frames=SIGMAS, peak_sigma_frames=PEAK_SIGMA,
                amplitude_factor=AMPLITUDE_FACTOR, n_resample=N_RESAMPLE, n_synthetic=N_SYNTHETIC,
                streams={k: dict(seed=v[0], spawn_key_head=v[1]) for k, v in STREAMS.items()},
                stream_path="spawn_key = (用途の番号, パネル（0 Fig1D、1 Fig5AB）, 信号か褪色の番号, 項目の番号…)",
                peak_levels=PEAK_LEVELS, scale_levels=SCALE_LEVELS, common_levels=COMMON_LEVELS, shift_frames=SHIFT_LEVELS,
                window_rule="半開区間 [a, b)、フレーム k は a ≤ 0.05k < b")


def main() -> int:
    panels = load_panels()
    with run_folder(RESULT_NAME, "第 1 段：データに現れる性質の確認（形の濃度依存・V–Ca の共変動・時間の前後関係・合成の感度確認。方針 C）") as out:
        results = {name: analyze_panel(name, panels[name], p) for p, name in enumerate(PANEL_ORDER)}
        for table in ["strength", "shape", "descriptors", "covariation", "features", "timing", "t50_records", "synthetic"]:
            pd.concat([results[n][table] for n in PANEL_ORDER]).to_csv(os.path.join(out, f"{table}.csv"), index=False)
        shape_figure(panels, os.path.join(out, "shape_overlay.png"))
        covariation_figure(results, os.path.join(out, "covariation_onset.png"))
        files = ["data_properties.py", "v_ca_record_covariation.py", "fig5_data.py", "data/recordings.csv", "data/fig5_refit_recordings.csv", "docs/data_properties_plan.md"]
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(settings=settings(), commit=code_commit(), sha256={p_: data.file_sha256(p_) for p_ in files},
                           records={n: len(panels[n]["c"]) for n in PANEL_ORDER}), f, indent=1, ensure_ascii=False, default=str)
        write_report(results, out)
        print(out)
    return 0


def write_report(results: dict, out: str) -> None:
    """数値の表だけを書く。読み（解釈）は critic を通したあとに追記する。"""
    def cat(table):
        return pd.concat([results[n][table] for n in PANEL_ORDER])
    shape = cat("shape")
    cov = cat("covariation")
    timing = cat("timing")
    syn = cat("synthetic")
    lines = ["# 第 1 段：データに現れる性質の確認（記述。方針 C）", "",
             "- 計画：docs/data_properties_plan.md 第 4 版（関門 2 承認 2026-12-07）。設定は config.json。採否のラベルは付けない。",
             "- データ：Fig1D の N2 64 記録（10⁻⁷ を含む。すでに見たデータで、独立な評価ではない）、Fig5AB の N2 117 記録（すでに探索・解析した別のパネルに同じ手順を当てたもの）。",
             "- 窓・k・S_c の目安・±0.25 s は、データを見たあとに決めた。結論は全体として探索的。", "",
             "## 応答の大きさ S_c（strength.csv）", "", markdown_table(cat("strength").pivot_table(index=["panel", "signal", "bleach"], columns="c", values="strength").round(2).reset_index()), "",
             "## 問い 1：形の差 D₊（shape.csv）", "",
             "between = 2 つの濃度から k 本ずつの平均の D₊、within = 同じ濃度の k 本ずつの平均の D₊（2,000 回）。position = 揺れやすいほうの within の分布で、between の中央値以下の割合。",
             "", markdown_table(shape[["panel", "signal", "bleach", "pair", "k", "d_plus_full", "loo_min", "loo_max", "between_median", "within1_median", "within1_q95", "within2_median", "within2_q95", "between_position", "included_s2", "included_s3", "included_s5"]].round(4)), "",
             "## 問い 2：共変動（covariation.csv、pooled = 10⁻⁸〜10⁻⁵ の濃度の中の順位。列の対応を仮定した探索的な結果）", "",
             markdown_table(cov[cov.scope == "pooled_-8_to_-5"][["panel", "bleach", "window", "kind", "baseline_mode", "n", "rho", "perm_median", "perm_q05", "perm_q95", "perm_position", "loo_min", "loo_max"]].round(3)), "",
             "## 問い 3：時間（timing.csv、正なら Ca の信号が遅い。対象は V・Ca とも S_c ≥ 2 の濃度。eligible_s3・s5 の列で目安を変えたときの対象）", "",
             "dt_mean = 平均波形の t50 の差、dt_median_difference = 各信号で振幅の条件を満たし t50 を算出できた記録の集合での中央値の差（V と Ca で集合は違いうる。n_v・n_ca・n_both を併記）、dt_paired_median = 両方で算出できた列の差の中央値（同じ列番号を同じ個体と仮定）。",
             "", markdown_table(timing[["panel", "bleach", "c", "version", "dt_mean", "half_q05", "half_q95", "dt_median_difference", "n_v", "n_ca", "n_both", "dt_paired_median", "count_v_boundary", "count_ca_boundary", "count_v_low_amplitude", "count_ca_low_amplitude", "eligible_s3", "eligible_s5"]].round(3)), "",
             "## 合成した変化に対する感度確認（synthetic.csv。元の状態からの変化として読む。e_r は記録ごとの形の違いと雑音を含む残差）", "",
             markdown_table(syn.round(4)), "",
             "## 読み", "", "（critic に通したあとに追記する）", ""]
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
