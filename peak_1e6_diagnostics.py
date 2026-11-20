"""10⁻⁶ の鋭い山が再現されない理由の切り分け（記述・診断。docs/peak_1e6_plan.md 第 2 版）。モデルの変更・候補の選び直しはしない。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python peak_1e6_diagnostics.py

データ：train 48 記録（10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵。10⁻⁷ は読まない）。V は %ΔF/F0、波形は 600 フレーム（20 Hz）、個体を束ねたものは (recordings, 600)。
  v′ = 刺激前（フレーム 0〜199）の平均を引いた V、raw = 基準補正なし。A は両方で出す。B のモデルは v′ を予測するので v′ だけ。
定義（計画 1 節）:
  山の窓 = フレーム 200〜279（10〜14 s）。山の高さ = 窓内の最大、山の時刻 = その時刻 [s]
  半値幅 = 山の高さの半分を超えている、山を含む連続区間の長さ [s]（peak_description.py と同じ）
  立ち上がり時刻 = 10 s 以降で、自分の山の 50% を初めて超える時刻 [s]
  山の高さが 0 以下なら、半値幅と立ち上がり時刻は定義しない（NaN）。件数は n_undefined に残す
  「再現」の目安（i）高さが観測平均の ±10% かつ半値幅が ±0.25 s、（ii）v′ の A0 のブートストラップ 95% 区間に高さと半値幅の両方が入る
A（モデルを使わない。各 CSV の名前に計画の番号を対応させて書く）:
  A0 bootstrap_intervals.csv, interval_overlap.csv：個体の復元抽出（2,000 回）での平均波形の山の 95% 区間
  A1 leave_out_peaks.csv, leave_out_summary.csv, leave_out_collapse.csv：1・2 個体を除いた平均の山
  A2 individual_peaks.csv, individual_robust_scale.csv：個体ごとの山と、中央値・MAD（絶対偏差の中央値、係数なし）からの距離
  A3 aligned_peaks.csv：各個体を自分の山の時刻でそろえた平均（±60 フレーム）と、刺激前の窓で同じ操作をした帰無
  A4 subsample_distribution.csv：16 個体の濃度から 8 個体を非復元で抽出したときの分布と、10⁻⁶・10⁻⁹ の位置
B（代表候補 10 件 × 選択用 10 seed、β* 固定。予測は v′ のスケール）:
  B1 loco_vs_insample_peaks.csv（seed ごと）, loco_vs_insample_by_candidate.csv（seed 間）, loco_vs_insample_across_candidates.csv（候補間）,
     mean_waveform_controls.csv（対照）
  B2 single_concentration_by_beta.csv, single_concentration_reach_betas.csv：各濃度の記録だけで読み出しを解く（in-sample、β 35 点）
  B3 time_shift_per_seed.csv, time_shift_summary.csv：LOCO の予測を ±40 フレームずらしたときの N0
  B4 peak_window_share.csv：LOCO の誤差のうち山の窓（フレーム 200〜279）が占める割合
  B5 peak_by_beta.csv：B1 の (a)(b) の山の高さを β 35 点で
  reproduction.csv：作り直した LOCO の N0 の平均（10 seed × 4 濃度、β*）と ledger の j の照合（相対 1e-12）
保存：config.json、上記の CSV、figures/（png 200 dpi と pdf）。REPORT.md は書かない。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import itertools
import json

import numpy as np
import pandas as pd

import v_metrics as vm
import v_search as vs
from awa_vca import data, evaluate, train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import STRUCTURES, readout_states, verified_plan_betas
from awa_vca.output import run_folder
from awa_vca.plot import _pyplot

SEARCH = "results/2026-11-12/155550_v_search"
LEDGER = "results/2026-11-17/021459_v_stage_a_waveforms/candidates_ledger.csv"
CONC = [-9.0, -8.0, -6.0, -5.0]
FS = vm.FS
PEAK = evaluate._frames(*evaluate.PEAK_WINDOW["voltage"])     # フレーム 200〜279（peak_description と同じ）
STIM_FRAME = vm.STIM.start
HALF_SPAN = 60                      # A3：自分の山の時刻の前後 ±60 フレーム（±3 s）
SHIFT_MAX = 40                      # B3：±40 フレーム（±2 s）
N_BOOT = 2000
BOOT_SEED = 20261117
N_SUBSAMPLE = 8
N_DRAWS = 10000
SUBSAMPLE_SEED = 20261118
MAD_LIMIT = 3.0
PEAK_TOL = 0.10
WIDTH_TOL = 0.25
RTOL = 1e-12
FEATURES = ["peak", "peak_time", "half_width", "rise_time"]
INDIVIDUAL_STATS = FEATURES + ["rms_diff"]
COLORS = {"S128": "#7f7f7f", "S256": "#d62728", "T128-tied": "#8c564b", "T128": "#1f77b4", "T128-both": "#2ca02c"}
CONC_COLORS = {-9.0: "#9467bd", -8.0: "#1f77b4", -6.0: "#d62728", -5.0: "#2ca02c"}


# ---------------------------------------------------------------- 山の指標
def peak_frame(trace: np.ndarray) -> int:
    """山の窓の中で最大のフレーム。"""
    return PEAK.start + int(np.argmax(trace[PEAK]))


def half_width(trace: np.ndarray, top: int) -> float:
    """top のフレームの高さの半分を超えている連続区間の長さ [s]。top の高さが 0 以下なら NaN（定義しない）。"""
    if trace[top] <= 0:
        return np.nan
    level = trace[top] / 2
    left, right = top, top
    while left > 0 and trace[left - 1] > level:
        left -= 1
    while right < len(trace) - 1 and trace[right + 1] > level:
        right += 1
    return (right - left + 1) / FS


def rise_time(trace: np.ndarray, top: int) -> float:
    """10 s 以降で、top の高さの 50% を初めて超える時刻 [s]。高さが 0 以下なら NaN。"""
    if trace[top] <= 0:
        return np.nan
    above = np.flatnonzero(trace[STIM_FRAME:top + 1] > trace[top] / 2)
    return (STIM_FRAME + int(above[0])) / FS


def trace_features(trace: np.ndarray) -> dict:
    """波形 (600,) の山の高さ・山の時刻 [s]・半値幅 [s]・立ち上がり時刻 [s]。"""
    top = peak_frame(trace)
    return dict(peak=float(trace[top]), peak_time=top / FS, half_width=half_width(trace, top), rise_time=rise_time(trace, top))


def features_array(traces: np.ndarray) -> np.ndarray:
    """traces (n, 600) → (n, 4)。列の順は FEATURES。"""
    return np.array([[f[k] for k in FEATURES] for f in map(trace_features, traces)])


def conc_label(c: float) -> str:
    return "10$^{%d}$" % int(c)


def spread(df: pd.DataFrame, by: list, columns: list) -> pd.DataFrame:
    """by ごとの columns の mean・min・max・SD（ddof = 1）。"""
    agg = df.groupby(by)[columns].agg(["mean", "min", "max", "std"])
    agg.columns = [f"{name}_{stat}" for name, stat in agg.columns]
    return agg.reset_index()


# ---------------------------------------------------------------- 入力
def load_inputs() -> tuple:
    """train の波形 (48, 600)、濃度 (48,)、記録の識別子 (48,)。対応表の順と濃度が一致しなければ止まる。"""
    voltage, log10_c = vs.load_train()
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    if len(recordings) != len(log10_c) or not np.array_equal(recordings.log10_concentration.to_numpy(float), log10_c):
        raise ValueError("load_train の記録の順と data/recordings.csv の train の行が対応しない")
    counts = {c: int((log10_c == c).sum()) for c in CONC}
    if counts != {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}:
        raise ValueError(f"濃度ごとの個体数が想定と違う: {counts}")
    return voltage, log10_c, recordings.recording_id.to_numpy()


def null_window() -> slice:
    """A3 の帰無：山の位置が窓内のどこでも ±HALF_SPAN が刺激前（フレーム 0〜199）に収まる窓。長さは山の窓と同じでなければ止まる。"""
    window = slice(HALF_SPAN, vm.PRE.stop - HALF_SPAN)
    if window.stop - window.start != PEAK.stop - PEAK.start:
        raise ValueError(f"帰無の窓の長さ {window.stop - window.start} が山の窓 {PEAK.stop - PEAK.start} と違う")
    return window


def beta_position(betas: list, beta: float) -> int:
    """格子の中で β と相対 1e-12 以内に一致する 1 点の番号（CSV の往復で最後の桁がずれるため）。"""
    hits = np.flatnonzero(np.isclose(betas, beta, rtol=RTOL, atol=0))
    if len(hits) != 1:
        raise ValueError(f"β {beta} が格子に 1 点だけ一致しない: {hits}")
    return int(hits[0])


def load_candidates(betas: list, seeds: list) -> list:
    """ledger の代表候補 10 件。行列 seed が plan と同じでなければ止まる。"""
    ledger = pd.read_csv(LEDGER, float_precision="round_trip")
    if len(ledger) != 10 or not (ledger.seeds == " ".join(str(s) for s in seeds)).all():
        raise ValueError("ledger が 10 件でない、または seed が plan と違う")
    return [dict(series=r.series, structure=r.structure, params=json.loads(r.params), beta=float(r.beta), j=float(r.j),
                 beta_index=beta_position(betas, float(r.beta))) for r in ledger.itertuples()]


def save_figure(fig, folder: str, name: str) -> None:
    for ext, kwargs in (("png", dict(dpi=200)), ("pdf", dict())):
        fig.savefig(os.path.join(folder, "figures", f"{name}.{ext}"), **kwargs)
    _pyplot().close(fig)


# ---------------------------------------------------------------- A0：ブートストラップ
def bootstrap_intervals(bases: dict, log10_c: np.ndarray) -> pd.DataFrame:
    """濃度ごとに個体を復元抽出（N_BOOT 回）し、平均波形の山の特徴量の 2.5・50・97.5% 点。抽出は 2 つの基準で共通。"""
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for c in CONC:
        n = int((log10_c == c).sum())
        idx = rng.integers(0, n, size=(N_BOOT, n))
        for basis, voltage in bases.items():
            traces = voltage[log10_c == c]
            observed = trace_features(traces.mean(0))
            boot = features_array(traces[idx].mean(axis=1))
            for k, name in enumerate(FEATURES):
                lo, mid, hi = np.nanpercentile(boot[:, k], [2.5, 50, 97.5])
                rows.append(dict(basis=basis, log10_c=c, n=n, feature=name, observed=observed[name], boot_lo=lo, boot_median=mid, boot_hi=hi,
                                 n_undefined=int(np.isnan(boot[:, k]).sum())))
    return pd.DataFrame(rows)


def interval_overlap(intervals: pd.DataFrame) -> pd.DataFrame:
    """濃度の組ごとに、95% 区間が重なるか（記述だけ。検定ではない）。"""
    rows = []
    for (basis, feature), group in intervals.groupby(["basis", "feature"]):
        by_c = group.set_index("log10_c")
        for a, b in itertools.combinations(CONC, 2):
            overlap = bool(by_c.boot_lo[a] <= by_c.boot_hi[b] and by_c.boot_lo[b] <= by_c.boot_hi[a])
            rows.append(dict(basis=basis, feature=feature, log10_c_a=a, log10_c_b=b, overlap=overlap))
    return pd.DataFrame(rows)


def reference_table(intervals: pd.DataFrame) -> pd.DataFrame:
    """v′ の観測平均の山の高さ・半値幅と、その 95% 区間（「再現」の目安用）。index = log10_c。"""
    v = intervals[intervals.basis == "v_prime"].set_index(["log10_c", "feature"])
    rows = {c: dict(obs_peak=v.observed[(c, "peak")], obs_half_width=v.observed[(c, "half_width")],
                    peak_lo=v.boot_lo[(c, "peak")], peak_hi=v.boot_hi[(c, "peak")],
                    hw_lo=v.boot_lo[(c, "half_width")], hw_hi=v.boot_hi[(c, "half_width")]) for c in CONC}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("log10_c")


def add_reach(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """目安（i）（ii）に届くか。peak・half_width 列と log10_c 列が要る。半値幅が NaN なら届かない。"""
    df = df.join(reference, on="log10_c")
    df["reaches_i"] = ((df.peak - df.obs_peak).abs() <= PEAK_TOL * df.obs_peak) & ((df.half_width - df.obs_half_width).abs() <= WIDTH_TOL)
    df["reaches_ii"] = df.peak.between(df.peak_lo, df.peak_hi) & df.half_width.between(df.hw_lo, df.hw_hi)
    return df


# ---------------------------------------------------------------- A1：個体を除いた平均
def leave_out_table(bases: dict, log10_c: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    """濃度ごとに、1 個体・2 個体を除いた平均の山（全通り）。removed は除いた記録の識別子。"""
    rows = []
    for basis, voltage in bases.items():
        for c in CONC:
            traces, names = voltage[log10_c == c], ids[log10_c == c]
            for k in (1, 2):
                for removed in itertools.combinations(range(len(traces)), k):
                    f = trace_features(np.delete(traces, removed, axis=0).mean(0))
                    rows.append(dict(basis=basis, log10_c=c, k_removed=k, removed=";".join(names[list(removed)]), **{x: f[x] for x in FEATURES[:3]}))
    return pd.DataFrame(rows)


def leave_out_collapse(leave: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    """10⁻⁶ で個体を除いた後の山が、10⁻⁵ の A0 区間（山の高さ）の上端を下回る組。"""
    upper = intervals[(intervals.log10_c == -5.0) & (intervals.feature == "peak")].set_index("basis").boot_hi
    out = leave[leave.log10_c == -6.0].copy()
    out["upper_1e5"] = out.basis.map(upper)
    return out[out.peak < out.upper_1e5].reset_index(drop=True)


# ---------------------------------------------------------------- A2：個体
def mad_distance(x: np.ndarray) -> tuple:
    """|x − 中央値| ÷ MAD（MAD = |x − 中央値| の中央値、係数なし）。MAD = 0 なら止まる。返り値：距離、中央値、MAD。"""
    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)))
    if mad == 0:
        raise ValueError(f"MAD が 0 で距離が定義できない: {x}")
    return np.abs(x - median) / mad, median, mad


def individual_table(bases: dict, log10_c: np.ndarray, ids: np.ndarray) -> tuple:
    """個体ごとの山・各個体と「その個体を除いた平均」の差の RMS（評価窓）・MAD での距離と印。返り値：個体の表、中央値と MAD の表。"""
    rows, scales = [], []
    for basis, voltage in bases.items():
        for c in CONC:
            traces, names = voltage[log10_c == c], ids[log10_c == c]
            frame = pd.DataFrame([trace_features(t) for t in traces])
            frame["rms_diff"] = [float(np.sqrt(vm.squared_error(t, np.delete(traces, i, axis=0).mean(0), 0.0))) for i, t in enumerate(traces)]
            for stat in INDIVIDUAL_STATS:
                distance, median, mad = mad_distance(frame[stat].to_numpy())
                frame[f"{stat}_dist"] = distance
                frame[f"{stat}_flag"] = distance > MAD_LIMIT
                scales.append(dict(basis=basis, log10_c=c, stat=stat, median=median, mad=mad))
            frame["flagged"] = frame[[f"{s}_flag" for s in INDIVIDUAL_STATS]].any(axis=1)
            frame.insert(0, "recording_id", names)
            frame.insert(0, "log10_c", c)
            frame.insert(0, "basis", basis)
            rows.append(frame)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(scales)


# ---------------------------------------------------------------- A3：自分の山でそろえた平均
def aligned_mean(traces: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """各個体を centers（フレーム）でそろえた ±HALF_SPAN の平均 (2·HALF_SPAN + 1,)。"""
    return np.mean([t[p - HALF_SPAN:p + HALF_SPAN + 1] for t, p in zip(traces, centers)], axis=0)


def aligned_table(bases: dict, log10_c: np.ndarray) -> tuple:
    """山の窓の最大でそろえた平均と、刺激前の窓（null_window）の最大でそろえた平均（選択の偏りの帰無）。返り値：表、{(basis, c): (そろえた, 帰無)}。"""
    window = null_window()
    rows, curves = [], {}
    for basis, voltage in bases.items():
        for c in CONC:
            traces = voltage[log10_c == c]
            own = np.array([peak_frame(t) for t in traces])
            null = np.array([window.start + int(np.argmax(t[window])) for t in traces])
            aligned, aligned_null = aligned_mean(traces, own), aligned_mean(traces, null)
            curves[(basis, c)] = (aligned, aligned_null)
            row = dict(basis=basis, log10_c=c, n=len(traces), mean_wave_peak=trace_features(traces.mean(0))["peak"],
                       aligned_peak=float(aligned[HALF_SPAN]), aligned_segment_max=float(aligned.max()), aligned_half_width=half_width(aligned, HALF_SPAN),
                       null_peak=float(aligned_null[HALF_SPAN]), null_segment_max=float(aligned_null.max()),
                       null_half_width=half_width(aligned_null, HALF_SPAN))
            row["peak_minus_null"] = row["aligned_peak"] - row["null_peak"]
            row["half_width_minus_null"] = row["aligned_half_width"] - row["null_half_width"]
            row["aligned_minus_mean_wave"] = row["aligned_peak"] - row["mean_wave_peak"]
            rows.append(row)
    return pd.DataFrame(rows), curves


# ---------------------------------------------------------------- A4：8 個体の抽出
def subsample_table(bases: dict, log10_c: np.ndarray) -> tuple:
    """-5・-8（各 16 個体）から N_SUBSAMPLE 個体を非復元で N_DRAWS 回。平均の山の高さ・半値幅・個体の山の時刻の幅（最大 − 最小）の分布と、
    -6・-9（各 8 個体）の値の位置（値以下・以上の割合）。返り値：表、{(basis, source): {stat: 分布}}、{(basis, target): {stat: 値}}。"""
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    rows, dists, targets = [], {}, {}
    for basis, voltage in bases.items():
        for target in (-6.0, -9.0):
            traces = voltage[log10_c == target]
            mean = trace_features(traces.mean(0))
            times = np.array([peak_frame(t) / FS for t in traces])
            targets[(basis, target)] = dict(peak=mean["peak"], half_width=mean["half_width"], time_range=float(times.max() - times.min()))
    for source in (-5.0, -8.0):
        n = int((log10_c == source).sum())
        draws = np.argsort(rng.random((N_DRAWS, n)), axis=1)[:, :N_SUBSAMPLE]
        for basis, voltage in bases.items():
            traces = voltage[log10_c == source]
            times = np.array([peak_frame(t) / FS for t in traces])
            means = features_array(np.stack([traces[d].mean(0) for d in draws]))
            dist = dict(peak=means[:, 0], half_width=means[:, 2], time_range=np.ptp(times[draws], axis=1))
            dists[(basis, source)] = dist
            for target in (-6.0, -9.0):
                for stat, values in dist.items():
                    value = targets[(basis, target)][stat]
                    lo, mid, hi = np.nanpercentile(values, [2.5, 50, 97.5])
                    rows.append(dict(basis=basis, source_log10_c=source, target_log10_c=target, statistic=stat, target_value=value,
                                     frac_le=float(np.mean(values <= value)), frac_ge=float(np.mean(values >= value)),
                                     draw_lo=lo, draw_median=mid, draw_hi=hi, n_undefined=int(np.isnan(values).sum()), n_draws=N_DRAWS))
    return pd.DataFrame(rows), dists, targets


# ---------------------------------------------------------------- B：モデル
def fit_readouts(states: dict, corrected: np.ndarray, log10_c: np.ndarray, fit_concentrations: list, betas: list) -> list:
    """fit_concentrations の基準補正した記録で読み出しを解く。β ごとの w のリスト。"""
    z, y = train.design_matrix(states, corrected, log10_c, fit_concentrations)
    return train.ridge_svd(z, y, betas)


def beta_rows(pred: np.ndarray, target: np.ndarray, d: float, betas: list, **keys) -> pd.DataFrame:
    """予測 (B, 600) の山の特徴量と N0 = sqrt(E) ÷ d を β ごとの行にする。"""
    features = features_array(pred)
    n0 = np.sqrt(vm.squared_error(pred, target, 0.0)) / d
    return pd.DataFrame(dict(keys, beta_index=np.arange(len(betas)), beta=betas, **{k: features[:, i] for i, k in enumerate(FEATURES)}, n0=n0))


def run_models(cands: list, seeds: list, betas: list, corrected: np.ndarray, log10_c: np.ndarray, targets: dict) -> tuple:
    """候補 × seed × 濃度で、LOCO・4 濃度で学習（in-sample）・その濃度の記録だけで学習の予測を作り、β 全点の特徴量と、β* の予測を返す。
    返り値：長い表、{scheme: β* の予測 (candidates, seeds, 4, 600)}（scheme は loco・insample）。"""
    frames = []
    star = {s: np.empty((len(cands), len(seeds), len(CONC), 600)) for s in ("loco", "insample")}
    for i, cand in enumerate(cands):
        kind, n_nodes = STRUCTURES[cand["structure"]]
        for s, seed in enumerate(seeds):
            states = readout_states(kind, n_nodes, cand["params"], seed, CONC)
            all_four = fit_readouts(states, corrected, log10_c, CONC, betas)
            for f, c in enumerate(CONC):
                fits = {"loco": fit_readouts(states, corrected, log10_c, [x for x in CONC if x != c], betas), "insample": all_four,
                        "single_concentration": fit_readouts(states, corrected, log10_c, [c], betas)}
                target, d = targets[c]
                for scheme, w_list in fits.items():
                    pred = np.stack([states[c] @ w for w in w_list])
                    frames.append(beta_rows(pred, target, d, betas, series=cand["series"], structure=cand["structure"], seed=seed, log10_c=c, scheme=scheme))
                    if scheme != "single_concentration":
                        star[scheme][i, s, f] = pred[cand["beta_index"]]
        print(f"  候補 {i + 1}/{len(cands)} {cand['series']} {cand['structure']}", flush=True)
    return pd.concat(frames, ignore_index=True), star


def check_reproduction(cands: list, loco_star: np.ndarray, targets: dict) -> pd.DataFrame:
    """作り直した LOCO の N0 の平均（seed × 濃度）が ledger の j と相対 1e-12 以内でなければ止まる。"""
    rows = []
    for i, cand in enumerate(cands):
        j = float(loco_n0(loco_star[i], targets).mean())
        rel = abs(j - cand["j"]) / cand["j"]
        if not rel <= RTOL:
            raise ValueError(f"LOCO の N0 が ledger の j を再現しない（相対差 {rel}）: {cand['series']} {cand['structure']}")
        rows.append(dict(series=cand["series"], structure=cand["structure"], j_recomputed=j, j_ledger=cand["j"], rel_diff=rel))
    return pd.DataFrame(rows)


def loco_n0(pred: np.ndarray, targets: dict) -> np.ndarray:
    """N0 (seeds, 4) = sqrt(E) ÷ d。pred (seeds, 4, 600)。"""
    return np.stack([np.sqrt(vm.squared_error(pred[:, f], targets[c][0], 0.0)) / targets[c][1] for f, c in enumerate(CONC)], axis=1)


def control_waveforms(targets: dict) -> dict:
    """B1 の帰無：外した濃度 c に対し、{(名前, c): 波形 (600,)}。
    train_mean = 残り 3 濃度の基準補正した個体平均の等しい重みの平均、neighbor_mean = 濃度の並びの両隣（端は片側 1 つ）の平均。"""
    out = {}
    for k, c in enumerate(CONC):
        out[("train_mean", c)] = np.mean([targets[x][0] for x in CONC if x != c], axis=0)
        out[("neighbor_mean", c)] = np.mean([targets[CONC[j]][0] for j in (k - 1, k + 1) if 0 <= j < len(CONC)], axis=0)
    return out


def control_table(controls: dict, targets: dict, reference: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (name, c), wave in controls.items():
        target, d = targets[c]
        f = trace_features(wave)
        rows.append(dict(control=name, log10_c=c, **f, n0=float(np.sqrt(vm.squared_error(wave, target, 0.0)) / d)))
    return add_reach(pd.DataFrame(rows), reference)


def peaks_at_star(long: pd.DataFrame, cands: list) -> pd.DataFrame:
    """B1：LOCO と in-sample の、β* での seed ごとの山。"""
    star_index = {(c["series"], c["structure"]): c["beta_index"] for c in cands}
    chosen = long.scheme.isin(["loco", "insample"]) & (long.beta_index == [star_index[k] for k in zip(long.series, long.structure)])
    return long[chosen].reset_index(drop=True)


def reach_betas(by_beta: pd.DataFrame, n_seeds: int) -> pd.DataFrame:
    """B2：候補 × 濃度ごとに、目安（i）（ii）に届く β（1 seed 以上・全 seed）。β は ; 区切り。"""
    rows = []
    for (series, structure, c), g in by_beta.groupby(["series", "structure", "log10_c"]):
        row = dict(series=series, structure=structure, log10_c=c)
        for rule in ("i", "ii"):
            counts = g[f"n_seeds_reaches_{rule}"]
            row[f"betas_any_seed_{rule}"] = ";".join(f"{b:.6g}" for b in g.beta[counts >= 1])
            row[f"betas_all_seeds_{rule}"] = ";".join(f"{b:.6g}" for b in g.beta[counts == n_seeds])
            row[f"n_betas_any_seed_{rule}"] = int((counts >= 1).sum())
            row[f"n_betas_all_seeds_{rule}"] = int((counts == n_seeds).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def by_beta_table(long: pd.DataFrame, reference: pd.DataFrame, schemes: list) -> pd.DataFrame:
    """候補 × 濃度 × scheme × β ごとの、seed にわたる山の高さ・半値幅・N0 の mean・min・max・SD と、届く seed の数。"""
    df = add_reach(long[long.scheme.isin(schemes)], reference)
    keys = ["series", "structure", "log10_c", "scheme", "beta_index", "beta"]
    table = spread(df, keys, ["peak", "half_width", "n0"])
    reached = df.groupby(keys)[["reaches_i", "reaches_ii"]].sum().rename(columns=lambda x: "n_seeds_" + x).reset_index()
    return table.merge(reached, on=keys)


# ---------------------------------------------------------------- B3：時刻のずれ
def shift_prediction(pred: np.ndarray, k: int) -> np.ndarray:
    """時間軸（最後の軸）で k フレーム遅らせる（k < 0 は早める）。空いた所は 0。"""
    out = np.roll(pred, k, axis=-1)
    if k > 0:
        out[..., :k] = 0.0
    if k < 0:
        out[..., k:] = 0.0
    return out


def n0_by_shift(loco_star: np.ndarray, targets: dict, shifts: np.ndarray) -> np.ndarray:
    """(candidates, seeds, 4, shifts) の N0。"""
    out = np.empty(loco_star.shape[:3] + (len(shifts),))
    for k, shift in enumerate(shifts):
        out[..., k] = loco_n0(shift_prediction(loco_star, int(shift)).reshape((-1, len(CONC), 600)), targets).reshape(loco_star.shape[:3])
    return out


def time_shift_tables(cands: list, seeds: list, loco_star: np.ndarray, curve: np.ndarray, shifts: np.ndarray, intervals: pd.DataFrame) -> tuple:
    """seed ごとの最適なずれ（N0 が最小）と、候補 × 濃度の要約（最適なずれの中央値、観測と予測の立ち上がり時刻）。"""
    best = curve.argmin(axis=-1)
    zero = int(np.flatnonzero(shifts == 0)[0])
    rows = []
    for i, cand in enumerate(cands):
        for s, seed in enumerate(seeds):
            for f, c in enumerate(CONC):
                rows.append(dict(series=cand["series"], structure=cand["structure"], seed=seed, log10_c=c, best_shift_frames=int(shifts[best[i, s, f]]),
                                 best_shift_s=float(shifts[best[i, s, f]]) / FS, n0_zero_shift=float(curve[i, s, f, zero]),
                                 n0_best=float(curve[i, s, f, best[i, s, f]])))
    per_seed = pd.DataFrame(rows)
    observed = intervals[(intervals.basis == "v_prime") & (intervals.feature == "rise_time")].set_index("log10_c").observed
    summary = []
    for i, cand in enumerate(cands):
        for f, c in enumerate(CONC):
            g = per_seed[(per_seed.series == cand["series"]) & (per_seed.structure == cand["structure"]) & (per_seed.log10_c == c)]
            predicted = trace_features(loco_star[i, :, f].mean(0))["rise_time"]
            summary.append(dict(series=cand["series"], structure=cand["structure"], log10_c=c, best_shift_s_median=float(g.best_shift_s.median()),
                                best_shift_s_min=float(g.best_shift_s.min()), best_shift_s_max=float(g.best_shift_s.max()),
                                n0_zero_shift_mean=float(g.n0_zero_shift.mean()), n0_best_mean=float(g.n0_best.mean()),
                                observed_rise_time=float(observed[c]), predicted_rise_time=predicted, rise_time_difference=predicted - float(observed[c])))
    return per_seed, pd.DataFrame(summary)


# ---------------------------------------------------------------- B4：山の窓の誤差の割合
def peak_window_share(cands: list, seeds: list, loco_star: np.ndarray, targets: dict) -> pd.DataFrame:
    """LOCO の二乗誤差の和のうち山の窓（フレーム 200〜279）が評価窓 W（200〜599）に占める割合 share と、窓の長さの比で割った値 share_per_length。
    J_s = mean_c N0_cs（seed ごと）。peak_window_drop = 山の窓の誤差を 0 にしたときの N0 の減少 ÷ 4 濃度（J の減少）。"""
    length_ratio = (PEAK.stop - PEAK.start) / (vm.WINDOW.stop - vm.WINDOW.start)
    rows = []
    for i, cand in enumerate(cands):
        n0 = loco_n0(loco_star[i], targets)
        for s, seed in enumerate(seeds):
            for f, c in enumerate(CONC):
                target, d = targets[c]
                sq = (loco_star[i, s, f] - target) ** 2
                total, in_peak = sq[vm.WINDOW].sum(), sq[PEAK].sum()
                n0_without = np.sqrt((total - in_peak) / (vm.WINDOW.stop - vm.WINDOW.start)) / d
                rows.append(dict(series=cand["series"], structure=cand["structure"], seed=seed, log10_c=c, n0=float(n0[s, f]), j_seed=float(n0[s].mean()),
                                 share=float(in_peak / total), share_per_length=float(in_peak / total / length_ratio),
                                 n0_share_of_j=float(n0[s, f] / n0[s].sum()), peak_window_drop=float((n0[s, f] - n0_without) / len(CONC)),
                                 peak_window_drop_fraction_of_j=float((n0[s, f] - n0_without) / len(CONC) / n0[s].mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def strip_positions(n: int, centre: float, width: float = 0.3) -> np.ndarray:
    return centre + np.linspace(-width, width, n)


def figure_leave_out(folder: str, basis: str, leave: pd.DataFrame, intervals: pd.DataFrame) -> None:
    """濃度ごとに、1 個体・2 個体を除いた平均の山の高さ。灰の太線 = A0 の 95% 区間、黒の短線 = 観測平均、赤 = 10⁻⁵ の区間の上端を下回る点。"""
    plt = _pyplot()
    peak = intervals[(intervals.basis == basis) & (intervals.feature == "peak")].set_index("log10_c")
    upper = peak.boot_hi[-5.0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, k in zip(axes, (1, 2)):
        for x, c in enumerate(CONC):
            g = leave[(leave.basis == basis) & (leave.log10_c == c) & (leave.k_removed == k)].sort_values("peak")
            low = g.peak < upper
            colors = np.where(low & (c == -6.0), "#d62728", "#1f77b4")
            ax.scatter(strip_positions(len(g), x), g.peak, s=8, c=colors, zorder=3)
            ax.vlines(x - 0.42, peak.boot_lo[c], peak.boot_hi[c], color="0.6", lw=5)
            ax.hlines(peak.observed[c], x - 0.5, x - 0.34, color="k", lw=1.5)
        ax.axhline(upper, color="0.3", ls="--", lw=0.8, label="10$^{-5}$ の 95% 区間の上端")
        ax.set_xticks(range(len(CONC)), [conc_label(c) for c in CONC])
        ax.set_title(f"{k} 個体を除いた平均（{basis}）")
    axes[0].set_ylabel("平均波形の山の高さ [%ΔF/F0]")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save_figure(fig, folder, f"leave_out_peaks_{basis}")


def figure_individuals(folder: str, basis: str, bases: dict, log10_c: np.ndarray, table: pd.DataFrame) -> None:
    """濃度ごとの個体の波形（8〜16 s）。外れぎみ（MAD の 3 倍超の統計量がある）の個体は色分け、他は灰、黒 = 平均。"""
    plt = _pyplot()
    t = np.arange(600) / FS
    ids = table[table.basis == basis]
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8), sharey=True)
    for ax, c in zip(axes, CONC):
        g = ids[ids.log10_c == c].reset_index(drop=True)
        traces = bases[basis][log10_c == c]
        flagged = g.index[g.flagged]
        if len(flagged) > len(plt.cm.tab10.colors):
            raise ValueError(f"外れぎみの個体が色の数より多い: {len(flagged)}")
        for i, trace in enumerate(traces):
            if i not in flagged:
                ax.plot(t, trace, color="0.7", lw=0.7)
        for color, i in zip(plt.cm.tab10.colors, flagged):
            stats = [s for s in INDIVIDUAL_STATS if g.loc[i, f"{s}_flag"]]
            ax.plot(t, traces[i], color=color, lw=1.2, label=f"{g.recording_id[i].split('_')[-1]}（{','.join(stats)}）")
        ax.plot(t, traces.mean(0), color="k", lw=2)
        ax.set_xlim(8, 16)
        ax.set_title(f"{conc_label(c)}（n = {len(traces)}）")
        ax.set_xlabel("時刻 [s]")
        ax.legend(fontsize=6)
    axes[0].set_ylabel(f"V（{basis}）[%ΔF/F0]")
    fig.tight_layout()
    save_figure(fig, folder, f"individual_waveforms_{basis}")


def figure_aligned(folder: str, basis: str, curves: dict) -> None:
    """自分の山の時刻でそろえた平均（実線）と、刺激前の窓でそろえた帰無（破線）。"""
    plt = _pyplot()
    lag = np.arange(-HALF_SPAN, HALF_SPAN + 1) / FS
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    for ax, c in zip(axes, CONC):
        aligned, null = curves[(basis, c)]
        ax.plot(lag, aligned, color="#d62728", lw=1.8, label="そろえた平均（10〜14 s の山）")
        ax.plot(lag, null, color="k", lw=1.2, ls="--", label="帰無（刺激前の窓）")
        ax.set_title(conc_label(c))
        ax.set_xlabel("山の時刻からの時間 [s]")
    axes[0].set_ylabel(f"V（{basis}）[%ΔF/F0]")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, folder, f"aligned_mean_{basis}")


def figure_subsample(folder: str, basis: str, dists: dict, targets: dict) -> None:
    """8 個体の抽出の分布（行 = 統計量、列 = 抽出元の濃度）。縦線 = 10⁻⁶・10⁻⁹ の値。"""
    plt = _pyplot()
    stats = [("peak", "平均の山の高さ [%ΔF/F0]"), ("half_width", "平均の半値幅 [s]"), ("time_range", "個体の山の時刻の幅 [s]")]
    fig, axes = plt.subplots(3, 2, figsize=(9, 8))
    for r, (stat, label) in enumerate(stats):
        for k, source in enumerate((-5.0, -8.0)):
            ax = axes[r, k]
            values = dists[(basis, source)][stat]
            ax.hist(values[~np.isnan(values)], bins=50, color="0.75")
            for target in (-6.0, -9.0):
                v = targets[(basis, target)][stat]
                ax.axvline(v, color=CONC_COLORS[target], lw=1.8, label=f"{conc_label(target)} = {v:.3g}（以下 {np.mean(values <= v):.3f}、以上 {np.mean(values >= v):.3f}）")
            ax.set_xlabel(label)
            ax.set_title(f"{conc_label(source)} から 8 個体（{basis}）", fontsize=8)
            ax.legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, folder, f"subsample_distribution_{basis}")


def figure_prediction_waveforms(folder: str, cands: list, star: dict, targets: dict, controls: dict) -> None:
    """代表候補（行）× 濃度（列）。黒 = 観測の個体平均 v′、青 = LOCO、橙 = in-sample（細線 = seed、太線 = seed 平均）、灰 = 対照の平均波形。"""
    plt = _pyplot()
    t = np.arange(600) / FS
    fig, axes = plt.subplots(len(cands), 4, figsize=(16, 2.3 * len(cands)), sharex=True)
    for i, cand in enumerate(cands):
        for f, c in enumerate(CONC):
            ax = axes[i, f]
            for scheme, color in (("loco", "#1f77b4"), ("insample", "#ff7f0e")):
                ax.plot(t, star[scheme][i, :, f].T, color=color, lw=0.4, alpha=0.4)
                ax.plot(t, star[scheme][i, :, f].mean(0), color=color, lw=1.4, label={"loco": "LOCO", "insample": "in-sample"}[scheme])
            ax.plot(t, controls[("train_mean", c)], color="0.5", lw=1.0, ls="--", label="対照：学習 3 濃度の平均")
            ax.plot(t, controls[("neighbor_mean", c)], color="0.5", lw=1.0, ls=":", label="対照：隣の濃度の平均")
            ax.plot(t, targets[c][0], color="k", lw=1.6, label="観測の平均")
            ax.set_xlim(8, 16)
            if i == 0:
                ax.set_title(conc_label(c))
        axes[i, 0].set_ylabel(f"{cand['series']}\n{cand['structure']}", fontsize=8)
    axes[0, 0].legend(fontsize=6)
    for ax in axes[-1]:
        ax.set_xlabel("時刻 [s]")
    fig.tight_layout()
    save_figure(fig, folder, "prediction_waveforms")


def figure_beta(folder: str, name: str, by_beta: pd.DataFrame, reference: pd.DataFrame, schemes: list) -> None:
    """山の高さの β 依存（seed 平均、候補ごとの線。縦軸は A0 区間の上端の 3 倍までで切る）。行 = scheme、列 = 濃度。灰の帯 = 観測 ±10%、水色の帯 = A0 の 95% 区間。実線 = current、破線 = wide。"""
    plt = _pyplot()
    fig, axes = plt.subplots(len(schemes), 4, figsize=(16, 3.4 * len(schemes)), sharex=True, squeeze=False)
    for r, scheme in enumerate(schemes):
        for ax, c in zip(axes[r], CONC):
            ref = reference.loc[c]
            ax.axhspan(ref.peak_lo, ref.peak_hi, color="#cfe5f5", lw=0)
            ax.axhspan(ref.obs_peak * (1 - PEAK_TOL), ref.obs_peak * (1 + PEAK_TOL), color="0.8", lw=0)
            ax.axhline(ref.obs_peak, color="k", lw=0.8)
            for (series, structure), g in by_beta[(by_beta.scheme == scheme) & (by_beta.log10_c == c)].groupby(["series", "structure"]):
                ax.plot(g.beta, g.peak_mean, color=COLORS[structure], ls="-" if series == "current" else "--", lw=1.0, label=f"{series} {structure}")
            ax.set_xscale("log")
            ax.set_ylim(-0.1 * ref.peak_hi, 3 * ref.peak_hi)          # 小さい β で桁違いに大きくなる線は範囲外で切れる（目安の帯を見えるようにする）
            ax.set_title(f"{conc_label(c)}（{scheme}）", fontsize=9)
    axes[0, 0].legend(fontsize=5)
    for ax in axes[-1]:
        ax.set_xlabel("β")
    axes[0, 0].set_ylabel("予測の山の高さ [%ΔF/F0]")
    fig.suptitle("縦軸は A0 の 95% 区間の上端の 3 倍まで（超える部分は切れている）。灰の帯 = 観測 ±10%、水色の帯 = A0 の 95% 区間", fontsize=8)
    fig.tight_layout()
    save_figure(fig, folder, name)


def figure_shift(folder: str, per_seed: pd.DataFrame, curve: np.ndarray, shifts: np.ndarray) -> None:
    """左：N0 が最小になるずれ [s]（点 = 候補 × seed、黒線 = 中央値）。右：N0 のずれ依存（候補・seed の平均）。正のずれ = 予測を遅らせる。"""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for x, c in enumerate(CONC):
        g = per_seed[per_seed.log10_c == c]
        axes[0].scatter(strip_positions(len(g), x, 0.35), g.best_shift_s, s=6, color=CONC_COLORS[c], alpha=0.6)
        axes[0].hlines(g.best_shift_s.median(), x - 0.4, x + 0.4, color="k", lw=1.5)
        axes[1].plot(shifts / FS, curve[:, :, x].mean(axis=(0, 1)), color=CONC_COLORS[c], label=conc_label(c))
    axes[0].set_xticks(range(len(CONC)), [conc_label(c) for c in CONC])
    axes[0].set_ylabel("N0 が最小になるずれ [s]")
    axes[1].set_xlabel("予測のずれ [s]（正 = 遅らせる）")
    axes[1].set_ylabel("N0（LOCO、β*、平均）")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, folder, "time_shift")


# ---------------------------------------------------------------- 実行
def analysis_a(folder: str, bases: dict, log10_c: np.ndarray, ids: np.ndarray) -> tuple:
    """A0〜A4 の CSV と図。返り値：A0 の表、目安用の参照の表。"""
    intervals = bootstrap_intervals(bases, log10_c)
    intervals.to_csv(os.path.join(folder, "bootstrap_intervals.csv"), index=False)
    interval_overlap(intervals).to_csv(os.path.join(folder, "interval_overlap.csv"), index=False)
    print("A0 完了", flush=True)
    leave = leave_out_table(bases, log10_c, ids)
    leave.to_csv(os.path.join(folder, "leave_out_peaks.csv"), index=False)
    spread(leave, ["basis", "log10_c", "k_removed"], ["peak", "peak_time", "half_width"]).to_csv(os.path.join(folder, "leave_out_summary.csv"), index=False)
    collapse = leave_out_collapse(leave, intervals)
    collapse.to_csv(os.path.join(folder, "leave_out_collapse.csv"), index=False)
    print(f"A1 完了。10⁻⁶ で除いた後の山が 10⁻⁵ の区間の上端を下回る組：{len(collapse)}", flush=True)
    individuals, scales = individual_table(bases, log10_c, ids)
    individuals.to_csv(os.path.join(folder, "individual_peaks.csv"), index=False)
    scales.to_csv(os.path.join(folder, "individual_robust_scale.csv"), index=False)
    print("A2 完了", flush=True)
    aligned, curves = aligned_table(bases, log10_c)
    aligned.to_csv(os.path.join(folder, "aligned_peaks.csv"), index=False)
    print("A3 完了", flush=True)
    subsample, dists, targets = subsample_table(bases, log10_c)
    subsample.to_csv(os.path.join(folder, "subsample_distribution.csv"), index=False)
    print("A4 完了", flush=True)
    for basis in bases:
        figure_leave_out(folder, basis, leave, intervals)
        figure_individuals(folder, basis, bases, log10_c, individuals)
        figure_aligned(folder, basis, curves)
        figure_subsample(folder, basis, dists, targets)
    return intervals, reference_table(intervals)


def analysis_b(folder: str, cands: list, seeds: list, betas: list, corrected: np.ndarray, log10_c: np.ndarray, targets: dict,
               intervals: pd.DataFrame, reference: pd.DataFrame) -> None:
    """B1〜B5 の CSV と図。"""
    long, star = run_models(cands, seeds, betas, corrected, log10_c, targets)
    check_reproduction(cands, star["loco"], targets).to_csv(os.path.join(folder, "reproduction.csv"), index=False)
    print("照合（10 件の j）が通った", flush=True)
    controls = control_waveforms(targets)
    control_table(controls, targets, reference).to_csv(os.path.join(folder, "mean_waveform_controls.csv"), index=False)
    b1 = add_reach(peaks_at_star(long, cands), reference)
    b1.to_csv(os.path.join(folder, "loco_vs_insample_peaks.csv"), index=False)
    columns = ["peak", "peak_time", "half_width", "rise_time", "n0"]
    keys = ["series", "structure", "log10_c", "scheme"]
    by_candidate = spread(b1, keys, columns).merge(b1.groupby(keys)[["reaches_i", "reaches_ii"]].sum().reset_index(), on=keys)
    by_candidate.to_csv(os.path.join(folder, "loco_vs_insample_by_candidate.csv"), index=False)
    candidate_means = b1.groupby(keys)[columns].mean().reset_index()
    spread(candidate_means, ["log10_c", "scheme"], columns).to_csv(os.path.join(folder, "loco_vs_insample_across_candidates.csv"), index=False)
    single = by_beta_table(long, reference, ["single_concentration"])
    single.to_csv(os.path.join(folder, "single_concentration_by_beta.csv"), index=False)
    reach_betas(single, len(seeds)).to_csv(os.path.join(folder, "single_concentration_reach_betas.csv"), index=False)
    by_beta = by_beta_table(long, reference, ["loco", "insample"])
    by_beta.to_csv(os.path.join(folder, "peak_by_beta.csv"), index=False)
    print("B1・B2・B5 完了", flush=True)
    shifts = np.arange(-SHIFT_MAX, SHIFT_MAX + 1)
    curve = n0_by_shift(star["loco"], targets, shifts)
    per_seed, summary = time_shift_tables(cands, seeds, star["loco"], curve, shifts, intervals)
    per_seed.to_csv(os.path.join(folder, "time_shift_per_seed.csv"), index=False)
    summary.to_csv(os.path.join(folder, "time_shift_summary.csv"), index=False)
    peak_window_share(cands, seeds, star["loco"], targets).to_csv(os.path.join(folder, "peak_window_share.csv"), index=False)
    print("B3・B4 完了", flush=True)
    figure_prediction_waveforms(folder, cands, star, targets, controls)
    figure_beta(folder, "peak_by_beta", by_beta, reference, ["loco", "insample"])
    figure_beta(folder, "single_concentration_peak_by_beta", single, reference, ["single_concentration"])
    figure_shift(folder, per_seed, curve, shifts)


def main() -> None:
    plan = vs.load_plan(SEARCH)
    betas, _ = verified_plan_betas(plan)
    seeds = list(plan["selection_seeds"])
    voltage, log10_c, ids = load_inputs()
    vs.check_a_floor(plan["a_floor"], voltage, log10_c)
    null_window()
    cands = load_candidates(betas, seeds)
    corrected = vm.baseline_correct(voltage)
    targets = vs.held_targets(voltage, log10_c, plan["a_floor"])
    bases = {"v_prime": corrected, "raw": voltage}
    with run_folder("peak_1e6_diagnostics", "10⁻⁶ の鋭い山が再現されない理由の切り分け（A：データだけの記述、B：代表候補 10 件の診断。記述・診断のみ）") as folder:
        os.makedirs(os.path.join(folder, "figures"))
        config = dict(plan="docs/peak_1e6_plan.md", search=SEARCH, ledger=LEDGER, ledger_sha256=file_sha256(LEDGER), selection_seeds=seeds,
                      n_betas=len(betas), a_floor=plan["a_floor"], concentrations=CONC, peak_window_frames=[PEAK.start, PEAK.stop],
                      null_window_frames=[null_window().start, null_window().stop], half_span_frames=HALF_SPAN, shift_max_frames=SHIFT_MAX,
                      n_bootstrap=N_BOOT, bootstrap_seed=BOOT_SEED, n_subsample=N_SUBSAMPLE, n_draws=N_DRAWS, subsample_seed=SUBSAMPLE_SEED,
                      mad_limit=MAD_LIMIT, reproduce_peak_tolerance=PEAK_TOL, reproduce_width_tolerance_s=WIDTH_TOL, reproduction_rtol=RTOL,
                      bases=list(bases), candidates=[f"{c['series']} {c['structure']}" for c in cands])
        json.dump(config, open(os.path.join(folder, "config.json"), "w"), ensure_ascii=False, indent=2)
        intervals, reference = analysis_a(folder, bases, log10_c, ids)
        analysis_b(folder, cands, seeds, betas, corrected, log10_c, targets, intervals, reference)
        print(folder)


if __name__ == "__main__":
    main()
