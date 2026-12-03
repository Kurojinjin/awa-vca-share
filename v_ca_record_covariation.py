"""V と Ca の記録ごとの対応の確認（docs/v_ca_record_covariation_plan.md）。モデルを当てはめないデータの記述。

読むもの：data/recordings.csv の Fig1D・N2 の 64 記録（10⁻⁷ を含む）。
V′・Ca′ (records, 600) %ΔF/F0 = 記録ごとに刺激前（フレーム 0〜199）の平均を引いたもの。
使い方：python v_ca_record_covariation.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from awa_vca import data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.waveform_features import baseline_slope

RECORDINGS = "data/recordings.csv"
PRE = slice(0, 200)
STIM_ONSET_S = 10.0
WINDOWS = {"onset_narrow": (10, 11), "onset_wide": (10, 13), "sustained": (13, 20), "post": (20, 25)}
FEATURES = list(WINDOWS) + ["pre_slope"]
CRITERION_FEATURES = ["onset_narrow", "onset_wide", "sustained"]
PEAK_WINDOW = (10, 15)
N_PERMUTATIONS = 2000
SEED = 20261201
BIN_S = 1.0
LAG_BINS = range(-3, 4)


# ---------------------------------------------------------------- 読み込み
def load() -> tuple:
    """返り値：V′ (64, 600)、Ca′ (64, 600)、log10_c (64,)、recording_id のリスト。"""
    table = data.load_recordings(RECORDINGS)
    table = table[(table.panel == "Fig1D") & (table.genotype == "N2")].sort_values("recording_id")
    if len(table) != 64:
        raise ValueError(f"Fig1D・N2 の記録が 64 でない: {len(table)}")
    voltage, calcium, log10_c = data.load_traces(table)
    v = voltage - voltage[:, PRE].mean(axis=1, keepdims=True)
    ca = calcium - calcium[:, PRE].mean(axis=1, keepdims=True)
    return v, ca, log10_c, table.recording_id.tolist()


def frames(window: tuple) -> slice:
    return slice(int(round(window[0] * data.FS)), int(round(window[1] * data.FS)))


# ---------------------------------------------------------------- 特徴量
def record_features(trace: np.ndarray) -> dict:
    """trace (records, 600) → {名前: (records,)}。窓平均と刺激前の傾き。"""
    out = {name: trace[:, frames(w)].mean(axis=1) for name, w in WINDOWS.items()}
    out["pre_slope"] = baseline_slope(trace)
    return out


def within_rank(x: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """濃度の中の順位を (rank − 1)/(n − 1) − 0.5 に直す（濃度の効果を除く）。"""
    out = np.empty_like(x)
    for c in np.unique(log10_c):
        idx = np.flatnonzero(log10_c == c)
        ranks = x[idx].argsort().argsort()
        out[idx] = ranks / (len(idx) - 1) - 0.5
    return out


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


# ---------------------------------------------------------------- 記録の水準
def correlation_table(fv: dict, fc: dict, log10_c: np.ndarray) -> pd.DataFrame:
    """全 5×5 の組 × 濃度（と pooled）の ρ。"""
    rows = []
    for nv in FEATURES:
        for nc in FEATURES:
            for c in np.unique(log10_c):
                m = log10_c == c
                rows.append(dict(v_feature=nv, ca_feature=nc, concentration=int(c), n=int(m.sum()), rho=rho(fv[nv][m], fc[nc][m])))
            rows.append(dict(v_feature=nv, ca_feature=nc, concentration="pooled", n=len(log10_c),
                             rho=rho(within_rank(fv[nv], log10_c), within_rank(fc[nc], log10_c))))
    return pd.DataFrame(rows)


def permuted_rhos(a: np.ndarray, b: np.ndarray, log10_c: np.ndarray, rng: np.random.Generator) -> dict:
    """同じ濃度の中で b の並びを入れ替えたときの ρ（濃度ごとと pooled）。返り値 {濃度: (N_PERMUTATIONS,)}。"""
    concentrations = np.unique(log10_c)
    out = {int(c): np.empty(N_PERMUTATIONS) for c in concentrations}
    out["pooled"] = np.empty(N_PERMUTATIONS)
    ra = within_rank(a, log10_c)
    for k in range(N_PERMUTATIONS):
        shuffled = b.copy()
        for c in concentrations:
            idx = np.flatnonzero(log10_c == c)
            shuffled[idx] = b[rng.permutation(idx)]
            out[int(c)][k] = rho(a[idx], shuffled[idx])
        out["pooled"][k] = rho(ra, within_rank(shuffled, log10_c))
    return out


def summary_table(corr: pd.DataFrame, fv: dict, fc: dict, log10_c: np.ndarray) -> pd.DataFrame:
    """主の組（同じ名前）：濃度ごとと pooled の ρ、帰無の |ρ| の中央値と 95 % 点。"""
    rng = np.random.default_rng(SEED)
    rows = []
    for name in FEATURES:
        null = permuted_rhos(fv[name], fc[name], log10_c, rng)
        sub = corr[(corr.v_feature == name) & (corr.ca_feature == name)]
        for _, r in sub.iterrows():
            key = r.concentration if r.concentration == "pooled" else int(r.concentration)
            absn = np.abs(null[key])
            rows.append(dict(feature=name, concentration=r.concentration, n=r.n, rho=r.rho,
                             null_abs_median=float(np.median(absn)), null_abs_q95=float(np.quantile(absn, 0.95))))
    return pd.DataFrame(rows)


def criterion_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in FEATURES:
        sub = summary[summary.feature == name]
        per_c = sub[sub.concentration != "pooled"]
        pooled = sub[sub.concentration == "pooled"].iloc[0]
        n_pos = int((per_c.rho > 0).sum())
        rows.append(dict(feature=name, n_positive=n_pos, n_concentrations=len(per_c), pooled_rho=pooled.rho,
                         pooled_null_q95=pooled.null_abs_q95, sign_ok=n_pos >= 4, pooled_ok=pooled.rho > pooled.null_abs_q95))
    out = pd.DataFrame(rows)
    out["both"] = out.sign_ok & out.pooled_ok
    return out


# ---------------------------------------------------------------- 濃度の水準
def rise_times(mean: np.ndarray) -> dict:
    """平均波形 (600,) → 山の高さ、山の時刻・半分到達の時刻（刺激開始から [s]）。
    山 ≤ 0 のときは時刻を NaN、理由 "nonpositive_peak"（waveform_features と同じ扱い）。"""
    seg = mean[frames(PEAK_WINDOW)]
    k_peak = int(seg.argmax())
    peak = float(seg[k_peak])
    if peak <= 0:
        return dict(peak=peak, t_peak=np.nan, t_half=np.nan, note="nonpositive_peak")
    k_half = int(np.flatnonzero(seg >= 0.5 * peak)[0])
    start = PEAK_WINDOW[0] - STIM_ONSET_S
    return dict(peak=peak, t_peak=start + k_peak / data.FS, t_half=start + k_half / data.FS, note="")


def concentration_table(v: np.ndarray, ca: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    rows = []
    for c in np.unique(log10_c):
        m = log10_c == c
        row = dict(concentration=int(c), n=int(m.sum()))
        for label, trace in (("v", v), ("ca", ca)):
            mean = trace[m].mean(axis=0)
            for name, w in WINDOWS.items():
                row[f"{label}_{name}"] = float(mean[frames(w)].mean())
            for key, value in rise_times(mean).items():
                row[f"{label}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 時間の関係（補助）
def binned_residuals(trace: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """記録 − 同じ濃度の他の記録の平均（自分を除く）を、10〜30 s で 1 s の区間平均に。(records, 20)。"""
    resid = np.empty_like(trace)
    for c in np.unique(log10_c):
        idx = np.flatnonzero(log10_c == c)
        total = trace[idx].sum(axis=0)
        resid[idx] = trace[idx] - (total - trace[idx]) / (len(idx) - 1)
    width = int(round(BIN_S * data.FS))
    seg = resid[:, frames((10, 30))]
    return seg.reshape(len(trace), -1, width).mean(axis=2)


def lag_table(v: np.ndarray, ca: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    """ずれ L 区間（正 = V が先：V の区間 t と Ca の区間 t + L）の Pearson 相関の、濃度ごとの中央値。"""
    bv, bc = binned_residuals(v, log10_c), binned_residuals(ca, log10_c)
    rows = []
    for c in np.unique(log10_c):
        idx = np.flatnonzero(log10_c == c)
        for lag in LAG_BINS:
            values = []
            for i in idx:
                a, b = (bv[i, :len(bv[i]) - lag], bc[i, lag:]) if lag >= 0 else (bv[i, -lag:], bc[i, :lag])
                values.append(np.corrcoef(a, b)[0, 1])
            rows.append(dict(concentration=int(c), lag_s=lag * BIN_S, median_r=float(np.median(values)), n=len(idx)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def scatter_figure(fv: dict, fc: dict, log10_c: np.ndarray, corr: pd.DataFrame, path: str) -> None:
    concentrations = np.unique(log10_c)
    fig, axes = plt.subplots(len(FEATURES), len(concentrations), figsize=(3.0 * len(concentrations), 2.6 * len(FEATURES)))
    for i, name in enumerate(FEATURES):
        for j, c in enumerate(concentrations):
            ax = axes[i, j]
            m = log10_c == c
            ax.scatter(fv[name][m], fc[name][m], s=16, color="k")
            r = corr[(corr.v_feature == name) & (corr.ca_feature == name) & (corr.concentration == int(c))].rho.iloc[0]
            ax.set_title(f"log10 c = {int(c)}  rho = {r:+.2f}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"Ca {name}", fontsize=9)
            if i == len(FEATURES) - 1:
                ax.set_xlabel(f"V {name}", fontsize=9)
            ax.tick_params(labelsize=7)
    fig.suptitle("Record-level V vs Ca features within each concentration (Fig1D N2, 64 records). Units: %dF/F0 (pre_slope: %/s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 報告
def md(df: pd.DataFrame) -> str:
    return markdown_table(df, 3)


def report_text(folder: str, crit: pd.DataFrame, summary: pd.DataFrame, conc: pd.DataFrame, lag: pd.DataFrame) -> str:
    wide = summary.pivot_table(index="feature", columns="concentration", values="rho", aggfunc="first").reindex(FEATURES)
    null = summary.pivot_table(index="feature", columns="concentration", values="null_abs_q95", aggfunc="first").reindex(FEATURES)
    lag_wide = lag.pivot_table(index="concentration", columns="lag_s", values="median_r")
    return "\n".join([
        "# V と Ca の記録ごとの対応の確認",
        "",
        "- 計画：docs/v_ca_record_covariation_plan.md（2026-12-01、利用者と合意）。モデルを当てはめないデータの記述。",
        f"- データ：data/recordings.csv の Fig1D・N2 の 64 記録（10⁻⁷ を含む）。V′・Ca′ = 刺激前（フレーム 0〜199）の平均を引いた %ΔF/F0。結果フォルダ：{folder}",
        "- 前提：V と Ca は同じ CSV の同じ列番号で対応する。animal_id は不明。対応が無い結果のときは「対応が無い」と「列の対応が違う」を区別できない。",
        f"- 窓：{WINDOWS}（s）。pre_slope = 0〜10 s の一次の傾き（陰性対照）。帰無：濃度の中で Ca の記録を入れ替え {N_PERMUTATIONS} 回（seed {SEED}）。",
        "",
        "## 記述の基準（事前に固定）",
        "onset・sustained の組で、(1) ρ > 0 が 4/5 濃度以上、(2) pooled ρ が帰無の |ρ| の 95 % 点を超える、(3) pre_slope の組がこの 2 つを満たさない、のすべてなら「記録のばらつきに V と Ca の共通の成分がある」と書く。偶然でも 4/5 以上は約 19 %。",
        "",
        md(crit),
        "",
        "## 記録の水準：同じ名前の組の Spearman ρ（濃度ごと、pooled = 濃度の中の順位をまとめたもの）",
        md(wide.reset_index()),
        "",
        "帰無（濃度の中で入れ替え）の |ρ| の 95 % 点（偶然で出る大きさの目安。検定ではない）",
        md(null.reset_index()),
        "",
        "- 全 5×5 の組：correlations.csv。散布図：scatter_by_concentration.png。",
        "",
        "## 濃度の水準：平均波形の特徴（全記録）",
        "時刻は刺激開始（10 s）から [s]。peak = 10〜15 s の最大、t_half = その 50 % に初めて達した時刻。平均波形の雑音（V の 4.5 Hz を含む）で、山は正に、時刻は早めに偏りうる。",
        md(conc),
        "",
        "## 時間の関係（補助）：残差（自分を除く濃度平均との差）の 1 s 区間平均の相関、濃度ごとの中央値",
        "正のずれ = V が先。1 s の区間平均は 2 Hz 以上を強く減らす。2 Hz 以上の連動は根拠に使わない。",
        md(lag_wide.reset_index()),
        "",
        "## 解釈",
        "（critic に通したあとに追記する）",
        "",
    ])


def main() -> int:
    with run_folder("v_ca_record_covariation", "V と Ca の記録ごとの対応の確認（Fig1D N2 64 記録、データの記述）") as folder:
        v, ca, log10_c, ids = load()
        fv, fc = record_features(v), record_features(ca)
        features = pd.DataFrame(dict(recording_id=ids, concentration=log10_c.astype(int),
                                     **{f"v_{k}": x for k, x in fv.items()}, **{f"ca_{k}": x for k, x in fc.items()}))
        corr = correlation_table(fv, fc, log10_c)
        summary = summary_table(corr, fv, fc, log10_c)
        crit = criterion_table(summary)
        conc = concentration_table(v, ca, log10_c)
        lag = lag_table(v, ca, log10_c)
        for name, df in dict(features=features, correlations=corr, summary=summary, criteria=crit,
                             concentration_table=conc, lag=lag).items():
            df.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        scatter_figure(fv, fc, log10_c, corr, os.path.join(folder, "scatter_by_concentration.png"))
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report_text(folder, crit, summary, conc, lag))
        print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
