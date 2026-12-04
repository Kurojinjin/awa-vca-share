"""Fig1D の V の刺激直後の山を、記録ごとに見る（記述。2026-12-04、利用者が承認した進め方の ②）。

問い：平均波形では 10⁻⁶ の山（2.59）が 10⁻⁵（1.85）より高い。これは記録ごとの山の高さの違いか、それとも次のどちらかで説明できるか。
    (a) 山の時刻が記録ごとにばらつき、平均すると山がなだらかになる
    (b) 10⁻⁶ の記録が 8 本と少ない
量（濃度ごと。V′ = 刺激前 0〜9.95 s の平均を引いた V、%ΔF/F0）：
    山の窓 P = フレーム 200〜279（10〜14 s）。記録ごとの山 = max_P V′、山の時刻 = argmax_P V′。
    平均波形の山 = max_P mean_records V′。
    そろえた平均の山：各記録を、山の時刻が濃度ごとの中央値に来るようにずらして平均した波形の max_P。
        ずらした端は NaN にして、平均から除く（値を作らない）。
    なまり = 平均波形の山 / そろえた平均の山（1 に近いほど、時刻のばらつきの影響が小さい）。
雑音の参照：記録ごとの最大値とそろえた平均は、雑音（4.5 Hz の成分を含む）で上に偏る。
    同じ長さの刺激前の窓 Q = フレーム 100〜179 で、同じ量を計算して並べる（刺激が無くても出る山の大きさ）。
p 値・検定・信頼区間は使わない。読み込むのは data/recordings.csv の Fig1D・N2 の 64 記録（v_ca_record_covariation.load）。

使い方（リポジトリの直下で）：
    python v_peak_alignment.py [--draft <scratchpad のフォルダ>]
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import v_ca_record_covariation as covariation
from awa_vca import data
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from beta_scale_check import ALL_C
from concentration_weight_check import T

RUN_NAME = "v_peak_alignment"
PEAK = slice(200, 280)          # 10〜14 s
NOISE = slice(100, 180)         # 5〜9 s（刺激前、同じ長さ）


def record_peaks(v: np.ndarray, window: slice) -> tuple:
    """V′ (n, 600) → 記録ごとの山の高さ (n,) と、山のフレーム (n,)（window の中の最大）。"""
    segment = v[:, window]
    return segment.max(axis=1), window.start + segment.argmax(axis=1)


def shift(trace: np.ndarray, lag: int) -> np.ndarray:
    """trace (600,) を lag フレームだけ右へずらす。はみ出た端は NaN。"""
    out = np.full(trace.shape, np.nan)
    if lag >= 0:
        out[lag:] = trace[:len(trace) - lag]
    else:
        out[:lag] = trace[-lag:]
    return out


def aligned_mean(v: np.ndarray, peak_frames: np.ndarray) -> np.ndarray:
    """記録ごとの山のフレームを中央値にそろえて平均した波形 (600,)。ずらした端の NaN は平均から除く。"""
    target = int(np.median(peak_frames))
    return np.nanmean(np.array([shift(trace, target - frame) for trace, frame in zip(v, peak_frames)]), axis=0)


def summary_row(v: np.ndarray, window: slice) -> dict:
    """1 濃度の V′ (n, 600) → 平均波形の山、そろえた平均の山、なまり、記録ごとの山と時刻の分布。"""
    heights, frames = record_peaks(v, window)
    mean_peak = v.mean(axis=0)[window].max()
    aligned_peak = aligned_mean(v, frames)[window].max()
    q25, med, q75 = np.percentile(heights, [25, 50, 75])
    t25, tmed, t75 = np.percentile(T[frames], [25, 50, 75])
    return dict(n=len(v), mean_peak=float(mean_peak), aligned_peak=float(aligned_peak), blunting=float(mean_peak / aligned_peak),
                record_peak_median=float(med), record_peak_q25=float(q25), record_peak_q75=float(q75),
                peak_time_median=float(tmed), peak_time_q25=float(t25), peak_time_q75=float(t75), peak_time_iqr=float(t75 - t25))


def summarize(v: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    """濃度 × 窓（山の窓・刺激前の雑音の窓）の表。"""
    rows = []
    for c in ALL_C:
        for name, window in (("peak_10_14s", PEAK), ("noise_5_9s", NOISE)):
            rows.append(dict(log10_c=c, window=name, **summary_row(v[log10_c == c], window)))
    return pd.DataFrame(rows)


def per_record(v: np.ndarray, log10_c: np.ndarray, ids: list) -> pd.DataFrame:
    heights, frames = record_peaks(v, PEAK)
    noise, _ = record_peaks(v, NOISE)
    return pd.DataFrame(dict(recording_id=ids, log10_c=log10_c.astype(int), peak=heights, peak_time_s=T[frames], noise_peak=noise))


def draw(v: np.ndarray, log10_c: np.ndarray, path: str) -> None:
    """濃度ごとに、記録（細線）、平均波形（黒）、山の時刻をそろえた平均（赤）。縦軸は全パネルでそろえる。"""
    fig, axes = plt.subplots(1, len(ALL_C), figsize=(3.2 * len(ALL_C), 3.0), sharex=True, sharey=True)
    for ax, c in zip(axes, ALL_C):
        x = v[log10_c == c]
        _, frames = record_peaks(x, PEAK)
        ax.plot(T, x.T, color="tab:gray", lw=0.4, alpha=0.5)
        ax.plot(T, x.mean(axis=0), color="black", lw=1.2, label="mean")
        ax.plot(T, aligned_mean(x, frames), color="tab:red", lw=1.0, label="peak-aligned mean")
        ax.axvspan(T[PEAK.start], T[PEAK.stop - 1], color="tab:blue", alpha=0.08)
        ax.set_title(f"10^{c} (n = {len(x)})")
        ax.set_xlim(5, 25)
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("V' (%dF/F0)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report_text(out: str, table: pd.DataFrame, sha256: dict) -> str:
    peak = table[table.window == "peak_10_14s"].drop(columns="window")
    noise = table[table.window == "noise_5_9s"].drop(columns="window")
    return "\n".join([
        "# Fig1D の V の刺激直後の山を記録ごとに見る（記述）",
        "",
        f"- データ：data/recordings.csv の Fig1D・N2 の 64 記録（v_ca_record_covariation.load、V′ = 刺激前の平均を引いた V）。結果：{out}。コードの sha256 は config.json。",
        "- 山の窓：10〜14 s（フレーム 200〜279）。雑音の参照：刺激前 5〜9 s（フレーム 100〜179、同じ長さ）。",
        "- そろえた平均：各記録の山の時刻を、濃度ごとの中央値にそろえて平均した波形の山。なまり = 平均波形の山 / そろえた平均の山。",
        "- 記録ごとの最大値とそろえた平均は、雑音（4.5 Hz の成分を含む）で上に偏る。偏りの大きさは雑音の窓の行で見る。4.5 Hz の成分は補正も除外もしていない。",
        "- 判定には使わない記述。p 値・検定・信頼区間は使わない。",
        "",
        "## 山の窓（10〜14 s）",
        "",
        markdown_table(peak, 3),
        "",
        "## 雑音の参照（刺激前 5〜9 s）",
        "",
        markdown_table(noise, 3),
        "",
        "## 図",
        "",
        "![](peak_alignment.png)",
        "",
        "- 灰 = 記録、黒 = 平均波形、赤 = 山の時刻をそろえた平均。青の帯 = 山の窓。",
        "",
    ])


def write(out: str, v: np.ndarray, log10_c: np.ndarray, ids: list) -> pd.DataFrame:
    table = summarize(v, log10_c)
    table.to_csv(os.path.join(out, "peak_summary.csv"), index=False)
    per_record(v, log10_c, ids).to_csv(os.path.join(out, "peaks_by_record.csv"), index=False)
    draw(v, log10_c, os.path.join(out, "peak_alignment.png"))
    return table


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draft", help="results に書かず、このフォルダに書く")
    args = parser.parse_args(argv)
    v, _, log10_c, ids = covariation.load()
    if args.draft:
        print(markdown_table(write(args.draft, v, log10_c, ids), 3))
        return 0
    with run_folder(RUN_NAME, "Fig1D の V の刺激直後の山を記録ごとに見る（10⁻⁶ が平均波形で高く見える理由の記述）") as out:
        table = write(out, v, log10_c, ids)
        sha256 = {path: data.file_sha256(path) for path in ["v_peak_alignment.py", "v_ca_record_covariation.py", "data/recordings.csv"]}
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(peak_frames=[PEAK.start, PEAK.stop], noise_frames=[NOISE.start, NOISE.stop], sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(out, table, sha256))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
