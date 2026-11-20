"""Ca にも、山の時刻をそろえた平均の診断を当てる（表示と記述だけ。学習なし）。V の診断は v_peak_stability の C 補助 2。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_ca_peak_alignment.py

Fig1D の N2 の 5 濃度・64 記録列（10⁻⁷ を含む）。V と Ca は同じ列で対応するので、列の組を保つ。
V は基準補正する（記録列ごとに刺激前フレーム 0〜199 の平均を引く。v_metrics と同じ）。
Ca は元のデータの正規化のまま使う（フレーム 180〜199 の平均が F/F0 = 1、つまり刺激の直前が 0 %ΔF/F0。既存の Ca の解析と同じ）。
Ca は褪色補正なしで刺激前に下がり続けるので、0〜199 の平均を引くと刺激の直前が 0 より下にずれる（154620 の版の誤り）。平滑化なし。
そろえ方は 2 通り：
  own_peak  各記録列の Ca の山（フレーム 200〜399、evaluate.PEAK_WINDOW の Ca）を、その濃度の中央値へそろえる
  v_peak    同じ列の V の山（フレーム 200〜279）をそろえる移動量を、そのまま Ca に当てる
帰無の対照：
  own_peak → 刺激前の同じ長さの窓（フレーム 0〜199）の最大で同じ手順
  v_peak   → V の移動量を、別の記録列へずらして当てる（列の対応を外す。n − 1 通りの巡回）
出すもの：平均の山の高さ・時刻・半値幅、最大の立ち上がりの傾き、移動量、V と Ca の山の時刻の対応。図の文字は英語。
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import v_metrics as vm
import v_peak_stability as ps
from awa_vca import data, output, plot
from run import check_source_hashes

CA_PEAK = slice(200, 400)       # Ca の山の窓：10.00〜19.95 s（evaluate.PEAK_WINDOW の Ca）
CA_NULL = slice(0, 200)         # 帰無の窓：刺激前の同じ長さ
SLOPE_HALF = 5                  # 傾きは前後 5 フレーム（0.5 s の幅）の差
X_LIMITS = (9, 22)


def load_pairs() -> tuple:
    """64 記録列の V と Ca（同じ列の組）。返り値：voltage (64, 600) 基準補正済み、calcium (64, 600) 元の正規化のまま、log10_c (64,)。単位は %ΔF/F0。"""
    recordings = data.load_recordings("data/recordings.csv")
    check_source_hashes(recordings)
    voltage, calcium, log10_c = data.load_traces(recordings)
    if not (recordings.v_column == recordings.ca_column).all():
        raise ValueError("V と Ca の列番号が対応していない行がある")
    counts = {c: int((log10_c == c).sum()) for c in sorted(set(log10_c.tolist()))}
    if counts != ps.N_RECORDS:
        raise ValueError(f"濃度ごとの記録数が想定と違う: {counts}")
    just_before = calcium[:, 180:200].mean(axis=1)
    if np.abs(just_before).max() > 0.05:
        raise ValueError(f"Ca の刺激直前（フレーム 180〜199）の平均が 0 %ΔF/F0 でない記録列がある: 最大 {np.abs(just_before).max():.3f}")
    return vm.baseline_correct(voltage), calcium, log10_c


def peak_frames(records: np.ndarray, window: slice) -> np.ndarray:
    return window.start + np.argmax(records[:, window], axis=1)


def shifts_to_median(top: np.ndarray) -> np.ndarray:
    """各記録列の山のフレームを、中央値（切り捨て）へそろえる移動量 [フレーム]。"""
    return int(np.floor(np.median(top))) - top


def shifted_mean(records: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """記録列 (n, 600) を shift フレームずつずらして平均する。全記録列がそろわないフレームは NaN。"""
    shifted = np.full(records.shape, np.nan)
    for i, s in enumerate(shift):
        if s >= 0:
            shifted[i, s:] = records[i, :600 - s]
        else:
            shifted[i, :600 + s] = records[i, -s:]
    return np.where(np.isfinite(shifted).all(axis=0), shifted.mean(axis=0), np.nan)


def max_slope(wave: np.ndarray, window: slice) -> float:
    """窓の中の最大の立ち上がりの傾き [%ΔF/F0 / s]：(x[k+5] − x[k−5]) ÷ 0.5 s の最大。"""
    k = np.arange(window.start, window.stop)
    return float(np.nanmax((wave[k + SLOPE_HALF] - wave[k - SLOPE_HALF]) / (2 * SLOPE_HALF / ps.FS)))


def describe(wave: np.ndarray, window: slice) -> dict:
    """平均波形の山の高さ・時刻・半値幅と、最大の傾き。"""
    top = window.start + int(np.nanargmax(wave[window]))
    width, reason, _ = ps.half_width(wave, top)
    return dict(height=float(wave[top]), time_s=top / ps.FS, half_width_s=width, half_width_reason=reason, max_slope=max_slope(wave, window))


def unpaired_gains(calcium: np.ndarray, shift: np.ndarray, plain_height: float) -> np.ndarray:
    """帰無：V の移動量を別の記録列へずらして当てたときの、Ca の山の高さの増分（n − 1 通りの巡回）。"""
    gains = [np.nanmax(shifted_mean(calcium, np.roll(shift, r))[CA_PEAK]) - plain_height for r in range(1, len(shift))]
    return np.array(gains)


def alignment_tables(voltage: dict, calcium: dict) -> tuple:
    rows, record_rows, waves = [], [], {}
    for c in ps.CONCENTRATIONS:
        v_top, ca_top = peak_frames(voltage[c], ps.PEAK), peak_frames(calcium[c], CA_PEAK)
        plain = calcium[c].mean(axis=0)
        own_shift, v_shift = shifts_to_median(ca_top), shifts_to_median(v_top)
        own, by_v = shifted_mean(calcium[c], own_shift), shifted_mean(calcium[c], v_shift)
        null_top = peak_frames(calcium[c], CA_NULL)
        null_gain = np.nanmax(shifted_mean(calcium[c], shifts_to_median(null_top))[CA_NULL]) - plain[CA_NULL].max()
        unpaired = unpaired_gains(calcium[c], v_shift, describe(plain, CA_PEAK)["height"])
        rho, _ = spearmanr(v_top, ca_top)
        base = dict(concentration=c, n_records=len(ca_top))
        for name, wave, shift in [("not_aligned", plain, np.zeros(len(ca_top), int)), ("own_peak", own, own_shift), ("v_peak", by_v, v_shift)]:
            valid = np.flatnonzero(np.isfinite(wave))
            rows.append(dict(base, alignment=name, **describe(wave, CA_PEAK), shift_min_frames=int(shift.min()), shift_max_frames=int(shift.max()),
                             shift_sd_s=float(shift.std(ddof=1) / ps.FS), valid_first_frame=int(valid.min()), valid_last_frame=int(valid.max())))
        rows[-2]["height_gain"], rows[-2]["null_gain_pre_window"] = rows[-2]["height"] - rows[-3]["height"], float(null_gain)
        rows[-1]["height_gain"] = rows[-1]["height"] - rows[-3]["height"]
        rows[-1]["null_gain_unpaired_min"], rows[-1]["null_gain_unpaired_max"] = float(unpaired.min()), float(unpaired.max())
        rows[-1]["spearman_v_ca_peak_time"] = float(rho)
        rows[-1]["median_ca_minus_v_peak_time_s"] = float(np.median(ca_top - v_top) / ps.FS)
        record_rows += [dict(base, record=i, v_peak_frame=int(v), ca_peak_frame=int(k), ca_peak_height=float(calcium[c][i, k]),
                             own_shift_frames=int(a), v_shift_frames=int(b))
                        for i, (v, k, a, b) in enumerate(zip(v_top, ca_top, own_shift, v_shift))]
        waves[c] = dict(not_aligned=plain, own_peak=own, v_peak=by_v)
    return pd.DataFrame(rows), pd.DataFrame(record_rows), waves


def shared_limits(waves: dict) -> tuple:
    shown = slice(int(X_LIMITS[0] * ps.FS), int(X_LIMITS[1] * ps.FS) + 1)
    values = np.concatenate([w[shown] for by_name in waves.values() for w in by_name.values()])
    low, high = np.nanmin(values), np.nanmax(values)
    return low - 0.05 * (high - low), high + 0.05 * (high - low)


def draw_row(axes, waves: dict, table: pd.DataFrame, name: str, label: str, limits: tuple = None) -> None:
    t = np.arange(600) / ps.FS
    for ax, c in zip(axes, ps.CONCENTRATIONS):
        ax.axvspan(10, 20, color="#f2e6a6", alpha=0.35, lw=0)
        ax.plot(t, waves[c]["not_aligned"], color="k", lw=1.4, label="Ca mean, not aligned")
        ax.plot(t, waves[c][name], color=ps.COLOR[c], lw=1.4, label=label)
        row = table[(table.concentration == c) & (table.alignment == name)].iloc[0]
        null = (f"null (pre-stimulus window) {row.null_gain_pre_window:+.2f}" if name == "own_peak"
                else f"null (unpaired shifts) {row.null_gain_unpaired_min:+.2f} to {row.null_gain_unpaired_max:+.2f}")
        ax.set_title(f"{ps.LABEL[c]} (n = {ps.N_RECORDS[c]}): peak gain {row.height_gain:+.2f}\n{null}", fontsize=9)
        ax.set_xlim(*X_LIMITS)
        ax.set_xlabel("time [s]")
        if limits is not None:
            ax.set_ylim(*limits)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper right")


def figure(plt, folder, waves, table, limits, filename):
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.8))
    draw_row(axes[0], waves, table, "own_peak", "after aligning each recording's Ca peak", limits)
    draw_row(axes[1], waves, table, "v_peak", "after applying the V-peak shifts of the same recording", limits)
    scale = "common y-axis" if limits is not None else "y-axis per concentration"
    axes[0, 0].set_ylabel(f"Ca [%dF/F0], {scale}")
    axes[1, 0].set_ylabel(f"Ca [%dF/F0], {scale}")
    fig.suptitle("Diagnostic only: Ca mean waveform after aligning peak times. Yellow: stimulus 10-20 s. No smoothing. Ca as distributed (0 = mean of the last 1 s before stimulus).\n"
                 "Top: aligned on each recording's own Ca peak (window 10-20 s). Bottom: shifted by the V-peak alignment of the paired recording. "
                 "Sharpness after alignment is not evidence of reproducibility.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, filename), dpi=150)
    plt.close(fig)


METHODS = dict(own_peak="after aligning each recording's Ca peak", v_peak="after applying the V-peak shifts of the same recording")
METHOD_NOTE = dict(own_peak="Each recording is shifted so that its own Ca peak (window 10-20 s) falls on the median peak time.",
                   v_peak="Each Ca recording is shifted by the amount that aligns the V peak of the same recording (window 10-14 s).")


def figure_one_method(plt, folder, waves, table, name, limits):
    """1 つのそろえ方だけの図。上段＝濃度ごとの縦軸、下段＝同じ曲線を共通の縦軸で（V の peak_alignment_both.png と同じ並び）。"""
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.8))
    draw_row(axes[0], waves, table, name, METHODS[name])
    draw_row(axes[1], waves, table, name, METHODS[name], limits)
    axes[0, 0].set_ylabel("Ca [%dF/F0], y-axis per concentration")
    axes[1, 0].set_ylabel("Ca [%dF/F0], common y-axis")
    fig.suptitle(f"Diagnostic only: Ca mean waveform after aligning peak times. {METHOD_NOTE[name]}\n"
                 "Top: y-axis per concentration. Bottom: the same curves on a common y-axis (only the axis differs). "
                 "Yellow: stimulus 10-20 s. No smoothing.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"ca_alignment_{name}_both_axes.png"), dpi=150)
    plt.close(fig)


def main():
    with output.run_folder("v_ca_peak_alignment", "Ca の山の時刻をそろえた平均の診断（Ca の山・同じ列の V の山の 2 通り、5 濃度、学習なし、図は英語）") as folder:
        v, ca, log10_c = load_pairs()
        voltage = {c: v[log10_c == c] for c in ps.CONCENTRATIONS}
        calcium = {c: ca[log10_c == c] for c in ps.CONCENTRATIONS}
        table, records, waves = alignment_tables(voltage, calcium)
        table.to_csv(os.path.join(folder, "ca_alignment.csv"), index=False)
        records.to_csv(os.path.join(folder, "ca_alignment_records.csv"), index=False)
        plt = plot._pyplot()
        figure(plt, folder, waves, table, None, "ca_two_methods_per_concentration_y.png")
        figure(plt, folder, waves, table, shared_limits(waves), "ca_two_methods_shared_y.png")
        for name in METHODS:
            figure_one_method(plt, folder, waves, table, name, shared_limits(waves))
        print(folder)


if __name__ == "__main__":
    main()
