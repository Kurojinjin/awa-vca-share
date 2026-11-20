"""山の時刻をそろえた平均の図の、縦軸を全濃度でそろえた版（表示だけ。計算は v_peak_stability と同じ関数）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_peak_alignment_figure.py

出力：
  peak_alignment_shared_y.png   縦軸を 5 濃度で共通にした版（単体）
  peak_alignment_both.png       上段＝濃度ごとの縦軸（151837 の peak_alignment.png と同じ表示）、下段＝共通の縦軸
そろえた平均・増分の値は、151837_v_peak_stability の alignment.csv と一致することを確かめる（合わなければ止まる）。
図の文字は英語。
"""
import os

import numpy as np
import pandas as pd

import v_metrics as vm
import v_peak_stability as ps
from awa_vca import output, plot

SAVED_ALIGNMENT = "results/2026-11-17/151837_v_peak_stability/alignment.csv"
X_LIMITS = (9, 16)


def shared_limits(waves: dict) -> tuple:
    """表示する時刻の範囲の中での、全濃度・そろえる前後の最小と最大に 5% の余白。"""
    shown = slice(int(X_LIMITS[0] * ps.FS), int(X_LIMITS[1] * ps.FS) + 1)
    values = np.concatenate([np.concatenate([plain[shown], aligned[shown]]) for plain, aligned in waves.values()])
    low, high = np.nanmin(values), np.nanmax(values)
    margin = 0.05 * (high - low)
    return low - margin, high + margin


def draw_row(axes, waves: dict, alignment: pd.DataFrame, limits: tuple = None) -> None:
    """1 段（5 濃度）。limits を渡すと、その縦軸を全パネルに使う。"""
    t = np.arange(600) / ps.FS
    for ax, c in zip(axes, ps.CONCENTRATIONS):
        plain, aligned = waves[c]
        ps.stimulus_band(ax)
        ax.plot(t, plain, color="k", lw=1.4, label="mean, not aligned")
        ax.plot(t, aligned, color=ps.COLOR[c], lw=1.4, label="mean after aligning peak times")
        rows = alignment[alignment.concentration == c].set_index("window")
        ax.set_title(f"{ps.LABEL[c]}: peak gain {rows.loc['peak_window', 'height_gain']:+.2f}\n"
                     f"null (pre-stimulus window) gain {rows.loc['null_window', 'height_gain']:+.2f}", fontsize=9)
        ax.set_xlim(*X_LIMITS)
        ax.set_xlabel("time [s]")
        if limits is not None:
            ax.set_ylim(*limits)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")


NOTE = ("Diagnostic only: mean after aligning each recording's peak time. Aligning noise maxima alone also raises the peak (null gain). "
        "Sharpness after alignment is not evidence of reproducibility.")


def figure_shared(plt, folder, waves, alignment, limits):
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.0), sharey=True)
    draw_row(axes, waves, alignment, limits)
    axes[0].set_ylabel("V [%dF/F0], common y-axis")
    fig.suptitle(NOTE, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "peak_alignment_shared_y.png"), dpi=150)
    plt.close(fig)


def figure_both(plt, folder, waves, alignment, limits):
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.6))
    draw_row(axes[0], waves, alignment)
    draw_row(axes[1], waves, alignment, limits)
    axes[0, 0].set_ylabel("V [%dF/F0], y-axis per concentration")
    axes[1, 0].set_ylabel("V [%dF/F0], common y-axis")
    fig.suptitle(NOTE + "\nTop: y-axis per concentration. Bottom: same curves on a common y-axis.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "peak_alignment_both.png"), dpi=150)
    plt.close(fig)


def main():
    with output.run_folder("v_peak_alignment_figure", "山の時刻をそろえた平均の図の、縦軸を全濃度でそろえた版（表示だけ、5 濃度、図は英語）") as folder:
        voltage, log10_c, _ = ps.load_records()
        corrected = vm.baseline_correct(voltage)
        traces = {c: corrected[log10_c == c] for c in ps.CONCENTRATIONS}
        alignment, _, waves = ps.alignment_tables(traces)
        saved = pd.read_csv(SAVED_ALIGNMENT)
        for column in ["unaligned_height", "aligned_height", "height_gain"]:
            if not np.allclose(alignment[column], saved[column], rtol=1e-12, atol=1e-12):
                raise ValueError(f"alignment.csv の {column} と合わない")
        limits = shared_limits(waves)
        plt = plot._pyplot()
        figure_shared(plt, folder, waves, alignment, limits)
        figure_both(plt, folder, waves, alignment, limits)
        with open(os.path.join(folder, "README.md"), "w") as f:
            f.write("# 山の時刻をそろえた平均の図：縦軸を全濃度でそろえた版\n\n"
                    "- スクリプト：`v_peak_alignment_figure.py`。表示だけを変えた図で、新しい計算・数値は無い。\n"
                    f"- 波形と増分は `{SAVED_ALIGNMENT}` と一致することを確かめた（相対差 1e-12 以内）。定義・制約は、そのフォルダの REPORT.md の 2.6 節。\n"
                    f"- 共通の縦軸：{limits[0]:.2f}〜{limits[1]:.2f} %ΔF/F0（表示範囲 9〜16 s の中の、全濃度・そろえる前後の最小と最大に 5% の余白）。\n"
                    "- `peak_alignment_shared_y.png`：共通の縦軸の版（単体）。\n"
                    "- `peak_alignment_both.png`：上段が濃度ごとの縦軸、下段が共通の縦軸。\n"
                    "- 10⁻⁷（test）の記録列を含む。そろえた後の山の鋭さは、再現性の根拠にしない。\n")
        print(folder)


if __name__ == "__main__":
    main()
