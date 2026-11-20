"""山の時刻をそろえる移動量を、同じ記録列の V と Ca の両方に当てた平均の図（表示と記述だけ。学習なし）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_ca_joint_alignment.py

そろえ方は 2 通り（v_ca_peak_alignment と同じ定義・同じ関数）：
  ca_peak  各記録列の Ca の山（フレーム 200〜399）を、その濃度の中央値へそろえる移動量
  v_peak   各記録列の V の山（フレーム 200〜279）を、その濃度の中央値へそろえる移動量
どちらの移動量も、同じ列の V と Ca に同じだけ当てる。V は基準補正（0〜199 の平均を引く）、Ca は元の正規化のまま。
出力：そろえ方ごとに 1 枚（上段 V、下段 Ca、各段の縦軸は 5 濃度で共通）、平均の山の高さと増分の CSV。図の文字は英語。
Ca の結果（own_peak・v_peak の Ca）は 155334_v_ca_peak_alignment の ca_alignment.csv と一致することを確かめる。
"""
import os

import numpy as np
import pandas as pd

import v_ca_peak_alignment as cpa
import v_peak_stability as ps
from awa_vca import output, plot

SAVED_CA = "results/2026-11-17/155334_v_ca_peak_alignment/ca_alignment.csv"
SIGNALS = dict(V=ps.PEAK, Ca=cpa.CA_PEAK)           # 山の高さを測る窓
SHIFT_SOURCE = dict(ca_peak="Ca", v_peak="V")       # 移動量をどちらの山から作るか
TITLE = dict(ca_peak="Shifts that align each recording's Ca peak, applied to both V and Ca",
             v_peak="Shifts that align each recording's V peak, applied to both V and Ca")


def joint_waves(records: dict) -> tuple:
    """records[c] = dict(V=(n, 600), Ca=(n, 600))。返り値：waves[name][c][signal] = (not_aligned, aligned) と高さの表。"""
    rows, waves = [], {name: {} for name in SHIFT_SOURCE}
    for c in ps.CONCENTRATIONS:
        for name, source in SHIFT_SOURCE.items():
            shift = cpa.shifts_to_median(cpa.peak_frames(records[c][source], SIGNALS[source]))
            waves[name][c] = {}
            for signal, window in SIGNALS.items():
                plain = records[c][signal].mean(axis=0)
                aligned = cpa.shifted_mean(records[c][signal], shift)
                waves[name][c][signal] = (plain, aligned)
                rows.append(dict(concentration=c, n_records=len(shift), alignment=name, signal=signal,
                                 unaligned_height=float(plain[window].max()), aligned_height=float(np.nanmax(aligned[window])),
                                 height_gain=float(np.nanmax(aligned[window]) - plain[window].max()),
                                 aligned_peak_time_s=float((window.start + np.nanargmax(aligned[window])) / ps.FS)))
    return waves, pd.DataFrame(rows)


def check_against_saved(table: pd.DataFrame) -> None:
    saved = pd.read_csv(SAVED_CA)
    for name, saved_name in [("ca_peak", "own_peak"), ("v_peak", "v_peak")]:
        mine = table[(table.alignment == name) & (table.signal == "Ca")].aligned_height.to_numpy()
        theirs = saved[saved.alignment == saved_name].height.to_numpy()
        if not np.allclose(mine, theirs, rtol=1e-12, atol=1e-12):
            raise ValueError(f"{name} の Ca の高さが {SAVED_CA} と合わない")


def row_limits(waves_one: dict, signal: str) -> tuple:
    shown = slice(int(cpa.X_LIMITS[0] * ps.FS), int(cpa.X_LIMITS[1] * ps.FS) + 1)
    values = np.concatenate([w[shown] for c in ps.CONCENTRATIONS for w in waves_one[c][signal]])
    low, high = np.nanmin(values), np.nanmax(values)
    return low - 0.05 * (high - low), high + 0.05 * (high - low)


def figure(plt, folder, waves_one: dict, table: pd.DataFrame, name: str) -> None:
    t = np.arange(600) / ps.FS
    fig, axes = plt.subplots(2, 5, figsize=(19, 7.8))
    for r, signal in enumerate(SIGNALS):
        limits = row_limits(waves_one, signal)
        for ax, c in zip(axes[r], ps.CONCENTRATIONS):
            plain, aligned = waves_one[c][signal]
            ax.axvspan(10, 20, color="#f2e6a6", alpha=0.35, lw=0)
            ax.plot(t, plain, color="k", lw=1.4, label=f"{signal} mean, not aligned")
            ax.plot(t, aligned, color=ps.COLOR[c], lw=1.4, label=f"{signal} mean, aligned")
            row = table[(table.concentration == c) & (table.alignment == name) & (table.signal == signal)].iloc[0]
            ax.set_title(f"{signal}, {ps.LABEL[c]} (n = {ps.N_RECORDS[c]})\npeak {row.unaligned_height:.2f} -> {row.aligned_height:.2f} "
                         f"(gain {row.height_gain:+.2f})", fontsize=9)
            ax.set_xlim(*cpa.X_LIMITS)
            ax.set_ylim(*limits)
            ax.set_xlabel("time [s]")
        axes[r, 0].set_ylabel(f"{signal} [%dF/F0], common y-axis in this row")
        axes[r, 0].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle(f"Diagnostic only: {TITLE[name]}. Top: V (baseline-corrected). Bottom: Ca (as distributed).\n"
                 "Yellow: stimulus 10-20 s. No smoothing. Aligning noise maxima also raises the peak; sharpness after alignment is not evidence of reproducibility.",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"v_and_ca_{name}_shifts.png"), dpi=150)
    plt.close(fig)


def main():
    with output.run_folder("v_ca_joint_alignment", "山をそろえる移動量（Ca の山・V の山の 2 通り）を同じ列の V と Ca の両方に当てた平均の図（5 濃度、学習なし、図は英語）") as folder:
        v, ca, log10_c = cpa.load_pairs()
        records = {c: dict(V=v[log10_c == c], Ca=ca[log10_c == c]) for c in ps.CONCENTRATIONS}
        waves, table = joint_waves(records)
        check_against_saved(table)
        table.to_csv(os.path.join(folder, "joint_alignment.csv"), index=False)
        plt = plot._pyplot()
        for name in SHIFT_SOURCE:
            figure(plt, folder, waves[name], table, name)
        print(folder)


if __name__ == "__main__":
    main()
