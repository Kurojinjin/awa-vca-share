"""train 4 濃度の実測 V の、刺激直後の山の記述（10⁻⁶ の鋭い山が再現されない理由を調べるための材料）。学習はしない。

使い方（リポジトリの根から）:
    python peak_description.py

濃度ごとに、次を出す（山の窓は evaluate.PEAK_WINDOW の V：10〜14 s）:
  - 個体平均の波形：山の高さ・時刻、半値幅（山の高さの半分を超えている連続区間の長さ）
  - 個体：個体ごとの山の高さ・時刻の中央値と範囲
  - 個体の中央値の波形の山の高さ
  - 1 個体ずつ除いた平均の山の高さの範囲（影響の大きさ）
保存済みの予測（B1 の 2 run と、構造比較の外した濃度の予測）の山の高さも並べる。
train の 48 記録だけを使う。test・Ca は使わない。
"""
import os

import numpy as np
import pandas as pd

from awa_vca import data, evaluate, output, plot
from run import check_source_hashes

B1_RUNS = {"pilot": "results/2026-11-09/175603_pilot", "search_selected": "results/2026-11-09/175614_search_selected"}
HELD_OUT = "results/2026-11-09/215952_structure_waveforms/held_out_predictions.npz"
WINDOW = evaluate._frames(*evaluate.PEAK_WINDOW["voltage"])


def peak(trace: np.ndarray) -> tuple:
    """山の窓の中の最大値と、その時刻 [s]。"""
    k = int(np.argmax(trace[WINDOW]))
    return float(trace[WINDOW][k]), (WINDOW.start + k) / data.FS


def half_width(trace: np.ndarray) -> float:
    """山の高さの半分を超えている、山を含む連続区間の長さ [s]。"""
    top = WINDOW.start + int(np.argmax(trace[WINDOW]))
    level = trace[top] / 2
    left, right = top, top
    while left > 0 and trace[left - 1] > level:
        left -= 1
    while right < len(trace) - 1 and trace[right + 1] > level:
        right += 1
    return (right - left + 1) / data.FS


def describe(voltage: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    rows = []
    for c in sorted(set(log10_c)):
        traces = voltage[log10_c == c]
        mean = traces.mean(0)
        individual = np.array([peak(t) for t in traces])
        loo = [peak(np.delete(traces, i, axis=0).mean(0))[0] for i in range(len(traces))]
        mean_peak, mean_time = peak(mean)
        rows.append(dict(log10_c=c, n=len(traces), mean_peak=mean_peak, mean_peak_time=mean_time, mean_half_width=half_width(mean),
                         median_waveform_peak=peak(np.median(traces, axis=0))[0],
                         individual_peak_median=float(np.median(individual[:, 0])), individual_peak_min=float(individual[:, 0].min()),
                         individual_peak_max=float(individual[:, 0].max()),
                         individual_time_median=float(np.median(individual[:, 1])),
                         individual_time_range=float(individual[:, 1].max() - individual[:, 1].min()),
                         leave_one_out_peak_min=float(min(loo)), leave_one_out_peak_max=float(max(loo)),
                         sustained_14_20=float(mean[evaluate._frames(14, 20)].mean())))
    return pd.DataFrame(rows)


def individual_table(voltage, log10_c) -> pd.DataFrame:
    rows = []
    for c in sorted(set(log10_c)):
        for i, t in enumerate(voltage[log10_c == c]):
            p, time = peak(t)
            rows.append(dict(log10_c=c, individual=i, peak=p, peak_time=time, half_width=half_width(t)))
    return pd.DataFrame(rows)


def saved_prediction_peaks(concentrations) -> pd.DataFrame:
    rows = []
    for name, folder in B1_RUNS.items():
        saved = np.load(os.path.join(folder, "predictions.npz"))
        for c in concentrations:
            p, time = peak(saved[f"voltage_c{c:g}"])
            rows.append(dict(source=f"B1 {name}（train 全体で学習。この濃度を含む）", log10_c=c, peak=p, peak_time=time))
    held = np.load(HELD_OUT)
    for key in held.files:
        if "_search" not in key:
            continue
        for f, c in enumerate(held["held_out"]):
            values = [peak(held[key][s, f]) for s in range(held[key].shape[0])]
            rows.append(dict(source=f"構造比較 {key}（この濃度を外して学習、fresh seed 平均）", log10_c=float(c),
                             peak=float(np.mean([v[0] for v in values])), peak_time=float(np.mean([v[1] for v in values]))))
    return pd.DataFrame(rows)


def plot_individuals(path, voltage, log10_c):
    plt = plot._pyplot()
    t = data.time_axis()
    concentrations = sorted(set(log10_c))
    fig, axes = plt.subplots(1, len(concentrations), figsize=(4.2 * len(concentrations), 3.4), sharey=True)
    for ax, c in zip(axes, concentrations):
        traces = voltage[log10_c == c]
        for tr in traces:
            ax.plot(t, tr, lw=0.6, alpha=0.7)
        ax.plot(t, traces.mean(0), color="k", lw=2, label="平均")
        ax.plot(t, np.median(traces, axis=0), color="k", lw=1.2, ls="--", label="中央値")
        ax.axvspan(10, 20, color="y", alpha=0.12, lw=0)
        ax.set_xlim(8, 16)
        ax.set_title(f"10^{c:g}（n = {len(traces)}）")
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel("V %ΔF/F0")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    with output.run_folder("peak_description", "train 4 濃度の V の刺激直後の山の記述（10⁻⁶ の山が再現されない理由の材料、学習なし）") as folder:
        build(folder)


def build(folder: str) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, _, log10_c = data.load_traces(recordings)
    summary = describe(voltage, log10_c)
    summary.to_csv(os.path.join(folder, "peak_summary.csv"), index=False)
    individual_table(voltage, log10_c).to_csv(os.path.join(folder, "individual_peaks.csv"), index=False)
    saved_prediction_peaks(sorted(set(log10_c))).to_csv(os.path.join(folder, "prediction_peaks.csv"), index=False)
    os.makedirs(os.path.join(folder, "figures"))
    plot_individuals(os.path.join(folder, "figures", "individuals_8_16s.png"), voltage, log10_c)
    print(folder)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
