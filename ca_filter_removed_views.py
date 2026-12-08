"""ca_filter_removed の保存波形の別の描き方 2 つ（記述。新しい順伝播・当てはめ・判定はしない。利用者の依頼 2026-12-08）。

入力：results/2026-12-08/ca_filter_removed/082717/waveforms.npz（観測 (F, 5, 600)、フィルタあり・なし (F, S, 5, 600)。F = 16 fold、S = 5 seed）。
図 1（fold_lines_<panel>.png）：時刻ごとの中央値を取らず、16 fold の線をそのまま重ねる。行 = 観測・フィルタあり・フィルタなし、列 = 濃度。
    予測は fold ごとの seed 平均。予測の行には、観測の 16 本を薄い灰色で重ねる。
図 2（mean_waveforms.png）：16 fold の平均（予測は fold × seed の平均）。
    各記録は 16 fold のうちちょうど 4 回ずつ評価側に入るので、観測の fold 平均の平均は全記録の平均にほぼ一致する
    （Fig1D は fold の濃度ごとの記録数が一定なので、fold ごとの褪色の補正 ρ の違いを除いて一致。Fig5AB は記録数が 4〜8 本で変わるので近似）。
使い方（リポジトリの直下で）：python ca_filter_removed_views.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from awa_vca.check_folder import run_folder

SOURCE = "results/2026-12-08/ca_filter_removed/082717/waveforms.npz"
PANELS = ("Fig1D", "Fig5AB_case_b")
CONCENTRATIONS = (-9, -8, -7, -6, -5)
SERIES = {"obs": ("観測（外側評価の平均）", "black"), "filtered": ("フィルタあり（τ_K 0.4 s）", "tab:blue"), "unfiltered": ("フィルタなし（b_C·z）", "tab:orange")}
T = np.arange(600) / 20.0


def read(panel: str) -> dict:
    """fold ごとの線 (F, 5, 600)：観測はそのまま、予測は seed 平均。"""
    with np.load(SOURCE) as d:
        lines = dict(obs=d[f"{panel}_obs"], filtered=d[f"{panel}_filtered"].mean(axis=1), unfiltered=d[f"{panel}_unfiltered"].mean(axis=1))
    if lines["obs"].shape != lines["filtered"].shape:
        raise ValueError(f"形が合わない: {lines['obs'].shape}・{lines['filtered'].shape}")
    return lines


def style(ax, title: str) -> None:
    ax.axvspan(10, 20, color="0.93", zorder=0)
    ax.set_xlim(8, 30)
    ax.set_title(title, fontsize=9)


def fold_lines(panel: str, lines: dict, path: str) -> None:
    fig, axes = plt.subplots(3, 5, figsize=(17, 9), sharex=True, sharey="col")
    for i, (name, (label, color)) in enumerate(SERIES.items()):
        for c, log10_c in enumerate(CONCENTRATIONS):
            ax = axes[i, c]
            if name != "obs":
                ax.plot(T, lines["obs"][:, c].T, color="0.75", lw=0.5)
            ax.plot(T, lines[name][:, c].T, color=color, lw=0.7, alpha=0.8)
            style(ax, f"{label}  10^{log10_c}")
        axes[i, 0].set_ylabel("Ca (%ΔF/F0)")
    for ax in axes[-1]:
        ax.set_xlabel("時刻 (s)")
    fig.suptitle(f"{panel}：判定の 16 fold の線をそのまま重ねた Ca（予測は fold ごとの seed 平均、予測の行の灰色は観測の 16 本）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def mean_waveforms(all_lines: dict, path: str) -> None:
    fig, axes = plt.subplots(len(all_lines), 5, figsize=(17, 3.2 * len(all_lines)), squeeze=False)
    for i, (panel, lines) in enumerate(all_lines.items()):
        for c, log10_c in enumerate(CONCENTRATIONS):
            ax = axes[i, c]
            for name, (label, color) in SERIES.items():
                ax.plot(T, lines[name][:, c].mean(axis=0), color=color, lw=1.3, label=label)
            style(ax, f"{panel}  10^{log10_c}")
            ax.set_xlabel("時刻 (s)")
        axes[i, 0].set_ylabel("Ca (%ΔF/F0)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("16 fold の平均の Ca（観測は全記録の平均にほぼ一致。予測は fold × seed の平均）", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    with run_folder("ca_filter_removed", "082717 の波形を fold の線の重ね描きと 16 fold の平均で描き直す（記述）") as out:
        all_lines = {panel: read(panel) for panel in PANELS}
        for panel, lines in all_lines.items():
            fold_lines(panel, lines, os.path.join(out, f"fold_lines_{panel}.png"))
        mean_waveforms(all_lines, os.path.join(out, "mean_waveforms.png"))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(__doc__ + "\n## 図\n\n" + "".join(f"![](fold_lines_{p}.png)\n\n" for p in PANELS) + "![](mean_waveforms.png)\n\n"
                    "フィルタなしの線は、フィルタありで当てはめた係数から z を読んだもので、当てはめ直したモデルの予測ではない。\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
