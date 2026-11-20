"""図。評価した全濃度を並べる（良い例だけを選ばない）。灰 = 実測の個体、色 = 実測の個体平均、黒破線 = 予測（刺激だけから生成）。"""
import os

import numpy as np

from awa_vca.data import time_axis

ROLE_COLOR = {"train": "#2a78d6", "test": "#eb6834"}
JAPANESE_FONT = "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    if os.path.exists(JAPANESE_FONT):
        fm.fontManager.addfont(JAPANESE_FONT)
        plt.rcParams["font.family"] = fm.FontProperties(fname=JAPANESE_FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    return plt


def observed_vs_predicted(path: str, observed: np.ndarray, log10_c: np.ndarray, roles: dict, predictions: dict, key: str, label: str) -> None:
    """濃度ごとに、実測（個体と平均）と予測を重ねる。observed (recordings, T)、predictions {c: predict の出力}。"""
    plt = _pyplot()
    t = time_axis()
    concentrations = sorted(predictions)
    fig, axes = plt.subplots(1, len(concentrations), figsize=(4 * len(concentrations), 3.4), sharey=True)
    for ax, c in zip(axes, concentrations):
        traces = observed[log10_c == c]
        ax.plot(t, traces.T, color="0.8", lw=0.5)
        ax.plot(t, traces.mean(0), color=ROLE_COLOR[roles[c]], lw=1.6, label="実測の平均")
        ax.plot(t, predictions[c][key], "k--", lw=1.3, label="予測")
        ax.axvspan(10, 20, color="y", alpha=0.1)
        ax.set_title(f"10^{c:g}（{roles[c]}、{len(traces)} 個体）", color=ROLE_COLOR[roles[c]])
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel(label)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def calcium_stage(path: str, roles: dict, predictions: dict) -> None:
    """Ca の段の中間量：ゲート φ、流入 J、潜在 C と K 後の y。"""
    plt = _pyplot()
    t = time_axis()
    concentrations = sorted(predictions)
    fig, axes = plt.subplots(3, len(concentrations), figsize=(4 * len(concentrations), 7.5), sharex=True, sharey="row")
    for j, c in enumerate(concentrations):
        p = predictions[c]
        axes[0, j].plot(t, p["phi"], color="C4")
        axes[1, j].plot(t, p["influx"], color="C2")
        axes[2, j].plot(t, p["latent_calcium"], color="C1", label="潜在 C")
        axes[2, j].plot(t, p["filtered"], "k:", label="K 後の y")
        axes[0, j].set_title(f"10^{c:g}（{roles[c]}）", color=ROLE_COLOR[roles[c]])
        axes[2, j].set_xlabel("時刻 [s]")
    axes[0, 0].set_ylabel("ゲート φ")
    axes[1, 0].set_ylabel("流入 J = G0 φ")
    axes[2, 0].set_ylabel("潜在 Ca（任意単位）")
    axes[2, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
