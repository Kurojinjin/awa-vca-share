"""観測と予測の波形の図：fold ごとの学習平均、fold の中央値と 10〜90 % の幅、段 = モデル・列 = 濃度の格子。と、matplotlib の準備。

波形は (folds, 5 濃度, 600)（濃度の順は timebase.ALL_C）、単位は %ΔF/F0。新しい当てはめはしない（保存済みの予測と観測を描くだけ）。
pyplot：日本語フォントと体裁を設定した Agg の matplotlib.pyplot。draw は設定を足さない plain の pyplot で描く（結合モデルの再現波形の図の見た目を保つため）。
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from awa_vca.base.timebase import ALL_C, T  # noqa: E402

RUN_NAME = "coupled_waveforms"
MODELS = {"main_r3": "tab:red", "oneway_r3": "tab:orange", "kq_zero_r3": "tab:olive", "g5_r3": "tab:green", "direct_r3": "tab:blue", "tandem": "tab:purple", "filter": "tab:brown"}
SIGNALS = {"v": "V", "ca": "Ca (bleach removed)"}
JAPANESE_FONT = "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"


def pyplot():
    import matplotlib.font_manager as fm
    if os.path.exists(JAPANESE_FONT):
        fm.fontManager.addfont(JAPANESE_FONT)
        plt.rcParams["font.family"] = fm.FontProperties(fname=JAPANESE_FONT).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    return plt


def train_means(records: list, name: str) -> np.ndarray:
    """fold ごとの外側学習の記録 (n, 600) → 5 濃度の濃度平均 (F, 5, 600)。"""
    return np.array([[rec[f"train_{name}"][rec["train_c"] == c].mean(axis=0) for c in ALL_C] for rec in records])


def fold_summary(stack: np.ndarray) -> tuple:
    """(F, 5, 600) → fold の中央値・10 % 点・90 % 点、それぞれ (5, 600)。"""
    low, median, high = np.percentile(stack, [10, 50, 90], axis=0)
    return median, low, high


def draw(name: str, observed: np.ndarray, null: np.ndarray, predicted: dict, path: str) -> None:
    """observed・null (F, 5, 600)、predicted {group: (F, 5, 600)} → 段 = モデル、列 = 濃度の図。"""
    obs, null_med = fold_summary(observed)[0], fold_summary(null)[0]
    fig, axes = plt.subplots(len(predicted), len(ALL_C), figsize=(3.0 * len(ALL_C), 1.9 * len(predicted)), sharex=True, sharey=True)
    for row, (group, stack) in enumerate(predicted.items()):
        median, low, high = fold_summary(stack)
        for c, log10_c in enumerate(ALL_C):
            ax = axes[row, c]
            ax.fill_between(T, low[c], high[c], color=MODELS[group], alpha=0.2, lw=0)
            ax.plot(T, null_med[c], color="tab:gray", ls="--", lw=1.0, label="train mean")
            ax.plot(T, obs[c], color="black", lw=1.0, label="observed (eval mean)")
            ax.plot(T, median[c], color=MODELS[group], lw=1.4, label=f"{group} (median, 10-90%)")
            if row == 0:
                ax.set_title(f"10^{log10_c}")
            if c == 0:
                ax.set_ylabel(group)
            if row == len(predicted) - 1:
                ax.set_xlabel("time (s)")
    handles = [plt.Line2D([], [], color="black", lw=1.0), plt.Line2D([], [], color="tab:gray", ls="--", lw=1.0)]
    fig.legend(handles, ["observed: eval mean (fold median)", "train mean (fold median)"], loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"{SIGNALS[name]}: prediction = seed mean, fold median and 10-90% band (16 judged folds)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
