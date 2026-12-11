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


RESIDUAL_LABELS = {"residual": "prediction - eval mean (%dF/F0)", "squared_error": "squared error / d^2"}


def y_axis_label(sharey: bool) -> str:
    return "shared y axis" if sharey else "y axis per panel"


def share_limits(axes: list) -> None:
    """axes の縦軸の範囲を、全体の最小〜最大にそろえる（描いた後に呼ぶ）。"""
    limits = np.array([ax.get_ylim() for ax in axes])
    for ax in axes:
        ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())


def draw_residuals(name: str, model_curves: dict, null_curve: np.ndarray, kind: str, path: str, sharey: bool = False) -> None:
    """model_curves {group: (F, 5, 600)}、null_curve (F, 5, 600)、kind = "residual"（%ΔF/F0）または "squared_error"（無次元、/d²）
    → 段 = モデル、列 = 濃度の図。色 = fold 中央値と 10〜90 % の幅、灰 = 帰無。縦軸は sharey = False ならパネルごと、True なら共通
    （squared_error は採点の 4 濃度だけで共通にし、10⁻⁹ の列は別の範囲。10⁻⁹ は分母が小さく値が大きいので、含めると 4 濃度がつぶれる）。採点の窓（T[200]〜T[599]）に網、10⁻⁹ は採点の外。"""
    if kind not in RESIDUAL_LABELS:
        raise ValueError(f"kind は {list(RESIDUAL_LABELS)} のどちらか: {kind}")
    null_med, null_low, null_high = fold_summary(null_curve)
    fig, axes = plt.subplots(len(model_curves), len(ALL_C), figsize=(3.0 * len(ALL_C), 1.9 * len(model_curves)), sharex=True, sharey=False)
    for row, (group, stack) in enumerate(model_curves.items()):
        median, low, high = fold_summary(stack)
        for c, log10_c in enumerate(ALL_C):
            ax = axes[row, c]
            ax.axvspan(T[200], T[599], color="tab:gray", alpha=0.08, lw=0)
            ax.fill_between(T, null_low[c], null_high[c], color="tab:gray", alpha=0.2, lw=0)
            ax.plot(T, null_med[c], color="tab:gray", ls="--", lw=1.0)
            ax.fill_between(T, low[c], high[c], color=MODELS[group], alpha=0.25, lw=0)
            ax.plot(T, median[c], color=MODELS[group], lw=1.4)
            if kind == "residual":
                ax.axhline(0, color="black", lw=0.6)
            if row == 0:
                ax.set_title(f"10^{log10_c}" + (" (not scored)" if log10_c == ALL_C[0] else ""))
            if c == 0:
                ax.set_ylabel(group)
            if row == len(model_curves) - 1:
                ax.set_xlabel("time (s)")
    label = y_axis_label(sharey)
    if sharey:
        columns = range(1, len(ALL_C)) if kind == "squared_error" else range(len(ALL_C))
        share_limits([axes[row, c] for row in range(len(model_curves)) for c in columns])
        if kind == "squared_error":
            share_limits(list(axes[:, 0]))
            label = "y shared over 4 scored conc.; 10^-9 separate"
    handles = [plt.Line2D([], [], color="tab:gray", ls="--", lw=1.0), plt.Rectangle((0, 0), 1, 1, color="tab:gray", alpha=0.08)]
    fig.legend(handles, ["train mean (null): fold median and 10-90%", "scored window (frames 200-599)"], loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"{SIGNALS[name]}: {RESIDUAL_LABELS[kind]}, fold median and 10-90% band (16 judged folds; {label})", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_band(name: str, predicted: dict, observed: np.ndarray, scale: np.ndarray, path: str, sharey: bool = False) -> None:
    """図 c：再現した波形のまわりの揺らぎ。predicted {group: (F, 5, 600)}（seed 平均の予測）、observed (F, 5, 600)（評価平均）、
    scale (F, 5, 600)（σ/√m、%ΔF/F0）→ 段 = モデル、列 = 濃度。太線 = 予測の fold 中央値、帯 = その ± scale の fold 中央値、
    細い灰 = fold ごとの評価平均。縦軸は sharey = False ならパネルごと、True なら全パネル共通。採点の窓に網、10⁻⁹ は採点の外。"""
    half = np.median(scale, axis=0)
    fig, axes = plt.subplots(len(predicted), len(ALL_C), figsize=(3.0 * len(ALL_C), 1.9 * len(predicted)), sharex=True, sharey=sharey)
    for row, (group, stack) in enumerate(predicted.items()):
        center = np.median(stack, axis=0)
        for c, log10_c in enumerate(ALL_C):
            ax = axes[row, c]
            ax.axvspan(T[200], T[599], color="tab:gray", alpha=0.08, lw=0)
            for trace in observed[:, c]:
                ax.plot(T, trace, color="tab:gray", lw=0.4, alpha=0.6)
            ax.fill_between(T, center[c] - half[c], center[c] + half[c], color=MODELS[group], alpha=0.3, lw=0)
            ax.plot(T, center[c], color=MODELS[group], lw=1.4)
            if row == 0:
                ax.set_title(f"10^{log10_c}" + (" (not scored)" if log10_c == ALL_C[0] else ""))
            if c == 0:
                ax.set_ylabel(group)
            if row == len(predicted) - 1:
                ax.set_xlabel("time (s)")
    handles = [plt.Line2D([], [], color="tab:gray", lw=0.6), plt.Rectangle((0, 0), 1, 1, color="tab:red", alpha=0.3)]
    fig.legend(handles, ["observed eval mean, each fold", "prediction (fold median) ± sigma/sqrt(m) (fold median)"], loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"{SIGNALS[name]}: reproduced waveform and expected fluctuation of an m-record eval mean (16 judged folds; {y_axis_label(sharey)})", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_standardized(name: str, model_z: dict, null_z: np.ndarray, path: str) -> None:
    """図 d：標準化した残差 z = (予測 − 評価平均)/(σ/√m)（無次元）。model_z {group: (F, 5, 600)}、null_z (F, 5, 600)
    → 段 = モデル、列 = 濃度。色 = fold 中央値と 10〜90 %、灰 = 帰無。±1（点線）・±2（破線）。縦軸は全パネルで共通。"""
    null_med, null_low, null_high = fold_summary(null_z)
    fig, axes = plt.subplots(len(model_z), len(ALL_C), figsize=(3.0 * len(ALL_C), 1.9 * len(model_z)), sharex=True, sharey=True)
    for row, (group, stack) in enumerate(model_z.items()):
        median, low, high = fold_summary(stack)
        for c, log10_c in enumerate(ALL_C):
            ax = axes[row, c]
            ax.axvspan(T[200], T[599], color="tab:gray", alpha=0.08, lw=0)
            for level, style in ((1, ":"), (2, "--")):
                ax.axhline(level, color="black", lw=0.5, ls=style)
                ax.axhline(-level, color="black", lw=0.5, ls=style)
            ax.fill_between(T, null_low[c], null_high[c], color="tab:gray", alpha=0.2, lw=0)
            ax.plot(T, null_med[c], color="tab:gray", ls="--", lw=1.0)
            ax.fill_between(T, low[c], high[c], color=MODELS[group], alpha=0.25, lw=0)
            ax.plot(T, median[c], color=MODELS[group], lw=1.2)
            if row == 0:
                ax.set_title(f"10^{log10_c}" + (" (not scored)" if log10_c == ALL_C[0] else ""))
            if c == 0:
                ax.set_ylabel(group)
            if row == len(model_z) - 1:
                ax.set_xlabel("time (s)")
    handles = [plt.Line2D([], [], color="tab:gray", ls="--", lw=1.0), plt.Line2D([], [], color="black", ls="--", lw=0.5)]
    fig.legend(handles, ["train mean (null): fold median and 10-90%", "|z| = 2 (dotted: 1)"], loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"{SIGNALS[name]}: (prediction - eval mean) / (sigma/sqrt(m)), fold median and 10-90% band (16 judged folds; shared y axis)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
