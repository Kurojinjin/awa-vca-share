"""20 fold の波形図（results/2026-11-27/v_waveform_comparison/225718）を、修論に載せる英語の版として描き直す（2026-11-28、利用者の依頼）。

描く内容は 225718 と同じ（主図 20・補足図 20・分割セット 1 の概観図 1）。文字を英語にし、図の中の脚注は図注（captions_en.md）へ移した。
読むのは 225718 に保存した CSV だけ（観測・予測・個々の記録・分母・Q_c）。学習・予測・採点はしない。data/source/ は読まない。
描く前の照合（許容差 1e-12）：
1. records_by_fold.csv の記録の濃度別平均 = waveforms_by_fold.csv の observed。
2. scales_by_fold.csv の d = q_by_fold.csv の d（全系列）。
使い方：python -m analyses.thesis_figures.v_waveforms_en
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from awa_vca.base import data  # noqa: E402
from awa_vca.check_folder import run_folder  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures", "v_method"))
import make_method_figures as base  # noqa: E402  （import しても描画しない）

PURPOSE = "225718 の 20 fold の波形図を、修論用に英語の文字・タイトル・図注で描き直す（保存済みの CSV だけを読む）"
SOURCE = "results/2026-11-27/v_waveform_comparison/225718"
SOURCE_FILES = ["waveforms_by_fold.csv", "records_by_fold.csv", "scales_by_fold.csv", "q_by_fold.csv", "REPORT.md"]
FOLDS = [(s, f) for s in range(1, 6) for f in range(1, 5)]
CONCENTRATIONS = [-9, -8, -7, -6, -5]
TOLERANCE = 1e-12
CODE_FILES = ["analyses/thesis_figures/v_waveforms_en.py", "figures/v_method/make_method_figures.py", "awa_vca/check_folder.py"]

# 色と線は 225718 と同じ。label は凡例、short は各パネルの Q_c の行。
STYLE = {
    "observed": dict(color=base.BLACK, lw=1.1, ls="-", label="Observed mean of test recordings"),
    "A": dict(color="#6E6E6E", lw=0.9, ls="-", label="A: single reservoir", short="A"),
    "B": dict(color="#3A3A3A", lw=0.9, ls="--", label="B: two-stage reservoir", short="B"),
    "E": dict(color="#A8A8A8", lw=0.9, ls="-.", label="E: delayed linear input", short="E"),
    "C": dict(color=base.BLUE, lw=0.9, ls="-", label="C: passive voltage", short="C"),
    "D1": dict(color="#56B4E9", lw=0.9, ls="--", label="D1: voltage-dependent gain", short="D1"),
    "D2": dict(color="#003D66", lw=0.9, ls="-.", label="D2: D1 + recovery state", short="D2"),
    "A_aux": dict(color="#6E6E6E", lw=0.9, ls=":", label="A$_\\mathrm{aux}$: restricted candidate set", short="A$_\\mathrm{aux}$"),
    "C_aux": dict(color=base.BLUE, lw=0.9, ls=":", label="C$_\\mathrm{aux}$: restricted candidate set", short="C$_\\mathrm{aux}$"),
    "D1_main": dict(color="#56B4E9", lw=0.9, ls="-", label="D1 (main selection rule)", short="D1"),
    "D2_main": dict(color="#003D66", lw=0.9, ls="-", label="D2 (main selection rule)", short="D2"),
    "D1_sens": dict(color="#56B4E9", lw=0.9, ls=":", label="D1$_\\mathrm{sens}$: relaxed selection rule", short="D1$_\\mathrm{sens}$"),
    "D2_sens": dict(color="#003D66", lw=0.9, ls=":", label="D2$_\\mathrm{sens}$: relaxed selection rule", short="D2$_\\mathrm{sens}$"),
    "ref_train_mean": dict(color=base.ORANGE, lw=0.9, ls="-", label="Training-set mean", short="Train. mean"),
    "ref_zero": dict(color="#555555", lw=0.7, ls=(0, (1, 1.5)), label="Zero prediction", short="Zero"),
}
RECORD_COLOR = "#CFCFCF"
MAIN_ROWS = [("Upstream\nrepresentation", ["A", "B", "E"]), ("Downstream\nvoltage dynamics", ["A", "C", "D1", "D2"]),
             ("Reference\npredictions", ["ref_train_mean", "ref_zero"])]
SUPPLEMENT_ROWS = [("Candidate set\nA vs A$_\\mathrm{aux}$", ["A", "A_aux"]), ("Candidate set\nC vs C$_\\mathrm{aux}$", ["C", "C_aux"]),
                   ("Selection rule\nD1 vs D1$_\\mathrm{sens}$", ["D1_main", "D1_sens"]),
                   ("Selection rule\nD2 vs D2$_\\mathrm{sens}$", ["D2_main", "D2_sens"])]
OVERVIEW_SERIES = ["A", "C", "D2", "ref_train_mean"]


def series_key(name: str) -> str:
    """描画用の名前 → CSV の系列名（D1_main → D1）。"""
    return name.removesuffix("_main")


# ================================================================ 読み込みと照合
def load_folds() -> list:
    """225718 の CSV から fold ごとの dict を作る。mean・predictions は (5 濃度, 600)、records は (記録, 600)、単位 %ΔF/F0。"""
    waves = pd.read_csv(os.path.join(SOURCE, "waveforms_by_fold.csv"))
    records = pd.read_csv(os.path.join(SOURCE, "records_by_fold.csv"))
    scales = pd.read_csv(os.path.join(SOURCE, "scales_by_fold.csv"))
    scores = pd.read_csv(os.path.join(SOURCE, "q_by_fold.csv"))
    folds = []
    for s, f in FOLDS:
        w = waves[(waves.split_set == s) & (waves.outer_fold == f)].sort_values(["log10_concentration", "frame"])
        if sorted(w.log10_concentration.unique()) != CONCENTRATIONS or len(w) != 5 * 600:
            raise ValueError(f"fold {s}-{f}: waveforms_by_fold.csv の行が 5 濃度 × 600 でない")
        series = [c for c in waves.columns if c not in ("split_set", "outer_fold", "log10_concentration", "frame", "time_s", "observed")]
        r = records[(records.split_set == s) & (records.outer_fold == f)].sort_values(["pair_id", "frame"])
        ids = list(dict.fromkeys(r.pair_id))
        rec = np.stack([r[r.pair_id == p].value.to_numpy() for p in ids])
        log10_c = np.array([r[r.pair_id == p].log10_concentration.iloc[0] for p in ids])
        sc = scales[(scales.split_set == s) & (scales.outer_fold == f)].sort_values("log10_concentration")
        folds.append(dict(
            key=(s, f), concentrations=CONCENTRATIONS, time=w[w.log10_concentration == -9].time_s.to_numpy(),
            mean=np.stack([w[w.log10_concentration == c].observed.to_numpy() for c in CONCENTRATIONS]),
            predictions={k: np.stack([w[w.log10_concentration == c][k].to_numpy() for c in CONCENTRATIONS]) for k in series},
            records=rec, log10_c=log10_c,
            scales=dict(d=sc.d.to_numpy(), floor_active=sc.floor_active.to_numpy().astype(bool)),
            scores=scores[(scores.split_set == s) & (scores.outer_fold == f)].set_index(["model", "log10_concentration"])))
    return folds


def check_rows(fold: dict) -> list:
    s, f = fold["key"]
    rows = []
    for i, c in enumerate(CONCENTRATIONS):
        chosen = fold["records"][fold["log10_c"] == c]
        diff = np.max(np.abs(chosen.sum(axis=0) / len(chosen) - fold["mean"][i])) / np.max(np.abs(fold["mean"][i]))
        rows.append(dict(split_set=s, outer_fold=f, check="records mean = observed", log10_concentration=c, series="observed", relative_difference=diff))
        for model in fold["scores"].index.get_level_values(0).unique():
            d_q = fold["scores"].loc[(model, c), "d"]
            rows.append(dict(split_set=s, outer_fold=f, check="d (scales) = d (q_by_fold)", log10_concentration=c, series=model,
                             relative_difference=abs(d_q - fold["scales"]["d"][i]) / abs(fold["scales"]["d"][i])))
    return rows


# ================================================================ 描画
def concentration_label(c: int) -> str:
    return f"10$^{{{c}}}$"


def plotted_values(fold: dict, i: int, names: list) -> np.ndarray:
    c = fold["concentrations"][i]
    values = [fold["mean"][i], fold["records"][fold["log10_c"] == c].ravel()] + [fold["predictions"][series_key(n)][i] for n in names]
    return np.concatenate([np.ravel(v) for v in values] + [[0.0, fold["scales"]["d"][i]]])


def y_limits(panels: list) -> dict:
    """10⁻⁹ の列は別の範囲、他の 4 濃度は図の中で共通の範囲（225718 と同じ規則）。"""
    def span(values):
        lo, hi = float(np.min(values)), float(np.max(values))
        pad = 0.05 * (hi - lo)
        return lo - pad, hi + pad
    minus9 = np.concatenate([plotted_values(fold, 0, names) for fold, names in panels])
    others = np.concatenate([plotted_values(fold, i, names) for fold, names in panels for i in range(1, 5)])
    return dict(minus9=span(minus9), others=span(others))


def shade(ax):
    """刺激前（0〜10 s）・刺激中（10〜20 s）・刺激後（20〜30 s）。"""
    ax.axvspan(0, 9.975, facecolor="#F2F2F2", edgecolor="none", zorder=0)
    ax.axvspan(9.975, 19.975, facecolor="#FFF6E0", edgecolor="none", zorder=0)
    ax.axvspan(19.975, 30, facecolor="#EEF4FA", edgecolor="none", zorder=0)


def d_marker(ax, fold: dict, i: int):
    """右端に 0 から d_c^T までの縦の棒。▲ は下限が分母、○ は振幅が分母。"""
    d = fold["scales"]["d"][i]
    floor = fold["scales"]["floor_active"][i]
    x = 29.0
    ax.plot([x, x], [0, d], color=base.BLACK, lw=1.4, solid_capstyle="butt", zorder=5)
    ax.plot([x], [d], marker="^" if floor else "o", ms=3.2, mfc=base.BLACK if floor else "white", mec=base.BLACK, mew=0.6, zorder=6)


def q_text(ax, fold: dict, i: int, names: list):
    """保存した Q_c（q_by_fold.csv）を左上に書く。"""
    c = fold["concentrations"][i]
    lines = [("$Q_c$", "#666666")] + [(f"{STYLE[n]['short']} {fold['scores'].loc[(series_key(n), c), 'q']:.3g}", STYLE[n]["color"]) for n in names]
    for k, (line, color) in enumerate(lines):
        ax.text(0.03, 0.97 - k * 0.1, line, transform=ax.transAxes, ha="left", va="top", fontsize=base.SMALL - 1.4, color=color, zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.2))


def panel(ax, fold: dict, i: int, names: list, limits: dict):
    c = fold["concentrations"][i]
    shade(ax)
    ax.axhline(0, color="#BBBBBB", lw=0.4, zorder=1)
    for y in fold["records"][fold["log10_c"] == c]:
        ax.plot(fold["time"], y, color=RECORD_COLOR, lw=0.4, zorder=2)
    for n in names:
        st = STYLE[n]
        ax.plot(fold["time"], fold["predictions"][series_key(n)][i], color=st["color"], lw=st["lw"], ls=st["ls"], zorder=4)
    ax.plot(fold["time"], fold["mean"][i], color=STYLE["observed"]["color"], lw=STYLE["observed"]["lw"], zorder=3)
    d_marker(ax, fold, i)
    q_text(ax, fold, i, names)
    ax.set_xlim(0, 30)
    ax.set_ylim(*(limits["minus9"] if i == 0 else limits["others"]))
    ax.set_xticks([0, 10, 20, 30])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if i == 0:
        ax.spines["left"].set_color(base.ORANGE)
        ax.spines["left"].set_linewidth(1.0)


def legend(fig, names: list, y: float):
    handles = [plt.Line2D([], [], color=RECORD_COLOR, lw=0.8), plt.Line2D([], [], color=STYLE["observed"]["color"], lw=1.1)]
    labels = ["Individual test recordings", STYLE["observed"]["label"]]
    for n in names:
        st = STYLE[n]
        handles.append(plt.Line2D([], [], color=st["color"], lw=st["lw"], ls=st["ls"]))
        labels.append(st["label"])
    handles += [plt.Line2D([], [], color=base.BLACK, marker="o", mfc="white", ls="none", ms=3.2),
                plt.Line2D([], [], color=base.BLACK, marker="^", ls="none", ms=3.2)]
    labels += ["$d_c^T = a_c^T$ (response amplitude)", "$d_c^T = a_\\mathrm{floor}^T$ (floor applied)"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=4, fontsize=base.SMALL - 0.6, frameon=False,
               handlelength=2.4, columnspacing=1.4)


def grid_figure(rows: list, title: str, legend_names: list, legend_rows: int):
    """rows = [(行の見出し, fold, names)]。5 列（濃度）× 行。10⁻⁹ の列は別の縦軸（拡大）。"""
    n = len(rows)
    width, row_h = 190.0, 33.0
    top = 12.0 + 4.2 * legend_rows + 6.0
    height = top + n * row_h + 4
    fig = plt.figure(figsize=(width * base.MM, height * base.MM))
    fig.patch.set_facecolor("white")
    limits = y_limits([(fold, names) for _, fold, names in rows])
    left, gap, extra = 24.0, 4.0, 6.0
    pw = (width - left - 4 - 4 * gap - extra) / 5
    for r, (heading, fold, names) in enumerate(rows):
        for i in range(5):
            x = left + i * (pw + gap) + (extra if i > 0 else 0.0)
            y = top + r * row_h
            ax = fig.add_axes([x / width, 1 - (y + row_h - 8) / height, pw / width, (row_h - 8) / height])
            panel(ax, fold, i, names, limits)
            if r == 0:
                c = fold["concentrations"][i]
                ax.set_title(concentration_label(c) + (" (expanded y-axis)" if i == 0 else ""), fontsize=base.BODY,
                             color=base.ORANGE if i == 0 else base.TEXT)
            if r == n - 1:
                ax.set_xlabel("Time (s)", fontsize=base.SMALL)
            else:
                ax.set_xticklabels([])
            if i == 0:
                ax.set_ylabel("V′ (%ΔF/F$_0$)", fontsize=base.SMALL - 0.6)
            elif i > 1:
                ax.set_yticklabels([])
        fig.text(2 / width, 1 - (top + r * row_h + (row_h - 8) / 2) / height, heading, rotation=90, ha="left", va="center",
                 fontsize=base.SMALL, linespacing=1.2, multialignment="center")
    fig.text(0.5, 1 - 3 / height, title, ha="center", va="top", fontsize=base.TITLE, weight="bold")
    legend(fig, legend_names, 1 - 9 / height)
    return fig


def figure_main(fold: dict, out: str):
    s, f = fold["key"]
    rows = [(heading, fold, names) for heading, names in MAIN_ROWS]
    names = ["A", "B", "E", "C", "D1", "D2", "ref_train_mean", "ref_zero"]
    fig = grid_figure(rows, f"Observed and predicted V′ responses (split set {s}, outer fold {f})", names, legend_rows=3)
    base.save(fig, out, f"waveforms_main_{s}-{f}_en")


def figure_supplement(fold: dict, out: str):
    s, f = fold["key"]
    rows = [(heading, fold, names) for heading, names in SUPPLEMENT_ROWS]
    names = ["A", "A_aux", "C", "C_aux", "D1_main", "D1_sens", "D2_main", "D2_sens"]
    fig = grid_figure(rows, f"Candidate-set and selection-rule variants (split set {s}, outer fold {f})", names, legend_rows=3)
    base.save(fig, out, f"waveforms_aux_sens_{s}-{f}_en")


def figure_overview(folds: list, out: str):
    """分割セット 1（先頭のセットに固定した規則。得点や見た目で選んでいない）の 4 fold。"""
    set1 = [fold for fold in folds if fold["key"][0] == 1]
    rows = [(f"Outer fold {fold['key'][1]}", fold, OVERVIEW_SERIES) for fold in set1]
    fig = grid_figure(rows, "Observed and predicted V′ responses across the four outer folds of split set 1", OVERVIEW_SERIES, legend_rows=2)
    base.save(fig, out, "waveforms_overview_set1_en")


# ================================================================ 図注・記録
def d_caption_table(folds: list) -> str:
    lines = ["| Fold | 10⁻⁹ | 10⁻⁸ | 10⁻⁷ | 10⁻⁶ | 10⁻⁵ |", "|---|---|---|---|---|---|"]
    for fold in folds:
        s, f = fold["key"]
        cells = [f"{d:.4f}{' ▲' if floor else ''}" for d, floor in zip(fold["scales"]["d"], fold["scales"]["floor_active"])]
        lines.append(f"| {s}-{f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


COMMON_CAPTION = (
    "Columns show the five stimulus concentrations (10⁻⁹ to 10⁻⁵). "
    "Thin grey lines are the individual test recordings of the outer fold, and the thick black line is their mean for each concentration "
    "(16 recordings per fold: 2, 4, 4, 2 and 4 at 10⁻⁹, 10⁻⁸, 10⁻⁷, 10⁻⁶ and 10⁻⁵). "
    "V′ is the voltage signal (%ΔF/F₀) after subtracting each recording's pre-stimulus mean (0–10 s); no smoothing, notch filtering or component removal was applied. "
    "Coloured lines are the frozen out-of-fold predictions, plotted as saved. "
    "Background shading marks the pre-stimulus (0–10 s, grey), stimulus (10–20 s, yellow) and post-stimulus (20–30 s, blue) periods; errors were evaluated over 10–30 s. "
    "The 10⁻⁹ column has its own, expanded y-axis; the other four columns share one y-axis within the figure. "
    "Numbers at the upper left of each panel are the saved normalised errors Q_c = M_c / (d_c^T)², where M_c is the mean squared error over the evaluation window. "
    "The vertical bar at the right edge of each panel has height d_c^T, the normalising scale estimated from the training set: "
    "open circles mark folds where d_c^T is the response amplitude a_c^T, and filled triangles mark folds where the floor a_floor^T was used. "
    "The 20 folds are repeated splits of the same 64 recordings and are not independent replicates. "
    "These panels were drawn after all scores had been computed and were not used for model selection or tuning."
)


def captions(folds: list) -> str:
    return f"""# Figure captions (English) — waveforms of the 20 outer folds

Source data: `{SOURCE}` (CSV files saved by v_waveform_comparison.py). Japanese captions: `{SOURCE}/captions_ja.md`.
Model names used in the legends: A, single reservoir; B, two-stage reservoir; C, passive voltage model; D1, voltage-dependent gain; D2, D1 with a recovery state; E, delayed linear input (DL).

## Main figures (waveforms_main_<set>-<fold>_en, 20 figures)

**Observed and predicted V′ responses for one outer fold.**
Top row: models that differ in the upstream representation (A, B and E). Middle row: models that differ in the downstream voltage dynamics (A, C, D1 and D2). Bottom row: reference predictions (training-set mean and zero). The same observed traces are repeated in every row.
The readout weights w were fitted separately for each model, so the rows do not compare responses to a common fixed drive.
{COMMON_CAPTION}

## Supplementary figures (waveforms_aux_sens_<set>-<fold>_en, 20 figures)

**Effect of the candidate set and of the selection rule on the predictions.**
Rows 1–2: main versions of A and C versus their auxiliary versions (A_aux, C_aux), in which the upstream parameter points and β were restricted to the same candidate set as D (U_D × B_D). Even with a common candidate set, the estimation method, the number of estimated parameters, the τ_v grid and the computational budget still differ.
Rows 3–4: D1 and D2 under the main selection rule versus the sensitivity versions (D1_sens, D2_sens), which also accept valid points that do not meet the first-order optimality criterion as representative solutions and re-select φ in the inner loop. Where the two versions select the same solution, their lines overlap.
{COMMON_CAPTION}

## Overview figure (waveforms_overview_set1_en)

**Observed and predicted V′ responses across the four outer folds of split set 1.**
Rows are the four outer folds of split set 1; across the four folds every one of the 64 recordings appears once as a test recording. Predictions of A, C, D2 and the training-set mean are shown.
Split set 1 was chosen by a fixed rule (the first set), not by scores or appearance. It includes fold 1-1, which was opened earlier for a limited experiment.
{COMMON_CAPTION}

## Normalising scale d_c^T (fold × concentration; ▲ = floor a_floor^T used)

{d_caption_table(folds)}
"""


def report(checks: pd.DataFrame, hashes: dict) -> str:
    worst = checks.groupby("check").relative_difference.max()
    lines = ["# 20 fold の波形図の英語版（修論用）", "",
             "**位置づけ**：`" + SOURCE + "` の図を、文字・タイトル・図注を英語にして描き直したもの。描いた値は 225718 の CSV と同じで、学習・予測・採点はしていない。",
             "225718 と同じく、全得点を見た後の記述的な可視化で、モデル選択・調整・主張の追加には使わない。", "",
             "## 225718 からの変更（見た目だけ）",
             "- 文字を英語にした。モデル名は凡例で「A: single reservoir」のように説明つきにした（各パネルの Q_c の行は記号だけ）。",
             "- 図の下の脚注を削り、内容を captions_en.md（英語の図注）へ移した。",
             "- 図にタイトルを付けた（英語）。ファイル名の末尾に _en を付けた。",
             "- 色・線種・縦軸の決め方・パネルの並びは変えていない。", "",
             "## 照合（描く前、許容差 1e-12）", "",
             "| 照合 | 行数 | 最大の相対差 | 判定 |", "|---|---|---|---|"]
    for name, value in worst.items():
        lines.append(f"| {name} | {int((checks.check == name).sum())} | {value:.3g} | {'一致' if value <= TOLERANCE else '不一致'} |")
    lines += ["", "## 出力", "",
              "- waveforms_main_<セット>-<fold>_en（20）、waveforms_aux_sens_<セット>-<fold>_en（20）、waveforms_overview_set1_en（1）。各 svg・pdf・png（300 dpi）。",
              "- captions_en.md：英語の図注案と d_c^T の表。checks.csv・inputs.json（読んだ CSV とコードの sha256）。", "",
              "## 支持すること・支持しないこと", "",
              "- 225718 と同じ。保存済みの予測と観測を見比べるための図で、新しい比較結果ではない。件数・平均差は 115611・140450 の集計を正とする。",
              f"- 生成コード：analyses/thesis_figures/v_waveforms_en.py（sha256 {hashes['code']['analyses/thesis_figures/v_waveforms_en.py']}）。"]
    return "\n".join(lines) + "\n"


def main() -> int:
    base.setup()
    folds = load_folds()
    checks = pd.DataFrame([row for fold in folds for row in check_rows(fold)])
    with run_folder("v_waveform_figures_en", PURPOSE) as out:
        checks.to_csv(os.path.join(out, "checks.csv"), index=False)
        bad = checks[~(checks.relative_difference <= TOLERANCE)]
        if len(bad):
            print(bad.to_string(index=False))
            raise ValueError(f"照合が {len(bad)} 行で許容差 {TOLERANCE} を超えた。図は出さずに止める")
        hashes = dict(inputs={os.path.join(SOURCE, p): data.file_sha256(os.path.join(SOURCE, p)) for p in SOURCE_FILES},
                      code={p: data.file_sha256(p) for p in CODE_FILES})
        with open(os.path.join(out, "inputs.json"), "w") as f:
            json.dump(hashes, f, ensure_ascii=False, indent=1)
        for fold in folds:
            figure_main(fold, out)
            figure_supplement(fold, out)
        figure_overview(folds, out)
        with open(os.path.join(out, "captions_en.md"), "w") as f:
            f.write(captions(folds))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report(checks, hashes))
        print(out)
        print(checks.groupby("check").relative_difference.max().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
