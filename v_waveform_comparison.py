"""記録単位 CV の 20 fold：観測の濃度別平均と、凍結した外側の予測の波形を並べる（記述的な可視化。2026-11-27、利用者と合意した計画）。

全得点を見た後の可視化で、モデル選択・設定の調整には使わない。学習・再採点・検定はしない。

入力（読むだけ）：
- 各 fold の採点フォルダ（meta.json → config・凍結フォルダ、scores.csv）。fold 1-1 は results/2026-11-23/record_cv_outer_score/104237、
  他の 19 fold は results/2026-11-25/record_cv_expansion_score/115529/score_index.json から。
- 凍結フォルダの frozen/predictions.npz（各系列 (5 濃度, 600)）と frozen/preprocessing.npz（d・floor_active）。sha256 を freeze_manifest.json と照合する。
- 外側評価 16 ペアの V（data/recordings.csv の対応表 → data/source/ の列、採点と同じ rd.read_voltage。単位 %ΔF/F0、刺激前 0〜199 の平均を引いた値）。

照合（全 20 fold をまとめて、描く前に行う。1 つでも相対差 1e-12 を超えたら、図を出さずに止める）：
1. 個々の記録の平均（記録の和 ÷ 数）と、観測の濃度別平均（rs.concentration_means）の一致。相対差 = max_t |差| / max_t |観測平均|。
2. 計算し直した観測平均と保存予測から作る M_c（rs.window_mse）と、scores.csv の m の一致。相対差 = |差| / |m|。全 12 系列 × 5 濃度。
3. scores.csv の d と、凍結の preprocessing.npz の d の一致。相対差 = |差| / |d|。

出力：waveforms_by_fold.csv（観測と 12 系列、wide）、records_by_fold.csv（個々の評価記録、long）、scales_by_fold.csv、q_by_fold.csv（scores.csv の写し）、
checks.csv、inputs.json、図（fold ごとの主図 20・補足図 20・分割セット 1 の概観図 1。svg・pdf・png）、captions_ja.md、REPORT.md。
使い方：python v_waveform_comparison.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from awa_vca import data  # noqa: E402
from awa_vca import record_cv_data as rd  # noqa: E402
from awa_vca import record_cv_scoring as rs  # noqa: E402
from awa_vca.check_folder import run_folder  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as base  # noqa: E402  （import しても描画しない）

PURPOSE = "20 fold の観測の濃度別平均と凍結予測の波形（全得点を見た後の記述的な可視化。選択・調整には使わない）"
FOLD_1_1 = "results/2026-11-23/record_cv_outer_score/104237"
SCORE_INDEX = "results/2026-11-25/record_cv_expansion_score/115529/score_index.json"
FOLDS = [(s, f) for s in range(1, 6) for f in range(1, 5)]
SERIES = ["A", "B", "C", "D1", "D2", "E", "A_aux", "C_aux", "D1_sens", "D2_sens", "ref_train_mean", "ref_zero"]
TOLERANCE = 1e-12
DT = 0.05                               # s / フレーム
TIME = np.arange(600) * DT              # (600,) s
CODE_FILES = ["v_waveform_comparison.py", "awa_vca/record_cv_data.py", "awa_vca/record_cv_scoring.py", "awa_vca/data.py", "v_metrics.py",
              "figures/v_method/make_method_figures.py", "awa_vca/check_folder.py"]

# 系列の描き方（色は方法図に合わせる：明示の電位を持つモデルは青の系統、その他は灰色、学習集合から作る量は橙、観測は黒）
STYLE = {
    "observed": dict(color=base.BLACK, lw=1.1, ls="-", label="観測（評価記録の平均）"),
    "A": dict(color="#6E6E6E", lw=0.9, ls="-", label="A"),
    "B": dict(color="#3A3A3A", lw=0.9, ls="--", label="B"),
    "E": dict(color="#A8A8A8", lw=0.9, ls="-.", label="E"),
    "C": dict(color=base.BLUE, lw=0.9, ls="-", label="C"),
    "D1": dict(color="#56B4E9", lw=0.9, ls="--", label="D1"),
    "D2": dict(color="#003D66", lw=0.9, ls="-.", label="D2"),
    "A_aux": dict(color="#6E6E6E", lw=0.9, ls=":", label="A_aux"),
    "C_aux": dict(color=base.BLUE, lw=0.9, ls=":", label="C_aux"),
    "D1_sens": dict(color="#56B4E9", lw=0.9, ls=":", label="D1_sens"),
    "D2_sens": dict(color="#003D66", lw=0.9, ls=":", label="D2_sens"),
    "D1_main": dict(color="#56B4E9", lw=0.9, ls="-", label="D1"),
    "D2_main": dict(color="#003D66", lw=0.9, ls="-", label="D2"),
    "ref_train_mean": dict(color=base.ORANGE, lw=0.9, ls="-", label="学習平均"),
    "ref_zero": dict(color="#555555", lw=0.7, ls=(0, (1, 1.5)), label="予測 0"),
}
RECORD_COLOR = "#CFCFCF"
MAIN_ROWS = [("上流の表現", ["A", "B", "E"]), ("下流の電位の動態", ["A", "C", "D1", "D2"]), ("参照", ["ref_train_mean", "ref_zero"])]
SUPPLEMENT_ROWS = [("探索候補：A と A_aux", ["A", "A_aux"]), ("探索候補：C と C_aux", ["C", "C_aux"]),
                   ("採用条件：D1 と D1_sens", ["D1_main", "D1_sens"]), ("採用条件：D2 と D2_sens", ["D2_main", "D2_sens"])]
OVERVIEW_SERIES = ["A", "C", "D2", "ref_train_mean"]


def series_key(name: str) -> str:
    """描画用の名前 → predictions.npz・scores.csv の系列名（D1_main → D1）。"""
    return name.removesuffix("_main")


# ================================================================ 読み込み
def score_folders() -> dict:
    """{(split_set, outer_fold): 採点フォルダ}（20 fold）。"""
    with open(SCORE_INDEX) as f:
        index = json.load(f)
    folders = {(1, 1): FOLD_1_1}
    for key, row in index["folds"].items():
        if row["returncode"] != 0:
            raise ValueError(f"採点が正常に終わっていない fold: {key}")
        s, f = (int(x) for x in key.split("-"))
        folders[(s, f)] = row["score_folder"]
    if sorted(folders) != FOLDS:
        raise ValueError(f"fold の一覧が 20 と違う: {sorted(folders)}")
    return folders


def checked_frozen(refit_folder: str, name: str) -> str:
    """frozen/<name> の sha256 を freeze_manifest.json と照合して、パスを返す。"""
    with open(os.path.join(refit_folder, "freeze_manifest.json")) as f:
        manifest = json.load(f)
    path = os.path.join(refit_folder, "frozen", name)
    if data.file_sha256(path) != manifest["files"][f"frozen/{name}"]:
        raise ValueError(f"凍結のファイルが manifest と違う: {path}")
    return path


def load_fold(split_set: int, outer_fold: int, score_folder: str) -> dict:
    """1 fold の保存結果と、外側評価 16 ペアの V（records (16, 600) %ΔF/F0）を読む。"""
    with open(os.path.join(score_folder, "meta.json")) as f:
        meta = json.load(f)
    with open(meta["config_path"]) as f:
        cfg = json.load(f)
    if (cfg["split"]["split_set"], cfg["split"]["outer_fold"]) != (split_set, outer_fold):
        raise ValueError(f"{score_folder}: config の分割が ({split_set}, {outer_fold}) と違う")
    concentrations = cfg["log10_concentrations"]
    refit = meta["refit_folder"]
    with np.load(checked_frozen(refit, "predictions.npz")) as z:
        predictions = {k: z[k] for k in SERIES}
    with np.load(checked_frozen(refit, "preprocessing.npz")) as z:
        scales = dict(d=z["d"], a=z["a"], a_floor=float(z["a_floor"]), floor_active=z["floor_active"].astype(bool))
    splits_path = os.path.join(cfg["record_cv"]["folder"], "splits.csv")
    split = rd.select_split(rd.load_splits(splits_path), split_set, outer_fold)
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    pairs = rd.pair_table(cfg["recordings"])
    records, log10_c, columns = rd.read_voltage(pairs, evaluation, evaluation, train)
    return dict(key=(split_set, outer_fold), score_folder=score_folder, refit_folder=refit, config_path=meta["config_path"],
                recordings_path=cfg["recordings"], splits_path=splits_path, concentrations=concentrations,
                predictions=predictions, scales=scales, scores=pd.read_csv(os.path.join(score_folder, "scores.csv")),
                ids=evaluation, records=records, log10_c=log10_c, columns=columns,
                mean=rs.concentration_means(records, log10_c, concentrations))


# ================================================================ 照合
def check_rows(fold: dict) -> list:
    """照合 1〜3 の行（fold・濃度・系列ごとの相対差）。"""
    s, f = fold["key"]
    rows = []
    for i, c in enumerate(fold["concentrations"]):
        chosen = fold["records"][fold["log10_c"] == c]
        mean_by_sum = chosen.sum(axis=0) / len(chosen)
        diff = np.max(np.abs(mean_by_sum - fold["mean"][i])) / np.max(np.abs(fold["mean"][i]))
        rows.append(dict(split_set=s, outer_fold=f, check="記録の平均＝観測平均", log10_concentration=c, series="observed", relative_difference=diff))
    saved = fold["scores"].set_index(["model", "log10_concentration"])
    for name in SERIES:
        m = rs.window_mse(fold["predictions"][name], fold["mean"])
        for i, c in enumerate(fold["concentrations"]):
            ref = saved.loc[(name, c), "m"]
            rows.append(dict(split_set=s, outer_fold=f, check="M_c＝scores.csv", log10_concentration=c, series=name, relative_difference=abs(m[i] - ref) / abs(ref)))
    for i, c in enumerate(fold["concentrations"]):
        d_saved = saved.loc[("A", c), "d"]
        rows.append(dict(split_set=s, outer_fold=f, check="d＝preprocessing", log10_concentration=c, series="A",
                         relative_difference=abs(d_saved - fold["scales"]["d"][i]) / abs(fold["scales"]["d"][i])))
    return rows


# ================================================================ 表
def waveform_table(folds: list) -> pd.DataFrame:
    """行 = (split_set, outer_fold, 濃度, フレーム)、列 = 観測と 12 系列（%ΔF/F0）。"""
    parts = []
    for fold in folds:
        s, f = fold["key"]
        for i, c in enumerate(fold["concentrations"]):
            part = pd.DataFrame(dict(split_set=s, outer_fold=f, log10_concentration=c, frame=np.arange(600), time_s=TIME, observed=fold["mean"][i]))
            for name in SERIES:
                part[name] = fold["predictions"][name][i]
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


def record_table(folds: list) -> pd.DataFrame:
    """行 = (split_set, outer_fold, pair_id, フレーム)、値 = 評価記録の V′（%ΔF/F0）。"""
    parts = []
    for fold in folds:
        s, f = fold["key"]
        for pid, c, y in zip(fold["ids"], fold["log10_c"], fold["records"]):
            parts.append(pd.DataFrame(dict(split_set=s, outer_fold=f, pair_id=pid, log10_concentration=c, frame=np.arange(600), time_s=TIME, value=y)))
    return pd.concat(parts, ignore_index=True)


def scale_table(folds: list) -> pd.DataFrame:
    rows = []
    for fold in folds:
        s, f = fold["key"]
        sc = fold["scales"]
        for i, c in enumerate(fold["concentrations"]):
            rows.append(dict(split_set=s, outer_fold=f, log10_concentration=c, n_eval=int(np.sum(fold["log10_c"] == c)), d=float(sc["d"][i]),
                             a=float(sc["a"][i]), a_floor=sc["a_floor"], floor_active=bool(sc["floor_active"][i])))
    return pd.DataFrame(rows)


def q_table(folds: list) -> pd.DataFrame:
    """scores.csv の Q_c の写し（再計算しない）。"""
    parts = []
    for fold in folds:
        s, f = fold["key"]
        part = fold["scores"][["model", "log10_concentration", "q", "m", "d"]].copy()
        part.insert(0, "outer_fold", f)
        part.insert(0, "split_set", s)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# ================================================================ 描画
def concentration_label(c: int) -> str:
    return f"10$^{{{c}}}$"


def plotted_values(fold: dict, i: int, names: list) -> np.ndarray:
    """縦軸の範囲を決める値（観測・個々の記録・描く系列）。"""
    c = fold["concentrations"][i]
    values = [fold["mean"][i], fold["records"][fold["log10_c"] == c].ravel()] + [fold["predictions"][series_key(n)][i] for n in names]
    return np.concatenate([np.ravel(v) for v in values] + [[0.0, fold["scales"]["d"][i]]])


def y_limits(panels: list) -> dict:
    """panels = [(fold, names)]。10⁻⁹ の列（index 0）は別の範囲、他の 4 濃度は共通の範囲。返り値 {"minus9": (lo, hi), "others": (lo, hi)}。"""
    def span(values):
        lo, hi = float(np.min(values)), float(np.max(values))
        pad = 0.05 * (hi - lo)
        return lo - pad, hi + pad
    minus9 = np.concatenate([plotted_values(fold, 0, names) for fold, names in panels])
    others = np.concatenate([plotted_values(fold, i, names) for fold, names in panels for i in range(1, 5)])
    return dict(minus9=span(minus9), others=span(others))


def shade(ax):
    """刺激前（0〜10 s）・刺激中（10〜20 s）・刺激後（20〜30 s）。方法図 3 と同じ色。評価の窓は 10〜30 s。"""
    ax.axvspan(0, 9.975, facecolor="#F2F2F2", edgecolor="none", zorder=0)
    ax.axvspan(9.975, 19.975, facecolor="#FFF6E0", edgecolor="none", zorder=0)
    ax.axvspan(19.975, 30, facecolor="#EEF4FA", edgecolor="none", zorder=0)


def d_marker(ax, fold: dict, i: int):
    """右端に、0 から d_c^T までの縦の棒。下限が分母の fold は ▲（d = a_floor）、振幅が分母の fold は ○（d = a_c）。"""
    d = fold["scales"]["d"][i]
    floor = fold["scales"]["floor_active"][i]
    x = 29.0
    ax.plot([x, x], [0, d], color=base.BLACK, lw=1.4, solid_capstyle="butt", zorder=5)
    ax.plot([x], [d], marker="^" if floor else "o", ms=3.2, mfc=base.BLACK if floor else "white", mec=base.BLACK, mew=0.6, zorder=6)
    ax.text(x - 0.6, d, "d", ha="right", va="center", fontsize=base.SMALL - 1, zorder=6)


def q_text(ax, fold: dict, i: int, names: list):
    """scores.csv の Q_c を左上に小さく書く。"""
    saved = fold["scores"].set_index(["model", "log10_concentration"])
    c = fold["concentrations"][i]
    lines = [("Q_c", "#666666")] + [(f"{STYLE[n]['label']} {saved.loc[(series_key(n), c), 'q']:.3g}", STYLE[n]["color"]) for n in names]
    for k, (line, color) in enumerate(lines):
        ax.text(0.03, 0.97 - k * 0.1, line, transform=ax.transAxes, ha="left", va="top", fontsize=base.SMALL - 1.4, color=color, zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.2))


def panel(ax, fold: dict, i: int, names: list, limits: dict):
    """1 濃度・1 行の波形：個々の記録（薄い灰）・観測（黒）・系列。"""
    c = fold["concentrations"][i]
    shade(ax)
    ax.axhline(0, color="#BBBBBB", lw=0.4, zorder=1)
    for y in fold["records"][fold["log10_c"] == c]:
        ax.plot(TIME, y, color=RECORD_COLOR, lw=0.4, zorder=2)
    for n in names:
        st = STYLE[n]
        ax.plot(TIME, fold["predictions"][series_key(n)][i], color=st["color"], lw=st["lw"], ls=st["ls"], zorder=4)
    ax.plot(TIME, fold["mean"][i], color=STYLE["observed"]["color"], lw=STYLE["observed"]["lw"], zorder=3)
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
    handles = [plt.Line2D([], [], color=RECORD_COLOR, lw=0.8)] + [plt.Line2D([], [], color=STYLE["observed"]["color"], lw=1.1)]
    labels = ["個々の評価記録", STYLE["observed"]["label"]]
    for n in names:
        st = STYLE[n]
        handles.append(plt.Line2D([], [], color=st["color"], lw=st["lw"], ls=st["ls"]))
        labels.append(st["label"])
    handles += [plt.Line2D([], [], color=base.BLACK, marker="o", mfc="white", ls="none", ms=3.2),
                plt.Line2D([], [], color=base.BLACK, marker="^", ls="none", ms=3.2)]
    labels += ["d_c^T（○：d = a_c）", "d_c^T（▲：d = a_floor、下限が効いた）"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=min(len(labels), 6), fontsize=base.SMALL - 0.6, frameon=False,
               handlelength=2.4, columnspacing=1.2)


def grid_figure(rows: list, title: str, note: str, legend_names: list):
    """rows = [(行の見出し, fold, names)]。5 列（濃度）× 行。10⁻⁹ の列は別の縦軸（拡大）。"""
    n = len(rows)
    width, row_h = 190.0, 33.0
    height = 22 + n * row_h + 14
    fig = plt.figure(figsize=(width * base.MM, height * base.MM))
    fig.patch.set_facecolor("white")
    limits = y_limits([(fold, names) for _, fold, names in rows])
    left, gap, top = 20.0, 4.0, 22.0
    extra = 6.0                         # 10⁻⁹（別の縦軸）と 10⁻⁸ の間を広げ、10⁻⁸ の目盛りの数字の場所を空ける
    pw = (width - left - 4 - 4 * gap - extra) / 5
    axes = []
    for r, (heading, fold, names) in enumerate(rows):
        for i in range(5):
            x = left + i * (pw + gap) + (extra if i > 0 else 0.0)
            y = top + r * row_h
            ax = fig.add_axes([x / width, 1 - (y + row_h - 8) / height, pw / width, (row_h - 8) / height])
            panel(ax, fold, i, names, limits)
            if r == 0:
                c = fold["concentrations"][i]
                ax.set_title(concentration_label(c) + ("（縦軸を拡大）" if i == 0 else ""), fontsize=base.BODY,
                             color=base.ORANGE if i == 0 else base.TEXT)
            if r == n - 1:
                ax.set_xlabel("時刻 [s]", fontsize=base.SMALL)
            else:
                ax.set_xticklabels([])
            if i == 0:
                ax.set_ylabel("V′ [%ΔF/F$_0$]", fontsize=base.SMALL - 0.6)
            elif i > 1:
                ax.set_yticklabels([])
            axes.append(ax)
        fig.text(2 / width, 1 - (top + r * row_h + (row_h - 8) / 2) / height, heading, rotation=90, ha="left", va="center", fontsize=base.SMALL)
    fig.text(0.5, 1 - 3 / height, title, ha="center", va="top", fontsize=base.TITLE, weight="bold")
    legend(fig, legend_names, 1 - 8.5 / height)
    fig.text(left / width, 2.5 / height, note, ha="left", va="bottom", fontsize=base.SMALL - 0.8, color="#444444", linespacing=1.3)
    return fig


COMMON_NOTE = ("背景：灰 刺激前 0〜10 s・黄 刺激中 10〜20 s・青 刺激後 20〜30 s（評価の窓は 10〜30 s）。値は刺激前の平均を引いた V′、平滑化なし。"
               "10$^{-9}$ の列だけ縦軸を拡大（他の 4 濃度は共通の縦軸）。\n"
               "左上の数字は scores.csv の Q_c（再計算していない）。右端の棒は分母 d_c^T の大きさ。全得点を見た後の記述的な可視化で、選択・調整には使わない。")


def figure_main(fold: dict, out: str):
    s, f = fold["key"]
    rows = [(heading, fold, names) for heading, names in MAIN_ROWS]
    fig = grid_figure(rows, f"分割セット {s}・外側 fold {f}：観測の濃度別平均と主のモデル・参照の予測", COMMON_NOTE,
                      ["A", "B", "E", "C", "D1", "D2", "ref_train_mean", "ref_zero"])
    base.save(fig, out, f"waveforms_main_{s}-{f}")


def figure_supplement(fold: dict, out: str):
    s, f = fold["key"]
    rows = [(heading, fold, names) for heading, names in SUPPLEMENT_ROWS]
    note = COMMON_NOTE + "\n主と補助版・感度版の予測が一致する fold（引き分け）では、線が重なって 1 本に見える。感度版は内側で φ も選び直している。"
    fig = grid_figure(rows, f"分割セット {s}・外側 fold {f}：探索候補（主と aux）・採用条件（主と sens）の予測", note,
                      ["A", "A_aux", "C", "C_aux", "D1_main", "D1_sens", "D2_main", "D2_sens"])
    base.save(fig, out, f"waveforms_aux_sens_{s}-{f}")


def figure_overview(folds: list, out: str):
    """分割セット 1（先頭のセットに固定した規則。得点や見た目で選んでいない）の 4 fold。"""
    set1 = [fold for fold in folds if fold["key"][0] == 1]
    rows = [(f"外側 fold {fold['key'][1]}", fold, OVERVIEW_SERIES) for fold in set1]
    note = COMMON_NOTE + "\n分割セット 1 は先頭のセットとして固定した（得点や見た目で選んでいない）。セット 1 には、先に開封した fold 1-1（限定実験の fold）が含まれる。"
    fig = grid_figure(rows, "分割セット 1 の 4 fold：観測の濃度別平均と A・C・D2・学習平均の予測", note, OVERVIEW_SERIES)
    base.save(fig, out, "waveforms_overview_set1")


# ================================================================ 記録
def input_hashes(folds: list) -> dict:
    files = {SCORE_INDEX}
    for fold in folds:
        files |= {os.path.join(fold["score_folder"], "meta.json"), os.path.join(fold["score_folder"], "scores.csv"), fold["config_path"],
                  os.path.join(fold["refit_folder"], "freeze_manifest.json"), os.path.join(fold["refit_folder"], "frozen", "predictions.npz"),
                  os.path.join(fold["refit_folder"], "frozen", "preprocessing.npz"), fold["recordings_path"], fold["splits_path"]}
        files |= set(fold["columns"])
    return dict(inputs={p: data.file_sha256(p) for p in sorted(files)}, code={p: data.file_sha256(p) for p in CODE_FILES},
                v_columns_read={f"{s}-{f}": fold["columns"] for fold in folds for s, f in [fold["key"]]})


def d_caption_table(scales: pd.DataFrame) -> str:
    lines = ["| fold | 10⁻⁹ | 10⁻⁸ | 10⁻⁷ | 10⁻⁶ | 10⁻⁵ |", "|---|---|---|---|---|---|"]
    for (s, f), group in scales.groupby(["split_set", "outer_fold"]):
        cells = [f"{row.d:.4f}{' ▲' if row.floor_active else ''}" for row in group.sort_values("log10_concentration").itertuples()]
        lines.append(f"| {s}-{f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def captions(scales: pd.DataFrame) -> str:
    return f"""# 図注案（20 fold の波形）

共通：fold は (分割セット, 外側 fold)。観測は、その fold の外側評価 16 ペア（各濃度 2・4・4・2・4）の V′ の濃度別平均（黒）で、個々の評価記録を薄い灰色で重ねた。
V′ は各記録の刺激前（0〜10 s）の平均を引いた値（%ΔF/F₀）。平滑化・ノッチ・成分の除外はしていない。予測は凍結した外側の予測（frozen/predictions.npz）をそのまま描いた。
背景の色は刺激前・刺激中（10〜20 s）・刺激後で、評価の窓は 10〜30 s。10⁻⁹ の列だけ縦軸を拡大し（列の見出しと左の軸を橙にした）、他の 4 濃度は図の中で共通の縦軸。
各パネルの左上の数字は scores.csv に保存した Q_c = M_c/(d_c^T)²（図のために再計算していない）。右端の棒は分母 d_c^T の大きさで、▲は下限 a_floor^T が分母になった fold、○は濃度別の振幅 a_c^T が分母の fold。
20 fold は同じ 64 記録の反復分割で、独立な反復ではない。全得点を見た後の記述的な可視化で、モデル選択・設定の調整には使わない。

## 主図（waveforms_main_<セット>-<fold>、20 枚）

上段：上流の表現の比較（A・B・E）。中段：下流の電位の動態の比較（A・C・D1・D2）。下段：参照（学習平均・予測 0）。どの段にも同じ観測と評価記録を重ねた。
読み出しの係数 w は各モデルで学習しており、同じ駆動波形を固定した比較ではない。

## 補足図（waveforms_aux_sens_<セット>-<fold>、20 枚）

1・2 段：探索候補集合の比較（A と A_aux、C と C_aux。補助版は上流点と β を D と同じ U_D × B_D に限った版）。候補をそろえても、推定法・推定する量の数・τ_v の格子・計算予算は一致しない。
3・4 段：採用条件の比較（D1 と D1_sens、D2 と D2_sens）。感度版は、有効で一次最適性の基準に届かない点も代表解に許し、内側で φ も選び直した版。予測が一致する fold（引き分け）では線が重なる。

## 概観図（waveforms_overview_set1）

分割セット 1 の外側 4 fold（行）を、A・C・D2・学習平均の予測と観測で並べた。セット 1 は先頭のセットとして固定した規則で選び、得点や見た目では選んでいない。
セット 1 には、先に開封した fold 1-1（限定実験の fold）が含まれる。4 fold の評価記録を合わせると 64 記録が一度ずつ現れる。

## 分母 d_c^T（fold × 濃度。▲ は下限 a_floor^T が分母）

{d_caption_table(scales)}
"""


def report(out: str, checks: pd.DataFrame, n_figures: dict, hashes: dict) -> str:
    worst = checks.groupby("check").relative_difference.max()
    lines = ["# 20 fold の観測と予測の波形（記述的な可視化）", "",
             "**位置づけ**：全得点（20 fold の採点・集計）を見た後の記述的な可視化。モデル選択・設定の調整・主張の追加には使わない。学習・再採点・検定はしていない。",
             "既存の結果・図は上書きしていない。", "",
             "## 条件",
             "- 計画：2026-11-27 に利用者と合意（範囲・縦軸・照合・記録の条件）。",
             "- 予測：各 fold の凍結 frozen/predictions.npz（sha256 を freeze_manifest.json と照合）。分母：frozen/preprocessing.npz。Q_c：各 fold の scores.csv（再計算しない）。",
             "- 観測：外側評価 16 ペアの V を、採点と同じ関数（rd.read_voltage・rs.concentration_means）で読み直した濃度別平均。data/source/ は読むだけ。",
             "- 平滑化なし。10⁻⁹ の列だけ縦軸を拡大。", "",
             "## 照合（全 20 fold、描く前にまとめて実施。許容差 1e-12、緩めない）", "",
             "| 照合 | 行数 | 最大の相対差 | 判定 |", "|---|---|---|---|"]
    for name, value in worst.items():
        lines.append(f"| {name} | {int((checks.check == name).sum())} | {value:.3g} | {'一致' if value <= TOLERANCE else '不一致'} |")
    lines += ["", "相対差の定義：記録の平均は max_t|差|/max_t|観測平均|、M_c は |差|/|scores.csv の m|、d は |差|/|preprocessing の d|。全行は checks.csv。", "",
              "## 出力", "",
              f"- 主図 {n_figures['main']} 枚、補足図 {n_figures['supplement']} 枚、概観図 {n_figures['overview']} 枚（各 svg・pdf・png）。",
              "- waveforms_by_fold.csv：行 = (分割セット, fold, 濃度, フレーム)、列 = 観測と 12 系列（%ΔF/F₀）。",
              "- records_by_fold.csv：個々の評価記録（long）。scales_by_fold.csv：d・a・a_floor・下限の有無。q_by_fold.csv：scores.csv の Q_c・M_c・d の写し。",
              "- captions_ja.md：図注案と d_c^T の表。inputs.json：入力・コードの sha256 と読んだ V の列。", "",
              "## 支持すること・支持しないこと", "",
              "- この出力は、保存済みの予測と観測の波形を同じ図の上で見比べられるようにしただけで、新しい比較結果ではない。",
              "- 図の見た目から、モデルの優劣・機構・構造の要不要を結論しない。件数・平均差は 115611・140450 の集計を正とする。",
              f"- 生成コード：v_waveform_comparison.py（sha256 {hashes['code']['v_waveform_comparison.py']}）。"]
    return "\n".join(lines) + "\n"


# ================================================================ 本体
def main() -> int:
    base.setup()
    folders = score_folders()
    folds = [load_fold(s, f, folders[(s, f)]) for s, f in FOLDS]
    checks = pd.DataFrame([row for fold in folds for row in check_rows(fold)])
    with run_folder("v_waveform_comparison", PURPOSE) as out:
        checks.to_csv(os.path.join(out, "checks.csv"), index=False)
        bad = checks[~(checks.relative_difference <= TOLERANCE)]
        if len(bad):
            print(bad.to_string(index=False))
            raise ValueError(f"照合が {len(bad)} 行で許容差 {TOLERANCE} を超えた。図は出さずに止める（checks.csv を参照）")
        hashes = input_hashes(folds)
        with open(os.path.join(out, "inputs.json"), "w") as f:
            json.dump(hashes, f, ensure_ascii=False, indent=1)
        scales = scale_table(folds)
        waveform_table(folds).to_csv(os.path.join(out, "waveforms_by_fold.csv"), index=False)
        record_table(folds).to_csv(os.path.join(out, "records_by_fold.csv"), index=False)
        scales.to_csv(os.path.join(out, "scales_by_fold.csv"), index=False)
        q_table(folds).to_csv(os.path.join(out, "q_by_fold.csv"), index=False)
        for fold in folds:
            figure_main(fold, out)
            figure_supplement(fold, out)
        figure_overview(folds, out)
        n_figures = dict(main=len(folds), supplement=len(folds), overview=1)
        with open(os.path.join(out, "captions_ja.md"), "w") as f:
            f.write(captions(scales))
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report(out, checks, n_figures, hashes))
        print(out)
        print(checks.groupby("check").relative_difference.max().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
