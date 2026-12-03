"""記録単位 CV の展開（20 fold）の結果の図表（2026-11-25、利用者と合意した計画）。

保存済みの CSV だけを読み、差・件数・セット平均のほかは計算しない。再学習・再採点・選択の変更はしない。
入力（読み込みのみ）：
- 集計 record_cv_expansion_aggregate の結果フォルダの CSV（primary_*、sensitivity_*、scores_by_fold、reference_difference_by_concentration、
  denominators_by_fold、d_representatives_by_fold）
- 補足 record_cv_expansion_supplement の結果フォルダの d_representatives_used.csv
- 照合だけ：台帳（sha256 を確認）が指す外側の再学習の frozen/d_representatives.json・models.json（感度の代表解の一次最適性の照合）

図（すべて fold 単位の 20 点が主、セットごとの 4 fold 平均を重ねる。差は ΔJ = J_前者 − J_後者）：
- results_reference_paired：主 6 モデルと参照（学習平均・予測 0）の対応差
- results_structure_paired：設計上の主要な構造の対の対応差
- results_concentration：濃度別の Q_c（対数軸）と分母 d_c^T（線形軸）
- results_aux_sens_paired：探索候補集合の比較と主版・感度版の比較
- results_representatives：D の予測に使った代表解とその種類
- results_scale_sensitivity：正規化の尺度ごとの対応差（補足。J_out^{−9} は探索的・事後追加）

使い方：python record_cv_expansion_figures.py <集計の結果フォルダ> <補足の結果フォルダ> <展開の結果フォルダ> <台帳の sha256>
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import record_cv_expansion as exp  # noqa: E402
from awa_vca import data  # noqa: E402
from awa_vca.check_folder import run_folder  # noqa: E402

PURPOSE = "記録単位 CV の展開（20 fold）の結果の図表（保存済みの CSV だけを読む。fold 単位の対応差・濃度別 Q_c・代表解の種類・正規化の感度）"
MM = 1 / 25.4
BODY, SMALL = 7.0, 6.0
SETS = (1, 2, 3, 4, 5)
SET_COLORS = {1: "#3B4CC0", 2: "#D1495B", 3: "#2A9D8F", 4: "#E9A23B", 5: "#6C4F96"}   # 分割セット（方法図の色の意味とは無関係）
MAIN = ("A", "B", "C", "D1", "D2", "E")
REFS = ("ref_train_mean", "ref_zero")
REF_NAMES = {"ref_train_mean": "学習平均", "ref_zero": "予測 0"}
CONCENTRATIONS = (-9, -8, -7, -6, -5)
STRUCTURE_PAIRS = (("A", "B"), ("A", "E"), ("A", "C"), ("C", "D1"), ("D1", "D2"), ("C", "D2"))   # 設計上の比較の順
SEARCH_PAIRS = (("A", "A_aux"), ("C", "C_aux"), ("D1", "A_aux"), ("D1", "C_aux"), ("D2", "A_aux"), ("D2", "C_aux"))
SENS_PAIRS = (("D1", "D1_sens"), ("D2", "D2_sens"))
SCALE_PAIRS = (("A", "C"), ("C", "D1"), ("D1", "D2"), ("C", "D2"))
SCALES = (("j_out", "J_out（主の指標）"), ("j_raw", "非正規化 J^raw"), ("j_half", "J^half（下限 0.5 倍）"),
          ("j_double", "J^dbl（下限 2 倍）"), ("j_common", "J^com（共通尺度）"), ("j_out_minus9_exploratory", "J_out^{−9}（探索的・事後追加）"))
SPECIALS = ("S_C", "S_D1")
KINDS = ("最適化解（一次最適性の基準を達成）", "特殊解", "有効・一次最適性は未達（感度版の採用）")
KIND_COLORS = dict(zip(KINDS, ("#FFFFFF", "#F4C27A", "#C9C9C9")))
INPUT_FILES = ("primary_common_fold_differences.csv", "primary_common_fold_summary.csv", "primary_reference_difference.csv",
               "primary_reference_counts.csv", "primary_set_means.csv", "summary_by_fold.csv", "scores_by_fold.csv",
               "reference_difference_by_concentration.csv", "denominators_by_fold.csv", "d_representatives_by_fold.csv",
               "sensitivity_common_fold_differences.csv", "sensitivity_reference_difference.csv")


# ================================================================ 読み込み
def read_csv(folder: str, name: str) -> pd.DataFrame:
    path = os.path.join(folder, name)
    table = pd.read_csv(path)
    if table.empty:
        raise ValueError(f"空の表: {path}")
    return table


def read_inputs(aggregate: str, supplement: str) -> dict:
    tables = {name: read_csv(aggregate, name) for name in INPUT_FILES}
    tables["d_representatives_used.csv"] = read_csv(supplement, "d_representatives_used.csv")
    return tables


# ================================================================ 対応差の整理
def with_set(frame: pd.DataFrame) -> pd.DataFrame:
    """fold の名前 "s-f" から分割セット s を足す。"""
    return frame.assign(split_set=frame.fold.str.split("-").str[0].astype(int))


def pair_rows(diffs: pd.DataFrame, pairs, metric: str) -> pd.DataFrame:
    """共通 fold の対応差（全モデル群）から、指定の対を指定の順で取り出す。delta = J_前者 − J_後者、20 行ずつ。"""
    rows = []
    for a, b in pairs:
        part = diffs[(diffs.group == "全モデル") & (diffs.model_a == a) & (diffs.model_b == b) & (diffs.metric == metric)]
        if len(part) != 20:
            raise ValueError(f"{a}−{b}（{metric}）の fold が 20 でない: {len(part)}")
        rows.append(part.assign(label=f"{a} − {b}"))
    return with_set(pd.concat(rows, ignore_index=True))


def reference_rows(reference: pd.DataFrame, models, reference_name: str, metric: str) -> pd.DataFrame:
    """モデル − 参照の対応差（delta = J_モデル − J_参照）、各 20 行。"""
    rows = []
    for m in models:
        part = reference[(reference.model == m) & (reference.reference == reference_name) & (reference.metric == metric)]
        if len(part) != 20:
            raise ValueError(f"{m}−{reference_name}（{metric}）の fold が 20 でない: {len(part)}")
        rows.append(part[["fold", "delta"]].assign(label=f"{m} − {REF_NAMES[reference_name]}", model_a=m, model_b=reference_name, metric=metric))
    return with_set(pd.concat(rows, ignore_index=True))


def count_signs(delta: pd.Series) -> dict:
    """前者が低い（Δ<0）・引き分け（Δ=0）・後者が低い（Δ>0）の fold 数。"""
    return dict(n_folds=len(delta), n_former_lower=int((delta < 0).sum()), n_tie=int((delta == 0).sum()), n_latter_lower=int((delta > 0).sum()))


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """対ごとの件数・fold 平均・セットごとの 4 fold 平均。"""
    out = []
    for label, g in rows.groupby("label", sort=False):
        set_means = g.groupby("split_set").delta.mean()
        if list(g.groupby("split_set").size()) != [4] * 5:
            raise ValueError(f"{label}：各セット 4 fold でない")
        out.append(dict(label=label, metric=g.metric.iloc[0], **count_signs(g.delta), mean_delta_fold=g.delta.mean(),
                        median_delta_fold=g.delta.median(), **{f"set{s}_mean_delta": set_means[s] for s in SETS}))
    return pd.DataFrame(out)


# ================================================================ 描画の部品
def setup() -> None:
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "font.size": BODY,
        "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def jitter(split_set: pd.Series, width: float = 0.32) -> np.ndarray:
    """セットごとに決まった縦のずらし（乱数は使わない。同じ図は毎回同じ）。"""
    return (split_set.to_numpy() - 3) / 4 * width


def paired_panel(ax, rows: pd.DataFrame, summary: pd.DataFrame, title: str) -> None:
    """横軸 ΔJ、縦に対を設計の順で並べる。小点 = fold、大きい菱形 = セット平均、右に件数。"""
    labels = list(summary.label)
    for i, label in enumerate(labels):
        g = rows[rows.label == label]
        y = i + jitter(g.split_set)
        ax.scatter(g.delta, y, s=7, c=[SET_COLORS[s] for s in g.split_set], alpha=0.75, linewidths=0, zorder=3)
        means = g.groupby("split_set").delta.mean()
        ax.scatter(means.values, i + jitter(pd.Series(means.index)), s=26, marker="D", c=[SET_COLORS[s] for s in means.index],
                   edgecolors="black", linewidths=0.5, zorder=4)
    ax.axvline(0, color="black", lw=0.7, zorder=2)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_title(title, fontsize=BODY + 0.5, loc="left")
    ax.set_xlabel("← 前者の誤差が小さい　　ΔJ = J(前者) − J(後者)（fold ごと）　　後者の誤差が小さい →")
    lo, hi = ax.get_xlim()
    span = max(abs(lo), abs(hi))
    ax.set_xlim(-span * 1.05, span * 1.05)
    for i, r in enumerate(summary.itertuples()):
        tie = f"、引き分け {r.n_tie}" if r.n_tie else ""
        ax.text(1.02, i, f"前者が低い {r.n_former_lower}/{r.n_folds}{tie}", transform=ax.get_yaxis_transform(), va="center", fontsize=SMALL)
    ax.grid(axis="x", color="#E5E5E5", lw=0.4, zorder=0)


def set_legend(fig, y: float = 0.005) -> None:
    handles = [Line2D([], [], marker="o", ls="", color=SET_COLORS[s], markersize=3.5, label=f"セット {s}") for s in SETS]
    handles += [Line2D([], [], marker="o", ls="", color="#666666", markersize=2.8, label="小点：fold（20 点）"),
                Line2D([], [], marker="D", ls="", markerfacecolor="#BBBBBB", markeredgecolor="black", markersize=4, label="菱形：セットの 4 fold 平均")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=SMALL, frameon=False, bbox_to_anchor=(0.5, y), handletextpad=0.3, columnspacing=1.0)


def save(fig, out: str, name: str) -> None:
    for ext in ("svg", "pdf", "png"):
        path = os.path.join(out, f"{name}.{ext}")
        if os.path.exists(path):
            raise FileExistsError(path)
        fig.savefig(path, facecolor="white", dpi=300 if ext == "png" else None)
    plt.close(fig)


# ================================================================ 図
def figure_paired(out, name, groups, height_mm, suptitle) -> None:
    """groups = [(rows, summary, 題), …] を縦に並べる。"""
    heights = [len(s) for _, s, _ in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(170 * MM, height_mm * MM), gridspec_kw=dict(height_ratios=heights), squeeze=False)
    for ax, (rows, summary, title) in zip(axes[:, 0], groups):
        paired_panel(ax, rows, summary, title)
    fig.suptitle(suptitle, fontsize=BODY, x=0.01, ha="left", y=0.995, color="#333333")
    fig.subplots_adjust(left=0.13, right=0.80, top=1 - 13 / height_mm, bottom=22 / height_mm, hspace=0.75)   # 上 13 mm・下 22 mm の余白
    set_legend(fig)
    save(fig, out, name)


NOTE_PAIRED = "点の単位：fold（同じ 64 記録の反復分割。20 点は独立な反復ではない）。菱形：各セット 4 fold の対応差の平均。誤差棒・検定なし。"


def concentration_table(scores: pd.DataFrame, by_conc: pd.DataFrame) -> tuple:
    """濃度別 Q_c（fold 単位）と、予測 0 より誤差が大きい fold 数。"""
    q = with_set(scores[scores.model.isin(MAIN + REFS)][["fold", "model", "log10_concentration", "q"]])
    zero = by_conc[(by_conc.reference == "ref_zero") & by_conc.model.isin(MAIN)]
    counts = (zero.assign(worse=zero.delta_q > 0, tie=zero.delta_q == 0).groupby(["log10_concentration", "model"])
              .agg(n_folds=("fold", "size"), n_worse_than_zero=("worse", "sum"), n_tie=("tie", "sum")).reset_index())
    return q, counts


def figure_concentration(out, q: pd.DataFrame, counts: pd.DataFrame, denominators: pd.DataFrame) -> None:
    order = MAIN + REFS
    fig = plt.figure(figsize=(180 * MM, 120 * MM))
    grid = fig.add_gridspec(2, 5, height_ratios=(2.2, 1.0), hspace=0.75, wspace=0.12, left=0.07, right=0.99, top=0.86, bottom=0.12)
    top_axes = [fig.add_subplot(grid[0, j]) for j in range(5)]
    lo, hi = q.q.min(), q.q.max()
    for j, (ax, c) in enumerate(zip(top_axes, CONCENTRATIONS)):
        for i, m in enumerate(order):
            g = q[(q.model == m) & (q.log10_concentration == c)]
            marker = "s" if m in REFS else "o"
            x = i + jitter(g.split_set, 0.5)
            ax.scatter(x, g.q, s=5, marker=marker, c=[SET_COLORS[s] for s in g.split_set], alpha=0.7, linewidths=0, zorder=3)
            means = g.groupby("split_set").q.mean()
            ax.scatter(i + jitter(pd.Series(means.index), 0.5), means.values, s=16, marker="D" if m not in REFS else "s",
                       c=[SET_COLORS[s] for s in means.index], edgecolors="black", linewidths=0.4, zorder=4)
            if m in MAIN:
                n = counts[(counts.model == m) & (counts.log10_concentration == c)].iloc[0]
                ax.text(i, 1.01, f"{int(n.n_worse_than_zero)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=SMALL - 0.5)
        ax.axvline(len(MAIN) - 0.5, color="#BBBBBB", lw=0.5)
        ax.set_yscale("log")
        ax.set_ylim(lo / 1.3, hi * 1.3)
        ax.set_xticks(range(len(order)), [REF_NAMES.get(m, m) for m in order], rotation=90)
        ax.set_title(f"10$^{{{c}}}$", fontsize=BODY + 0.5, pad=11)
        ax.grid(axis="y", color="#E5E5E5", lw=0.4, which="both", zorder=0)
        if j:
            ax.tick_params(labelleft=False)
    top_axes[0].set_ylabel(r"$Q_c = M_c/(d_c^T)^2$（対数軸）")
    fig.text(0.07, 0.975, "各パネル上の数字：予測 0 より誤差が大きい（Q_c が大きい）fold 数／20（主 6 モデル）", fontsize=SMALL, ha="left")
    ax = fig.add_subplot(grid[1, :])
    for j, c in enumerate(CONCENTRATIONS):
        g = with_set(denominators[denominators.log10_concentration == c])
        x = j + jitter(g.split_set, 0.5)
        floor = g.floor_active.to_numpy(bool)
        colors = np.array([SET_COLORS[s] for s in g.split_set])
        ax.scatter(x[floor], g.d[floor], s=14, marker="^", c=colors[floor], linewidths=0, zorder=3)
        ax.scatter(x[~floor], g.d[~floor], s=10, marker="o", facecolors="none", edgecolors=colors[~floor], linewidths=0.7, zorder=3)
        ax.text(j, 1.02, f"下限 {int(floor.sum())}/{len(g)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=SMALL - 0.5)
    ax.set_xticks(range(5), [f"10$^{{{c}}}$" for c in CONCENTRATIONS])
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"分母 $d_c^T$（線形軸）")
    ax.grid(axis="y", color="#E5E5E5", lw=0.4, zorder=0)
    handles = [Line2D([], [], marker="o", ls="", color=SET_COLORS[s], markersize=3.5, label=f"セット {s}") for s in SETS]
    handles += [Line2D([], [], marker="o", ls="", color="#666666", markersize=2.8, label="モデル（fold）"),
                Line2D([], [], marker="s", ls="", color="#666666", markersize=2.8, label="参照（fold）"),
                Line2D([], [], marker="D", ls="", markerfacecolor="#BBBBBB", markeredgecolor="black", markersize=4, label="縁取りの大きい記号：セット平均"),
                Line2D([], [], marker="^", ls="", color="#666666", markersize=4, label="下限 a_floor が分母（d = a_floor）"),
                Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="#666666", markersize=4, label="a_c^T が分母")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=SMALL, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "results_concentration")


def representative_kinds(used: pd.DataFrame) -> pd.DataFrame:
    """予測に使った代表解の種類。特殊解 → 特殊解。連鎖の主の代表解と同じ点 → 最適化解（主の代表解は R から選ぶので基準を達成）。
    主の代表解と違う点 → 感度の規則で入った、有効・一次最適性は未達の点（R にあれば主の代表解は L_T 最小のそれになるため）。"""
    def kind(r):
        if r.used_representative in SPECIALS:
            return KINDS[1]
        if r.used_representative == r.representative:
            return KINDS[0]
        return KINDS[2]
    return used.assign(kind=used.apply(kind, axis=1))


def frozen_met(ledger: dict, kinds: pd.DataFrame) -> pd.DataFrame:
    """照合：凍結の d_representatives.json の candidates の met（一次最適性の達成）と、予測に使った点の対応。"""
    rows = []
    for r in kinds.itertuples():
        folder = os.path.join(ledger["folds"][r.fold]["refit"]["folder"], "frozen")
        models = json.load(open(os.path.join(folder, "models.json")))
        reps = json.load(open(os.path.join(folder, "d_representatives.json")))
        chain = reps[models[r.model]["task"]]
        expected_name = chain["sensitivity_name"] if r.model.endswith("_sens") else chain["name"]
        if expected_name != r.used_representative:
            raise ValueError(f"{r.fold} {r.model}：凍結の代表解 {expected_name} と CSV {r.used_representative} が違う")
        point = [c for c in chain["candidates"] if c["name"] == r.used_representative]
        if len(point) != 1:
            raise ValueError(f"{r.fold} {r.model}：候補 {r.used_representative} が 1 つでない")
        rows.append(dict(fold=r.fold, model=r.model, used_representative=r.used_representative, kind=r.kind,
                         frozen_kind=point[0]["kind"], frozen_valid=point[0]["valid"], frozen_met=point[0]["met"]))
    table = pd.DataFrame(rows)
    expected = table.kind.map({KINDS[0]: True, KINDS[1]: None, KINDS[2]: False})
    agrees = [(e is None and m is None) or (e == m) for e, m in zip(expected, table.frozen_met)]
    table["consistent"] = pd.Series(agrees, index=table.index) & table.frozen_valid.astype(bool)
    return table


def figure_representatives(out, kinds: pd.DataFrame) -> None:
    models = ("D1", "D2", "D1_sens", "D2_sens")
    folds = list(dict.fromkeys(kinds.fold))
    fig, ax = plt.subplots(figsize=(110 * MM, 150 * MM))
    for i, f in enumerate(folds):
        for j, m in enumerate(models):
            r = kinds[(kinds.fold == f) & (kinds.model == m)].iloc[0]
            hatch = "////" if r.kind == KINDS[2] else None
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=KIND_COLORS[r.kind], edgecolor="#888888", lw=0.4, hatch=hatch))
            ax.text(j + 0.5, i + 0.5, r.used_representative, ha="center", va="center", fontsize=SMALL - 0.3,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85) if hatch else None)
    ax.set_xlim(0, len(models))
    ax.set_ylim(len(folds), 0)
    ax.set_xticks(np.arange(len(models)) + 0.5, models)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(folds)) + 0.5, folds)
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel("fold（分割セット−外側 fold）")
    counts = kinds.groupby(["model", "kind"]).size().unstack(fill_value=0).reindex(index=models, columns=KINDS, fill_value=0)
    for j, m in enumerate(models):
        ax.text(j + 0.5, len(folds) + 0.4, f"最適化解 {counts.loc[m, KINDS[0]]}\n特殊解 {counts.loc[m, KINDS[1]]}\n未達 {counts.loc[m, KINDS[2]]}",
                ha="center", va="top", fontsize=SMALL - 0.3, linespacing=1.3)
    handles = [Patch(facecolor=KIND_COLORS[k], edgecolor="#888888", hatch="////" if k == KINDS[2] else None, label=k) for k in KINDS]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=SMALL, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.93, bottom=0.2)
    save(fig, out, "results_representatives")


def figure_scales(out, scale_rows: pd.DataFrame, scale_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 150 * MM))
    for ax, (metric, title) in zip(axes.flat, SCALES):
        rows = scale_rows[scale_rows.metric == metric]
        summary = scale_summary[scale_summary.metric == metric]
        labels = list(summary.label)
        for i, label in enumerate(labels):
            g = rows[rows.label == label]
            ax.scatter(g.delta, i + jitter(g.split_set), s=5, c=[SET_COLORS[s] for s in g.split_set], alpha=0.75, linewidths=0, zorder=3)
            means = g.groupby("split_set").delta.mean()
            ax.scatter(means.values, i + jitter(pd.Series(means.index)), s=14, marker="D", c=[SET_COLORS[s] for s in means.index],
                       edgecolors="black", linewidths=0.4, zorder=4)
        ax.axvline(0, color="black", lw=0.6)
        ax.axhline(len(SCALE_PAIRS) - 0.5, color="#BBBBBB", lw=0.5)
        ax.set_yticks(range(len(labels)), labels if ax in axes[:, 0] else [""] * len(labels))
        ax.set_ylim(len(labels) - 0.5, -0.5)
        lo, hi = ax.get_xlim()
        span = max(abs(lo), abs(hi))
        ax.set_xlim(-span * 1.05, span * 1.05)
        for i, r in enumerate(summary.itertuples()):
            ax.text(1.0, i, f"{r.n_former_lower}" + (f"（引分 {r.n_tie}）" if r.n_tie else ""), transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=SMALL - 0.5)
        ax.set_title(title, fontsize=BODY, loc="left", color="#B03A2E" if metric.endswith("exploratory") else "black")
        ax.set_xlabel("ΔJ = J(前者) − J(後者)（負：前者が小さい）", fontsize=SMALL)
        ax.grid(axis="x", color="#E5E5E5", lw=0.4, zorder=0)
    fig.text(0.01, 0.975, "各パネル右の数字：前者が低い fold 数／20（引分：差がちょうど 0 の fold 数）。横軸の尺度は指標ごとに違う（J^raw は非正規化）。"
             "赤字の J_out^{−9} は既存 fold (1,1) を見た後に追加した探索的な指標", fontsize=SMALL, ha="left")
    fig.subplots_adjust(left=0.14, right=0.95, top=0.92, bottom=0.12, hspace=0.45, wspace=0.18)
    set_legend(fig)
    save(fig, out, "results_scale_sensitivity")


# ================================================================ 検査（手計算との照合）
def check_rows(t: dict, structure: pd.DataFrame, struct_summary: pd.DataFrame, counts: pd.DataFrame, q: pd.DataFrame,
               kinds: pd.DataFrame, met: pd.DataFrame) -> list:
    checks = []

    def add(name, ok, detail):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))
        if not ok:
            raise AssertionError(f"検査に失敗: {name}: {detail}")

    toy = count_signs(pd.Series([-1.0, 0.0, 2.0, -3.0]))
    add("件数の手計算例 [−1, 0, 2, −3]", toy == dict(n_folds=4, n_former_lower=2, n_tie=1, n_latter_lower=1), str(toy))
    toy_rows = pd.DataFrame(dict(label="x", metric="m", fold=[f"{s}-{f}" for s in SETS for f in (1, 2, 3, 4)],
                                 delta=[float(s * 10 + f) for s in SETS for f in (1, 2, 3, 4)]))
    toy_sum = summarize(with_set(toy_rows)).iloc[0]
    add("セット平均の手計算例（セット s の値 10s+1..10s+4 → 10s+2.5）", all(toy_sum[f"set{s}_mean_delta"] == s * 10 + 2.5 for s in SETS),
        ";".join(f"{toy_sum[f'set{s}_mean_delta']}" for s in SETS))
    j = t["summary_by_fold.csv"].set_index(["fold", "model"]).j_out
    recomputed = structure.apply(lambda r: j[(r.fold, r.model_a)] - j[(r.fold, r.model_b)], axis=1)
    add("差の符号：保存の delta = J_out(前者) − J_out(後者)（summary_by_fold から再計算）", np.allclose(recomputed, structure.delta, atol=1e-12),
        f"最大の差 {np.abs(recomputed - structure.delta).max():.3g}（{len(structure)} 行）")
    set_means = t["primary_set_means.csv"]
    set_means = set_means[set_means.metric == "j_out"].set_index(["split_set", "model"]).value
    diffs = []
    for r in struct_summary.itertuples():
        a, b = r.label.split(" − ")
        diffs += [abs(getattr(r, f"set{s}_mean_delta") - (set_means[(s, a)] - set_means[(s, b)])) for s in SETS]
    add("セット平均の差 = セット平均どうしの差（primary_set_means）", max(diffs) < 1e-12, f"最大の差 {max(diffs):.3g}")
    stored = t["primary_common_fold_summary.csv"]
    stored = stored[(stored.group == "全モデル") & (stored.metric == "j_out")].set_index(["model_a", "model_b"])
    mism = [r.label for r in struct_summary.itertuples()
            if stored.loc[tuple(r.label.split(" − ")), "n_a_lower"] != r.n_former_lower
            or abs(stored.loc[tuple(r.label.split(" − ")), "mean_delta"] - r.mean_delta_fold) > 1e-12]
    add("前者が低い fold 数と平均が集計（primary_common_fold_summary）と一致", not mism, ";".join(mism) or "全対一致")
    qi = q.set_index(["fold", "model", "log10_concentration"]).q
    manual = sum(int(qi[(f, "E", -9)] > qi[(f, "ref_zero", -9)]) for f in q.fold.unique())
    stored_e = int(counts[(counts.model == "E") & (counts.log10_concentration == -9)].n_worse_than_zero.iloc[0])
    add("10⁻⁹ で E が予測 0 より大きい fold 数（scores_by_fold の q から手で数え直す）", manual == stored_e, f"手計算 {manual}、表 {stored_e}")
    add("Q_c に 0 以下の値が無い（対数軸で全点を描ける）", (q.q > 0).all(), f"最小 {q.q.min():.4g}、0 以下 {(q.q <= 0).sum()} 件")
    add("代表解の種類が凍結記録の met と一致（最適化解 = met True、未達 = met False、特殊解 = met None）", met.consistent.all(),
        f"{int(met.consistent.sum())}/{len(met)}")
    special = kinds[kinds.kind == KINDS[1]].groupby("model").size().reindex(["D1", "D2", "D1_sens", "D2_sens"], fill_value=0)
    add("特殊解の数が補足（supplement 115746）と一致：D1 2、D2 2、D1_sens 0、D2_sens 0", list(special) == [2, 2, 0, 0], str(dict(special)))
    return checks


# ================================================================ 主処理
def sha_of(path: str) -> str:
    return data.file_sha256(path)


def main(aggregate: str, supplement: str, expansion: str, ledger_sha256: str) -> int:
    ledger = exp.read_ledger(expansion, ledger_sha256)
    t = read_inputs(aggregate, supplement)
    diffs = t["primary_common_fold_differences.csv"]
    reference = t["primary_reference_difference.csv"]

    ref_rows = pd.concat([reference_rows(reference, MAIN, r, "j_out") for r in REFS], ignore_index=True)
    ref_groups = [(ref_rows[ref_rows.model_b == r], summarize(ref_rows[ref_rows.model_b == r]), f"主 6 モデル − {REF_NAMES[r]}") for r in REFS]
    structure = pair_rows(diffs, STRUCTURE_PAIRS, "j_out")
    struct_summary = summarize(structure)
    search = pair_rows(diffs, SEARCH_PAIRS, "j_out")
    sens = pair_rows(diffs, SENS_PAIRS, "j_out")

    sens_diffs = t["sensitivity_common_fold_differences.csv"]
    sens_ref = t["sensitivity_reference_difference.csv"]
    scale_parts = []
    for metric, _ in SCALES:
        source_diffs = diffs if metric == "j_out" else sens_diffs
        source_ref = reference if metric == "j_out" else sens_ref
        scale_parts += [pair_rows(source_diffs, SCALE_PAIRS, metric), reference_rows(source_ref, MAIN, "ref_train_mean", metric)]
    scale_rows = pd.concat(scale_parts, ignore_index=True)
    scale_summary = pd.concat([summarize(scale_rows[scale_rows.metric == m]) for m, _ in SCALES], ignore_index=True)

    q, counts = concentration_table(t["scores_by_fold.csv"], t["reference_difference_by_concentration.csv"])
    denominators = t["denominators_by_fold.csv"]
    kinds = representative_kinds(t["d_representatives_used.csv"])
    met = frozen_met(ledger, kinds)
    checks = check_rows(t, structure, struct_summary, counts, q, kinds, met)

    with run_folder("record_cv_expansion_figures", PURPOSE) as out:
        print("結果フォルダ:", out, flush=True)
        setup()
        figure_paired(out, "results_reference_paired", ref_groups, 120, NOTE_PAIRED)
        figure_paired(out, "results_structure_paired", [(structure, struct_summary, "主要な構造の対（設計上の比較の順）")], 85, NOTE_PAIRED)
        figure_paired(out, "results_aux_sens_paired",
                      [(search, summarize(search), "(1) 探索候補集合：主版 − 補助版、限定集合（U_D × B_D）での D − A_aux・C_aux"),
                       (sens, summarize(sens), "(2) 主版 − 感度版（採用条件に加え、内側で選ばれた φ の違いも含む）")], 125, NOTE_PAIRED)
        figure_concentration(out, q, counts, denominators)
        figure_representatives(out, kinds)
        figure_scales(out, scale_rows, scale_summary)

        tables = dict(paired_reference=ref_rows, paired_structure=structure, paired_search=search, paired_sens=sens, scale_paired=scale_rows)
        for name, rows in tables.items():
            rows.to_csv(os.path.join(out, f"{name}_by_fold.csv"), index=False)
        summaries = pd.concat([summarize(ref_rows[ref_rows.model_b == r]) for r in REFS] + [struct_summary, summarize(search), summarize(sens)], ignore_index=True)
        summaries.to_csv(os.path.join(out, "paired_summary.csv"), index=False)
        scale_summary.to_csv(os.path.join(out, "scale_paired_summary.csv"), index=False)
        q.to_csv(os.path.join(out, "concentration_q_by_fold.csv"), index=False)
        counts.to_csv(os.path.join(out, "worse_than_zero_counts.csv"), index=False)
        denominators[["fold", "log10_concentration", "a", "a_floor", "d", "floor_active"]].to_csv(os.path.join(out, "denominators_plotted.csv"), index=False)
        kinds.to_csv(os.path.join(out, "representative_kinds.csv"), index=False)
        met.to_csv(os.path.join(out, "representative_met_check.csv"), index=False)
        pd.DataFrame(checks).to_csv(os.path.join(out, "checks.csv"), index=False)
        inputs = dict(aggregate_folder=aggregate, supplement_folder=supplement, expansion_folder=expansion, ledger_sha256=ledger_sha256,
                      input_sha256={**{os.path.join(aggregate, n): sha_of(os.path.join(aggregate, n)) for n in INPUT_FILES},
                                    os.path.join(supplement, "d_representatives_used.csv"): sha_of(os.path.join(supplement, "d_representatives_used.csv"))},
                      checked_frozen_records="台帳の各 fold の refit/frozen/models.json・d_representatives.json（照合だけ。図の値には使わない）",
                      code_sha256={"record_cv_expansion_figures.py": sha_of("record_cv_expansion_figures.py")},
                      matplotlib=matplotlib.__version__, pandas=pd.__version__)
        with open(os.path.join(out, "inputs.json"), "w") as f:
            json.dump(inputs, f, ensure_ascii=False, indent=1)
    print(out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("使い方: python record_cv_expansion_figures.py <集計の結果フォルダ> <補足の結果フォルダ> <展開の結果フォルダ> <台帳の sha256>")
    sys.exit(main(*sys.argv[1:]))
