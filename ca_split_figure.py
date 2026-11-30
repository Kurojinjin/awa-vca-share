"""Ca 段階 A の分割の方法図（V の方法図 figures/v_method/make_method_figures.py の図 2 と同じ形式）。

a：1 つの外側 fold の処理（Ca 段階 A の版：内側 3 分割は直接 Ca の β の選択だけに使い、V を経由する候補は外側学習 48 に直接当てる）。
b：実際の割り当て（分割表 data/record_cv/splits.csv の 64 記録 × 5 セットの外側評価の fold 番号）。分割表だけを読み、V・Ca は読まない。
c：情報の使用範囲（Ca 段階 A）。
使い方：python ca_split_figure.py
"""
import os
import sys

import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as vm  # noqa: E402

from awa_vca import data  # noqa: E402
from awa_vca.check_folder import run_folder  # noqa: E402

SPLITS = "data/record_cv/splits.csv"
CONCENTRATIONS = [-9, -8, -7, -6, -5]
FOLD_COLORS = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73", 4: "#CC79A7"}


# ---------------------------------------------------------------- a：1 つの外側 fold
def panel_a(ax):
    ax.text(2, 2, "a", fontsize=vm.TITLE + 1, weight="bold", va="top")
    ax.text(6, 2.3, "1 つの外側 fold の処理（Ca 段階 A）", fontsize=vm.TITLE, weight="bold", va="top")
    x, w = 6, 116
    ax.text(x, 9.5, "全 64 ペア（pair_id 単位。V と Ca は同じ記録の対で、同じ fold に置く）", fontsize=vm.SMALL, va="top")
    vm.split_bar(ax, x, 13.5, w, 5, [(8, vm.GRAY_FILL, vm.GRAY, None, r"$10^{-9}$：8"), (16, vm.GRAY_FILL, vm.GRAY, None, r"$10^{-8}$：16"),
                                       (16, vm.GRAY_FILL, vm.GRAY, None, r"$10^{-7}$：16"), (8, vm.GRAY_FILL, vm.GRAY, None, r"$10^{-6}$：8"),
                                       (16, vm.GRAY_FILL, vm.GRAY, None, r"$10^{-5}$：16")])
    vm.arrow(ax, (x + 40, 19), (x + 40, 24.5))
    ax.text(x + 42, 21.7, "外側 4 分割（各 16 ペア、濃度で層化 2・4・4・2・4。V と同じ分割表）", fontsize=vm.SMALL, va="center")
    vm.split_bar(ax, x, 25, w, 6, [(48, vm.ORANGE_FILL, vm.ORANGE, None, r"外側学習 $T_{out}$：48 ペア"),
                                     (16, vm.EVAL_FILL, vm.BLACK, "////", r"外側評価 $E$：16 ペア")])
    fx, fw = x - 1, 98
    ax.add_patch(FancyBboxPatch((fx, 34.5), fw, 116, boxstyle="round,pad=0,rounding_size=1.5", facecolor="none", edgecolor=vm.ORANGE, linewidth=1.1))
    ax.text(fx + 2, 36.5, r"凍結の段：外側学習 48 ペアの中だけで行う処理（$E$ の Ca は読まない）", fontsize=vm.BODY, color=vm.ORANGE, weight="bold", va="top")
    vm.arrow(ax, (fx + 91, 31.2), (fx + 91, 49.5), color=vm.ORANGE)
    vm.lines(ax, fx + 2, 41.5, [
        (r"凍結済みの入力：上流の状態 $x$ と $\hat V$（V の検証で、同じ fold の $T_{out}$ から凍結）。Ca では学び直さない", vm.GRAY),
        (r"$\bar y^{T}$・$d^{T}$ は $T_{out}$ の Ca から（濃度別平均と分母）", vm.ORANGE)], size=vm.SMALL - 0.4, step=3.6)
    # 直接 Ca：内側 3 分割で β を選ぶ
    ax.text(fx + 2, 50, "直接 Ca だけ：内側 3 分割（48 を濃度で層化した 16 ペアずつ）で β を選ぶ", fontsize=vm.SMALL, va="top", weight="bold")
    for k in range(3):
        y = 55 + k * 8.5
        parts = [(16, vm.ORANGE_FILL, vm.ORANGE, None, "") for _ in range(3)]
        parts[k] = (16, vm.PINK_FILL, vm.PINK, None, "")
        ax.text(fx + 2, y + 2.5, f"k={k + 1}", fontsize=vm.SMALL, va="center")
        vm.split_bar(ax, fx + 9, y, 30, 5, parts)
        ax.text(fx + 9 + 10 * k + 5, y + 2.5, r"$V_k$", fontsize=vm.SMALL, ha="center", va="center", color=vm.PINK)
        vm.arrow(ax, (fx + 40, y + 2.5), (fx + 44, y + 2.5))
        ax.text(fx + 45, y + 0.2, r"$T_k$（32）で $d^{T_k}$ を作り、β（35 点）ごとに $w$ を解く", fontsize=vm.SMALL - 0.4, va="top", color=vm.ORANGE)
        ax.text(fx + 45, y + 3.4, r"$V_k$（16）の濃度別平均で $J_{Ca}$ を採点", fontsize=vm.SMALL - 0.4, va="top", color=vm.PINK)
    cx = fx + 46
    vm.arrow(ax, (cx, 80.5), (cx, 84))
    vm.box(ax, fx + 3, 84.5, 86, 10, "", edge=vm.PINK, face=vm.PINK_FILL)
    ax.text(cx, 89.5, r"$\beta^* = \arg\min_\beta \frac{1}{3}\sum_{k} J_{Ca}(V_k;\beta)$（$10^{-12}$〜$10^{5}$、同値なら大きい β）",
            fontsize=vm.BODY, ha="center", va="center")
    vm.arrow(ax, (cx, 94.5), (cx, 97.5))
    vm.box(ax, fx + 3, 98, 86, 8, r"β* で $T_{out}$ 48 ペア全体に $w$ を解き直す（リッジ、SVD）", edge=vm.ORANGE, face=vm.ORANGE_FILL, size=vm.SMALL + 0.2)
    # V を経由する候補：内側分割を使わない
    ax.text(fx + 2, 110, r"V を経由する候補（線形・整流版・ゲートつき・exp）：内側分割は使わない", fontsize=vm.SMALL, va="top", weight="bold")
    vm.box(ax, fx + 3, 114.5, 86, 11, r"$T_{out}$ の濃度別平均 $\bar y^{T}$ に直接当てはめ（Sobol 16 開始点、trf、代表解）" + "\n" +
           r"腕（A〜D2・観測 V・摂動）× 行（主・$\tau_K$・広げた境界・固定）ごと", edge=vm.ORANGE, face=vm.ORANGE_FILL, size=vm.SMALL + 0.2)
    vm.arrow(ax, (cx, 125.5), (cx, 130.5))
    vm.box(ax, fx + 3, 131, 86, 16, "凍結（台帳 freeze_manifest.json に各ファイルの sha256）\n" + r"全ての予測 $\hat F_c(t)$（5 濃度 × 600 フレーム）、係数、β*、$d^{T}_c$" +
           "\n" + "凍結の後は変えない。採点の段は、台帳の照合を通ってから始まる", edge=vm.BLUE, face=vm.BLUE_FILL, lw=1.1, size=vm.SMALL + 0.2)
    ex, ew = 104, 20
    vm.arrow(ax, (ex + ew / 2, 31.2), (ex + ew / 2, 131))
    ax.text(ex + ew / 2 + 1.5, 80, "評価から\n選択・学習へ\n戻る経路は\n無い", fontsize=vm.SMALL - 0.4, ha="left", va="center")
    vm.box(ax, ex, 131, ew, 16, "採点の段で\n" + r"$E$ の Ca を読み" + "\n" + r"平均 $\bar y_c^{E}$", edge=vm.BLACK, face=vm.EVAL_FILL, hatch="////", size=vm.SMALL - 0.2)
    ax.texts[-1].set_bbox(dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    vm.arrow(ax, (cx, 147), (cx + 4, 157), color=vm.BLUE)
    vm.arrow(ax, (ex + ew / 2, 147), (ex + 4, 157), color=vm.BLACK)
    vm.box(ax, fx + 30, 157, 90, 12, r"$J_{Ca} = \frac{1}{5}\sum_c \mathrm{mean}_W(\hat F_c - \bar y^{E}_c)^2 / (d_c^{T})^2$" + "\n" +
           r"$d_c^{T}$ は $T_{out}$ から（$E$ から作らない）。$W$ = 200〜599", edge=vm.BLACK, face="white", lw=1.0, size=vm.SMALL + 0.3)


# ---------------------------------------------------------------- b：実際の割り当て
def panel_b(ax, s: pd.DataFrame):
    bx = 131
    ax.text(bx, 2, "b", fontsize=vm.TITLE + 1, weight="bold", va="top")
    ax.text(bx + 4, 2.3, "実際の割り当て（20 fold）", fontsize=vm.TITLE, weight="bold", va="top")
    ev = s[s.role == "outer_eval"]
    table = ev.pivot_table(index=["log10_concentration", "pair_id"], columns="split_set", values="outer_fold", aggfunc="first")
    if table.isna().any().any() or len(table) != 64:
        raise ValueError("各記録が各セットでちょうど 1 回外側評価に入る、になっていない")
    cell_w, cell_h, gap = 6.5, 0.95, 1.6
    x0, y = bx + 14, 13
    for k in range(1, 6):
        ax.text(x0 + (k - 0.5) * cell_w, y - 2, f"{k}", fontsize=vm.SMALL - 0.6, ha="center", va="center")
    ax.text(x0 + 2.5 * cell_w, y - 5.5, "分割セット", fontsize=vm.SMALL - 0.6, ha="center", va="center")
    for c in CONCENTRATIONS:
        rows = table.loc[c]
        top = y
        for _, folds in rows.iterrows():
            for k in range(1, 6):
                ax.add_patch(Rectangle((x0 + (k - 1) * cell_w, y), cell_w, cell_h, facecolor=FOLD_COLORS[int(folds[k])], edgecolor="white", linewidth=0.2))
            y += cell_h
        ax.text(x0 - 1.5, (top + y) / 2, f"$10^{{{c}}}$\n{len(rows)} 記録", fontsize=vm.SMALL - 0.8, ha="right", va="center")
        y += gap
    ly = y + 1.5
    for f, color in FOLD_COLORS.items():
        ax.add_patch(Rectangle((bx + (f - 1) * 12, ly), 3, 2.5, facecolor=color, edgecolor="none"))
        ax.text(bx + (f - 1) * 12 + 4, ly + 1.25, f"fold {f}", fontsize=vm.SMALL - 0.6, va="center")
    vm.lines(ax, bx, ly + 5, [
        ("行＝記録（濃度ごとに並べる）、列＝分割セット。", vm.TEXT),
        ("色＝その記録が外側評価に入る fold。", vm.TEXT),
        ("各セットで、各記録は外側評価に 1 回、", vm.TEXT),
        ("残りの 3 fold では外側学習に入る。", vm.TEXT),
        ("分割 seed はセット s に 2026112310 + s。", vm.TEXT),
        ("20 fold は同じ 64 記録の再利用で、独立でない。", vm.TEXT)], size=vm.SMALL - 0.6, step=3.0)
    return ly + 5 + 6 * 3.0


# ---------------------------------------------------------------- c：情報の使用範囲
def panel_c(ax, top: float):
    bx = 131
    ax.text(bx, top + 3, "c", fontsize=vm.TITLE + 1, weight="bold", va="top")
    ax.text(bx + 4, top + 3.3, "情報の使用範囲（Ca 段階 A）", fontsize=vm.TITLE, weight="bold", va="top")
    rows = [("量", "内側", "外側", vm.TEXT),
            (r"$x$・$\hat V$", "凍結", r"凍結（V の $T_{out}$）", vm.GRAY),
            (r"$\bar y^{T}$, $d^{T}$", r"$T_k$（32）", r"$T_{out}$（48）", vm.ORANGE),
            (r"直接 Ca の $w$", r"$T_k$（32）", r"$T_{out}$（48）", vm.ORANGE),
            ("β の選択", r"$V_1$〜$V_3$", "選び直さない", vm.PINK),
            ("非線形の係数", "使わない", r"$T_{out}$（48）", vm.ORANGE),
            (r"外側評価 $E$ の Ca", "使わない", "採点の段だけ", vm.TEXT)]
    y = top + 11
    for i, (name, inner, outer, color) in enumerate(rows):
        weight = "bold" if i == 0 else "normal"
        ax.text(bx, y, name, fontsize=vm.SMALL - 0.4, color=color, va="center", weight=weight)
        ax.text(bx + 21, y, inner, fontsize=vm.SMALL - 0.4, color=color, va="center", weight=weight)
        ax.text(bx + 34, y, outer, fontsize=vm.SMALL - 0.4, color=color, va="center", weight=weight)
        if i == 0:
            ax.plot([bx, bx + 51], [y + 2.2, y + 2.2], color=vm.GRAY, lw=0.5)
        y += 4.6
    vm.lines(ax, bx, y + 1, [
        ("正規化の尺度は、その段の学習側だけで作る。", vm.TEXT),
        ("凍結と採点は別の段で、それぞれ承認の後に", vm.TEXT),
        ("実行した（採点は 1 回だけ）。", vm.TEXT)], size=vm.SMALL - 0.6, step=3.0)


def main() -> int:
    s = pd.read_csv(SPLITS)
    with run_folder("ca_split_figure", f"Ca 段階 A の分割の方法図（V の方法図の図 2 と同じ形式。{SPLITS} だけを読む）") as out:
        vm.setup()
        fig, ax = vm.canvas(182, 172)
        panel_a(ax)
        bottom = panel_b(ax, s)
        panel_c(ax, bottom)
        vm.save(fig, out, "ca_split")
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# Ca 段階 A の分割の方法図\n\n"
                    f"- 図：`ca_split.png`（300 dpi）・`.svg`・`.pdf`。形式は `figures/v_method/make_method_figures.py` の図 2 と同じ。\n"
                    f"- b は分割表 `{SPLITS}`（sha256 {data.file_sha256(SPLITS)}）の実際の割り当て。V・Ca のデータは読まない。\n")
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
