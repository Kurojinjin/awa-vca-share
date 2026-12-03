"""図 1 の新版：比較モデルの 2 軸の概観パネルを上に足した版（2026-11-25、利用者の判断）。既存の図 1（make_method_figures.py）は変えない。

概観の 2 軸：
- 横：下流の電位の動態を順に足す（A：読み出しだけ → C：受動の v → D1：＋電位依存の増幅 m → D2：＋回復 r）。上流は 256 ノードで共通。
- 縦：上流の表現を変える（B：上流を 2 段 128 → 128 にして後段を読む、E：上流を遅延特徴 400 に置き換える）。読み出しは A と同じリッジ。
- 補助（A_aux・C_aux：上流点と β を D と同じ部分集合に限る）と感度版（D1_sens・D2_sens：未達の有効点も代表解に許す）は、構造ではなく推定手順の違い。

実データ・結果は読まない。使い方：python figures/v_method/make_overview_figure.py <新しい出力フォルダ>（既にあれば止まる）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_method_figures as base  # noqa: E402  （import しても描画・保存はしない。main は __main__ のときだけ）

OVERVIEW_H = 60.0


def model_box(ax, x, y, name, text, edge=base.GRAY, face=base.GRAY_FILL):
    base.box(ax, x, y, 30, 12, "", edge=edge, face=face)
    ax.text(x + 2, y + 6, name, ha="left", va="center", fontsize=base.TITLE + 0.5, weight="bold")
    ax.text(x + 9.5, y + 6, text, ha="left", va="center", fontsize=base.SMALL - 0.3, linespacing=1.2)


def compare(ax, start, end, rad=0.0):
    """比較の対：両向きの細い線。"""
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="<|-|>", color="#555555", lw=0.6, mutation_scale=5,
                                                          shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def overview(ax, x0, y0, width):
    base.panel_frame(ax, x0, y0, width, OVERVIEW_H - 2, "概観", "比較の 2 軸（構造の入れ子）と、構造以外の比較")
    xs = [x0 + 34 + i * 37 for i in range(4)]
    y1, y2 = y0 + 14, y0 + 38
    ax.text(x0 + 3, y1 + 6, "上流 256\n（共通）", ha="left", va="center", fontsize=base.SMALL, linespacing=1.2)
    ax.text(x0 + 3, y2 + 6, "上流を\n変える", ha="left", va="center", fontsize=base.SMALL, linespacing=1.2)
    model_box(ax, xs[0], y1, "A", "読み出しだけ\nV̂ = wᵀx")
    model_box(ax, xs[1], y1, "C", "受動の v\n（1 次の低域通過）", edge=base.BLUE, face=base.BLUE_FILL)
    model_box(ax, xs[2], y1, "D1", "C ＋ 増幅 m\n（v に依存）", edge=base.BLUE, face=base.BLUE_FILL)
    model_box(ax, xs[3], y1, "D2", "D1 ＋ 回復 r", edge=base.BLUE, face=base.BLUE_FILL)
    for i, label in enumerate(("＋v", "＋m", "＋r")):
        base.arrow(ax, (xs[i] + 30.5, y1 + 6), (xs[i + 1] - 0.5, y1 + 6), label=label, label_at=((xs[i] + 30 + xs[i + 1]) / 2, y1 + 3.6))
    ax.text(xs[3] + 15, y1 - 2.2, "→ 下流の電位の動態を順に足す", ha="center", va="bottom", fontsize=base.SMALL)
    model_box(ax, xs[0] - 17, y2, "B", "上流 2 段\n128 → 128")
    model_box(ax, xs[0] + 17, y2, "E", "遅延特徴 400\n（上流なし）")
    compare(ax, (xs[0] + 8, y1 + 12.3), (xs[0] - 4, y2 - 0.3))
    compare(ax, (xs[0] + 22, y1 + 12.3), (xs[0] + 30, y2 - 0.3))
    compare(ax, (xs[1] + 22, y1 + 12.3), (xs[3] + 8, y1 + 12.3), rad=0.25)
    ax.text((xs[1] + xs[3]) / 2 + 15, y1 + 22.5, "C − D2", ha="center", va="center", fontsize=base.SMALL - 0.4, color="#555555")
    note_x = xs[1] + 18
    base.lines(ax, note_x, y2 + 1.5, [
        ("比較の対（設計上の順）：A−B・A−E（上流）、A−C・C−D1・D1−D2・C−D2（下流）", base.TEXT),
        ("構造以外：A_aux・C_aux（上流点と β を D と同じ U_D × B_D に限る）、", base.TEXT),
        ("　D1_sens・D2_sens（未達の有効点も代表解に許し、φ も選び直す）", base.TEXT),
        ("ノード数・係数の数・候補の数・推定法はそろえていない", base.GRAY)], size=base.SMALL - 0.3, step=3.3)


def figure1_overview(out: str) -> None:
    gap = 3.0
    width = 3 * base.PW + 2 * gap + 2
    top = OVERVIEW_H + gap
    height = top + 2 * base.PH + 2 * gap + 44 + 2
    fig, ax = base.canvas(width, height)
    overview(ax, 1, 1, 3 * base.PW + 2 * gap)
    for draw, (col, row) in zip((base.panel_a, base.panel_b, base.panel_c, base.panel_d1, base.panel_d2, base.panel_e),
                                ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))):
        draw(ax, 1 + col * (base.PW + gap), top + row * (base.PH + gap))
    base.legend_fig1(ax, 1, top + 2 * base.PH + 2 * gap, 3 * base.PW + 2 * gap)
    base.save(fig, out, "fig1_models_overview")


def main(out: str) -> int:
    os.makedirs(out)                    # 既にあれば止まる（上書きしない）
    base.setup()
    figure1_overview(out)
    print(out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python figures/v_method/make_overview_figure.py <新しい出力フォルダ>")
    sys.exit(main(sys.argv[1]))
