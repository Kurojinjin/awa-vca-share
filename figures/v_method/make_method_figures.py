"""V（電位）の記録単位 CV の方法図（図 1・図 2・図 2 補・図 3）を作る。数値結果の図ではない。

実データ・config・分割表・既存の結果は読まない。図 3 の波形は、このスクリプトの中で作る模式波形（合成例）。
根拠の対応は sources.md、図注は captions_ja.md。

使い方：
    python figures/v_method/make_method_figures.py figures/v_method/output
出力先のフォルダが既にあれば止まる（上書きしない）。再生成は新しいフォルダ名で行う。

座標：各図は mm 単位の 1 枚の座標系（x は右向き、y は下向き）に描く。
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

MM = 1 / 25.4

# ---------------------------------------------------------------- 色と線（図 1〜3 で共通の意味）
GRAY = "#7F7F7F"        # 固定の計算（学習しない）
GRAY_FILL = "#EDEDED"
ORANGE = "#D68A00"      # 学習集合だけから推定する量（係数・パラメータ・前処理量・正規化尺度）
ORANGE_FILL = "#FCEBC6"
PINK = "#C0508F"        # 内側 CV の検証で選ぶ設定 φ、内側の検証集合
PINK_FILL = "#F7E1EE"
BLUE = "#0072B2"        # 明示の電位状態 v、モデルの予測
BLUE_FILL = "#D6E9F5"
GREEN = "#009E73"       # その他の動的状態（m、r）
GREEN_FILL = "#D5F0E6"
BLACK = "#1A1A1A"       # 外側評価（評価側）
EVAL_FILL = "#BDBDBD"
TEXT = "#1A1A1A"

BODY, SMALL, TITLE = 7.0, 6.2, 8.5


def setup() -> None:
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": BODY,
        "svg.fonttype": "none",       # SVG の文字を文字として残す（編集できる）
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
    })


def canvas(width_mm: float, height_mm: float) -> tuple:
    """mm 単位の座標（y は下向き）を持つ図と軸。"""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(height_mm, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


# ---------------------------------------------------------------- 描画の部品
def box(ax, x, y, w, h, text="", edge=GRAY, face=GRAY_FILL, lw=0.8, ls="-", size=BODY, color=TEXT, hatch=None,
        weight="normal", round_=0.8, align="center"):
    """左上 (x, y)、幅 w・高さ h の角丸の箱と、その中の文字。"""
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", linewidth=lw, linestyle=ls,
                           edgecolor=edge, facecolor=face, hatch=hatch)
    ax.add_patch(patch)
    if text:
        tx = x + w / 2 if align == "center" else x + 1.2
        ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size, color=color, weight=weight, linespacing=1.25)
    return patch


def state(ax, cx, cy, r, text, kind):
    """動的状態の丸。kind = "voltage"（明示電位 v：青の二重丸）か "other"（m・r：緑）。"""
    if kind == "voltage":
        ax.add_patch(Circle((cx, cy), r, facecolor=BLUE_FILL, edgecolor=BLUE, linewidth=1.3))
        ax.add_patch(Circle((cx, cy), r - 0.7, facecolor="none", edgecolor=BLUE, linewidth=0.6))
    else:
        ax.add_patch(Circle((cx, cy), r, facecolor=GREEN_FILL, edgecolor=GREEN, linewidth=1.0))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=BODY + 1)


def arrow(ax, start, end, color=TEXT, lw=0.8, ls="-", rad=0.0, label=None, label_at=None, label_color=None, size=SMALL,
          ha="center", va="center"):
    """start → end の矢印。ls = "--" は 1 フレーム前（k−1）の値への依存。"""
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=7,
                                connectionstyle=f"arc3,rad={rad}"))
    if label:
        at = label_at or ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 - 1.5)
        ax.text(at[0], at[1], label, ha=ha, va=va, fontsize=size, color=label_color or color)


def self_loop(ax, cx, top, half=2.0, color=GRAY, label=None, side="top"):
    """自己減衰（x_{k−1}→x_k など）の破線の輪。top は箱か丸の上端（side="bottom" なら下端）の y。"""
    sign = -1 if side == "top" else 1
    start, end = (cx - half, top), (cx + half, top)
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, linestyle=(0, (2, 1.5)), shrinkA=0, shrinkB=0,
                                mutation_scale=6, connectionstyle=f"arc3,rad={1.6 * sign}"))
    if label:
        ax.text(cx + half + 1.6, top + sign * 3.4, label, ha="center", va="center", fontsize=SMALL - 0.4, color=color)


def lines(ax, x, y, rows, size=SMALL, step=3.2):
    """rows = [(文字, 色), …] を上から並べる。"""
    for i, (text, color) in enumerate(rows):
        ax.text(x, y + i * step, text, ha="left", va="top", fontsize=size, color=color)


def panel_frame(ax, x, y, w, h, label, title):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
    ax.text(x + 1.5, y + 1.5, label, ha="left", va="top", fontsize=TITLE + 1, weight="bold")
    ax.text(x + 1.5 + 3.2 * len(label) + 1.0, y + 1.8, title, ha="left", va="top", fontsize=TITLE, weight="bold")


def input_box(ax, x, cy):
    box(ax, x, cy - 4, 7, 8, r"$u_k$")


def output_box(ax, x, cy):
    box(ax, x, cy - 4, 8, 8, r"$\hat V_k$", edge=BLUE, face="white", lw=1.3)


# ================================================================ 図 1：比較モデルの概念図
PW, PH = 58.0, 66.0      # パネルの幅・高さ（mm）
CY = 31.0                 # パネルの中の流れの中心線
NOTE_Y = 48.0             # パネルの注記の開始


def panel_a(ax, x0, y0):
    panel_frame(ax, x0, y0, PW, PH, "A", "単段リザバー")
    ax.text(x0 + 2, y0 + 9, r"$\hat V_k = w^\top x_k$", fontsize=BODY, va="top")
    input_box(ax, x0 + 2, y0 + CY)
    box(ax, x0 + 14, y0 + CY - 6, 15, 12, "リザバー\n" + r"$x_k$（256）")
    self_loop(ax, x0 + 21.5, y0 + CY - 6)
    output_box(ax, x0 + 47, y0 + CY)
    arrow(ax, (x0 + 9, y0 + CY), (x0 + 14, y0 + CY), color=GRAY, label=r"$W_{in}$", label_color=GRAY)
    arrow(ax, (x0 + 29, y0 + CY), (x0 + 47, y0 + CY), color=ORANGE, lw=1.2, label=r"$w$", label_color=ORANGE)
    lines(ax, x0 + 2, y0 + NOTE_Y, [
        (r"固定：$W$、$W_{in}$（行列 seed 1 個）", GRAY),
        (r"選択 φ：$h=(\alpha,$ input_scale$)\in U$（128 点）× β（35 点）", PINK),
        (r"学習：$w$（256 係数、重み付きリッジ）", ORANGE),
        (r"明示の動的状態：$x$ のみ（$\hat V$ は代数的な読み出し）", TEXT)])


def panel_b(ax, x0, y0):
    panel_frame(ax, x0, y0, PW, PH, "B", "二段リザバー")
    ax.text(x0 + 2, y0 + 9, r"$\hat V_k = w^\top x^V_k$（前段 $x^S$ は読み出さない）", fontsize=BODY, va="top")
    ax.text(x0 + 2, y0 + 13.5, r"後段は同じフレームの $x^S_k$ を受ける", fontsize=SMALL, va="top", color=GRAY)
    input_box(ax, x0 + 2, y0 + CY)
    box(ax, x0 + 12, y0 + CY - 6, 11, 12, "前段\n" + r"$x^S_k$（128）")
    box(ax, x0 + 29, y0 + CY - 6, 11, 12, "後段\n" + r"$x^V_k$（128）")
    self_loop(ax, x0 + 17.5, y0 + CY - 6)
    self_loop(ax, x0 + 34.5, y0 + CY - 6)
    output_box(ax, x0 + 48, y0 + CY)
    arrow(ax, (x0 + 9, y0 + CY), (x0 + 12, y0 + CY), color=GRAY)
    arrow(ax, (x0 + 23, y0 + CY), (x0 + 29, y0 + CY), color=GRAY, label=r"$W^{VS}$", label_color=GRAY)
    arrow(ax, (x0 + 40, y0 + CY), (x0 + 48, y0 + CY), color=ORANGE, lw=1.2, label=r"$w$", label_color=ORANGE)
    lines(ax, x0 + 2, y0 + NOTE_Y, [
        (r"固定：$W^S$、$W^V$、$W_{in}$、$W^{VS}$（独立リーク $\alpha_S$、$\alpha_V$）", GRAY),
        (r"選択 φ：$h_B$（4 座標）$\in U_B$（128 点）× β（35 点）", PINK),
        (r"学習：$w$（128 係数、後段だけ、リッジ）", ORANGE),
        ("ノード：前段 128 ＋ 後段 128 ＝ 計 256", TEXT)])


def upstream(ax, x0, y0, x_left=11):
    """C・D1・D2 の上流（A と同じ単段リザバー）と I_k。I の文字の中心の x を返す。"""
    input_box(ax, x0 + 2, y0 + CY)
    box(ax, x0 + x_left, y0 + CY - 6, 11, 12, "リザバー\n" + r"$x_k$（256）", size=SMALL + 0.3)
    self_loop(ax, x0 + x_left + 5.5, y0 + CY - 6)
    arrow(ax, (x0 + 9, y0 + CY), (x0 + x_left, y0 + CY), color=GRAY)
    ix = x0 + x_left + 17
    arrow(ax, (x0 + x_left + 11, y0 + CY), (ix - 2.6, y0 + CY), color=ORANGE, lw=1.2, label=r"$w$", label_color=ORANGE)
    ax.text(ix, y0 + CY, r"$I_k$", ha="center", va="center", fontsize=BODY + 1)
    return ix


def panel_c(ax, x0, y0):
    panel_frame(ax, x0, y0, PW, PH, "C", "受動電位")
    ax.text(x0 + 2, y0 + 9, r"$v_k = a_v v_{k-1} + (1-a_v)\, I_k$", fontsize=BODY, va="top")
    ax.text(x0 + 2, y0 + 13.5, r"$I_k = w^\top x_k,\ \ \hat V_k = v_k$", fontsize=BODY, va="top")
    ix = upstream(ax, x0, y0)
    vx = x0 + 39
    state(ax, vx, y0 + CY, 4.2, r"$v$", "voltage")
    self_loop(ax, vx, y0 + CY - 4.2, half=2.2, color=BLUE, label=r"$a_v$")
    arrow(ax, (ix + 2.6, y0 + CY), (vx - 4.2, y0 + CY))
    output_box(ax, x0 + 48, y0 + CY)
    arrow(ax, (vx + 4.2, y0 + CY), (x0 + 48, y0 + CY), color=BLUE)
    lines(ax, x0 + 2, y0 + NOTE_Y, [
        ("固定：上流は A と同じ（256 ノード）", GRAY),
        (r"選択 φ：$h\in U$（128）× $\tau_v\in G_v$（9 点）× β（35）", PINK),
        (r"学習：$w$（256 係数、フィルタ後の $\tilde x$ へのリッジ）", ORANGE),
        (r"動的状態：$x$、$v$", TEXT)])


def d_core(ax, x0, y0, with_r: bool):
    """D1・D2 の共通部分：上流 → I → v ← m。v・m・(r) の中心を返す。"""
    ix = upstream(ax, x0, y0, x_left=10)
    vx, vy = x0 + 38, y0 + CY
    mx, my = x0 + 31, y0 + CY + 11.5
    state(ax, vx, vy, 4.0, r"$v$", "voltage")
    self_loop(ax, vx, vy - 4.0, half=2.1, color=BLUE, label=r"$a_v$")
    arrow(ax, (ix + 2.6, vy), (vx - 4.0, vy))
    state(ax, mx, my, 3.3, r"$m$", "other")
    self_loop(ax, mx - 0.0, my + 3.3, half=1.8, color=GREEN, side="bottom")
    ax.text(mx - 5.6, my + 4.6, r"$a_m$", fontsize=SMALL - 0.4, color=GREEN, ha="center")
    # v_{k−1} → m_k（破線、m∞）、m_k → v_k（実線、+g(m − m_rest)）
    arrow(ax, (vx - 3.3, vy + 2.4), (mx + 1.0, my - 3.2), ls="--", rad=0.25,
          label=r"$m_\infty(v_{k-1})$", label_at=(x0 + 26.5, y0 + CY + 5.2), size=SMALL - 0.4)
    arrow(ax, (mx + 3.2, my - 0.8), (vx - 0.6, vy + 4.0), rad=0.3)
    ax.text(mx + 10.0, my + 7.6, r"$+g(m_k-m_{\mathrm{rest}})$", fontsize=SMALL - 0.4, ha="center", va="center")
    output_box(ax, x0 + 49, y0 + CY)
    arrow(ax, (vx + 4.0, vy), (x0 + 49, vy), color=BLUE)
    if not with_r:
        return
    rx, ry = x0 + 52.5, y0 + CY + 11.5
    state(ax, rx, ry, 3.3, r"$r$", "other")
    ax.text(rx + 3.4, ry - 4.4, r"$a_r$", fontsize=SMALL - 0.4, color=GREEN, ha="center")
    self_loop(ax, rx, ry + 3.3, half=1.8, color=GREEN, side="bottom")
    arrow(ax, (vx + 3.0, vy + 2.7), (rx - 3.2, ry - 1.0), ls="--", rad=-0.15)
    arrow(ax, (rx - 1.5, ry - 3.0), (vx + 1.6, vy + 3.7), rad=0.3)
    ax.text(x0 + 45.5, y0 + CY + 9.8, r"$-g_r r_k$", fontsize=SMALL - 0.4, ha="center", va="center")


def panel_d1(ax, x0, y0):
    panel_frame(ax, x0, y0, PW, PH, "D1", "電位依存増幅")
    ax.text(x0 + 2, y0 + 8.5, r"$m_k = a_m m_{k-1} + (1-a_m)\, m_\infty(v_{k-1})$", fontsize=SMALL + 0.3, va="top")
    ax.text(x0 + 2, y0 + 12.5, r"$v_k = a_v v_{k-1} + (1-a_v)\,(I_k + g(m_k-m_{\mathrm{rest}}))$", fontsize=SMALL + 0.3, va="top")
    ax.text(x0 + 2, y0 + 16.5, r"$m_\infty(v)=\sigma((v-\theta)/s)$、$m_{\mathrm{rest}}=m_\infty(0)$、$\hat V_k = v_k$", fontsize=SMALL + 0.3, va="top")
    d_core(ax, x0, y0, with_r=False)
    lines(ax, x0 + 2, y0 + NOTE_Y + 4, [
        (r"選択 φ：$h\in U_D$（U の先頭 2 点）× β $\in B_D$（5 点）", PINK),
        (r"学習（非線形）：$w$、$\tau_v$、$\tau_m$、$s$、$m_{\mathrm{rest}}$、$\kappa$（計 261）", ORANGE),
        (r"$\theta$、$g$ は $(s, m_{\mathrm{rest}}, \kappa)$ から導く量", TEXT),
        (r"動的状態：$x$、$v$、$m$", TEXT)])


def panel_d2(ax, x0, y0):
    panel_frame(ax, x0, y0, PW, PH, "D2", "D1 ＋ 回復状態")
    ax.text(x0 + 2, y0 + 8.5, r"$m_k$ は D1 と同じ、$r_k = a_r r_{k-1} + (1-a_r)\, v_{k-1}$", fontsize=SMALL + 0.3, va="top")
    ax.text(x0 + 2, y0 + 12.5, r"$v_k = a_v v_{k-1} + (1-a_v)\,(I_k + g(m_k-m_{\mathrm{rest}}) - g_r r_k)$", fontsize=SMALL + 0.3, va="top")
    ax.text(x0 + 2, y0 + 16.5, r"$\hat V_k = v_k$", fontsize=SMALL + 0.3, va="top")
    d_core(ax, x0, y0, with_r=True)
    lines(ax, x0 + 2, y0 + NOTE_Y + 4, [
        (r"選択 φ：D1 と同じ形（$U_D$ 2 点 × β $\in B_D$ 5 点）", PINK),
        (r"学習（非線形）：D1 の 261 ＋ $g_r$、$\tau_r$（計 263）", ORANGE),
        ("上流は A と同じ（固定、256 ノード）", GRAY),
        (r"動的状態：$x$、$v$、$m$、$r$", TEXT)])


def panel_e(ax, x0, y0):
    panel_frame(ax, x0, y0, PW, PH, "E", "遅延入力（DL）")
    ax.text(x0 + 2, y0 + 9, r"$\hat V_k = \sum_{j=0}^{399} w_j\, u_{k-j}$（系列の開始より前の $u$ は 0）", fontsize=BODY, va="top")
    input_box(ax, x0 + 2, y0 + CY)
    box(ax, x0 + 13, y0 + CY - 6, 22, 12, "遅延線（固定）\n" + r"$[u_k, u_{k-1}, \ldots, u_{k-399}]$", size=SMALL)
    output_box(ax, x0 + 47, y0 + CY)
    arrow(ax, (x0 + 9, y0 + CY), (x0 + 13, y0 + CY), color=GRAY)
    arrow(ax, (x0 + 35, y0 + CY), (x0 + 47, y0 + CY), color=ORANGE, lw=1.2, label=r"$w$", label_color=ORANGE)
    lines(ax, x0 + 2, y0 + NOTE_Y, [
        ("固定：遅延の長さ L = 399（400 特徴、調整しない）", GRAY),
        ("選択 φ：β（35 点）", PINK),
        (r"学習：$w$（400 係数、リッジ）", ORANGE),
        ("動的状態：なし（上流のリザバーを使わない）", TEXT)])


def legend_fig1(ax, x0, y0, width):
    ax.add_patch(Rectangle((x0, y0), width, 44, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
    ax.text(x0 + 2, y0 + 2, "凡例と共通部分", fontsize=BODY + 0.5, weight="bold", va="top")
    y = y0 + 9
    box(ax, x0 + 3, y - 2.2, 6, 4.4)
    ax.text(x0 + 11, y, "固定の計算（学習しない）", va="center", fontsize=SMALL)
    ax.plot([x0 + 50, x0 + 57], [y, y], color=ORANGE, lw=1.4)
    ax.text(x0 + 59, y, "学習集合で推定する係数・パラメータ（橙の字・矢印）", va="center", fontsize=SMALL)
    ax.text(x0 + 124, y, "φ", va="center", fontsize=BODY, color=PINK, weight="bold")
    ax.text(x0 + 128, y, "内側 CV の検証で選ぶ設定（桃の字）", va="center", fontsize=SMALL)
    y += 7
    state(ax, x0 + 6, y, 2.6, "", "voltage")
    ax.text(x0 + 11, y, r"明示の電位状態 $v$", va="center", fontsize=SMALL)
    state(ax, x0 + 53.5, y, 2.4, "", "other")
    ax.text(x0 + 59, y, r"その他の動的状態（$m$、$r$）", va="center", fontsize=SMALL)
    ax.text(x0 + 124, y, r"$I_k$", va="center", fontsize=BODY)
    ax.text(x0 + 130, y, "枠なし：代数的な量", va="center", fontsize=SMALL)
    y += 7
    arrow(ax, (x0 + 3, y), (x0 + 9, y))
    ax.text(x0 + 11, y, r"同じフレーム $k$ の値への依存", va="center", fontsize=SMALL)
    arrow(ax, (x0 + 50, y), (x0 + 57, y), ls="--")
    ax.text(x0 + 59, y, r"1 フレーム前（k−1）の値への依存（輪は自己減衰 $a_\tau$）", va="center", fontsize=SMALL)
    box(ax, x0 + 124, y - 2.2, 5, 4.4, edge=BLUE, face="white", lw=1.2)
    ax.text(x0 + 131, y, r"電位の予測 $\hat V_k$", va="center", fontsize=SMALL)
    y += 6
    lines(ax, x0 + 3, y, [
        (r"共通：入力 $u_k = (\log_{10} c + 10)\cdot 1[200 \leq k \leq 399]$、$\Delta t$ = 0.05 s、$a_\tau = \exp(-\Delta t/\tau)$。", TEXT),
        (r"上流 $x_k = (1-\alpha)x_{k-1} + \alpha \tanh(W x_{k-1} + W_{in} u_k)$、$x_{-1}=0$（A・C・D1・D2 で共通、256 ノード、密度 0.2、$\rho_W$ = 0.9、バイアスなし）。", TEXT),
        ("ノード数・学習する係数の数・内側で選ぶ候補の数・推定法（閉じた形／非線形）はモデル間でそろえていない。同じ容量での比較ではない。", TEXT),
        ("状態は数理モデルの変数で、生物学的な実体との対応は仮定しない。モデル名は構造の呼び名で、機構の同定を意味しない。", TEXT)], size=SMALL - 0.2, step=3.6)


def figure1(out: str) -> None:
    gap = 3.0
    width = 3 * PW + 2 * gap + 2
    height = 2 * PH + 2 * gap + 44 + 2
    fig, ax = canvas(width, height)
    for draw, (col, row) in zip((panel_a, panel_b, panel_c, panel_d1, panel_d2, panel_e),
                                ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))):
        draw(ax, 1 + col * (PW + gap), 1 + row * (PH + gap))
    legend_fig1(ax, 1, 1 + 2 * PH + 2 * gap, 3 * PW + 2 * gap)
    save(fig, out, "fig1_models")


# ================================================================ 図 2：学習・モデル選択・外側評価
def split_bar(ax, x, y, w, h, parts):
    """parts = [(割合, face, edge, hatch, 文字)] を左から並べた帯。"""
    total = sum(p[0] for p in parts)
    left = x
    for frac, face, edge, hatch, label in parts:
        width = w * frac / total
        ax.add_patch(Rectangle((left, y), width, h, facecolor=face, edgecolor=edge, hatch=hatch, linewidth=0.7))
        if label:
            ax.text(left + width / 2, y + h / 2, label, ha="center", va="center", fontsize=SMALL,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85) if hatch else None)
        left += width


def figure2(out: str) -> None:
    fig, ax = canvas(182, 172)
    # ---- (a) 1 つの外側 fold
    ax.text(2, 2, "a", fontsize=TITLE + 1, weight="bold", va="top")
    ax.text(6, 2.3, "1 つの外側 fold の処理", fontsize=TITLE, weight="bold", va="top")
    x, w = 6, 116
    ax.text(x, 9.5, "全 64 ペア（pair_id 単位。1 ペア＝同じ記録の V と Ca の時系列で、同じ fold に置く）", fontsize=SMALL, va="top")
    split_bar(ax, x, 13.5, w, 5, [(8, GRAY_FILL, GRAY, None, r"$10^{-9}$：8"), (16, GRAY_FILL, GRAY, None, r"$10^{-8}$：16"),
                                    (16, GRAY_FILL, GRAY, None, r"$10^{-7}$：16"), (8, GRAY_FILL, GRAY, None, r"$10^{-6}$：8"),
                                    (16, GRAY_FILL, GRAY, None, r"$10^{-5}$：16")])
    arrow(ax, (x + 40, 19), (x + 40, 24.5))
    ax.text(x + 42, 21.7, "外側 4 分割（各ブロック 16 ペア、濃度で層化 2・4・4・2・4）", fontsize=SMALL, va="center")
    split_bar(ax, x, 25, w, 6, [(48, ORANGE_FILL, ORANGE, None, r"外側学習 $T_{out}$：48 ペア"),
                                  (16, EVAL_FILL, BLACK, "////", r"外側評価 $E$：16 ペア")])
    # 外側学習の中だけの処理（橙の枠）
    fx, fw = x - 1, 98
    ax.add_patch(FancyBboxPatch((fx, 34.5), fw, 115, boxstyle="round,pad=0,rounding_size=1.5", facecolor="none",
                                edgecolor=ORANGE, linewidth=1.1))
    ax.text(fx + 2, 36.5, r"外側学習 48 ペアの中だけで行う処理（$E$ は読まない）", fontsize=BODY, color=ORANGE, weight="bold", va="top")
    arrow(ax, (fx + 91, 31.2), (fx + 91, 49.5), color=ORANGE)
    lines(ax, fx + 2, 41.5, [
        ("固定の上流状態 x：行列 seed・h・濃度だけで決まり、学習しない（内側・外側で共通）", GRAY),
        (r"基準補正 $y' = y - \mathrm{mean}_{0..199}(y)$ は各記録の中で完結", GRAY)], size=SMALL - 0.4, step=3.6)
    ax.text(fx + 2, 50, "内側 3 分割（48 の中を濃度で層化した 16 ペアずつの 3 ブロック）", fontsize=SMALL, va="top")
    for k in range(3):
        y = 55 + k * 9
        parts = [(16, ORANGE_FILL, ORANGE, None, "") for _ in range(3)]
        parts[k] = (16, PINK_FILL, PINK, None, "")
        ax.text(fx + 2, y + 2.5, f"k={k + 1}", fontsize=SMALL, va="center")
        split_bar(ax, fx + 9, y, 30, 5, parts)
        ax.text(fx + 9 + 10 * k + 5, y + 2.5, r"$V_k$", fontsize=SMALL, ha="center", va="center", color=PINK)
        arrow(ax, (fx + 40, y + 2.5), (fx + 44, y + 2.5))
        ax.text(fx + 45, y + 0.2, r"$T_k$（32）だけで $\bar y^{T}$・$d^{T}$ を推定し、候補 φ ごとに学習", fontsize=SMALL - 0.4, va="top", color=ORANGE)
        ax.text(fx + 45, y + 3.4, r"$V_k$（16）の濃度別平均で $Q_c(V_k)$ を採点", fontsize=SMALL - 0.4, va="top", color=PINK)
    ax.text(fx + 2, 82.5, r"橙＝学習 $T_k$（32 ペア）、桃＝検証 $V_k$（16 ペア）", fontsize=SMALL - 0.4, va="top")
    cx = fx + 46
    arrow(ax, (cx, 86), (cx, 89.5))
    box(ax, fx + 3, 90, 86, 14, "", edge=PINK, face=PINK_FILL)
    ax.text(cx, 93.5, r"$J_{sel}(\varphi) = \frac{1}{3}\sum_{k=1}^{3} \frac{1}{5}\sum_{c} Q_c(V_k;\varphi)$，  $Q_c = M_c / (d_c^{T_k})^2$",
            fontsize=BODY, ha="center", va="center")
    ax.text(cx, 100, r"$\varphi^* = \arg\min J_{sel}$（同値なら β の大きい方 → 候補番号の小さい方）", fontsize=SMALL, ha="center", va="center")
    lines(ax, fx + 3, 105.3, [
        ("D1・D2 の φ は、3 fold すべてに採点できる代表解があるときだけ対象。", TEXT),
        ("対象の φ が無ければ、そのモデルは「選択失敗」（代わりの設定は使わない）。", TEXT)], size=SMALL - 0.6, step=3.0)
    arrow(ax, (cx, 112), (cx, 115.5))
    box(ax, fx + 3, 116, 86, 11, r"φ* で外側学習 48 ペア全体に再学習" + "\n" + r"$\bar y^{T}$・$d^{T}$・$w$・D のパラメータを $T_{out}$ だけで推定",
        edge=ORANGE, face=ORANGE_FILL, size=SMALL + 0.2)
    arrow(ax, (cx, 127), (cx, 130.5))
    box(ax, fx + 3, 131, 86, 15, "凍結（各ファイルの sha256 を記録）\n" + r"予測 $\hat y_c(t)$（5 濃度 × 600 フレーム）、係数、前処理量、正規化尺度 $d_c^{T}$" +
        "\n" + "凍結の後は変えない（評価を見て選び直さない）", edge=BLUE, face=BLUE_FILL, lw=1.1, size=SMALL + 0.2)
    # 外側評価（凍結の後）
    ex, ew = 104, 20
    arrow(ax, (ex + ew / 2, 31.2), (ex + ew / 2, 131))
    ax.text(ex + ew / 2 + 1.5, 80, "評価から\n選択・学習へ\n戻る経路は\n無い", fontsize=SMALL - 0.4, ha="left", va="center")
    box(ax, ex, 131, ew, 15, "凍結の後に\n" + r"$E$ を読み込み" + "\n" + r"平均 $\bar y_c^{E}$", edge=BLACK, face=EVAL_FILL, hatch="////", size=SMALL - 0.2)
    ax.texts[-1].set_bbox(dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    arrow(ax, (cx, 146), (cx + 4, 156.5), color=BLUE)
    arrow(ax, (ex + ew / 2, 146), (ex + 4, 156.5), color=BLACK)
    box(ax, fx + 30, 156.5, 90, 12, r"$J_{out} = \frac{1}{5}\sum_c M_c(E) / (d_c^{T})^2$" + "\n" + r"$d_c^{T}$ は $T_{out}$ から（$E$ から作らない）",
        edge=BLACK, face="white", lw=1.0, size=SMALL + 0.3)

    # ---- (b) 反復の範囲
    bx = 131
    ax.text(bx, 2, "b", fontsize=TITLE + 1, weight="bold", va="top")
    ax.text(bx + 4, 2.3, "反復の範囲（20 fold）", fontsize=TITLE, weight="bold", va="top")
    for f in range(4):
        ax.text(bx + 13 + f * 8.6 + 3.5, 10, f"fold {f + 1}", fontsize=SMALL - 0.8, ha="center", va="center")
    for s in range(5):
        y = 13 + s * 6.5
        ax.text(bx, y + 2, f"セット {s + 1}", fontsize=SMALL - 0.6, va="center")
        for f in range(4):
            parts = [(1, ORANGE_FILL, ORANGE, None, "") for _ in range(4)]
            parts[f] = (1, EVAL_FILL, BLACK, "////", "")
            split_bar(ax, bx + 13 + f * 8.6, y, 7, 4, parts)
    lines(ax, bx, 48, [
        ("帯 1 本＝64 ペアを 4 ブロックに", TEXT),
        ("分けたもの。斜線＝その fold の", TEXT),
        ("外側評価 16 ペア。", TEXT),
        ("セットの中で評価ブロックは重ならず、", TEXT),
        ("各ペアは評価に 1 回、同じセットの", TEXT),
        ("他の 3 fold では学習側に入る", TEXT),
        ("（設計どおり。情報の分離は fold ごと）。", TEXT),
        ("分割 seed はセット s に 2026112310 + s。", TEXT),
        ("20 fold は同じ 64 記録の再利用で、", TEXT),
        ("独立な標本ではない。", TEXT)], size=SMALL - 0.6, step=3.0)
    # ---- (c) 情報の使用範囲
    ax.text(bx, 82, "c", fontsize=TITLE + 1, weight="bold", va="top")
    ax.text(bx + 4, 82.3, "情報の使用範囲", fontsize=TITLE, weight="bold", va="top")
    rows = [("量", "内側", "外側", TEXT),
            (r"$y'$（基準補正）", "各記録", "各記録", GRAY),
            (r"$\bar y^{T}$, $d^{T}$, $A_T$", r"$T_k$（32）", r"$T_{out}$（48）", ORANGE),
            ("係数・初期解", r"$T_k$（32）", r"$T_{out}$（48）", ORANGE),
            ("φ の選択", r"$V_1$〜$V_3$", "選び直さない", PINK),
            (r"外側評価 $E$", "使わない", "凍結後に採点", BLACK)]
    for i, (q, inner, outer, color) in enumerate(rows):
        y = 90 + i * 5.2
        weight = "bold" if i == 0 else "normal"
        for dx, text in ((0, q), (21, inner), (34, outer)):
            ax.text(bx + dx, y, text, fontsize=SMALL - 0.5, va="center", color=color, weight=weight)
        if i == 0:
            ax.plot([bx, bx + 49], [y + 2.4, y + 2.4], color=GRAY, lw=0.5)
    lines(ax, bx, 123, [
        ("前処理量・正規化尺度は、その段の", TEXT),
        ("学習集合だけで推定する。", TEXT),
        ("非線形推定（D1・D2）の手順は図 2 補。", TEXT)], size=SMALL - 0.6, step=3.0)
    save(fig, out, "fig2_framework")


# ================================================================ 図 2 補：D1・D2 の非線形推定
def figure2_supplement(out: str) -> None:
    fig, ax = canvas(182, 132)
    ax.text(2, 2, "D1・D2 の 1 つの当てはめ（学習集合 T、φ = (h, β)）。T だけを使う", fontsize=TITLE, weight="bold", va="top")
    # 左：初期解と特殊解
    box(ax, 3, 10, 52, 13, r"C の初期解：$G_v$ の各 $\tau_v$ でリッジを解き" + "\n" + r"$L_T$ 最小の $\tau_v^{init}$ と $w_C$", edge=ORANGE, face=ORANGE_FILL, size=SMALL)
    arrow(ax, (29, 23), (29, 28))
    box(ax, 3, 28, 52, 22, "特殊解（最適化しない）\n" + r"D1：$S_C$（C の初期解に $\kappa=0$）" + "\n" + r"D2：$S_C$（$\kappa=0$, $g_r=0$）" + "\n" +
        r"　　$S_{D1}$（D1 の代表解に $g_r=0$）" + "\n" + "有効性の検査だけ。一次最適性は判定対象外", edge=GREEN, face="white", ls="-.", size=SMALL - 0.3)
    arrow(ax, (55, 16.5), (64, 16.5))
    # 中央：開始点と第 1 段
    box(ax, 64, 10, 56, 13, "開始点 3 つ（D1-a・b・c ／ D2-a・b・c）\nD2-a・b は D1 の代表解から（無ければ作らない）", size=SMALL - 0.2)
    arrow(ax, (92, 23), (92, 27))
    box(ax, 64, 27, 56, 10, "第 1 段：least_squares（trf）、最大 200 評価\nftol = xtol = 1e-8、gtol = 1e-6", size=SMALL - 0.2)
    arrow(ax, (92, 37), (92, 41))
    box(ax, 74, 41, 36, 7, "終点の最終検査（上から順）", edge=TEXT, face="white", size=SMALL)
    branches = [(60, "非有限値", "位置を保存して\n計算を止める\n（原因を調べる）", TEXT, "white", "-"),
                (91, "無効", "理由を記録\n（継続しない）\n" + r"$\max|v| > 10A_T$ か" + "\n基礎状態の\nスペクトル半径 ≥ 1", GRAY, GRAY_FILL, "-"),
                (122, r"有効・$q_{opt} \leq 10^{-6}$", "採用候補", ORANGE, ORANGE_FILL, "-"),
                (153, r"有効・$q_{opt} > 10^{-6}$", "1 回だけ継続\n最大 200 評価\nftol = xtol = None\n→ 同じ表で再判定\n（なお未達なら「未達」）", TEXT, "white", "--")]
    for bx, cond, result, edge, face, ls in branches:
        arrow(ax, (92, 48), (bx + 13.5, 57))
        ax.text(bx + 13.5, 59.5, cond, fontsize=SMALL - 0.2, ha="center", va="center", weight="bold")
        box(ax, bx, 62.5, 27, 20, result, edge=edge, face=face, ls=ls, size=SMALL - 0.6)
    # 代表解
    arrow(ax, (20, 50), (20, 90), color=GREEN, ls="-.")
    ax.text(21.5, 70, "有効な\n特殊解", fontsize=SMALL - 0.3, ha="left", va="center", color=GREEN)
    arrow(ax, (135.5, 82.5), (88, 90), color=ORANGE)
    arrow(ax, (166.5, 82.5), (96, 90), color=ORANGE, ls="--")
    ax.text(150, 88.3, "継続後の採用候補", fontsize=SMALL - 0.5, color=ORANGE, ha="center", va="center")
    box(ax, 12, 90, 88, 12, r"R = 採用候補 ∪ 有効な特殊解 から $L_T$ 最小を代表解とする" + "\n" + r"同値なら $S_C$ → $S_{D1}$ → 開始点の番号（検証の得点では選ばない）",
        edge=ORANGE, face=ORANGE_FILL, size=SMALL - 0.1)
    labels = [(3, 30, "最適化解", "採点できる", "-", 1.2),
              (36, 30, r"特殊解（$S_C$ か $S_{D1}$）", "採点できる", "-.", 1.2),
              (69, 36, "未達のみ", "R が空で有効・未達の点だけ\n主比較では採点不能", ":", 0.9),
              (108, 28, "無効", "有効な点が無い\n採点不能", "-", 0.6)]
    for lx, lw_, name, note, ls, lw in labels:
        box(ax, lx, 108, lw_, 12, name + "\n" + note, edge=TEXT, face="white", ls=ls, lw=lw, size=SMALL - 0.4)
    for lx, lw_, *_ in labels[:2]:
        arrow(ax, (40, 102), (lx + lw_ / 2, 108), lw=0.6)
    box(ax, 142, 92, 38, 28, "", edge=GRAY, face="white", hatch="....")
    ax.text(161, 106, "未完了\n外部の打ち切り（時間上限）で\n終わっていない系列がある\n→ 代表解を選ばない\n（推定の結果ではない）", ha="center", va="center",
            fontsize=SMALL - 0.6, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
    lines(ax, 3, 123.5, [
        (r"一次最適性の基準：$q_{opt}$ = optimality / max(1, cost) ≤ $10^{-6}$。SciPy の成功終了（status）は終了の理由として保存し、採用の条件にしない。", TEXT),
        ("特殊解の採用は、D の一次最適性の達成を意味しない。未完了（時間切れ）と、完了後の推定未達（未達のみ・無効）は分けて記録する。", TEXT)],
        size=SMALL - 0.3, step=3.6)
    save(fig, out, "fig2_supplement_nonlinear_fit")


# ================================================================ 図 3：波形から評価指標を計算する
T = np.arange(600)
W = slice(200, 600)


def response(t, amp, rise, decay, sag=0.25):
    """模式の応答の形：刺激中（200〜399）に立ち上がって少し下がり、刺激後に減衰する。"""
    out = np.zeros(len(t), dtype=float)
    on = (t >= 200) & (t <= 399)
    k = t[on] - 200
    out[on] = amp * (1 - np.exp(-k / rise)) * (1 - sag * (1 - np.exp(-k / 120)))
    end = out[399]
    after = t >= 400
    out[after] = end * np.exp(-(t[after] - 399) / decay)
    return out


def smooth_noise(rng, n, scale, width=6):
    kernel = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    kernel /= kernel.sum()
    return scale * np.convolve(rng.normal(size=n + len(kernel) - 1), kernel, mode="valid") * np.sqrt(width) * 1.5


def synthetic(rng, amp, n, noise):
    """模式の記録 (n, 600)（基準補正済み）と、その平均 (600,)。"""
    records = np.array([response(T, amp * rng.uniform(0.75, 1.25), rng.uniform(15, 35), rng.uniform(40, 80)) + smooth_noise(rng, 600, noise)
                        for _ in range(n)])
    records -= records[:, :200].mean(axis=1, keepdims=True)
    return records, records.mean(axis=0)


def synthetic_data() -> dict:
    """図 3 用の模式データ。5 つの「濃度」は名前だけで、実測の振幅・波形ではない。"""
    rng = np.random.default_rng(20261125)
    amps, counts = [0.15, 0.45, 0.8, 1.0, 1.1], [2, 4, 4, 2, 4]
    data = dict(eval_records=[], eval_mean=[], train_mean=[], prediction=[])
    for amp, n in zip(amps, counts):
        records, mean = synthetic(rng, amp, n, 0.06)
        _, train_mean = synthetic(rng, amp, 3 * n, 0.06)
        data["eval_records"].append(records)
        data["eval_mean"].append(mean)
        data["train_mean"].append(train_mean)
        data["prediction"].append(response(T, amp * 0.9, 45, 45, sag=0.15))
    train_mean = np.array(data["train_mean"])
    a = np.sqrt(np.mean(train_mean[:, W] ** 2, axis=1))
    a_floor = float(np.median(np.sqrt(np.mean(train_mean[:, :200] ** 2, axis=1))))
    d = np.maximum(a, a_floor)
    m = np.array([np.mean((p[W] - e[W]) ** 2) for p, e in zip(data["prediction"], data["eval_mean"])])
    q = m / d ** 2
    data.update(a=a, a_floor=a_floor, d=d, m=m, q=q, j_out=float(q.mean()))
    return data


def shade_windows(ax):
    ax.axvspan(0, 199.5, facecolor="#F2F2F2", edgecolor="none", zorder=0)
    ax.axvspan(199.5, 399.5, facecolor="#FFF6E0", edgecolor="none", zorder=0)
    ax.axvspan(399.5, 599, facecolor="#EEF4FA", edgecolor="none", zorder=0)


FIG3_W, FIG3_H = 180.0, 190.0


def axes_mm(fig, left, top, width, height):
    """mm 単位（上から）の位置に軸を置く。"""
    return fig.add_axes([left / FIG3_W, 1 - (top + height) / FIG3_H, width / FIG3_W, height / FIG3_H])


def figure3(out: str, data: dict) -> None:
    fig = plt.figure(figsize=(FIG3_W * MM, FIG3_H * MM))
    fig.patch.set_facecolor("white")
    ax_a = axes_mm(fig, 17, 16, 156, 46)
    ax_d = axes_mm(fig, 17, 72, 156, 17)
    ax_e = axes_mm(fig, 17, 93, 156, 22)
    ax_d.sharex(ax_a)
    ax_e.sharex(ax_a)
    c = 3                                       # 図 3A・B に描く模式の「濃度」（添字だけ）
    records, mean, pred = data["eval_records"][c], data["eval_mean"][c], data["prediction"][c]
    fig.text(0.5, 1 - 2 / FIG3_H, "模式波形（説明用の合成例であり、実験結果ではない）", ha="center", va="top", fontsize=BODY + 0.5, weight="bold")
    for ax in (ax_a, ax_d, ax_e):
        shade_windows(ax)
        ax.spines[["top", "right"]].set_visible(False)
    # ---- A
    for i, r in enumerate(records):
        ax_a.plot(T, r, color="#9E9E9E", lw=0.6, label="個々の評価記録 $y'_i(t)$" if i == 0 else None)
    ax_a.plot(T, mean, color=BLACK, lw=1.8, label=r"評価記録の平均 $\bar y_c^{E}(t)$（比較の相手）")
    ax_a.plot(T, pred, color=BLUE, lw=1.8, ls=(0, (5, 1.5)), label=r"凍結済みの予測 $\hat y_c(t)$")
    ax_a.set_ylabel("V（a.u.）", fontsize=SMALL)
    ax_a.set_yticks([0])
    top = max(records.max(), mean.max(), pred.max())
    ax_a.set_ylim(-0.25 * top, top * 1.3)
    for x0, x1, text in ((0, 199, "0〜199：主指標の評価対象外\n（各記録の基準補正と $a_{floor}$ に使う）"), (200, 399, "200〜399：刺激中"), (400, 599, "400〜599：刺激後")):
        ax_a.text((x0 + x1) / 2, top * 1.27, text, ha="center", va="top", fontsize=SMALL - 0.3)
    t0 = 225
    ax_a.annotate("", xy=(t0, pred[t0]), xytext=(t0, mean[t0]), arrowprops=dict(arrowstyle="<->", color=TEXT, lw=0.8, shrinkA=0, shrinkB=0))
    ax_a.text(t0 + 8, top * 0.12, r"$e_c(t) = \hat y_c(t) - \bar y_c^{E}(t)$" + "\n（平均波形との差）", fontsize=SMALL, va="center")
    ax_a.plot([t0, t0 + 7], [(pred[t0] + mean[t0]) / 2, top * 0.17], color=TEXT, lw=0.4)
    ax_a.legend(loc="center left", fontsize=SMALL - 0.4, frameon=True, framealpha=0.95, edgecolor="none", bbox_to_anchor=(0.0, 0.52))
    fig.text(4 / FIG3_W, 1 - 9 / FIG3_H, "A", fontsize=TITLE + 1, weight="bold", va="top")
    fig.text(10 / FIG3_W, 1 - 9.3 / FIG3_H, "評価記録と予測（1 濃度 c）。主指標は予測と濃度別平均波形の差で、個々の記録との差ではない", fontsize=BODY, va="top")
    plt.setp(ax_a.get_xticklabels(), visible=False)
    # ---- B：差と二乗誤差
    e = pred - mean
    ax_d.axhline(0, color=GRAY, lw=0.5)
    ax_d.plot(T[200:], e[200:], color=TEXT, lw=0.9, label=r"① 差 $e_c(t)$（符号あり）")
    ax_d.set_ylabel("差（a.u.）", fontsize=SMALL)
    ax_d.set_yticks([0])
    ax_d.legend(loc="lower right", fontsize=SMALL - 0.4, frameon=True, framealpha=0.95, edgecolor="none")
    plt.setp(ax_d.get_xticklabels(), visible=False)
    fig.text(4 / FIG3_W, 1 - 65 / FIG3_H, "B", fontsize=TITLE + 1, weight="bold", va="top")
    fig.text(10 / FIG3_W, 1 - 65.3 / FIG3_H, "時間方向の誤差：① 差 → ② 時刻ごとの二乗 → ③ 窓 W = {200, …, 599} で平均", fontsize=BODY, va="top")
    sq = e ** 2
    ax_e.plot(T[200:], sq[200:], color=TEXT, lw=0.9, label=r"② $e_c(t)^2 = [\hat y_c(t) - \bar y_c^{E}(t)]^2$")
    ax_e.hlines(sq[W].mean(), 200, 599, color=TEXT, lw=1.0, ls=(0, (2, 1.2)), label=r"③ $M_c = \frac{1}{|W|}\sum_{t\in W} e_c(t)^2$（|W| = 400）")
    ax_e.set_ylabel("二乗誤差\n（a.u.²）", fontsize=SMALL)
    ax_e.set_yticks([0])
    ax_e.set_ylim(0, sq.max() * 1.1)
    ax_e.set_xlim(0, 599)
    ax_e.set_xticks([0, 200, 400, 599])
    ax_e.set_xlabel("フレーム（0.05 s / フレーム）", fontsize=SMALL)
    ax_e.legend(loc="upper right", fontsize=SMALL - 0.4, frameon=True, framealpha=0.95, edgecolor="none")
    ax_e.text(100, sq.max() * 0.5, "W の外は使わない", ha="center", va="center", fontsize=SMALL - 0.3, color=GRAY)
    # ---- C：正規化と濃度平均
    ax_c = axes_mm(fig, 0, 126, FIG3_W, FIG3_H - 126)
    ax_c.set_xlim(0, FIG3_W)
    ax_c.set_ylim(FIG3_H - 126, 0)
    ax_c.axis("off")
    ax_c.text(4, 1, "C", fontsize=TITLE + 1, weight="bold", va="top")
    ax_c.text(10, 1.3, "④ 学習側の尺度で正規化 → ⑤ 5 濃度を等重みで平均（棒は模式データからの計算値で、実験の値ではない。縦軸の目盛は無し）",
              fontsize=BODY, va="top")
    names = [r"$10^{-9}$", r"$10^{-8}$", r"$10^{-7}$", r"$10^{-6}$", r"$10^{-5}$"]
    groups = [(8, "③ $M_c$", data["m"], TEXT, "white", "予測（青）と評価平均（黒）から"),
              (60, r"$(d_c^{T})^2$", data["d"] ** 2, ORANGE, ORANGE_FILL, "外側学習 48 ペアだけから"),
              (112, r"④ $Q_c = M_c / (d_c^{T})^2$", data["q"], TEXT, "white", "濃度ごとの正規化 MSE")]
    base, height = 38, 20
    for gx, title, values, edge, face, note in groups:
        ax_c.text(gx, 8.5, title, fontsize=BODY, va="top")
        ax_c.text(gx, 13, note, fontsize=SMALL - 0.4, va="top", color=edge if edge == ORANGE else TEXT)
        scaled = values / values.max() * height
        for i, (v, name) in enumerate(zip(scaled, names)):
            ax_c.add_patch(Rectangle((gx + i * 7, base - v), 5, v, facecolor=face, edgecolor=edge, linewidth=0.8))
            ax_c.text(gx + i * 7 + 2.5, base + 2.2, name, ha="center", va="center", fontsize=SMALL - 0.8)
        ax_c.plot([gx - 1, gx + 35], [base, base], color=GRAY, lw=0.5)
    ax_c.text(51, 28, "÷", fontsize=TITLE + 3, ha="center", va="center")
    ax_c.text(103, 28, "＝", fontsize=TITLE + 3, ha="center", va="center")
    arrow(ax_c, (149, 28), (157, 28))
    ax_c.text(153, 24.5, r"⑤ $\frac{1}{5}\sum_c$", fontsize=SMALL, ha="center")
    j = data["j_out"] / data["q"].max() * height
    ax_c.add_patch(Rectangle((161, base - j), 6, j, facecolor="white", edgecolor=TEXT, linewidth=1.0))
    ax_c.text(164, base + 2.2, r"$J_{out}$", ha="center", va="center", fontsize=SMALL)
    ax_c.plot([159, 169], [base, base], color=GRAY, lw=0.5)
    lines(ax_c, 8, 45, [
        (r"$d_c^{T} = \max(a_c^{T}, a_{floor}^{T})$，  $a_c^{T} = \mathrm{RMS}_{t\in W}\, \bar y_c^{T}(t)$，  "
         r"$a_{floor}^{T} = \mathrm{median}_c\, \mathrm{RMS}_{t=0..199}\, \bar y_c^{T}(t)$（RMS＝二乗平均の平方根）", TEXT),
        (r"$T$ は外側学習 48 ペア（内側の $J_{sel}$ では内側学習 $T_k$ の 32 ペア）。$\bar y_c^{T}$ は学習記録の濃度別平均。", TEXT),
        (r"$J_{out} = \frac{1}{5}\sum_c Q_c$：二乗 → 時間平均 → 正規化 → 濃度平均の順。平方根は取らない。", TEXT),
        ("色：黒＝評価側（比較の相手）、橙＝学習側（正規化尺度）、青＝モデル側（凍結済みの予測）。", TEXT)], size=SMALL - 0.3, step=4.6)
    save(fig, out, "fig3_error_metric")


def save_synthetic(out: str, data: dict) -> None:
    """図 3 の模式データを CSV に残す（実験の値ではない）。"""
    import csv
    with open(os.path.join(out, "fig3_synthetic_waveforms.csv"), "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["note: 模式データ（合成例、実験結果ではない）。図 3 A・B に描いた濃度の添字 3"])
        records = data["eval_records"][3]
        writer.writerow(["frame"] + [f"eval_record_{i}" for i in range(len(records))] + ["eval_mean", "prediction"])
        for t in T:
            writer.writerow([t] + [f"{r[t]:.6g}" for r in records] + [f"{data['eval_mean'][3][t]:.6g}", f"{data['prediction'][3][t]:.6g}"])
    with open(os.path.join(out, "fig3_synthetic_scores.csv"), "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["note: 模式データからの計算値（実験の値ではない）"])
        writer.writerow(["concentration_label", "M_c", "a_c_T", "d_c_T", "Q_c"])
        for name, m, a, d, q in zip(["1e-9", "1e-8", "1e-7", "1e-6", "1e-5"], data["m"], data["a"], data["d"], data["q"]):
            writer.writerow([name, f"{m:.6g}", f"{a:.6g}", f"{d:.6g}", f"{q:.6g}"])
        writer.writerow(["a_floor_T", f"{data['a_floor']:.6g}"])
        writer.writerow(["J_out", f"{data['j_out']:.6g}"])


# ================================================================ 保存
def save(fig, out: str, name: str) -> None:
    for ext in ("svg", "pdf"):
        path = os.path.join(out, f"{name}.{ext}")
        if os.path.exists(path):
            raise FileExistsError(path)
        fig.savefig(path, facecolor="white")
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=300, facecolor="white")
    plt.close(fig)


def main(out: str) -> int:
    os.makedirs(out)                    # 既にあれば止まる（上書きしない）
    setup()
    figure1(out)
    figure2(out)
    figure2_supplement(out)
    data = synthetic_data()
    figure3(out, data)
    save_synthetic(out, data)
    print(out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python figures/v_method/make_method_figures.py <新しい出力フォルダ>")
    sys.exit(main(sys.argv[1]))
