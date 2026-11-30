"""Ca 段階 A の候補の構造図（V の方法図 figures/v_method/make_method_figures.py の図 1 と同じ形式）。計算なし、データは読まない。

構成：上＝概観（比べる軸と対）、中＝候補ごとのパネル（直接 Ca・線形・整流版・ゲートつき・exp・参照）、下＝凡例と共通部分。
色・箱・状態の丸・矢印の意味は V の図と同じ（部品は make_method_figures から import する。同じリポジトリの、関数の定義だけのファイル）。
式の出典：awa_vca/direct_ca.py・direct_ca_inner.py・linear_drive.py・exp_drive.py・calcium.py・ca_stage_a.py・ca_prior_sensitivity.py、
境界は configs/ca_bounds_v4/（主）、当てはめの設定は configs/ca_stage_a.json、β の格子は record_cv_data（10⁻¹²〜10⁵ の 35 点）。
J(V̂) の小さな図は、形を示すための例示の値で、当てはめた値ではない。
使い方：python ca_stage_a_model_figure.py
"""
import os
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as vm  # noqa: E402

from awa_vca.check_folder import run_folder  # noqa: E402

PW, PH, GAP = 58.0, 66.0, 3.0
CY, NOTE_Y = 33.0, 48.0
OVERVIEW_H = 60.0
LEGEND_H = 54.0
WIDTH = 3 * PW + 2 * GAP + 2
CA_EDGE = vm.BLACK


# ---------------------------------------------------------------- 部品
def frame(ax, x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
    ax.text(x + 1.5, y + 1.8, title, ha="left", va="top", fontsize=vm.TITLE, weight="bold")


def equations(ax, x, y, rows, size=vm.SMALL + 0.3, step=4.0):
    for i, text in enumerate(rows):
        ax.text(x, y + i * step, text, fontsize=size, va="top")


def ca_box(ax, x, cy, text=r"$\hat F_k$"):
    """Ca の予測（黒の太枠）。"""
    vm.box(ax, x, cy - 4, 9, 8, text, edge=CA_EDGE, face="white", lw=1.3)


def v_input(ax, x, cy):
    """凍結した V モデルの予測 V̂（青の枠、青の地）。"""
    vm.box(ax, x, cy - 4, 9, 8, r"$\hat V_k$", edge=vm.BLUE, face=vm.BLUE_FILL, lw=1.1)


def inset(ax, x, y, w, h, f, title):
    """J(V̂) の形（例示）。V̂ は −2〜6。"""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="#C8C8C8", linewidth=0.4))
    v = np.linspace(-2, 6, 200)
    j = f(v)
    lo, hi = min(j.min(), 0.0), j.max()
    px = x + (v + 2) / 8 * w
    py = y + h - (j - lo) / (hi - lo) * h * 0.9 - 0.05 * h
    zero_y = y + h - (0 - lo) / (hi - lo) * h * 0.9 - 0.05 * h
    ax.plot([x, x + w], [zero_y, zero_y], color="#BBBBBB", lw=0.4)
    ax.plot([x + w / 4, x + w / 4], [y, y + h], color="#BBBBBB", lw=0.4)
    ax.plot(px, py, color=vm.ORANGE, lw=1.1)
    ax.text(x + w / 2, y + h + 1.6, title, ha="center", va="center", fontsize=vm.SMALL - 1.0, color=vm.GRAY)


def v_chain(ax, x0, y0, params, curve):
    """V̂ → J → C → y → F̂（V を経由する 4 候補で共通）。params：J の矢印に付ける学習する係数。"""
    cy = y0 + CY
    v_input(ax, x0 + 2, cy)
    jx = x0 + 19.5
    vm.arrow(ax, (x0 + 11, cy), (jx - 2.6, cy), color=vm.ORANGE, lw=1.2, label=params, label_color=vm.ORANGE)
    ax.text(jx, cy, r"$J_k$", ha="center", va="center", fontsize=vm.BODY + 1)
    cx, yx = x0 + 29, x0 + 39.5
    vm.state(ax, cx, cy, 3.6, r"$C$", "other")
    vm.self_loop(ax, cx, cy - 3.6, half=2.0, color=vm.GREEN, label=r"$a_C$")
    vm.arrow(ax, (jx + 2.6, cy), (cx - 3.6, cy))
    vm.state(ax, yx, cy, 3.6, r"$y$", "other")
    vm.self_loop(ax, yx, cy - 3.6, half=2.0, color=vm.GRAY, label=r"$a_K$")
    vm.arrow(ax, (cx + 3.6, cy), (yx - 3.6, cy))
    ca_box(ax, x0 + 47.5, cy)
    vm.arrow(ax, (yx + 3.6, cy), (x0 + 47.5, cy))
    ax.text(x0 + 52, cy + 6.2, r"$-y_{\mathrm{rest}}$", ha="center", va="center", fontsize=vm.SMALL - 0.6, color=vm.GRAY)
    inset(ax, x0 + 13, cy + 5.5, 13, 7, curve, r"$J(\hat V)$ の形（例示）")


def accumulation_rows(first):
    return [first,
            r"$C_k = a_C C_{k-1} + \tau_C (1-a_C)\, J_k$",
            r"$y_k = a_K y_{k-1} + (1-a_K)\, C_k$，$\hat F_k = y_k - y_{\mathrm{rest}}$"]


# ---------------------------------------------------------------- 概観
def overview(ax, x0, y0):
    frame(ax, x0, y0, WIDTH - 2, OVERVIEW_H, "概観　Ca の候補（$\\hat V$ を通るか、流入の形）と、比べる対")
    ax.text(x0 + 3, y0 + 16, "V の段を\n通らない", fontsize=vm.SMALL, va="center", linespacing=1.3)
    ax.text(x0 + 3, y0 + 37, r"$\hat V$ を通る" + "\n（V → Ca）", fontsize=vm.SMALL, va="center", linespacing=1.3)
    boxes = dict(direct=(x0 + 22, y0 + 10, "直接 Ca", r"$\hat F = K[x]\,w$（上流の状態から）"),
                 linear=(x0 + 22, y0 + 31, "線形", r"$J = a\hat V$"),
                 relu=(x0 + 64, y0 + 31, "整流版", r"$J = a\max(\hat V, 0)$"),
                 gated=(x0 + 106, y0 + 31, "ゲートつき", r"$J = g\,\sigma((\hat V-\theta)/s)$"),
                 exp=(x0 + 148, y0 + 31, "exp", r"$J = \exp(\log A + \hat V/s)$"))
    for name, (x, y, title, eq) in boxes.items():
        face = vm.GRAY_FILL if name == "direct" else vm.BLUE_FILL
        edge = vm.GRAY if name == "direct" else vm.BLUE
        vm.box(ax, x, y, 30, 11, "", edge=edge, face=face, lw=1.0)
        ax.text(x + 2, y + 5.5, title, fontsize=vm.BODY + 0.5, weight="bold", va="center")
        ax.text(x + 29, y + 8.6, eq, fontsize=vm.SMALL - 0.4, va="center", ha="right")
    vm.arrow(ax, (x0 + 52, y0 + 36.5), (x0 + 64, y0 + 36.5), label="+整流", label_at=(x0 + 58, y0 + 34))
    vm.arrow(ax, (x0 + 94, y0 + 36.5), (x0 + 106, y0 + 36.5), label="+飽和", label_at=(x0 + 100, y0 + 34))
    vm.arrow(ax, (x0 + 136, y0 + 36.5), (x0 + 148, y0 + 36.5), label="裾の近似", label_at=(x0 + 142, y0 + 34))
    ax.text(x0 + 100, y0 + 30.5 - 2.5, "", fontsize=vm.SMALL)
    # 分類する対：直接 − ゲートつき
    ax.annotate("", xy=(x0 + 121, y0 + 31), xytext=(x0 + 52, y0 + 15.5),
                arrowprops=dict(arrowstyle="<|-|>", color=vm.TEXT, lw=1.4, mutation_scale=8, connectionstyle="arc3,rad=-0.12"))
    ax.text(x0 + 96, y0 + 14.5, "直接 − ゲートつき：分類する唯一の対（腕 A、主の行）", fontsize=vm.SMALL, weight="bold", va="center")
    ax.text(x0 + 22, y0 + 45, "共通の後段：流入 $J$ → 蓄積・除去 $C$（$\\tau_C$）→ 観測フィルタ $K$（$\\tau_K$）→ $\\hat F$。$\\hat V$ を通る 4 候補は、流入の形だけが違う。",
            fontsize=vm.SMALL - 0.2, va="top")
    vm.lines(ax, x0 + 22, y0 + 49, [
        ("他の対（直接−線形・線形−ゲートつき・exp・整流版を含む対）は、検出力が足りず ΔJ の数値だけ。参照（予測 0・学習平均）は変換ではない。", vm.GRAY),
        ("$\\hat V$ の入力（腕）：A（主）、B・C・D1・D2（感度）、観測 V・摂動（診断）。行：主（τ_K 0.4 s）、τ_K 0.2・0.8 s、広げた境界、係数の固定（感度）。", vm.GRAY)],
             size=vm.SMALL - 0.4, step=3.3)


# ---------------------------------------------------------------- パネル
def panel_direct(ax, x0, y0):
    frame(ax, x0, y0, PW, PH, "直接 Ca（V の段なし）")
    equations(ax, x0 + 2, y0 + 8.5, [r"$z_k = K[x]_k$（$x$ の各列に $K$、初期状態 0）",
                                      r"$\hat F_k = w^\top z_k = K[w^\top x]_k$（切片なし）"])
    cy = y0 + CY
    vm.input_box(ax, x0 + 2, cy)
    vm.box(ax, x0 + 12, cy - 6, 12, 12, "リザバー\n" + r"$x_k$（256）", size=vm.SMALL + 0.3)
    vm.self_loop(ax, x0 + 18, cy - 6)
    vm.arrow(ax, (x0 + 9, cy), (x0 + 12, cy), color=vm.GRAY)
    vm.box(ax, x0 + 28, cy - 6, 11, 12, r"$K$（各列）" + "\n" + r"$z_k$", size=vm.SMALL + 0.3)
    vm.self_loop(ax, x0 + 33.5, cy - 6, label=r"$a_K$")
    vm.arrow(ax, (x0 + 24, cy), (x0 + 28, cy), color=vm.GRAY)
    ca_box(ax, x0 + 47.5, cy)
    vm.arrow(ax, (x0 + 39, cy), (x0 + 47.5, cy), color=vm.ORANGE, lw=1.2, label=r"$w$", label_color=vm.ORANGE)
    vm.lines(ax, x0 + 2, y0 + NOTE_Y, [
        (r"固定：上流 $x$（腕の凍結した上流の点 $h$）、$K$（$\tau_K$）", vm.GRAY),
        (r"選択 φ：β（35 点、$10^{-12}$〜$10^{5}$）を内側 3 分割で", vm.PINK),
        (r"学習：$w$（腕 A は 256 係数、リッジ、SVD）", vm.ORANGE),
        (r"動的状態：$x$、$K$ の状態。$\hat V$ は使わない", vm.TEXT)])


def panel_linear(ax, x0, y0):
    frame(ax, x0, y0, PW, PH, "線形")
    equations(ax, x0 + 2, y0 + 8.5, accumulation_rows(r"$J_k = a\,\hat V_k$（$\hat V<0$ では流入が負）"))
    v_chain(ax, x0, y0, r"$a$", lambda v: 0.5 * v)
    vm.lines(ax, x0 + 2, y0 + NOTE_Y + 1.5, [
        (r"固定：$\hat V$（凍結）、$\tau_K$（行ごと）", vm.GRAY),
        ("選択 φ：なし", vm.PINK),
        ("学習（非線形、計 2）：", vm.ORANGE),
        (r"　$a\in[10^{-3}, 10^{3}]$、$\tau_C\in[0.1, 30]$ s", vm.ORANGE),
        (r"動的状態：$C$、$y$（基礎状態 0）", vm.TEXT)])


def panel_relu(ax, x0, y0):
    frame(ax, x0, y0, PW, PH, "整流版（linear_relu）")
    equations(ax, x0 + 2, y0 + 8.5, accumulation_rows(r"$J_k = a\,\max(\hat V_k, 0)$"))
    v_chain(ax, x0, y0, r"$a$", lambda v: 0.5 * np.maximum(v, 0))
    vm.lines(ax, x0 + 2, y0 + NOTE_Y + 1.5, [
        (r"固定：$\hat V$（凍結）、$\tau_K$（行ごと）", vm.GRAY),
        ("選択 φ：なし", vm.PINK),
        ("学習（非線形、計 2）：", vm.ORANGE),
        (r"　$a$、$\tau_C$（線形と同じ境界）", vm.ORANGE),
        (r"動的状態：$C$、$y$（基礎状態 0）", vm.TEXT)])


def panel_gated(ax, x0, y0):
    frame(ax, x0, y0, PW, PH, "ゲートつき")
    equations(ax, x0 + 2, y0 + 8.5, accumulation_rows(r"$J_k = g\,\sigma((\hat V_k-\theta)/s)$"))
    v_chain(ax, x0, y0, r"$\theta, s, g$", lambda v: 1 / (1 + np.exp(-(v - 2) / 0.6)))
    vm.lines(ax, x0 + 2, y0 + NOTE_Y + 1.5, [
        (r"固定：$\hat V$（凍結）、$\tau_K$（行ごと）", vm.GRAY),
        ("選択 φ：なし", vm.PINK),
        (r"学習（非線形、計 4）：$\theta\in[-2, 6]$、$s\in[0.05, 5]$、", vm.ORANGE),
        (r"　$g\in[10^{-3}, 10^{3}]$、$\tau_C\in[0.1, 30]$ s", vm.ORANGE),
        (r"動的状態：$C$、$y$（基礎状態 $\tau_C\, g\,\sigma(-\theta/s)$）", vm.TEXT)])


def panel_exp(ax, x0, y0):
    frame(ax, x0, y0, PW, PH, "exp")
    equations(ax, x0 + 2, y0 + 8.5, accumulation_rows(r"$J_k = \exp(\log A + \hat V_k/s)$（$\theta \gg \hat V$ の裾）"))
    v_chain(ax, x0, y0, r"$\log A, s$", lambda v: np.exp(-3 + v / 1.2))
    vm.lines(ax, x0 + 2, y0 + NOTE_Y + 1.5, [
        (r"固定：$\hat V$（凍結）、$\tau_K$（行ごと）", vm.GRAY),
        ("選択 φ：なし", vm.PINK),
        (r"学習（非線形、計 3）：$\log A\in[-40, \log 10^{3}]$、", vm.ORANGE),
        (r"　$s\in[0.05, 5]$、$\tau_C\in[0.1, 30]$ s", vm.ORANGE),
        (r"動的状態：$C$、$y$（基礎状態 $\tau_C A$）", vm.TEXT)])


def panel_reference(ax, x0, y0):
    frame(ax, x0, y0, PW, PH, "参照（変換ではない）")
    equations(ax, x0 + 2, y0 + 8.5, [r"学習平均：$\hat F_{c,k} = \bar y^{T}_{c,k}$（濃度 $c$ ごと）", r"予測 0：$\hat F_{c,k} = 0$"])
    cy1, cy2 = y0 + CY - 6, y0 + CY + 7
    vm.box(ax, x0 + 2, cy1 - 4, 20, 8, "外側学習 48 の Ca", size=vm.SMALL)
    vm.arrow(ax, (x0 + 22, cy1), (x0 + 47.5, cy1), color=vm.ORANGE, lw=1.2, label=r"濃度別平均 $\bar y^{T}_c$", label_color=vm.ORANGE)
    ca_box(ax, x0 + 47.5, cy1)
    vm.box(ax, x0 + 2, cy2 - 4, 20, 8, "0（定数）", size=vm.SMALL)
    vm.arrow(ax, (x0 + 22, cy2), (x0 + 47.5, cy2), color=vm.GRAY)
    ca_box(ax, x0 + 47.5, cy2)
    vm.lines(ax, x0 + 2, y0 + NOTE_Y + 1.5, [
        ("固定：予測 0", vm.GRAY),
        ("選択 φ：なし", vm.PINK),
        (r"学習：$\bar y^{T}_c$（外側学習 48 の濃度別平均）", vm.ORANGE),
        (r"$\hat V$・$x$ を使わない。候補の誤差の水準の基準", vm.TEXT)])


# ---------------------------------------------------------------- 凡例と共通部分
def legend(ax, x0, y0, width):
    ax.add_patch(Rectangle((x0, y0), width, LEGEND_H, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
    ax.text(x0 + 2, y0 + 2, "凡例と共通部分", fontsize=vm.BODY + 0.5, weight="bold", va="top")
    y = y0 + 9
    vm.box(ax, x0 + 3, y - 2.2, 6, 4.4)
    ax.text(x0 + 11, y, "固定の計算（学習しない）", va="center", fontsize=vm.SMALL)
    ax.plot([x0 + 50, x0 + 57], [y, y], color=vm.ORANGE, lw=1.4)
    ax.text(x0 + 59, y, "外側学習で推定する係数・パラメータ（橙の字・矢印）", va="center", fontsize=vm.SMALL)
    ax.text(x0 + 124, y, "φ", va="center", fontsize=vm.BODY, color=vm.PINK, weight="bold")
    ax.text(x0 + 128, y, "内側 CV の検証で選ぶ設定（桃の字）", va="center", fontsize=vm.SMALL)
    y += 7
    vm.box(ax, x0 + 3, y - 2.2, 6, 4.4, edge=vm.BLUE, face=vm.BLUE_FILL, lw=1.1)
    ax.text(x0 + 11, y, r"凍結した V モデルの予測 $\hat V_k$（Ca では学び直さない）", va="center", fontsize=vm.SMALL)
    vm.state(ax, x0 + 92.5, y, 2.4, "", "other")
    ax.text(x0 + 97, y, r"動的状態（$C$、$y$）", va="center", fontsize=vm.SMALL)
    ax.text(x0 + 124, y, r"$J_k$", va="center", fontsize=vm.BODY)
    ax.text(x0 + 130, y, "枠なし：代数的な量", va="center", fontsize=vm.SMALL)
    y += 7
    vm.arrow(ax, (x0 + 3, y), (x0 + 9, y))
    ax.text(x0 + 11, y, r"同じフレーム $k$ の値への依存", va="center", fontsize=vm.SMALL)
    vm.self_loop(ax, x0 + 53.5, y + 1.5, half=1.8, color=vm.GRAY)
    ax.text(x0 + 59, y, r"輪：1 フレーム前の自分への依存（自己減衰 $a_\tau$）", va="center", fontsize=vm.SMALL)
    vm.box(ax, x0 + 124, y - 2.2, 5, 4.4, edge=CA_EDGE, face="white", lw=1.2)
    ax.text(x0 + 131, y, r"Ca の予測 $\hat F_k$", va="center", fontsize=vm.SMALL)
    y += 6
    vm.lines(ax, x0 + 3, y, [
        (r"共通：$\Delta t$ = 0.05 s、$a_\tau = \exp(-\Delta t/\tau)$。観測フィルタ $K$ は 1 次のローパス（DC 利得 1）で、$\tau_K$ は行ごとに固定（主 0.4 s、感度 0.2・0.8 s。0.4 s は pilot 用の近似で出典未確認）。", vm.TEXT),
        (r"学習の損失（線形・整流版・ゲートつき・exp）：$L = \frac{1}{5}\sum_c \mathrm{mean}_{k\in W}(\hat F_{c,k} - \bar y^{T}_{c,k})^2 / (d^{T}_c)^2$、$W$ = フレーム 200〜599。$\bar y^{T}$・$d^{T}$ は外側学習 48 から。評価の $J_{Ca}$ も同じ形。", vm.TEXT),
        ("非線形の当てはめ：Sobol 16 開始点、trf（max_nfev 800、継続 1 回）、主の境界。基礎状態（$\\hat V$ = 0 の定常）から始め、その値を引く。直接 Ca は切片なしで、刺激前の予測は 0。", vm.TEXT),
        (r"直接 Ca の上流 $x$ は各腕の凍結した上流の状態（C は C 自身の $x$）。$\hat V$ を通る候補の入力は、腕ごとの凍結 $\hat V$（観測 V・摂動の腕では、その V）。", vm.TEXT),
        ("係数の数・推定法（閉じた形／非線形）・内側で選ぶ設定は候補の間でそろえていない。同じ容量での比較ではない。", vm.TEXT),
        (r"$C$・$J$ は校正していない潜在量（任意単位）。状態は数理モデルの変数で、生物学的な実体との対応は仮定しない。候補の名前は構造の呼び名で、機構の同定を意味しない。", vm.TEXT)],
             size=vm.SMALL - 0.4, step=3.5)


def figure(out: str) -> None:
    vm.setup()
    height = OVERVIEW_H + 2 * PH + 3 * GAP + LEGEND_H + 3
    fig, ax = vm.canvas(WIDTH, height)
    overview(ax, 1, 1)
    top = 1 + OVERVIEW_H + GAP
    panels = (panel_direct, panel_linear, panel_relu, panel_gated, panel_exp, panel_reference)
    for draw, (col, row) in zip(panels, ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))):
        draw(ax, 1 + col * (PW + GAP), top + row * (PH + GAP))
    legend(ax, 1, top + 2 * (PH + GAP), WIDTH - 2)
    vm.save(fig, out, "ca_candidates")


def main() -> int:
    with run_folder("ca_stage_a_model_figure", "段階 A の Ca の候補の構造図（V の方法図と同じ形式、日本語。計算なし、データは読まない）") as out:
        figure(out)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# 段階 A の Ca の候補の構造図\n\n"
                    "- 図：`ca_candidates.png`（300 dpi）・`.svg`・`.pdf`。形式は `figures/v_method/make_method_figures.py` の図 1 と同じ。\n"
                    "- 計算なし、データは読まない。J(V̂) の小さな図は形を示すための例示の値で、当てはめた値ではない。\n"
                    "- 式・境界・設定の出典はスクリプトの先頭の docstring。\n")
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
