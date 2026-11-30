"""Ca 段階 A の Ca の段の中身（変数・更新式・係数）の図。V の方法図と同じ形式。計算なし、データは読まない。

a：V を経由する候補の 1 フレームの更新（V̂_k → J_k → C_k → y_k → F̂_k）と、各変数の意味・単位・式。
b：流入の関数 f の 4 つの形（線形・整流版・ゲートつき・exp）と、学習する係数の主の範囲、基礎状態。
c：直接 Ca の中身（x_k → z_k = K[x]_k → F̂_k = wᵀz_k）。
d：変数の表（記号・意味・形・単位・扱い）。
式の出典：awa_vca/calcium.py・linear_drive.py・exp_drive.py・direct_ca.py・direct_ca_inner.py・ca_stage_a.py・ca_prior_sensitivity.py。
使い方：python ca_stage_a_ca_internals_figure.py
"""
import os
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as vm  # noqa: E402

from awa_vca.check_folder import run_folder  # noqa: E402

W = 182.0


def title(ax, x, y, letter, text):
    ax.text(x, y, letter, fontsize=vm.TITLE + 1, weight="bold", va="top")
    ax.text(x + 4, y + 0.3, text, fontsize=vm.TITLE, weight="bold", va="top")


def node_note(ax, cx, y, rows):
    for i, (text, color) in enumerate(rows):
        ax.text(cx, y + i * 3.3, text, fontsize=vm.SMALL - 0.7, color=color, ha="center", va="top")


# ---------------------------------------------------------------- a：1 フレームの更新
def panel_a(ax, y0):
    title(ax, 2, y0, "a", "V を経由する候補：1 フレーム（Δt = 0.05 s）ごとの更新")
    cy = y0 + 20
    vm.box(ax, 3, cy - 5, 16, 10, r"$\hat V_k$", edge=vm.BLUE, face=vm.BLUE_FILL, lw=1.2, size=vm.BODY + 1)
    vm.box(ax, 27, cy - 5, 20, 10, r"$f(\hat V_k;\,\phi_f)$", edge=vm.ORANGE, face=vm.ORANGE_FILL, lw=1.1, size=vm.BODY + 0.5)
    vm.arrow(ax, (19, cy), (27, cy))
    ax.text(55, cy, r"$J_k$", ha="center", va="center", fontsize=vm.BODY + 2)
    vm.arrow(ax, (47, cy), (52.5, cy))
    cx, yx, mx = 79, 108, 128
    vm.state(ax, cx, cy, 5.2, r"$C_k$", "other")
    vm.self_loop(ax, cx, cy - 5.2, half=2.6, color=vm.GREEN, label=r"$a_C$")
    vm.arrow(ax, (57.5, cy), (cx - 5.2, cy), label=r"$\times\,\tau_C(1-a_C)$", label_at=(65.5, cy - 2.8), color=vm.TEXT)
    vm.state(ax, yx, cy, 5.2, r"$y_k$", "other")
    vm.self_loop(ax, yx, cy - 5.2, half=2.6, color=vm.GRAY, label=r"$a_K$")
    vm.arrow(ax, (cx + 5.2, cy), (yx - 5.2, cy), label=r"$\times\,(1-a_K)$", label_at=(93.5, cy - 2.8), color=vm.TEXT)
    ax.add_patch(Circle((mx, cy), 2.6, facecolor="white", edgecolor=vm.TEXT, linewidth=0.8))
    ax.text(mx, cy, "−", ha="center", va="center", fontsize=vm.BODY + 1)
    vm.arrow(ax, (yx + 5.2, cy), (mx - 2.6, cy))
    vm.arrow(ax, (mx, cy + 9), (mx, cy + 2.6), color=vm.GRAY)
    ax.text(mx, cy + 10.5, r"$y_{\mathrm{rest}}$", ha="center", va="top", fontsize=vm.SMALL, color=vm.GRAY)
    vm.box(ax, 138, cy - 5, 16, 10, r"$\hat F_k$", edge=vm.BLACK, face="white", lw=1.4, size=vm.BODY + 1)
    vm.arrow(ax, (mx + 2.6, cy), (138, cy))
    vm.box(ax, 160, cy - 5, 20, 10, "取り置いた\n" + r"$\bar y^{E}_{c,k}$ と比べる", edge=vm.BLACK, face=vm.EVAL_FILL, size=vm.SMALL - 0.4)
    vm.arrow(ax, (154, cy), (160, cy), ls="--", color=vm.GRAY)
    # 各変数の注記
    ny = cy + 7.5
    node_note(ax, 11, ny, [("入力（凍結）", vm.BLUE), ("V の予測", vm.TEXT), ("%ΔF/F0（V）", vm.GRAY)])
    node_note(ax, 37, ny, [("流入の関数", vm.ORANGE), ("時間を持たない", vm.TEXT), (r"係数 $\phi_f$ を学習", vm.ORANGE)])
    node_note(ax, 55, ny + 4, [("有効流入", vm.TEXT), ("（任意単位）", vm.GRAY)])
    node_note(ax, cx, ny + 1, [("潜在 Ca", vm.GREEN), ("蓄積・除去", vm.TEXT), (r"$\tau_C$ を学習", vm.ORANGE)])
    node_note(ax, yx, ny + 1, [("観測フィルタ後", vm.GREEN), ("GCaMP の遅れ", vm.TEXT), (r"$\tau_K$ は固定", vm.GRAY)])
    node_note(ax, mx, ny + 8.5, [("基礎状態", vm.GRAY)])
    node_note(ax, 146, ny, [("Ca の予測", vm.TEXT), ("%ΔF/F0（Ca）", vm.GRAY), ("刺激前は 0", vm.GRAY)])
    # 式
    ey = y0 + 46
    vm.lines(ax, 4, ey, [
        (r"$J_k = f(\hat V_k;\,\phi_f)$", vm.TEXT),
        (r"$C_k = a_C\,C_{k-1} + \tau_C\,(1-a_C)\,J_k$，  $a_C = \exp(-\Delta t/\tau_C)$　　（連続時間では $dC/dt = -C/\tau_C + J$ を、$J$ を 1 フレーム一定として厳密に離散化）", vm.TEXT),
        (r"$y_k = a_K\,y_{k-1} + (1-a_K)\,C_k$，  $a_K = \exp(-\Delta t/\tau_K)$　　（1 次ローパス、定常での利得 1。$dy/dt = (C - y)/\tau_K$）", vm.TEXT),
        (r"$\hat F_k = y_k - y_{\mathrm{rest}}$，  $y_{\mathrm{rest}} = C_{\mathrm{rest}} = \tau_C\, f(0;\,\phi_f)$　　（$\hat V = 0$ の定常。$C$・$y$ はこの値から始めるので、刺激前の予測は 0）", vm.TEXT)],
             size=vm.SMALL - 0.2, step=4.4)


# ---------------------------------------------------------------- b：流入の関数
def curve(ax, x, y, w, h, fn):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="#C8C8C8", linewidth=0.4))
    v = np.linspace(-2, 6, 200)
    j = fn(v)
    lo, hi = min(j.min(), 0.0), j.max()
    py = y + h - (j - lo) / (hi - lo) * h * 0.86 - 0.07 * h
    zy = y + h - (0 - lo) / (hi - lo) * h * 0.86 - 0.07 * h
    ax.plot([x, x + w], [zy, zy], color="#BBBBBB", lw=0.4)
    ax.plot([x + w / 4, x + w / 4], [y, y + h], color="#BBBBBB", lw=0.4)
    ax.plot(x + (v + 2) / 8 * w, py, color=vm.ORANGE, lw=1.2)
    ax.text(x + w, zy + 1.6, r"$\hat V$", fontsize=vm.SMALL - 1.2, ha="right", va="center", color=vm.GRAY)


def panel_b(ax, y0):
    title(ax, 2, y0, "b", "流入の関数 f の 4 つの形（違うのはここだけ）")
    specs = [
        ("線形", r"$J = a\,\hat V$", ["$a\\in[10^{-3}, 10^{3}]$"], r"$J(0) = 0$", lambda v: 0.5 * v,
         r"$\hat V<0$ で流入が負"),
        ("整流版", r"$J = a\max(\hat V, 0)$", ["$a$（線形と同じ）"], r"$J(0) = 0$", lambda v: 0.5 * np.maximum(v, 0),
         r"$\hat V<0$ は流入 0"),
        ("ゲートつき", r"$J = g\,\sigma((\hat V-\theta)/s)$", [r"$\theta\in[-2, 6]$", r"$s\in[0.05, 5]$", r"$g\in[10^{-3}, 10^{3}]$"],
         r"$J(0) = g\,\sigma(-\theta/s)$", lambda v: 1 / (1 + np.exp(-(v - 2) / 0.6)), "しきい値 θ・幅 s・上限 g"),
        ("exp", r"$J = \exp(\log A + \hat V/s)$", [r"$\log A\in[-40, \log 10^{3}]$", r"$s\in[0.05, 5]$"], r"$J(0) = A$",
         lambda v: np.exp(-3 + v / 1.2), "ゲートつきの θ ≫ V̂ の裾"),
    ]
    cw = 44
    for i, (name, eq, params, rest, fn, note) in enumerate(specs):
        x = 2 + i * (cw + 1.3)
        y = y0 + 7
        ax.add_patch(Rectangle((x, y), cw, 40, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
        ax.text(x + 1.5, y + 1.5, name, fontsize=vm.BODY, weight="bold", va="top")
        ax.text(x + 1.5, y + 6.5, eq, fontsize=vm.SMALL, va="top")
        curve(ax, x + 25, y + 1.5, 17, 10.5, fn)
        vm.lines(ax, x + 1.5, y + 14.5, [("学習：", vm.ORANGE)] + [("  " + p, vm.ORANGE) for p in params] + [(r"  $\tau_C\in[0.1, 30]$ s", vm.ORANGE)],
                 size=vm.SMALL - 0.7, step=3.2)
        ax.text(x + 1.5, y + 33, "基礎：" + rest, fontsize=vm.SMALL - 0.7, va="top", color=vm.GRAY)
        ax.text(x + 1.5, y + 36.3, note, fontsize=vm.SMALL - 0.9, va="top", color=vm.GRAY)


# ---------------------------------------------------------------- c：直接 Ca
def panel_c(ax, y0):
    title(ax, 2, y0, "c", "直接 Ca：上流の状態からの線形の読み出し（V の段を通らない）")
    cy = y0 + 16
    vm.box(ax, 3, cy - 5, 22, 10, "上流の状態\n" + r"$x_k$（P = 256）", size=vm.SMALL)
    vm.box(ax, 35, cy - 5, 26, 10, "各列に " + r"$K$" + "\n" + r"$z_k = a_K z_{k-1} + (1-a_K) x_k$", size=vm.SMALL - 0.6)
    vm.self_loop(ax, 48, cy - 5, label=r"$a_K$")
    vm.arrow(ax, (25, cy), (35, cy), color=vm.GRAY)
    vm.box(ax, 82, cy - 5, 16, 10, r"$\hat F_k$", edge=vm.BLACK, face="white", lw=1.4, size=vm.BODY + 1)
    vm.arrow(ax, (61, cy), (82, cy), color=vm.ORANGE, lw=1.3, label=r"$\hat F_k = w^\top z_k$", label_color=vm.ORANGE)
    vm.lines(ax, 104, y0 + 7, [
        (r"$z_{-1} = 0$、切片なし（$x = 0$ で予測 0）", vm.TEXT),
        (r"$w$（P 係数）：リッジ $(\Sigma_c\, n_c Z_c^\top Z_c + \beta I)\,w = \Sigma_c\, Z_c^\top s_c$", vm.ORANGE),
        (r"　$Z_c$：濃度 $c$ の $z$（0〜599）、$s_c$：学習側の Ca の和。SVD で解く", vm.ORANGE),
        (r"β：$10^{-12}$〜$10^{5}$ の 35 点から、Ca の内側 3 分割で選ぶ", vm.PINK),
        (r"$K$ は線形なので $\hat F = K[w^\top x]$ とも書ける", vm.GRAY),
        (r"$x$ は腕ごとの上流（B は後段 $x^V$ 128）。$\hat V$ は使わない", vm.GRAY)], size=vm.SMALL - 0.6, step=3.9)


# ---------------------------------------------------------------- d：変数の表
def panel_d(ax, y0):
    title(ax, 2, y0, "d", "変数の一覧（1 fold・1 濃度あたり。k = 0〜599）")
    rows = [("記号", "意味", "形", "単位", "扱い", vm.TEXT),
            (r"$\hat V_k$", "V の予測（その腕の出力。C・D1・D2 では v）", "(600,)", "%ΔF/F0（V）", "凍結（V の検証）", vm.BLUE),
            (r"$x_k$", "上流のリザバーの状態（直接 Ca の入力）", "(600, P)", "無次元", "凍結の h から再生成", vm.GRAY),
            (r"$J_k$", "有効流入", "(600,)", "任意単位", r"$f$ で決まる", vm.TEXT),
            (r"$C_k$", "潜在 Ca（蓄積・除去）", "(600,)", "任意単位", "状態（基礎から開始）", vm.GREEN),
            (r"$y_k$", "観測フィルタ K を通した Ca", "(600,)", "%ΔF/F0（Ca）", "状態（基礎から開始）", vm.GREEN),
            (r"$\hat F_k$", r"Ca の予測（$y_k - y_{\mathrm{rest}}$ または $w^\top z_k$）", "(600,)", "%ΔF/F0（Ca）", "出力", vm.TEXT),
            (r"$\phi_f$, $\tau_C$", "流入の係数と蓄積の時定数", "2〜4 個", "―", "外側学習 48 の Ca で推定", vm.ORANGE),
            (r"$\tau_K$", "観測フィルタの時定数", "1 個", "s", "固定（0.4、感度 0.2・0.8）", vm.GRAY),
            (r"$w$, β", "直接 Ca の読み出しと正則化", "P 個、1 個", "―", "w は外側学習 48、β は内側", vm.ORANGE),
            (r"$\bar y^{T}_c$, $d^{T}_c$", "学習側の濃度別平均と分母（損失に使う）", "(600,), 1 個", "%ΔF/F0（Ca）", "外側学習 48 の Ca から", vm.ORANGE)]
    xs = [4, 22, 92, 114, 140]
    y = y0 + 8
    for i, row in enumerate(rows):
        color = row[-1]
        for x, text in zip(xs, row[:-1]):
            ax.text(x, y, text, fontsize=vm.SMALL - 0.6, color=color if x == 4 or i == 0 else vm.TEXT, va="center",
                    weight="bold" if i == 0 else "normal")
        if i == 0:
            ax.plot([3, W - 3], [y + 2.2, y + 2.2], color=vm.GRAY, lw=0.5)
        y += 4.3
    ax.text(4, y + 1, "学習の損失（V を経由する候補）：" + r"$L = \frac{1}{5}\sum_c \mathrm{mean}_{k\in W}(\hat F_{c,k} - \bar y^{T}_{c,k})^2/(d^{T}_c)^2$、W = 200〜599。"
            "評価の $J_{Ca}$ は $\\bar y^{T}$ を $\\bar y^{E}$ に替えた同じ形。", fontsize=vm.SMALL - 0.6, va="top")


def figure(out: str) -> None:
    vm.setup()
    fig, ax = vm.canvas(W, 221)
    ax.text(2, 1.5, "Ca の段の中身：変数・更新式・係数（Ca 段階 A）", fontsize=vm.TITLE + 1, weight="bold", va="top")
    panel_a(ax, 9)
    panel_b(ax, 76)
    panel_c(ax, 126)
    panel_d(ax, 157)
    vm.save(fig, out, "ca_internals")


def main() -> int:
    with run_folder("ca_stage_a_ca_internals_figure", "Ca 段階 A の Ca の段の中身（変数・更新式・係数）の図（計算なし、データは読まない）") as out:
        figure(out)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# Ca の段の中身の図\n\n- 図：`ca_internals.png`（300 dpi）・`.svg`・`.pdf`。計算なし、データは読まない。\n"
                    "- b の曲線は形を示す例示の値で、当てはめた値ではない。式の出典はスクリプトの docstring。\n")
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
