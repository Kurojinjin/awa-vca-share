"""結合モデル（spec A.3）の構成図（修論用、2026-12-03、利用者の依頼）。

数値の計算はしない。図だけを PDF・SVG・PNG で書き出す。
- リザバーの中のノードと結合は、実際の行列 W（single_reservoir.make_matrices、seed 20261211、N = 128、density 0.2、spectral_radius 0.9）の
  先頭 SHOWN 個のノードの間の非零の結合だけを描く（128 ノードの一部。概念を示すためのもの）。
- ゲートの差し込み図は、実装の m_∞(v) = σ((v − θ)/s)、θ = s ln((1 − m_rest)/m_rest) を例の値で描く（当てはめた値ではない）。
- ブレーキの差し込み図は h(z) = 1/(1 + c_zm max(z, 0)) を例の値で描く。
使い方：python model_architecture_figure.py
"""
import os

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

from awa_vca import single_reservoir
from awa_vca.check_folder import run_folder
from awa_vca.plot import _pyplot

SEED, N, DENSITY, RADIUS, INPUT_SCALE = 20261211, 128, 0.2, 0.9, 0.1
SHOWN = 14
EXAMPLE = dict(m_rest=0.05, s=0.5, c_zm=3.0)        # 差し込み図の例の値（当てはめた値ではない）

COLOR = dict(up="#6a3d9a", v="#c0392b", gate="#d35400", ca="#1e8449", brake="#2471a3", fixed="0.45")


def arrow(ax, start, end, color, style="-", rad=0.0, width=1.6, head="-|>", z=2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=head, mutation_scale=14, color=color, lw=width, linestyle=style,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def box(ax, x, y, w, h, color, title, sub=None, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", ec=color, fc=fill, lw=2, zorder=3))
    ax.text(x + w / 2, y + h / 2 + (0.9 if sub else 0), title, ha="center", va="center", fontsize=11, weight="bold", color="0.1", zorder=4)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.3, sub, ha="center", va="center", fontsize=9, color="0.3", zorder=4)


def node(ax, center, radius, color, title, sub):
    ax.add_patch(Circle(center, radius, ec=color, fc="white", lw=2.4, zorder=3))
    ax.text(center[0], center[1] + 0.9, title, ha="center", va="center", fontsize=11, weight="bold", zorder=4)
    ax.text(center[0], center[1] - 1.3, sub, ha="center", va="center", fontsize=9, color="0.3", zorder=4)


def reservoir(ax, center, radius):
    """実際の W の先頭 SHOWN ノードの間の結合を、円の中のグラフとして描く。"""
    w = single_reservoir.make_matrices(SEED, N, DENSITY, RADIUS, INPUT_SCALE)["W"][:SHOWN, :SHOWN]
    angle = np.linspace(0, 2 * np.pi, SHOWN, endpoint=False) + 0.2
    rng = np.random.default_rng(0)                    # ノードの置き場所の揺らぎだけに使う
    r = radius * (0.45 + 0.35 * rng.random(SHOWN))
    xy = np.c_[center[0] + r * np.cos(angle), center[1] + r * np.sin(angle)]
    ax.add_patch(Circle(center, radius, ec=COLOR["up"], fc="#f4effa", lw=2.4, zorder=1))
    for i, j in zip(*np.nonzero(w)):
        if i != j:
            ax.plot(*xy[[j, i]].T, color=COLOR["up"], alpha=0.25 + 0.5 * abs(w[i, j]) / np.abs(w).max(), lw=0.8, zorder=2)
    for p in xy:
        ax.add_patch(Circle(p, 0.55, ec=COLOR["up"], fc="white", lw=1.2, zorder=3))
    return xy


def gate_inset(fig, ax, rect):
    """m_∞(v) = σ((v − θ)/s) と m_rest・θ。"""
    m_rest, s = EXAMPLE["m_rest"], EXAMPLE["s"]
    theta = s * np.log((1 - m_rest) / m_rest)
    inset = ax.inset_axes(rect, transform=ax.transData)
    v = np.linspace(-1.0, 4.0, 200)
    inset.plot(v, 1 / (1 + np.exp(-(v - theta) / s)), color=COLOR["gate"], lw=1.8)
    inset.axvline(0, color="0.6", lw=0.6)
    inset.axhline(m_rest, color="0.6", lw=0.6, ls=":")
    inset.plot([theta], [0.5], "o", color=COLOR["gate"], ms=3)
    inset.text(theta + 0.15, 0.42, "θ", fontsize=8)
    inset.text(2.6, m_rest + 0.05, "$m_{rest}$", fontsize=8)
    inset.set_xticks([0]), inset.set_yticks([0, 1])
    inset.set_xlabel("$v$", fontsize=8, labelpad=0), inset.set_ylabel("$m_\\infty$", fontsize=8, labelpad=0)
    inset.tick_params(labelsize=7, length=2)
    inset.set_facecolor("none")


def brake_inset(ax, rect):
    """h(z) = 1/(1 + c_zm max(z, 0))。"""
    inset = ax.inset_axes(rect, transform=ax.transData)
    z = np.linspace(-0.5, 2.0, 200)
    inset.plot(z, 1 / (1 + EXAMPLE["c_zm"] * np.maximum(z, 0)), color=COLOR["brake"], lw=1.8)
    inset.axvline(0, color="0.6", lw=0.6)
    inset.set_xticks([0]), inset.set_yticks([0, 1]), inset.set_ylim(0, 1.1)
    inset.set_xlabel("$z$", fontsize=8, labelpad=0), inset.set_ylabel("$h$", fontsize=8, labelpad=0)
    inset.tick_params(labelsize=7, length=2)
    inset.set_facecolor("white")


def path_arrow(ax, points, color, style="-", head="-|>", width=1.8):
    """折れ線 points [(x, y), ...] の最後の区間だけに矢じりをつける。"""
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=width, ls=style, zorder=2, solid_capstyle="round")
    arrow(ax, points[-2], points[-1], color, style=style, head=head, width=width)


def draw(path_stem: str) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(15, 8.8))
    ax.set_xlim(0, 110), ax.set_ylim(-5, 62), ax.set_aspect("equal"), ax.axis("off")

    # 上流（固定。w だけ学習）
    box(ax, 1, 21, 9, 7, COLOR["fixed"], "匂いの刺激", "$u_k$")
    res_c, res_r = (21, 24.5), 7.5
    reservoir(ax, res_c, res_r)
    ax.text(res_c[0], res_c[1] + res_r + 1.6, "リザバー $\\mathbf{x}_k$（$N$ = 128、固定）", ha="center", fontsize=11, weight="bold")
    ax.text(res_c[0], res_c[1] - res_r - 2.2, "$\\mathbf{x}_k=(1-\\alpha)\\mathbf{x}_{k-1}+\\alpha\\tanh(W\\mathbf{x}_{k-1}+\\mathbf{w}_{in}u_k)$",
            ha="center", fontsize=8.5)
    arrow(ax, (10.4, 24.5), (res_c[0] - res_r, 24.5), COLOR["fixed"])
    ax.add_patch(Polygon([[29.3, 30], [33.5, 27], [33.5, 22], [29.3, 19]], closed=True, ec=COLOR["up"], fc="#f4effa", lw=1.6, zorder=2))
    ax.text(31.4, 25.6, "$P_r$", ha="center", va="center", fontsize=10)
    ax.text(31.4, 23.2, "射影", ha="center", va="center", fontsize=8, color="0.3")
    for i, y in enumerate([28.0, 24.5, 21.0]):
        ax.add_patch(Circle((37.5, y), 1.2, ec=COLOR["up"], fc="white", lw=1.6, zorder=3))
        ax.text(37.5, y, f"$\\xi_{i + 1}$", ha="center", va="center", fontsize=9, zorder=4)
    ax.text(37.5, 33.2, "主成分 $\\xi_k$", ha="center", fontsize=10, weight="bold")
    ax.text(37.5, 30.6, "$r$ 本、RMS で正規化", ha="center", fontsize=8, color="0.3")

    # 膜電位と観測
    v_c = (52, 14)
    node(ax, v_c, 4.6, COLOR["v"], "膜電位", "$v_k$（$\\tau_v$）")
    for y in [28.0, 24.5, 21.0]:
        arrow(ax, (38.8, y), (v_c[0] - 3.6, v_c[1] + 2.8), COLOR["up"], width=1.0)
    ax.text(39.0, 11.0, "① 押し上げ\n$I_k=\\mathbf{w}^\\top\\xi_k$（$\\mathbf{w}$ を学習）", fontsize=9.5, color=COLOR["up"], ha="center", linespacing=1.3)
    arrow(ax, (v_c[0], v_c[1] - 4.6), (v_c[0], 3.0), COLOR["v"])
    box(ax, 46.5, -3.6, 11, 6.2, COLOR["v"], "観測 膜電位", "$\\hat V_k=v_k$")

    # ゲート
    gx, gy, gw, gh = 44, 32, 17, 16
    ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.3,rounding_size=1", ec=COLOR["gate"], fc="#fdf2e9", lw=2.4, zorder=1))
    ax.text(gx, gy + gh + 1.3, "② ゲート $m_k$（$\\tau_m$）", ha="left", fontsize=11, weight="bold")
    ax.text(gx + gw / 2, gy + gh - 1.6, "$m_\\infty=\\sigma((v_{k-1}-\\theta)/s)\\cdot h(z_{k-1})$", ha="center", fontsize=8.5)
    gate_inset(fig, ax, [gx + 2.8, gy + 2.2, gw - 4.4, gh - 5.6])
    arrow(ax, (v_c[0], v_c[1] + 4.6), (v_c[0], gy - 0.4), COLOR["v"])
    ax.text(v_c[0] + 0.8, 25.0, "$v_{k-1}$", fontsize=10, ha="left", color=COLOR["v"])

    # 流入（掛け算）
    q_c = (72, 40)
    ax.add_patch(Circle(q_c, 3.4, ec=COLOR["gate"], fc="white", lw=2.4, zorder=3))
    ax.text(q_c[0], q_c[1] + 0.6, "×", ha="center", va="center", fontsize=18, color=COLOR["gate"], zorder=4)
    ax.text(q_c[0], q_c[1] - 1.8, "$q_k$", ha="center", va="center", fontsize=9, zorder=4)
    ax.text(q_c[0], q_c[1] + 4.4, "Ca 流入", ha="center", fontsize=11, weight="bold")
    ax.text(q_c[0], q_c[1] + 7.4, "$q_k=(E-v_{k-1})(m_k-m_{rest})$", ha="center", fontsize=9)
    arrow(ax, (gx + gw + 0.3, q_c[1]), (q_c[0] - 3.4, q_c[1]), COLOR["gate"])
    ax.text(64.8, q_c[1] + 0.9, "$m_k-m_{rest}$", fontsize=9, color=COLOR["gate"], ha="center")
    arrow(ax, (v_c[0] + 3.3, v_c[1] + 3.2), (q_c[0] - 2.3, q_c[1] - 2.5), "0.35", width=1.2)
    ax.text(59.2, 22.5, "駆動力 $E-v_{k-1}$", fontsize=9, color="0.3", rotation=52)

    # 正の帰還（③）
    arrow(ax, (q_c[0] + 1.2, q_c[1] - 7.2), (v_c[0] + 4.6, v_c[1] + 0.3), COLOR["v"], rad=-0.3, width=2.2)
    ax.text(75.5, 15.0, "③ 膜電位を押し上げる：$+k_q\\,q_k$", fontsize=10, color=COLOR["v"], weight="bold", ha="center")

    # 溜まった Ca と観測
    z_c = (88, 40)
    node(ax, z_c, 4.6, COLOR["ca"], "溜まった Ca", "$z_k$（$\\tau_z$）")
    arrow(ax, (q_c[0] + 3.4, q_c[1]), (z_c[0] - 4.6, z_c[1]), COLOR["ca"], width=2.6)
    ax.text(79.6, q_c[1] + 0.9, "溜まる", fontsize=9, color=COLOR["ca"], ha="center")
    box(ax, 96.5, 36.5, 12, 7, COLOR["ca"], "指示薬 $K$", "$\\tilde z_k$、$\\tau_K$ = 0.4 s（固定）")
    arrow(ax, (z_c[0] + 4.6, z_c[1]), (96.2, z_c[1]), COLOR["ca"])
    arrow(ax, (102.5, 36.2), (102.5, 30.6), COLOR["ca"])
    box(ax, 96.5, 23.8, 12, 6.2, COLOR["ca"], "観測 Ca", "$\\hat{y}_{C,k}=b_C\\tilde z_k$")

    # ブレーキ（④、当てはめの後半で学習）
    top = 54.0
    path_arrow(ax, [(z_c[0], z_c[1] + 4.6), (z_c[0], top), (gx + gw - 1.5, top), (gx + gw - 1.5, gy + gh + 0.4)], COLOR["brake"], style="--", head="-[")
    ax.text(73, top + 1.0, "④ ゲートを閉じる：$h(z_{k-1})$ を掛ける", fontsize=10, color=COLOR["brake"], ha="center", weight="bold")
    brake_inset(ax, [91.0, 46.0, 6.0, 4.6])
    ax.text(98.5, 48.0, "$h(z)=\\dfrac{1}{1+c_{zm}\\max(z,0)}$", fontsize=9, color=COLOR["brake"], va="center")
    path_arrow(ax, [(z_c[0], z_c[1] - 4.6), (z_c[0], 4.0), (v_c[0] + 3.3, 4.0), (v_c[0] + 3.3, v_c[1] - 3.3)], COLOR["brake"], style="--", head="-[")
    ax.text(73, 5.0, "④ 膜電位を下げる：$-g_z\\,z_{k-1}$", fontsize=10, color=COLOR["brake"], ha="center", weight="bold")

    # 凡例と注
    y0 = -2.0
    ax.plot([66, 71], [y0, y0], color="0.2", lw=2.4)
    ax.text(71.6, y0, "実線：前半・後半とも学習する経路", va="center", fontsize=8.5)
    ax.plot([66, 71], [y0 - 2.4, y0 - 2.4], color=COLOR["brake"], lw=1.8, ls="--")
    ax.text(71.6, y0 - 2.4, "破線：ブレーキ（当てはめの後半で学習、前半は 0）。平らな矢じりは抑制", va="center", fontsize=8.5)
    ax.text(1, 58.5, "学習する係数：$\\mathbf{w}$, $\\tau_v$, $\\tau_m$, $s$, $m_{rest}$, $k_q$, $\\tau_z$, $b_C$（後半に $g_z$, $c_{zm}$）\n"
                     "固定：$W$, $\\mathbf{w}_{in}$, $\\alpha$, $P_r$（刺激だけから）, $E$（fold ごと）, $\\tau_K$",
            fontsize=9, va="top", color="0.2")
    ax.text(1, 52.0, "$k-1$：前のフレームの値。$k$：同じフレームで先に計算した値。\n"
                     "1 フレームの計算の順：$I_k\\to m_k\\to q_k\\to v_k\\to z_k\\to\\tilde z_k$",
            fontsize=8.5, va="top", color="0.35")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200, bbox_inches="tight")


def main() -> None:
    with run_folder("model_architecture_figure", "結合モデル（spec A.3）の構成図（修論用）") as folder:
        draw(os.path.join(folder, "coupled_model_architecture"))
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write("\n".join([
                "# 結合モデル（spec A.3）の構成図", "",
                "- 図：coupled_model_architecture.pdf・.svg・.png。数値の計算はしていない。",
                f"- リザバーの中のグラフは、実際の W（seed {SEED}、N = {N}、density {DENSITY}、spectral_radius {RADIUS}）の先頭 {SHOWN} ノードの間の非零の結合（128 ノードの一部）。",
                f"- ゲートとブレーキの差し込み図は例の値（m_rest = {EXAMPLE['m_rest']}、s = {EXAMPLE['s']}、c_zm = {EXAMPLE['c_zm']}）。当てはめた値ではない。", ""]))
        print(folder)


if __name__ == "__main__":
    main()
