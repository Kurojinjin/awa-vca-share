"""V の比較の模式図（計算なし。データも読まない）。

図 1  scope_<段階>：当初の構想図（ESN ＋ 固定形の生物物理要素）の全体を描き、検証の段階ごとに、
      その段階の対象を鮮明に、前の段階までの対象を中間の濃さに、残りを白い幕で薄くする。
      段階は STAGES：刺激 → V（現在の比較）、V → Ca の順路、Ca → V の帰還、共通上流からのゲインと適応。
      2 番目以降は、これからの検証の範囲を示すだけで、設計・指標は決めていない。
図 2  five_structures：比較した 5 構造（S128・S256・T128-tied・T128・T128-both）の模式図。
      構造ごとの 1 枚ずつの図も保存する。

構造の定義は awa_vca/nested_selection.py の STRUCTURES と docs/v_stage_a_detail.md の 3 節に合わせた。

使い方:
    python v_model_diagrams.py
"""
import os

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from awa_vca import output
from awa_vca.plot import _pyplot

GOLD, PURPLE, RED, GREEN, GRAY, DARK = "#c9a227", "#6a5aa8", "#b9483f", "#3d8a5a", "#9a9a9a", "#333333"
GOLD_FILL, PURPLE_FILL, RED_FILL, GREEN_FILL, LOOP_FILL, TAG_FILL = "#fdf0cc", "#f3f1f9", "#fdf1ef", "#e6f3ea", "#fff5d6", "#fbe3e3"
BACKGROUND = "#fdfdfb"
VEIL_ALPHA = 0.80     # まだ入れていない要素にかける白い幕の濃さ
EARLIER_ALPHA = 0.45  # 前の段階までの対象にかける白い幕の濃さ


# ---------------------------------------------------------------- 部品
def box(ax, x0, y0, x1, y1, edge, fill, z, lw=2.0, dashed=False):
    """角の丸い四角。座標は左上 (x0, y0)・右下 (x1, y1)。"""
    pad = 0.012 * min(abs(x1 - x0), abs(y1 - y0)) + 4
    ax.add_patch(FancyBboxPatch((x0 + pad, min(y0, y1) + pad), (x1 - x0) - 2 * pad, abs(y1 - y0) - 2 * pad,
                                boxstyle=f"round,pad={pad}", ec=edge, fc=fill, lw=lw, ls="--" if dashed else "-", zorder=z))


def arrow(ax, points, color, z, lw=2.4, dashed=False, curve=0.0, head=22):
    """折れ線の矢印。points は [(x, y), …]。最後の区間に矢じりを付ける。"""
    style = (0, (4, 3)) if dashed else "-"
    for p, q in zip(points[:-2], points[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, ls=style, zorder=z, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=head, color=color, lw=lw, ls=style,
                                 connectionstyle=f"arc3,rad={curve}", shrinkA=0, shrinkB=0, zorder=z))


def network(ax, x0, y0, x1, y1, color, n, seed, z):
    """リザバーを表す点と線（飾り。実際の結合ではない）。"""
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    order = np.argsort(xy[:, 0])
    for i, j in zip(order[:-1], order[1:]):
        ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=color, lw=0.9, alpha=0.30, zorder=z)
    ax.scatter(xy[:, 0], xy[:, 1], s=55, color=color, alpha=0.30, lw=0, zorder=z)


def label(ax, x, y, text, z, color=DARK, size=10, weight="normal", ha="center", va="center"):
    ax.text(x, y, text, color=color, fontsize=size, fontweight=weight, ha=ha, va=va, zorder=z, linespacing=1.5)


def tag(ax, x0, y0, x1, y1, text, z):
    """変異体で切れる経路の札。"""
    box(ax, x0, y0, x1, y1, "#e2a5a5", TAG_FILL, z, lw=1.0)
    label(ax, (x0 + x1) / 2, (y0 + y1) / 2, text, z, color=RED, size=8.5)


# ---------------------------------------------------------------- 図 1：構想図と検証の範囲（段階ごと）
def draw_upstream(ax, z):
    """匂い入力 → 共通上流リザバー RS。"""
    box(ax, 48, 617, 245, 720, GOLD, GOLD_FILL, z)
    label(ax, 146, 655, "匂い入力 $u(t)$", z, color="#7a5c00", size=12, weight="bold")
    label(ax, 146, 687, "log 濃度 × ステップ", z, color="#7a5c00", size=9.5)
    arrow(ax, [(245, 668), (308, 668)], GOLD, z)
    box(ax, 310, 556, 645, 782, PURPLE, PURPLE_FILL, z)
    network(ax, 360, 615, 610, 715, PURPLE, 9, 1, z)
    label(ax, 477, 582, "$R_S$：共通上流リザバー", z, color="#4b3f86", size=12, weight="bold")
    label(ax, 477, 746, "リーク率 $α_S$、input_scale", z, color="#4b3f86", size=9.5)


def draw_v_reservoir(ax, z):
    """RS → V 固有リザバー RV → 読み出し（V̂ の手前まで）。"""
    arrow(ax, [(618, 554), (768, 450)], PURPLE, z)
    label(ax, 640, 488, "inter_scale\n（$W_{VS}$）", z, color="#4b3f86", size=9, ha="right")
    box(ax, 740, 232, 1075, 443, RED, RED_FILL, z)
    network(ax, 800, 295, 1040, 400, RED, 9, 2, z)
    label(ax, 908, 258, "$R_V$：V 固有リザバー", z, color="#8a2f28", size=12, weight="bold")
    label(ax, 908, 421, "リーク率 $α_V$", z, color="#8a2f28", size=9.5)
    arrow(ax, [(1075, 330), (1396, 330)], RED, z)
    label(ax, 1258, 310, "$w_V$（ridge）", z, color="#8a2f28", size=10)
    arrow(ax, [(645, 607), (1403, 358)], PURPLE, z, dashed=True, curve=0.12, lw=2.0)
    label(ax, 995, 600, "前段の状態も読み出す\n（T128-both だけ）", z, color="#4b3f86", size=9.5)


def draw_v_node(ax, z):
    """V̂ と V の観測。"""
    ax.add_patch(Circle((1430, 330), 33, ec=RED, fc=RED_FILL, lw=2.2, zorder=z))
    label(ax, 1430, 330, r"$\hat{V}$", z, color="#8a2f28", size=13, weight="bold")
    arrow(ax, [(1430, 297), (1430, 235)], RED, z)
    box(ax, 1287, 148, 1575, 233, "#555555", "white", z)
    label(ax, 1431, 177, "V の観測", z, size=12, weight="bold")
    label(ax, 1431, 206, "paQuasAr3（N2、Fig1D）", z, size=9.5)


def draw_ca_forward(ax, z, compare_notes=False):
    """V̂ → ゲート → × → Ca 動態 → Ĉ → K → Ca の観測（順路）。compare_notes：この段階で比べる点を書き添える。"""
    arrow(ax, [(1430, 363), (1430, 461)], RED, z)
    box(ax, 1356, 463, 1505, 527, RED, "white", z)
    label(ax, 1430, 495, r"ゲート $φ(\hat{V})$", z, color="#8a2f28", size=11, weight="bold")
    arrow(ax, [(1430, 527), (1430, 830)], RED, z)
    ax.add_patch(Circle((1430, 860), 28, ec=PURPLE, fc="white", lw=2.2, zorder=z))
    label(ax, 1430, 860, "×", z, color=PURPLE, size=15, weight="bold")
    arrow(ax, [(1430, 888), (1430, 981)], RED, z)
    label(ax, 1450, 938, "$J$", z, color="#8a2f28", size=10)
    box(ax, 1325, 983, 1536, 1075, GREEN, "white", z)
    label(ax, 1430, 1013, "Ca 動態 $L_τ$", z, color="#256b42", size=11, weight="bold")
    label(ax, 1430, 1045, "（② なら多時定数）", z, color="#256b42", size=9)
    arrow(ax, [(1430, 1075), (1430, 1133)], GREEN, z)
    ax.add_patch(Circle((1430, 1168), 33, ec=GREEN, fc=GREEN_FILL, lw=2.2, zorder=z))
    label(ax, 1430, 1168, r"$\hat{C}$", z, color="#256b42", size=13, weight="bold")
    arrow(ax, [(1430, 1201), (1430, 1276)], GREEN, z)
    box(ax, 1363, 1278, 1498, 1342, "#555555", "white", z)
    label(ax, 1430, 1310, "$K$（固定）", z, size=10.5, weight="bold")
    arrow(ax, [(1498, 1310), (1600, 1310)], GREEN, z)
    box(ax, 1602, 1271, 1875, 1353, "#555555", "white", z)
    label(ax, 1738, 1298, "Ca の観測", z, size=12, weight="bold")
    label(ax, 1738, 1327, "GCaMP6f", z, size=9.5)
    if compare_notes:
        label(ax, 1342, 495, "有無を比べる", z, color="#8a2f28", size=9.5, ha="right")
        label(ax, 1388, 832, "ゲインは一定（$G_0$）", z, color="#4b3f86", size=9.5, ha="right")


def draw_ca_feedback(ax, z):
    """Ĉ → κnet → V̂（Ca から V への帰還）。"""
    arrow(ax, [(1463, 1168), (1655, 1168), (1655, 732)], GREEN, z, dashed=True)
    box(ax, 1502, 614, 1821, 730, GREEN, "white", z)
    label(ax, 1661, 655, r"$κ_{net}$：符号自由のフィルタ", z, color="#256b42", size=11, weight="bold")
    label(ax, 1661, 688, r"$Σ_k\,β_k\,(e_k * \hat{C})$　速い＋／遅い−", z, color="#256b42", size=9)
    arrow(ax, [(1655, 614), (1655, 330), (1466, 330)], GREEN, z, dashed=True)


def draw_upstream_gain(ax, z):
    """RS → ゲイン G(t) → ×（共通上流からのゲイン）と、適応の候補 ③。"""
    arrow(ax, [(477, 782), (477, 860), (796, 860)], PURPLE, z)
    label(ax, 636, 840, "③ 上流側の適応＝遅いノード（候補）", z, color="#4b3f86", size=8.5)
    box(ax, 798, 814, 1165, 908, PURPLE, "white", z)
    label(ax, 981, 844, "ゲイン $G(t)$", z, color="#4b3f86", size=11, weight="bold")
    label(ax, 981, 878, r"$G_0\,\exp(w_G^{\top} z)$，$z$：$x_S$ の上位主成分", z, color="#4b3f86", size=9)
    arrow(ax, [(1165, 860), (1400, 860)], PURPLE, z, dashed=True)
    label(ax, 1055, 790, "③ Ca 側の適応（候補）：$G$ に Ca 依存の不活性化因子を掛ける", z, color="#4b3f86", size=8.5)


def draw_other_parts(ax, z):
    """どの段階でも対象にしていない部分：閉ループの領域の色、候補 ①・④、変異体の札。"""
    box(ax, 1170, 265, 1830, 1225, "#e3cf7a", LOOP_FILL, z, lw=1.2, dashed=True)
    label(ax, 1597, 180, "低次元の閉ループ", z, color="#8a6d00", size=11, weight="bold", ha="left")
    label(ax, 1597, 209, "（リザバーの外）", z, color="#8a6d00", size=9.5, ha="left")
    arrow(ax, [(370, 782), (370, 945), (1422, 945)], GRAY, z, dashed=True, lw=1.6)
    label(ax, 720, 974, "① 共通上流 → Ca の直接枝（候補）：流入 $J$ に加算（V によらない）", z, color="#666666", size=8.5)
    arrow(ax, [(1536, 1008), (1543, 1062)], GRAY, z, dashed=True, curve=-1.6, lw=1.6, head=16)
    label(ax, 1586, 974, "④ CICR", z, color="#666666", size=9.5, weight="bold")
    tag(ax, 62, 737, 260, 768, "切断 osm-9：入力 → $R_S$", z)
    tag(ax, 1502, 742, 1833, 774, "切断 slo：$β_-$ = 0　ncx・TRPM：$β_+$ = 0", z)
    tag(ax, 1474, 843, 1629, 873, "切断 egl-19：$G$ = 0", z)
    tag(ax, 1609, 1077, 1798, 1106, "切断 unc-68・itr-1：④", z)


PARTS = dict(upstream=draw_upstream, v_reservoir=draw_v_reservoir, v_node=draw_v_node, ca_forward=draw_ca_forward,
             ca_feedback=draw_ca_feedback, upstream_gain=draw_upstream_gain)

# 段階ごとの範囲。current＝この段階の対象（鮮明）、earlier＝前の段階までの対象（中間の濃さ）。残りは薄くする。
STAGES = {
    "scope_v_readout": dict(
        title="検証の範囲 1：刺激 → V（現在の V の比較）",
        current=["upstream", "v_reservoir", "v_node"], earlier=[], compare_notes=False),
    "scope_ca_forward": dict(
        title="検証の範囲 2：V → Ca の順路（Ca から V への帰還なし）",
        current=["v_node", "ca_forward"], earlier=["upstream", "v_reservoir"], compare_notes=True),
    "scope_ca_feedback": dict(
        title="検証の範囲 3：Ca から V への帰還を加える（閉ループ）",
        current=["v_node", "ca_forward", "ca_feedback"], earlier=["upstream", "v_reservoir"], compare_notes=True),
    "scope_upstream_gain": dict(
        title="検証の範囲 4：共通上流からのゲインと適応",
        current=["upstream", "upstream_gain", "ca_forward"], earlier=["v_reservoir", "v_node", "ca_feedback"], compare_notes=False),
}


def veil(ax, alpha, z):
    ax.add_patch(Rectangle((0, 110), 2000, 1430, fc=BACKGROUND, ec="none", alpha=alpha, zorder=z))


def scope_figure(plt, folder, name):
    """構想図の全体を描き、段階 name の対象を鮮明に、前の段階の対象を中間の濃さに、残りを薄くする。"""
    stage = STAGES[name]
    if set(stage["current"]) & set(stage["earlier"]):
        raise ValueError(f"current と earlier が重なっている: {name}")
    fig, ax = plt.subplots(figsize=(16, 12.3))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set(xlim=(0, 2000), ylim=(1540, 0))
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    # 下から：残り（z 1）→ 幕 → 前の段階（z 6）→ 幕 → この段階（z 10）。残りにかかる幕は合わせて VEIL_ALPHA になる。
    draw_other_parts(ax, z=1)
    for part in PARTS:
        if part not in stage["current"] + stage["earlier"]:
            PARTS[part](ax, 1)
    veil(ax, 1 - (1 - VEIL_ALPHA) / (1 - EARLIER_ALPHA), z=5)
    for part in stage["earlier"]:
        PARTS[part](ax, 6)
    veil(ax, EARLIER_ALPHA, z=8)
    for part in stage["current"]:
        if part == "ca_forward":
            draw_ca_forward(ax, 10, compare_notes=stage["compare_notes"])
        else:
            PARTS[part](ax, 10)

    label(ax, 1000, 48, stage["title"], 10, size=17, weight="bold")
    label(ax, 1000, 92, "鮮明＝この段階の対象　　中間の濃さ＝前の段階までの対象　　薄い部分＝構想にはあるが、まだ入れていない要素",
          10, color="#555555", size=10.5)
    save(fig, plt, folder, name)


# ---------------------------------------------------------------- 図 2：5 構造
STRUCTURE_NOTES = {
    "S128": ("単一のリザバー、128 ノード", "読み出し 128 重み", "探索：α、input_scale"),
    "S256": ("単一のリザバー、256 ノード", "読み出し 256 重み", "探索：α、input_scale"),
    "T128-tied": ("二段 128 → 128、リーク率は共通", "読み出し 128 重み（後段だけ）", "探索：α、input_scale、inter_scale"),
    "T128": ("二段 128 → 128、リーク率は別", "読み出し 128 重み（後段だけ）", "探索：$α_S$、$α_V$、input_scale、inter_scale"),
    "T128-both": ("二段 128 → 128、リーク率は別", "読み出し 256 重み（前段 ＋ 後段）", "探索：$α_S$、$α_V$、input_scale、inter_scale"),
}


def draw_input(ax, z=3):
    box(ax, 20, 95, 150, 165, GOLD, GOLD_FILL, z)
    label(ax, 85, 118, "匂い入力 $u$", z, color="#7a5c00", size=10.5, weight="bold")
    label(ax, 85, 144, "log 濃度 × ステップ", z, color="#7a5c00", size=8)


def draw_output(ax, x_from, color, text, z=3):
    """読み出しの矢印 → V̂ → V の観測。"""
    arrow(ax, [(x_from, 130), (777, 130)], color, z)
    label(ax, (x_from + 777) / 2, 108, text, z, color=DARK, size=9)
    ax.add_patch(Circle((805, 130), 27, ec=RED, fc=RED_FILL, lw=2.0, zorder=z))
    label(ax, 805, 130, r"$\hat{V}$", z, color="#8a2f28", size=12, weight="bold")
    arrow(ax, [(832, 130), (866, 130)], RED, z)
    box(ax, 868, 100, 990, 160, "#555555", "white", z, lw=1.5)
    label(ax, 929, 119, "V の観測", z, size=9.5, weight="bold")
    label(ax, 929, 143, "と比べる", z, size=8.5)


def draw_single(ax, n_nodes):
    """単一のリザバー。256 は箱と点の数を増やして表す。"""
    half = 62 if n_nodes == 128 else 92
    draw_input(ax)
    arrow(ax, [(150, 130), (228, 130)], GOLD, 3)
    label(ax, 189, 108, "input_scale", 3, color="#7a5c00", size=8.5)
    box(ax, 230, 130 - half, 520, 130 + half, PURPLE, PURPLE_FILL, 3)
    network(ax, 255, 130 - half + 38, 495, 130 + half - 30, PURPLE, 9 if n_nodes == 128 else 18, n_nodes, 3)
    label(ax, 375, 130 - half + 19, f"リザバー：{n_nodes} ノード、リーク率 α", 4, color="#4b3f86", size=10, weight="bold")
    draw_output(ax, 520, PURPLE, f"$w$：{n_nodes} 重み（ridge）")


def draw_two_stage(ax, leak_front, leak_back, read_front):
    """二段のリザバー。read_front が真なら、前段の状態も読み出しに入れる。"""
    draw_input(ax)
    arrow(ax, [(150, 130), (238, 130)], GOLD, 3)
    label(ax, 194, 108, "input_scale", 3, color="#7a5c00", size=8.5)
    box(ax, 240, 68, 430, 192, PURPLE, PURPLE_FILL, 3)
    network(ax, 260, 106, 410, 165, PURPLE, 9, 128, 3)
    label(ax, 335, 87, f"前段 $R_S$：128、{leak_front}", 4, color="#4b3f86", size=9.5, weight="bold")
    arrow(ax, [(430, 130), (513, 130)], PURPLE, 3)
    label(ax, 472, 108, "inter_scale", 3, color="#4b3f86", size=8.5)
    box(ax, 515, 68, 705, 192, RED, RED_FILL, 3)
    network(ax, 535, 106, 685, 165, RED, 9, 129, 3)
    label(ax, 610, 87, f"後段 $R_V$：128、{leak_back}", 4, color="#8a2f28", size=9.5, weight="bold")
    draw_output(ax, 705, RED, "$w$（ridge）")
    if read_front:
        arrow(ax, [(335, 192), (335, 228), (805, 228), (805, 159)], PURPLE, 3, dashed=True, lw=2.0)
        label(ax, 570, 244, "前段の状態も読み出しに入れる（構想図のスキップ readout）", 3, color="#4b3f86", size=8.5)


def draw_structure(ax, name):
    """1 構造の模式図。座標は横 0〜1000、縦 0〜260（下向き）。"""
    ax.set(xlim=(0, 1000), ylim=(262, -2))
    ax.axis("off")
    if name == "S128":
        draw_single(ax, 128)
    elif name == "S256":
        draw_single(ax, 256)
    elif name == "T128-tied":
        draw_two_stage(ax, "α", "α（共通）", read_front=False)
    elif name == "T128":
        draw_two_stage(ax, "$α_S$", "$α_V$", read_front=False)
    elif name == "T128-both":
        draw_two_stage(ax, "$α_S$", "$α_V$", read_front=True)
    else:
        raise ValueError(f"知らない構造: {name}")
    label(ax, 20, 22, name, 5, size=13, weight="bold", ha="left")
    state, readout, searched = STRUCTURE_NOTES[name]
    label(ax, 150, 22, f"{state}／{readout}／{searched}", 5, color="#555555", size=9, ha="left")


def five_structures_figure(plt, folder):
    names = list(STRUCTURE_NOTES)
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.9 * len(names) + 0.9))
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.925, bottom=0.035, hspace=0.06)
    for ax, name in zip(axes, names):
        draw_structure(ax, name)
        ax.plot([0, 1000], [261, 261], color="#dddddd", lw=0.8, zorder=0)
    fig.suptitle("V の比較に使った 5 構造", fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.945, "どの構造も、リザバーの結合は固定（密度 0.2、スペクトル半径 0.9、バイアスなし）で、学習するのは読み出し $w$ だけ。"
             "予測は刺激だけから作る。", ha="center", fontsize=9, color="#555555")
    fig.text(0.5, 0.012, "点と線は飾りで、実際の結合ではない。T128-both が、構想図の V の経路（$R_S$ → $R_V$ ＋ スキップ readout）に当たる。",
             ha="center", fontsize=8.5, color="#555555")
    save(fig, plt, folder, "five_structures")

    for name in names:
        fig, ax = plt.subplots(figsize=(11, 2.9))
        fig.patch.set_facecolor(BACKGROUND)
        ax.set_position([0.01, 0.02, 0.98, 0.96])
        draw_structure(ax, name)
        save(fig, plt, folder, "structure_" + name.replace("-", "_"))


# ---------------------------------------------------------------- 保存
def save(fig, plt, folder, name):
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


REPORT = """# V の比較の模式図

計算なし。データは読んでいない。`v_model_diagrams.py` が描いた図だけを置く。

| ファイル | 中身 |
|---|---|
| scope_v_readout.png / .pdf | 範囲 1：現在の V の比較（匂い入力 → RS → RV → 読み出し → V̂ → V の観測） |
| scope_ca_forward.png / .pdf | 範囲 2：V → Ca の順路（ゲート → Ca 動態 → K → Ca の観測。帰還なし、ゲインは一定） |
| scope_ca_feedback.png / .pdf | 範囲 3：Ca から V への帰還を加えた閉ループ |
| scope_upstream_gain.png / .pdf | 範囲 4：共通上流からのゲインと適応 |
| five_structures.png / .pdf | 比較した 5 構造（S128・S256・T128-tied・T128・T128-both）の模式図を縦に並べた |
| structure_<構造>.png / .pdf | 構造ごとの 1 枚 |

- scope の図は、当初の構想図の全体のうち、その段階の対象を鮮明に、前の段階までの対象を中間の濃さに、残りを薄くした。
  範囲 2〜4 は、これからの検証の範囲（利用者が 2026-11-17 に示した順）を示すだけで、設計・指標・基準は決めていない。
  左下にあった式の枠は、利用者の指示で外した。
- 構造の定義は `awa_vca/nested_selection.py` の STRUCTURES と `docs/v_stage_a_detail.md` の 3 節に合わせた。
- 構想図は、利用者が示した画像を見て描き直した（元の作図ファイルはこのリポジトリに無い）。
  変異体の札のはさみの記号は「切断」の文字に置き換えた。
- 構想図の式との違い：現在の V の比較には Ca からの帰還の項が無く、T128-both の読み出しは [xS; xV] をそのまま使う。
- 図の中の点と線は飾りで、実際の結合ではない。
- この図は説明用で、結果・結論は何も足していない。
"""


def main():
    plt = _pyplot()
    with output.run_folder("v_model_diagrams", "V の比較の模式図（構想図の中の検証範囲、5 構造）。計算なし") as folder:
        for name in STAGES:
            scope_figure(plt, folder, name)
        five_structures_figure(plt, folder)
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(REPORT)
        print(folder)


if __name__ == "__main__":
    main()
