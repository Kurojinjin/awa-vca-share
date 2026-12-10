"""結合モデルと比較モデルの構成図を、機械学習の論文の作法（パイプライン＋拡大図、凍結／学習の色分け、テンソルの形、学習時だけの損失）で描く（英語、2026-12-09、利用者の依頼）。

数値の計算はしない。図だけを SVG・PDF・PNG で書き出す。式・接続は実装（awa_vca/coupled/update.py・coupled_voltage_brake.py・coupled_direct.py・
tandem_readout.py・filter_readout.py、analyses/coupled_fig1d/search.py）に合わせる。
- overview：上段に全体のパイプライン（刺激 → 凍結リザバー → 凍結の主成分射影 → 学習するセル（T フレームを再帰）→ V̂・Ĉa → 損失）、下段にセルの内部。
- variants：セルの比較モデル 5 種（main・one-way・k_q = 0・G5・direct）と、読み出しだけの比較 2 種（tandem・filter）。
線の約束：実線 = 同じフレーム k の中の計算、破線 = 前のフレーム k−1 の値を使う（再帰）、灰色の破線と × = 外した経路、黄色の下地 = 足した経路。
使い方：python -m analyses.thesis_figures.model_architecture_ml
"""
import os

from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path

from awa_vca.check_folder import run_folder
from awa_vca.figures.waveforms import pyplot

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
INK, SUB = "#1d2330", "#5b6470"
FROZEN, FROZEN_FILL = "#8a94a0", "#eef0f3"
TRAIN, TRAIN_FILL = "#2f6fb0", "#e8f0f9"
CA, CA_FILL = "#c4690f", "#fbefe2"
LOSS = "#7a3e9d"
CUT, ADD = "#b9bec4", "#f2c94c"


# ---------------------------------------------------------------- 部品
def setup(width: float, height: float):
    """図と軸（座標は 1 単位 = 1/100 インチ、y は下向き）。"""
    plt = pyplot()
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return plt, fig, ax


def label(ax, x, y, s, size=9, color=INK, bold=False, ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", ha=ha, va=va, zorder=8)


def block(ax, x, y, w, h, title, lines=(), ec=TRAIN, fc=TRAIN_FILL, dashed=False, size=10):
    """角丸の箱。title は太字、lines は下に小さく。"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", ec=ec, fc=fc, lw=1.4,
                                linestyle=(0, (4, 3)) if dashed else "-", zorder=3))
    n = len(lines)
    top = y + h / 2 - 8 * n
    label(ax, x + w / 2, top, title, size=size, bold=True)
    for i, line in enumerate(lines):
        label(ax, x + w / 2, top + 17 + 15 * i, line, size=8, color=SUB)


def line(ax, points, color=INK, dashed=False, width=1.3, head=True, z=2, curve=False):
    """折れ線（curve なら 3 次ベジエ、点は 4 つ）の矢印。"""
    codes = [Path.MOVETO] + ([Path.CURVE4] * 3 if curve else [Path.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(path=Path(points, codes), arrowstyle="-|>" if head else "-", mutation_scale=9, color=color, lw=width,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=z))


def highlight(ax, points, curve=False):
    """足した経路の黄色の下地。"""
    codes = [Path.MOVETO] + ([Path.CURVE4] * 3 if curve else [Path.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(path=Path(points, codes), arrowstyle="-", color=ADD, lw=7, alpha=0.6, zorder=1, capstyle="round"))


def cross(ax, x, y):
    label(ax, x, y, "×", size=13, color="#8a3b3b", bold=True)


def state(ax, x, y, name, tau, ec, fc, r=22):
    """状態の節（円）。中に時定数 τ を書く（1 次の遅れの状態）。"""
    ax.add_patch(Circle((x, y), r, ec=ec, fc=fc, lw=1.6, zorder=4))
    label(ax, x, y - 5 if tau else y, name, size=11, bold=True)
    if tau:
        label(ax, x, y + 10, tau, size=7.5, color=ec)


# ---------------------------------------------------------------- セルの計算グラフ
# 節の位置（セルの左上を原点、幅 520・高さ 300）
POS = dict(xi=(20, 210), v=(150, 210), vhat=(150, 285), vbar=(60, 70), m=(150, 70), q=(300, 70), z=(430, 70), cahat=(535, 70))


def cell(ax, ox, oy, variant="main", edge_labels=True):
    """セルを (ox, oy) に描く。variant：main・one_way・kq_zero・g5・direct。"""
    p = {k: (ox + x, oy + y) for k, (x, y) in POS.items()}
    lab = edge_labels
    xi, v, vhat, vbar, m, q, z, cahat = (p[k] for k in ("xi", "v", "vhat", "vbar", "m", "q", "z", "cahat"))
    # 入力と出力
    label(ax, xi[0], xi[1], r"$\xi_k$", size=11, color=FROZEN, bold=True)
    line(ax, [(xi[0] + 14, xi[1]), (v[0] - 23, v[1])], color=TRAIN)
    if lab:
        label(ax, (xi[0] + v[0]) / 2 + 4, xi[1] - 11, r"$w^\top\xi_k$", size=8, color=TRAIN)
    line(ax, [(v[0], v[1] + 23), (vhat[0], vhat[1] - 9)], color=TRAIN)
    label(ax, vhat[0], vhat[1], r"$\hat V_k$", size=10, color=TRAIN, bold=True)
    line(ax, [(z[0] + 23, z[1]), (cahat[0] - 12, cahat[1])], color=CA)
    label(ax, cahat[0] + 4, cahat[1], r"$\widehat{Ca}_k$", size=10, color=CA, bold=True)
    if lab:
        label(ax, (z[0] + 23 + cahat[0] - 12) / 2, z[1] - 11, r"$b_C K_{\tau_K}$", size=8, color=CA)
    # 前のフレームの V からゲートと駆動力へ（破線）
    line(ax, [(v[0], v[1] - 23), (m[0], m[1] + 23)], color=TRAIN, dashed=True)
    line(ax, [(v[0] + 17, v[1] - 16), (q[0] - 20, q[1] + 18)], color=TRAIN, dashed=True)
    if lab:
        if variant == "g5":
            label(ax, m[0] + 6, m[1] + 42, r"$\sigma\!\left(\frac{v_{k-1}-\theta}{s}\right)$", size=8, color=TRAIN, ha="left")
        else:
            label(ax, m[0] - 8, (v[1] + m[1]) / 2, r"$\sigma\!\left(\frac{v_{k-1}-\theta}{s}\right)$", size=8, color=TRAIN, ha="right")
        label(ax, q[0] - 44, q[1] + 34, r"$E - v_{k-1}$", size=8, color=TRAIN, ha="right")
    # ゲート → 流入 → 溜まり（同じフレーム）
    line(ax, [(m[0] + 23, m[1]), (q[0] - 26, q[1])], color=CA)
    line(ax, [(q[0] + 26, q[1]), (z[0] - 23, z[1])], color=CA)
    if lab:
        label(ax, (m[0] + q[0]) / 2, m[1] - 11, r"$m_k - m_{rest}$", size=8, color=CA)
        label(ax, (q[0] + z[0]) / 2, q[1] - 11, r"$\tau_z q_k$", size=8, color=CA)
    # 流入 → V（正帰還 k_q、同じフレーム）
    kq = [(q[0] + 4, q[1] + 18), (q[0] + 10, q[1] + 120), (v[0] + 80, v[1] - 6), (v[0] + 23, v[1] - 4)]
    if variant in ("one_way", "kq_zero"):
        line(ax, kq, color=CUT, dashed=True, curve=True, width=1.2)
        cross(ax, q[0] - 4, q[1] + 98)
    else:
        line(ax, kq, color=CA, curve=True)
        if lab:
            label(ax, q[0] + 16, q[1] + 92, r"$+k_q q_k$", size=8, color=CA, ha="left")
    # 溜まり → ゲート（不活性化 h）、溜まり → V（ブレーキ −g_z）、どちらも前のフレーム
    to_m = [(z[0] - 8, z[1] - 22), (z[0] - 40, z[1] - 75), (m[0] + 40, m[1] - 75), (m[0] + 8, m[1] - 22)]
    to_v = [(z[0], z[1] + 23), (z[0], v[1] + 40), (v[0] + 8, v[1] + 40), (v[0] + 8, v[1] + 22)]
    brake_removed = variant == "g5"
    if brake_removed:
        line(ax, to_m, color=CUT, dashed=True, curve=True, width=1.2)
        cross(ax, (z[0] + m[0]) / 2, z[1] - 57)
    else:
        line(ax, to_m, color=CA, dashed=True, curve=True)
        if lab:
            label(ax, (z[0] + m[0]) / 2, z[1] - 68, r"$\times\, h(z_{k-1}) = 1/(1 + c_{zm}\,[z_{k-1}]_+)$", size=8, color=CA)
    if variant in ("one_way", "g5"):
        line(ax, to_v, color=CUT, dashed=True, width=1.2)
        cross(ax, (z[0] + v[0]) / 2 + 40, v[1] + 40)
    else:
        line(ax, to_v, color=CA, dashed=True)
        if lab:
            label(ax, (z[0] + v[0]) / 2 + 40, v[1] + 52, r"$-g_z z_{k-1}$", size=8, color=CA)
    # G5：V の遅い成分 v̄ がブレーキを駆動する
    if variant == "g5":
        a = [(v[0] - 18, v[1] - 14), (vbar[0], vbar[1] + 23)]
        b = [(vbar[0] + 23, vbar[1]), (m[0] - 23, m[1])]
        c = [(vbar[0] - 14, vbar[1] + 18), (vbar[0] - 40, vbar[1] + 120), (v[0] - 70, v[1] + 30), (v[0] - 22, v[1] + 8)]
        for path, curve in ((a, False), (b, False), (c, True)):
            highlight(ax, path, curve)
        line(ax, a, color=TRAIN)
        line(ax, b, color=TRAIN, dashed=True)
        line(ax, c, color=TRAIN, dashed=True, curve=True)
        state(ax, *vbar, r"$\bar v$", r"$\tau_n$", TRAIN, TRAIN_FILL)
        if lab:
            label(ax, vbar[0] - 4, vbar[1] - 40, r"$\times\, h(\bar v_{k-1})$", size=8, color=TRAIN)
            label(ax, vbar[0] - 52, vbar[1] + 150, r"$-g_n \bar v_{k-1}$", size=8, color=TRAIN, ha="left")
    # direct：主成分から溜まりへの直接の経路
    if variant == "direct":
        d = [(xi[0], xi[1] + 12), (xi[0], v[1] + 100), (z[0] + 30, v[1] + 100), (z[0] + 30, z[1] + 30), (z[0] + 16, z[1] + 17)]
        highlight(ax, d)
        line(ax, d, color=FROZEN)
        if lab:
            label(ax, (xi[0] + z[0]) / 2, v[1] + 112, r"$+\,w_z^\top \xi_k$ into $z$", size=8, color=INK)
    # 状態の節（最後に描いて線の上に置く）
    state(ax, *v, r"$v$", r"$\tau_v$", TRAIN, TRAIN_FILL)
    state(ax, *m, r"$m$", r"$\tau_m$", CA, CA_FILL)
    ax.add_patch(FancyBboxPatch((q[0] - 26, q[1] - 18), 52, 36, boxstyle="round,pad=0,rounding_size=6", ec=CA, fc=CA_FILL, lw=1.6, zorder=4))
    label(ax, q[0], q[1], r"$q$", size=11, bold=True)
    state(ax, *z, r"$z$", r"$\tau_z$", CA, CA_FILL)


# ---------------------------------------------------------------- 全体図
def overview(folder: str) -> str:
    plt, fig, ax = setup(1200, 760)
    label(ax, 30, 28, "Coupled V–Ca model: architecture", size=15, bold=True, ha="left")
    label(ax, 30, 52, "C = 5 stimulus concentrations, T = 600 frames (20 Hz), N = 128 reservoir units, r = 3 principal components",
          size=9, color=SUB, ha="left")
    y, h = 90, 92
    block(ax, 30, y, 130, h, "Stimulus", [r"$u \in \mathbb{R}^{C\times T}$"], ec=FROZEN, fc="white")
    block(ax, 200, y, 190, h, "Echo-state reservoir", ["frozen (random W, seed)", r"$x \in \mathbb{R}^{C\times T\times N}$"], ec=FROZEN, fc=FROZEN_FILL)
    block(ax, 430, y, 190, h, "PCA projection", ["frozen, top-r, RMS-scaled", r"$\xi \in \mathbb{R}^{C\times T\times r}$"], ec=FROZEN, fc=FROZEN_FILL)
    block(ax, 660, y, 220, h, "Coupled V–Ca cell", ["trainable, 9 + r parameters", "recurrent over k = 1 … T"], ec=TRAIN, fc=TRAIN_FILL, size=11)
    block(ax, 930, y - 6, 110, 44, r"$\hat V \in \mathbb{R}^{C\times T}$", ec=TRAIN, fc="white")
    block(ax, 930, y + h - 38, 110, 44, r"$\hat{Ca} \in \mathbb{R}^{C\times T}$", ec=CA, fc="white")
    for x0, x1 in ((160, 200), (390, 430), (620, 660)):
        line(ax, [(x0, y + h / 2), (x1 - 2, y + h / 2)], color=FROZEN)
    line(ax, [(880, y + 25), (928, y + 16)], color=TRAIN)
    line(ax, [(880, y + h - 25), (928, y + h - 16)], color=CA)
    # 学習時だけの損失
    block(ax, 1070, y, 110, h, "Loss", [r"$J_V + J_{Ca}$", r"$+\,\beta\|w\|^2$"], ec=LOSS, fc="white", dashed=True)
    line(ax, [(1040, y + 16), (1068, y + 30)], color=LOSS, dashed=True)
    line(ax, [(1040, y + h - 16), (1068, y + h - 30)], color=LOSS, dashed=True)
    label(ax, 1125, y + h + 16, "training only", size=8, color=LOSS)
    label(ax, 1125, y + h + 31, "targets: concentration-", size=8, color=SUB)
    label(ax, 1125, y + h + 44, "mean of training records", size=8, color=SUB)
    # 再帰の印
    line(ax, [(860, y + h), (860, y + h + 22), (680, y + h + 22), (680, y + h + 2)], color=TRAIN, dashed=True)
    label(ax, 770, y + h + 34, r"state $(v, m, q, z)_{k-1} \rightarrow k$", size=8, color=TRAIN)
    # 拡大の枠と線
    cy = 290
    ax.add_patch(Rectangle((30, cy), 1150, 400, ec=TRAIN, fc="none", lw=1.0, linestyle=(0, (2, 3)), zorder=0))
    line(ax, [(660, y + h), (30, cy)], color=TRAIN, head=False, width=0.6, dashed=True)
    line(ax, [(880, y + h), (1180, cy)], color=TRAIN, head=False, width=0.6, dashed=True)
    label(ax, 46, cy + 20, "Inside the cell (one frame k)", size=11, bold=True, ha="left")
    cell(ax, 90, cy + 80, "main")
    notes = [r"Each state $s \in \{v, m, z\}$ is a leaky integrator:",
             r"    $s_k = a_\tau s_{k-1} + (1 - a_\tau)\,(\mathrm{its\ input})$,  $a_\tau = e^{-\Delta t/\tau}$,  $\Delta t$ = 0.05 s",
             r"Influx:  $q_k = (E - v_{k-1})(m_k - m_{rest})$",
             r"Gate input:  $\sigma((v_{k-1}-\theta)/s)\; h(z_{k-1})$",
             r"Voltage input:  $w^\top\xi_k + k_q q_k - g_z z_{k-1}$",
             r"Stored Ca input:  $\tau_z q_k$;   readout $\widehat{Ca} = b_C\,K_{\tau_K}[z]$",
             r"$\theta = s\,\ln((1-m_{rest})/m_{rest})$;  $E$ and $\tau_K$ = 0.4 s fixed",
             "",
             r"Ca → V paths: influx feedback ($k_q$) and stored-Ca brake ($g_z$);",
             r"stored Ca also inactivates the gate ($c_{zm}$)."]
    for i, s in enumerate(notes):
        label(ax, 720, cy + 80 + 24 * i, s, size=9, color=SUB, ha="left")
    legend(ax, 30, 730)
    return save(plt, fig, folder, "architecture_overview")


# ---------------------------------------------------------------- 比較モデルの図
VARIANTS = (
    ("main", "(a) Main (coupled)", "9 + r parameters"),
    ("one_way", "(b) One-way — H1", r"$k_q = g_z = 0$;  7 + r"),
    ("kq_zero", r"(c) $k_q = 0$ — H2", "influx feedback removed;  8 + r"),
    ("g5", "(d) G5 — H5", r"brakes driven by slow V $\bar v$;  10 + r"),
    ("direct", "(e) Direct path — upstream", r"$+\,w_z^\top\xi_k$ into $z$;  9 + 2r"),
)


def variants(folder: str) -> str:
    plt, fig, ax = setup(1800, 1060)
    label(ax, 30, 30, "Compared models: one change at a time to the coupled cell, plus readout-only baselines", size=15, bold=True, ha="left")
    for i, (variant, title, sub) in enumerate(VARIANTS):
        col, row = i % 3, i // 3
        x0, y0 = 30 + 590 * col, 60 + 470 * row
        ax.add_patch(FancyBboxPatch((x0, y0), 570, 450, boxstyle="round,pad=0,rounding_size=10", ec="#d9dde1", fc="white", lw=1.0, zorder=0))
        label(ax, x0 + 16, y0 + 22, title, size=12, bold=True, ha="left")
        label(ax, x0 + 16, y0 + 42, sub, size=9, color=SUB, ha="left")
        cell(ax, x0 + 5, y0 + 100, variant)
    readout_panel(ax, 30 + 590 * 2, 60 + 470)
    legend(ax, 30, 1035)
    return save(plt, fig, folder, "compared_models")


def readout_panel(ax, x0, y0):
    """(f) 読み出しだけの比較：tandem と filter。どちらも V と Ca へ別々のリッジ。"""
    ax.add_patch(FancyBboxPatch((x0, y0), 570, 450, boxstyle="round,pad=0,rounding_size=10", ec="#d9dde1", fc="white", lw=1.0, zorder=0))
    label(ax, x0 + 16, y0 + 22, "(f) Readout-only baselines", size=12, bold=True, ha="left")
    label(ax, x0 + 16, y0 + 42, "no mechanistic cell; separate ridge readouts for V and Ca", size=9, color=SUB, ha="left")
    rows = ((y0 + 80, "Tandem — H6", "Reservoir 1", ["frozen, shared W"], "Reservoir 2", ["frozen, N = 128"]),
            (y0 + 270, "Filter bank — reference", "16 leaky filters", [r"$\tau_j$ 0.05–50 s, fixed"], None, None))
    for y, name, b1, l1, b2, l2 in rows:
        label(ax, x0 + 16, y, name, size=10, bold=True, ha="left")
        yy = y + 20
        block(ax, x0 + 16, yy, 70, 60, r"$u$", ec=FROZEN, fc="white")
        line(ax, [(x0 + 86, yy + 30), (x0 + 104, yy + 30)], color=FROZEN)
        if b2:
            block(ax, x0 + 106, yy, 120, 60, b1, l1, ec=FROZEN, fc=FROZEN_FILL, size=9)
            line(ax, [(x0 + 226, yy + 30), (x0 + 244, yy + 30)], color=FROZEN)
            block(ax, x0 + 246, yy, 120, 60, b2, l2, ec=FROZEN, fc=FROZEN_FILL, size=9)
            end = x0 + 366
        else:
            block(ax, x0 + 106, yy, 260, 60, b1, l1, ec=FROZEN, fc=FROZEN_FILL, size=9)
            end = x0 + 366
        line(ax, [(end, yy + 30), (end + 30, yy + 30), (end + 30, yy + 8), (end + 52, yy + 8)], color=TRAIN)
        line(ax, [(end + 30, yy + 30), (end + 30, yy + 52), (end + 52, yy + 52)], color=CA)
        block(ax, end + 54, yy - 12, 130, 40, r"Ridge $\to \hat V$", ec=TRAIN, fc=TRAIN_FILL, size=9)
        block(ax, end + 54, yy + 32, 130, 40, r"Ridge $\to \hat{Ca}$", ec=CA, fc=CA_FILL, size=9)
    label(ax, x0 + 16, y0 + 420, r"ridge $\beta$ chosen by inner 3-fold CV; no multi-start fitting", size=8, color=SUB, ha="left")


# ---------------------------------------------------------------- 凡例と保存
def legend(ax, x, y):
    items = [("swatch", FROZEN_FILL, FROZEN, "frozen (not trained)"), ("swatch", TRAIN_FILL, TRAIN, "trainable / V side"),
             ("swatch", CA_FILL, CA, "Ca side"), ("solid", INK, None, "same frame k"), ("dashed", INK, None, "uses frame k−1 (recurrent)"),
             ("cut", CUT, None, "removed path"), ("add", ADD, None, "added path"), ("loss", LOSS, None, "training only")]
    cx = x
    for kind, c1, c2, text in items:
        if kind == "swatch":
            ax.add_patch(FancyBboxPatch((cx, y - 7), 24, 14, boxstyle="round,pad=0,rounding_size=3", ec=c2, fc=c1, lw=1.2, zorder=3))
        elif kind == "add":
            ax.plot([cx, cx + 24], [y, y], color=ADD, lw=7, alpha=0.6, solid_capstyle="round")
            ax.plot([cx, cx + 24], [y, y], color=INK, lw=1.3)
        else:
            ax.plot([cx, cx + 24], [y, y], color=c1, lw=1.3, linestyle="-" if kind == "solid" else (0, (4, 3)))
            if kind == "cut":
                cross(ax, cx + 12, y)
        label(ax, cx + 30, y, text, size=8, color=SUB, ha="left")
        cx += 30 + 6.2 * len(text) + 26


def save(plt, fig, folder: str, name: str) -> str:
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=220 if ext == "png" else None, facecolor="white")
    plt.close(fig)
    return name


def write_all(folder: str) -> list:
    return [overview(folder), variants(folder)]


if __name__ == "__main__":
    with run_folder("model_architecture_ml", "結合モデルと比較モデルの構成図（機械学習の論文の作法、英語）") as out:
        write_all(out)
