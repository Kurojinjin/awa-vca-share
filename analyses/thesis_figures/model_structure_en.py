"""結合モデルと比べる相手の構造図の英語版（指導教員への共有用・修論用、2026-12-09、利用者の依頼）。model_structure_figures.py の配置をそのまま使い、文言だけを英語にした（状態の欄は除いた）。

数値の計算はしない。図だけを SVG・PDF・PNG で書き出す。見た目は docs/pages/coupled_transition_page.html の「実装の定義つきの図」に合わせ、
式・記号・接続は実装（awa_vca/coupled/update.py・coupled_direct.py・coupled_voltage_brake.py・tandem_readout.py・filter_readout.py）と
docs/coupled/coupled_implementation_spec.md に合わせる。座標は元の SVG と同じ（横 1100、y は下向き）。
使い方：python -m analyses.thesis_figures.model_structure_en
"""
import os

from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path

from awa_vca.check_folder import run_folder
from awa_vca.figures.waveforms import pyplot

FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
INK, SUB, LINE = "#16191c", "#5b636b", "#d9dde1"
COLOR = dict(up="#6a3fb0", v="#c8282d", gate="#c4690f", ca="#178a46", brake="#2f6fb5", cut="#b9bec4", add="#f2c94c")
TOP, BOTTOM, WIDTH = -100, 700, 1100


# ---- 描画の部品（座標は元の SVG の単位。1 単位 = 0.72 pt） ----

def pt(px: float) -> float:
    return 0.72 * px


def text(ax, x, y, s, size=12, bold=False, color=INK, ha="center"):
    ax.text(x, y, s, fontsize=pt(size), weight="bold" if bold else "normal", color=color, ha=ha, va="baseline", zorder=6)


def polyline(*points) -> Path:
    return Path(points, [Path.MOVETO] + [Path.LINETO] * (len(points) - 1))


def cubic(p0, p1, p2, p3) -> Path:
    return Path([p0, p1, p2, p3], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])


def arrow(ax, path: Path, color: str, width=1.8, dashed=False, z=2):
    style = (0, (3.0, 2.5)) if dashed else "-"
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=pt(15), color=color, lw=pt(width), linestyle=style,
                                 shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", zorder=z))


def cut(ax, path: Path, mark, label=None, label_at=None):
    """主モデルから外した経路：薄い灰色の破線と ×。"""
    arrow(ax, path, COLOR["cut"], width=2.0, dashed=True, z=1)
    ax.text(*mark, "×", fontsize=pt(26), weight="bold", color="#8a3b3b", ha="center", va="center", zorder=7)
    if label:
        text(ax, *label_at, label, size=12, bold=True, color="#8a3b3b", ha="left")


def added(ax, path: Path, color: str):
    """主モデルに足した経路：黄色の下地の上に太い矢印。"""
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-", color=COLOR["add"], lw=pt(13), alpha=0.55, zorder=1, capstyle="round"))
    arrow(ax, path, color, width=3.0, z=2)


def node(ax, x, y, title, sub, color, size=15, r=46, fill="white", lw=3.0):
    ax.add_patch(Circle((x, y), r, ec=color, fc=fill, lw=pt(lw), zorder=4))
    text(ax, x, y - 4, title, size=size, bold=True)
    text(ax, x, y + 16, sub, size=12, color=SUB)


def box(ax, x, y, w, h, title, sub, color, lw=1.5, bold=False, size=13, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", ec=color, fc=fill, lw=pt(lw), zorder=4))
    text(ax, x + w / 2, y + h / 2 - 4 + (0 if sub else 8), title, size=size, bold=bold)
    if sub:
        text(ax, x + w / 2, y + h / 2 + 15, sub, size=12, color=SUB)


def frame(title: str, n_coefficients: str, caption: list):
    """図の枠：題、係数の数、状態、凡例、注。返り値 (fig, ax)。"""
    plt = pyplot()
    for path in FONTS:
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})
    fig = plt.figure(figsize=(WIDTH / 100, (BOTTOM - TOP) / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(BOTTOM, TOP)
    ax.axis("off")
    text(ax, 14, -66, title, size=19, bold=True, ha="left")
    text(ax, 14, -42, f"Trainable coefficients: {n_coefficients}", size=13, color=SUB, ha="left")
    legend(ax)
    for i, line in enumerate(caption):
        text(ax, 20, 652 + 20 * i, line, size=12, color=SUB, ha="left")
    return fig, ax


def legend(ax):
    y = 618
    ax.plot([20, 60], [y, y], color=INK, lw=pt(3), zorder=3)
    text(ax, 68, y + 5, "Thick: first-order lag", ha="left")
    ax.plot([262, 302], [y, y], color=INK, lw=pt(1.8), zorder=3)
    text(ax, 310, y + 5, "Thin: instantaneous", ha="left")
    ax.plot([458, 498], [y, y], color=COLOR["brake"], lw=pt(2.5), ls=(0, (3.0, 2.5)), zorder=3)
    text(ax, 506, y + 5, "Dashed: trained in stage 2 only", ha="left")
    ax.plot([800, 840], [y, y], color=COLOR["cut"], lw=pt(2.0), ls=(0, (3.0, 2.5)), zorder=3)
    text(ax, 820, y + 1, "×", size=18, bold=True, color="#8a3b3b")
    text(ax, 848, y + 5, "Removed", ha="left")
    ax.plot([940, 980], [y, y], color=COLOR["add"], lw=pt(11), alpha=0.55, solid_capstyle="round", zorder=2)
    ax.plot([940, 980], [y, y], color=INK, lw=pt(3), zorder=3)
    text(ax, 988, y + 5, "Added", ha="left")


# ---- 主モデルの部品 ----

def upstream(ax, r_label="r ∈ {3, 5, 10, 20}"):
    """刺激 → リザバー → 主成分 → ① 膜電位への入力。"""
    box(ax, 6, 305, 84, 50, "Stimulus", "$u_k$", SUB)
    arrow(ax, polyline((90, 330), (128, 330)), SUB)
    node(ax, 176, 330, "Reservoir", "$x_k$ (N = 128)", COLOR["up"], size=14, lw=2.5)
    text(ax, 176, 398, "α, input scale: searched", size=11, color=SUB)
    arrow(ax, polyline((222, 330), (282, 330)), COLOR["up"])
    text(ax, 252, 318, "Project $P_r$")
    text(ax, 252, 350, "N → r", color=SUB)
    box(ax, 284, 305, 80, 50, "PCs $\\xi_k$", None, COLOR["up"], lw=2.0, bold=True)
    text(ax, 324, 372, r_label, size=11.5, color=SUB)
    text(ax, 324, 388, "RMS-normalized", size=11, color=SUB)
    arrow(ax, polyline((364, 330), (458, 330)), COLOR["up"])
    text(ax, 411, 318, "① $I_k = w^{\\top}\\xi_k$", bold=True)
    text(ax, 411, 350, "w trained", color=SUB)


def gate_and_flux(ax):
    """② 膜電位 → ゲート、ゲート・駆動力 → Ca 流入。"""
    arrow(ax, polyline((506, 284), (506, 168)), COLOR["gate"], width=3)
    text(ax, 494, 204, "② Opens with lag $\\tau_m$", size=13, bold=True, ha="right")
    text(ax, 494, 222, "Target $\\sigma((v_{k-1}-\\theta)/s)$", ha="right")
    text(ax, 494, 240, "Resting level $m_{rest}$", color=SUB, ha="right")
    arrow(ax, polyline((552, 120), (628, 120)), COLOR["gate"])
    text(ax, 590, 108, "Open $m_k$")
    arrow(ax, polyline((536, 295), (646, 151)), SUB)
    text(ax, 598, 176, "Driving force", ha="right")
    text(ax, 598, 192, "$E - v_{k-1}$", ha="right")
    text(ax, 690, 80, "$q_k = (E - v_{k-1})(m_k - m_{rest})$", size=13, bold=True)


FLUX_TO_V = cubic((700, 148), (710, 270), (640, 330), (554, 330))
Z_TO_GATE = cubic((875, 76), (850, 10), (540, 10), (520, 76))
Z_TO_V = polyline((890, 166), (890, 470), (506, 470), (506, 380))


def flux_to_v(ax):
    arrow(ax, FLUX_TO_V, COLOR["v"])
    text(ax, 696, 262, "③ $+k_q q_k$ into the V equation", size=13, bold=True, ha="left")


def accumulate(ax, z_sub="$z_k$"):
    """③ 流入 → 溜まった Ca → 観測 Ca。"""
    arrow(ax, polyline((750, 120), (842, 120)), COLOR["ca"], width=3)
    text(ax, 796, 108, "③ Stores", size=13, bold=True)
    text(ax, 796, 142, "Lag $\\tau_z$")
    node(ax, 890, 120, "Stored Ca", z_sub, COLOR["ca"], size=14)
    arrow(ax, polyline((936, 120), (978, 120)), COLOR["ca"])
    box(ax, 980, 96, 110, 48, "Observed Ca $\\hat{y}_C$", None, COLOR["ca"])
    text(ax, 1035, 166, "$\\tilde{z} = K[z]$, $\\tau_K$ = 0.4 s")
    text(ax, 1035, 184, "$\\hat{y}_C = b_C\\,\\tilde{z}$")


def voltage(ax):
    """膜電位・ゲート・流入の節と、観測の膜電位。"""
    arrow(ax, polyline((474, 363), (432, 426)), COLOR["v"])
    box(ax, 360, 428, 100, 44, "Observed V", None, COLOR["v"])
    text(ax, 420, 404, "$\\hat{V}_k = v_k$", ha="right")
    node(ax, 506, 120, "Gate", "$m_k$", COLOR["gate"])
    box(ax, 630, 92, 120, 56, "Ca influx", "$q_k$", COLOR["gate"], lw=3, bold=True, size=15)
    node(ax, 506, 330, "Voltage", "$v_k$, $\\tau_v$", COLOR["v"])


def z_brakes(ax):
    arrow(ax, Z_TO_GATE, COLOR["brake"], width=2.5, dashed=True)
    text(ax, 700, -4, "④ Gate target multiplied by $h(z_{k-1}) = 1/(1 + c_{zm}\\max(z_{k-1}, 0))$", size=13, bold=True, color=COLOR["brake"])
    arrow(ax, Z_TO_V, COLOR["brake"], width=2.5, dashed=True)
    text(ax, 698, 492, "④ $-g_z z_{k-1}$ added to the V equation", size=13, bold=True, color=COLOR["brake"])


COMMON_NOTE = ("k−1: previous frame; k: value computed earlier in the same frame. E = 2 × max of the training-side concentration-mean V in the window (fixed). "
               "$\\theta = s\\,\\ln((1-m_{rest})/m_{rest})$.")


def main_core(ax):
    upstream(ax)
    gate_and_flux(ax)
    accumulate(ax)
    voltage(ax)


# ---- 各モデル ----

def coupled(ax):
    main_core(ax)
    flux_to_v(ax)
    z_brakes(ax)


def one_way(ax):
    main_core(ax)
    cut(ax, FLUX_TO_V, (684, 262), "③ $k_q = 0$", (700, 262))
    arrow(ax, Z_TO_GATE, COLOR["brake"], width=2.5, dashed=True)
    text(ax, 700, -4, "④ Gate target multiplied by $h(z_{k-1}) = 1/(1 + c_{zm}\\max(z_{k-1}, 0))$ (kept)", size=13, bold=True, color=COLOR["brake"])
    cut(ax, Z_TO_V, (698, 470), "④ $g_z = 0$", (712, 492))


def no_flux_drive(ax):
    main_core(ax)
    cut(ax, FLUX_TO_V, (684, 262), "③ $k_q = 0$", (700, 262))
    z_brakes(ax)


DIRECT = polyline((324, 405), (324, 530), (940, 530), (940, 163), (921, 154))


def direct(ax):
    main_core(ax)
    flux_to_v(ax)
    z_brakes(ax)
    added(ax, DIRECT, COLOR["up"])
    text(ax, 632, 552, "⑤ $+(1 - a_z)\\,w_z^{\\top}\\xi_k$ added to the z equation ($w_z$: r values, trained in both stages, init 0)",
         size=13, bold=True, color=COLOR["up"])


V_TO_VBAR = cubic((468, 308), (380, 300), (320, 260), (326, 168))
VBAR_TO_V = polyline((284, 120), (232, 120), (232, 268), (440, 268), (466, 300))


def voltage_brake(ax):
    upstream(ax)
    gate_and_flux(ax)
    accumulate(ax)
    text(ax, 1035, 206, "z: Ca readout only", size=12, color=SUB)
    voltage(ax)
    flux_to_v(ax)
    cut(ax, Z_TO_GATE, (700, 26), None)
    text(ax, 700, -4, "Both brakes from z removed (no $c_{zm}$, $g_z$)", size=13, bold=True, color="#8a3b3b")
    cut(ax, Z_TO_V, (698, 470), None)
    added(ax, V_TO_VBAR, COLOR["brake"])
    node(ax, 330, 120, "Slow V", "$\\bar{v}_k$, $\\tau_n$", COLOR["brake"], size=12, r=46)
    text(ax, 330, 48, "$\\bar{v}_k = a_n \\bar{v}_{k-1} + (1 - a_n)\\,v_k$", bold=True, color=COLOR["brake"])
    text(ax, 330, 64, "($\\bar{v}_0 = 0$)", color=SUB)
    arrow(ax, polyline((377, 120), (458, 120)), COLOR["brake"], width=2.5, dashed=True)
    text(ax, 418, 103, "④'", size=13, bold=True, color=COLOR["brake"])
    text(ax, 128, 176, "④' Gate target times", size=12.5, bold=True, color=COLOR["brake"])
    text(ax, 128, 193, "$h(\\bar{v}_{k-1}) = 1/(1 + c_n\\max(\\bar{v}_{k-1}, 0))$", size=12, color=COLOR["brake"])
    arrow(ax, VBAR_TO_V, COLOR["brake"], width=2.5, dashed=True)
    text(ax, 224, 250, "④' $-g_n \\bar{v}_{k-1}$ into V", size=12.5, bold=True, color=COLOR["brake"], ha="right")
    text(ax, 330, 290, "Lag $\\tau_n$", size=12.5, bold=True, color=COLOR["brake"], ha="right")


def readout_baselines(ax):
    """二段のリザバー（上）と線形フィルタ（下）。どちらも V と Ca を別々のリッジで読み出す。"""
    for y0, label in ((20, "(a) Two-stage reservoir (H6 comparator)"), (300, "(b) Linear filter bank (reference)")):
        text(ax, 14, y0, label, size=15, bold=True, ha="left")
    # (a)
    y = 140
    box(ax, 6, y - 25, 84, 50, "Stimulus", "$u_k$", SUB)
    arrow(ax, polyline((90, y), (128, y)), SUB)
    node(ax, 176, y, "Stage 1", "$x_{S,k}$ (N = 128)", COLOR["up"], size=14, lw=2.5)
    text(ax, 176, y + 70, "Same W, $W_{in}$ as main", size=11, color=SUB)
    text(ax, 176, y + 86, "$\\alpha_S$, input scale", size=11, color=SUB)
    arrow(ax, polyline((222, y), (338, y)), COLOR["up"])
    text(ax, 280, y - 12, "$W_{VS}\\,x_{S,k}$")
    text(ax, 280, y + 20, "same frame", color=SUB)
    node(ax, 386, y, "Stage 2", "$x_{V,k}$ (N = 128)", COLOR["up"], size=14, lw=2.5)
    text(ax, 386, y + 70, "$W_V$, $W_{VS}$: separate draws", size=11, color=SUB)
    text(ax, 386, y + 86, "$\\alpha_V$, coupling scale", size=11, color=SUB)
    readouts(ax, 432, y, "$x_{V,k}$ as is (128-dim)")
    # (b)
    y = 420
    box(ax, 6, y - 25, 84, 50, "Stimulus", "$u_k$", SUB)
    arrow(ax, polyline((90, y), (148, y)), SUB)
    box(ax, 150, y - 45, 280, 90, "16 first-order filters", "$y_{j,k} = a_j y_{j,k-1} + (1 - a_j) u_k$", COLOR["up"], lw=3, bold=True, size=14)
    text(ax, 290, y + 66, "$\\tau_j$ = 0.05–50 s (log-spaced), no randomness", size=11.5, color=SUB)
    readouts(ax, 430, y, "$y_k$ (16-dim)")


def readouts(ax, x0, y, feature):
    """特徴 → V のリッジ・Ca のリッジ → 観測。"""
    text(ax, x0 + 230, y + 84, f"Features: {feature}", size=11.5, color=SUB)
    arrow(ax, polyline((x0, y), (x0 + 60, y), (x0 + 60, y - 38), (x0 + 128, y - 38)), COLOR["up"])
    arrow(ax, polyline((x0 + 60, y), (x0 + 60, y + 38), (x0 + 128, y + 38)), COLOR["up"])
    box(ax, x0 + 130, y - 60, 200, 44, "Ridge $\\hat{V}_k = w_V^{\\top}$ feat.", None, COLOR["v"], lw=2)
    box(ax, x0 + 130, y + 16, 200, 44, "Ridge $\\hat{y}_{C,k} = w_C^{\\top}$ feat.", None, COLOR["ca"], lw=2)
    arrow(ax, polyline((x0 + 330, y - 38), (x0 + 388, y - 38)), COLOR["v"])
    arrow(ax, polyline((x0 + 330, y + 38), (x0 + 388, y + 38)), COLOR["ca"])
    box(ax, x0 + 390, y - 60, 110, 44, "Observed V", None, COLOR["v"])
    box(ax, x0 + 390, y + 16, 110, 44, "Observed Ca $\\hat{y}_C$", None, COLOR["ca"])
    text(ax, x0 + 515, y - 30, "V and Ca solved separately", size=11.5, color=SUB, ha="left")
    text(ax, x0 + 515, y - 12, "No intercept", size=11.5, color=SUB, ha="left")
    text(ax, x0 + 515, y + 6, "β chosen by inner 3 folds", size=11.5, color=SUB, ha="left")
    text(ax, x0 + 515, y + 24, "No gate, influx, stored Ca,", size=11.5, color="#8a3b3b", ha="left")
    text(ax, x0 + 515, y + 42, "or brake", size=11.5, color="#8a3b3b", ha="left")


FIGURES = (
    ("coupled_main", coupled, "1. Main model (coupled V–Ca)", "9 + r",
     [COMMON_NOTE,
      "Fitted coordinates: $\\kappa_q = k_q E$, $\\gamma_z = g_z E\\tau_z$, $\\chi_{zm} = c_{zm} E\\tau_z$. $\\hat{y}_C$ is compared with the target after removing bleaching $\\rho(t - \\bar{t}_{pre})$. ⑤ (PCs → z) is Fig. 4."]),
    ("one_way_h1", one_way, "2. One-way (H1 comparator): $k_q = g_z = 0$", "7 + r",
     [COMMON_NOTE,
      "Both Ca → V paths (③ $k_q$, ④ $g_z$) fixed at 0. Only $c_{zm}$ (Ca closes the gate) is kept, trained in stage 2. V is set by input ① alone."]),
    ("no_flux_drive_h2", no_flux_drive, "3. $k_q = 0$ (H2 comparator)", "8 + r",
     [COMMON_NOTE,
      "Only ③ (influx drives V) is removed. Both ④ paths ($g_z$, $c_{zm}$) are trained in stage 2. Compared metric: error of the $10^{-6}$ peak height (frames 200–239)."]),
    ("direct_path", direct, "4. Direct path (can upstream alone drive Ca?)", "9 + 2r",
     [COMMON_NOTE,
      "Only the z equation differs from main. With $w_z = 0$ it matches main exactly. Penalty: $\\beta\\|w\\|^2 + \\beta\\|w_z\\|^2$."]),
    ("voltage_brake_g5", voltage_brake, "5. G5: brake driven by slow voltage (H5 comparator)", "10 + r (one more than main: $\\tau_n$)",
     [COMMON_NOTE,
      "Only difference from main: the brakes are driven by $\\bar{v}$, not z. Fitted coordinates: $\\gamma_n = g_n$, $\\chi_n = c_n E$. Stage 1 fixes $g_n = c_n = 0$."]),
    ("readout_baselines_h6", readout_baselines, "6. Readout-only comparators: two-stage reservoir (H6) and linear filters", "(a) 128 × 2 (V, Ca) + β; (b) 16 × 2 + β",
     ["(a) $x_{S,k} = (1-\\alpha_S)x_{S,k-1} + \\alpha_S\\tanh(W x_{S,k-1} + W_{in}u_k)$; $x_{V,k} = (1-\\alpha_V)x_{V,k-1} + \\alpha_V\\tanh(W_V x_{V,k-1} + W_{VS}x_{S,k})$.",
      "Weights: $1/d_c^2$ over the 4 concentrations. Refit on the full outer-training set with the chosen β. (b) is deterministic."]),
)


def write_all(folder: str) -> list:
    """全図を folder に SVG・PDF・PNG で書く。返り値：書いた図の名前。"""
    plt = pyplot()
    for name, draw, title, n_coefficients, caption in FIGURES:
        fig, ax = frame(title, n_coefficients, caption)
        draw(ax)
        for ext in ("svg", "pdf", "png"):
            fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=200 if ext == "png" else None, facecolor="white")
        plt.close(fig)
    return [name for name, *_ in FIGURES]


if __name__ == "__main__":
    with run_folder("model_structure_figures_en", "結合モデルと比べる相手の構造図の英語版（共有用・修論用）") as out:
        write_all(out)
