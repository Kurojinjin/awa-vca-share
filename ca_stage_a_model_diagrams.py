"""Ca 段階 A の 5 候補（直接 Ca・線形・整流版・ゲートつき・exp）の構造の模式図（データ・当てはめなし）。

式（awa_vca/direct_ca.py・linear_drive.py・exp_drive.py・calcium.py・ca_stage_a.py）：
    直接 Ca：    F̂ = K[x w]，w はリッジ（β は内側 3 分割で選ぶ）。V̂ を使わない。
    線形：      J = a V̂
    整流版：    J = a max(V̂, 0)
    ゲートつき：J = g sigmoid((V̂ − θ)/s)
    exp：       J = exp(log A + V̂/s)
    共通：      C[k] = aC C[k−1] + τC (1 − aC) J[k]（dC/dt = −C/τC + J），y = K[C]（1 次ローパス τK），F̂ = y − y_rest
図の中の J(V̂) の曲線は形を示すための例示の値で、当てはめた値ではない。
使い方：python ca_stage_a_model_diagrams.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from awa_vca.check_folder import run_folder

FOOTER = ("Schematic only. Curves in the J(V) insets use illustrative parameter values, not fitted values. "
          "Main row: tau_K = 0.4 s (sensitivity rows 0.2 and 0.8 s). Loss: J_Ca over frames 200-599, normalized by d_c^2.")
BOX = dict(boxstyle="round,pad=0.02,rounding_size=0.02", lw=1.2)
COLORS = dict(direct="tab:blue", linear="tab:green", linear_relu="tab:olive", gated="tab:red", exp="tab:purple", shared="0.85", frozen="0.93")


def box(ax, x, y, w, h, text, face, fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=face, edgecolor="0.25", **BOX))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return (x, y, w, h)


def arrow(ax, a, b, color="0.25"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2, color=color))


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def inset_curve(fig, rect, v, j, color, title):
    ax = fig.add_axes(rect)
    ax.plot(v, j, color=color, lw=2)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("V-hat", fontsize=7, labelpad=1)
    ax.set_ylabel("J", fontsize=7, labelpad=1)
    ax.set_title(title, fontsize=7, pad=2)


def influx_curves() -> dict:
    """例示の J(V̂)。V̂ (%ΔF/F0 の V の尺度) は −2〜6（主の θ_g の境界の範囲）。"""
    v = np.linspace(-2, 6, 300)
    return dict(linear=(v, 0.5 * v, "J = a V"), linear_relu=(v, 0.5 * np.maximum(v, 0), "J = a max(V, 0)"),
                gated=(v, 1 / (1 + np.exp(-(v - 2) / 0.6)), "J = g sigmoid((V - theta)/s)"),
                exp=(v, np.exp(-3 + v / 1.2), "J = exp(log A + V/s)"))


def draw(path: str) -> None:
    fig = plt.figure(figsize=(17, 12.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 12.5)
    ax.axis("off")
    ax.text(8.5, 12.15, "Ca candidates in stage A: structure", ha="center", fontsize=14, weight="bold")

    # 共通の上流（凍結）
    u = box(ax, 0.3, 10.3, 1.6, 0.9, "odor stimulus\nu(t)", COLORS["shared"])
    res = box(ax, 2.4, 10.3, 2.6, 0.9, "reservoir (fixed matrices,\nupstream point h of the arm)", COLORS["frozen"])
    vro = box(ax, 5.6, 10.3, 2.6, 0.9, "V readout (frozen,\nV validation; arm A main)", COLORS["frozen"])
    vhat = box(ax, 8.8, 10.3, 1.4, 0.9, "V-hat(t)", COLORS["shared"])
    arrow(ax, right(u), left(res))
    arrow(ax, right(res), left(vro))
    arrow(ax, right(vro), left(vhat))
    ax.text(10.5, 10.75, "Upstream is frozen (not refit for Ca). Arms A (main), B, C, D1, D2 differ in V model / upstream point.\n"
            "Diagnostic arms replace V-hat with observed V or perturbed V-hat (amplitude x0.8, x1.2; delay +-0.5 s).",
            fontsize=8, va="center")

    # 直接 Ca
    y0 = 8.3
    ax.text(0.3, y0 + 1.15, "direct Ca (no V stage)", fontsize=11, weight="bold", color=COLORS["direct"])
    x = box(ax, 0.3, y0, 2.2, 0.9, "reservoir state\nx(t)  (T x P)", COLORS["frozen"])
    kx = box(ax, 3.1, y0, 2.6, 0.9, "K on each column\nZ = K[x], tau_K", "white")
    w = box(ax, 6.3, y0, 3.2, 0.9, "linear readout  Z w\nridge, beta from inner 3-fold CV\n(grid 1e-12 .. 1e5)", "white", 8.5)
    out = box(ax, 10.1, y0, 1.9, 0.9, "F-hat_Ca(t)", "white")
    arrow(ax, (3.7, 10.3), (1.4, y0 + 0.9), COLORS["direct"])
    arrow(ax, right(x), left(kx), COLORS["direct"])
    arrow(ax, right(kx), left(w), COLORS["direct"])
    arrow(ax, right(w), left(out), COLORS["direct"])
    ax.text(12.3, y0 + 0.45, "F-hat = K[x w] = Z w, no intercept; 0 before the stimulus.\n"
            "Free: w (P weights, linear). Does not take V-hat as input.\nUses each arm's own upstream state x.", fontsize=8, va="center")

    # V を経由する 4 候補
    rows = [("linear", "J = a V-hat", "a >= 0, tau_C"), ("linear_relu", "J = a max(V-hat, 0)", "a >= 0, tau_C"),
            ("gated", "J = g sigmoid((V-hat - theta)/s)", "theta, s, g, tau_C"), ("exp", "J = exp(log A + V-hat/s)", "log A, s, tau_C")]
    names = dict(linear="linear", linear_relu="linear, rectified (linear_relu)", gated="gated", exp="exp")
    curves = influx_curves()
    for i, (name, influx, free) in enumerate(rows):
        y = 6.3 - 1.75 * i
        c = COLORS[name]
        ax.text(0.3, y + 1.15, names[name] + "  (V-hat -> Ca)", fontsize=11, weight="bold", color=c)
        vin = box(ax, 0.3, y, 1.4, 0.9, "V-hat(t)", COLORS["shared"])
        j = box(ax, 2.3, y, 3.4, 0.9, "influx\n" + influx, "white", 8.5)
        acc = box(ax, 6.3, y, 3.2, 0.9, "accumulation / removal\ndC/dt = -C/tau_C + J", "white", 8.5)
        k = box(ax, 10.1, y, 2.2, 0.9, "observation filter K\n1st-order low-pass, tau_K", "white", 8)
        out = box(ax, 12.9, y, 1.7, 0.9, "F-hat_Ca(t)\n= y - y_rest", "white", 8.5)
        for a_, b_ in [(vin, j), (j, acc), (acc, k), (k, out)]:
            arrow(ax, right(a_), left(b_), c)
        ax.text(2.3, y - 0.22, f"free: {free}   (tau_K fixed per row)", fontsize=7.5, color="0.3")
        v, jv, title = curves[name]
        inset_curve(fig, [14.95 / 17, (y + 0.05) / 12.5, 1.7 / 17, 0.95 / 12.5], v, jv, c, title)

    ax.text(0.3, 0.55, "Rest state: V-hat = 0 gives the baseline (linear: 0; gated: tau_C g sigmoid(-theta/s); exp: tau_C A); "
            "F-hat is measured from it. C and J are latent quantities (arbitrary units).", fontsize=8)
    ax.text(0.3, 0.2, FOOTER, fontsize=8, color="0.3")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    with run_folder("ca_stage_a_model_diagrams", "段階 A の Ca の 5 候補の構造の模式図（データ・当てはめなし。図の文言は英語）") as out:
        path = os.path.join(out, "ca_candidates_structure.png")
        draw(path)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# 段階 A の Ca の候補の構造の模式図\n\n"
                    "- 図：`ca_candidates_structure.png`（直接 Ca・線形・整流版・ゲートつき・exp）。データは読まず、当てはめもしない。\n"
                    "- 式の出典：`awa_vca/direct_ca.py`・`direct_ca_inner.py`・`linear_drive.py`・`exp_drive.py`・`calcium.py`・`ca_stage_a.py`・`ca_prior_sensitivity.py`。\n"
                    "- 右の J(V̂) の小さな図は、形を示すための例示の値で、当てはめた値ではない。\n")
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
