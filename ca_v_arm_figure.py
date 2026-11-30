"""V の各構造（腕 A・B・C・D1・D2）に、Ca 段階 A で Ca をどう付けたかの図（計算なし、データは読まない）。

上段の各パネル：V の構造（figures/v_method/make_method_figures.py の図 1 のパネルをそのまま描く）。
下段の各パネル：その腕に付けた Ca。
  ・V を経由する 4 候補（線形・整流版・ゲートつき・exp）は、その腕の凍結 V̂ を入力にする（C・D1・D2 では V̂ = v。m・r は渡さない）。
  ・直接 Ca は、その腕自身の上流の状態 x を入力にする（A・C・D1・D2 は単段 256 ノード、B は後段 x^V の 128 ノード）。
  ・Ca は V に戻らない（帰還なし）。V の係数は凍結のまま学び直さない。
出典：awa_vca/ca_stage_a_inputs.py（upstream_states・single_arm_states・two_stage_arm_states）、awa_vca/ca_stage_a.py（arm_inputs）。
使い方：python ca_v_arm_figure.py
"""
import os
import sys

from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as vm  # noqa: E402

from awa_vca.check_folder import run_folder  # noqa: E402

PW, PH, GAP = vm.PW, vm.PH, 3.0
CA_H = 36.0
CELL_H = PH + CA_H + 1
ARMS = {
    "A": dict(draw=vm.panel_a, v="$\\hat V = w_V^\\top x$（256 ノードの読み出し）", x="$x$（同じ 256 ノード）",
              note="V̂ と直接 Ca が、同じ状態 x から読み出す"),
    "B": dict(draw=vm.panel_b, v="$\\hat V = w_V^\\top x^V$（後段 128 の読み出し）", x="$x^V$（後段 128。前段は使わない）",
              note="直接 Ca も後段の状態だけを読む"),
    "C": dict(draw=vm.panel_c, v="$\\hat V = v$（受動電位）", x="$x$（C 自身の $h$、256 ノード）",
              note="11/20 fold で A と同じ上流の点。v は Ca に渡すが、x̃ は使わない"),
    "D1": dict(draw=vm.panel_d1, v="$\\hat V = v$（$m$ は渡さない）", x="$x$（D1 自身の $h$、256 ノード）",
               note="Ca は v だけを見る。m は V の中の状態のまま"),
    "D2": dict(draw=vm.panel_d2, v="$\\hat V = v$（$m$・$r$ は渡さない）", x="$x$（D2 自身の $h$、256 ノード）",
               note="Ca は v だけを見る。m・r は V の中の状態のまま"),
}


def ca_panel(ax, x0, y0, arm: str, spec: dict):
    """腕に付けた Ca（V を経由する 4 候補と直接 Ca）。"""
    ax.add_patch(Rectangle((x0, y0), PW, CA_H, facecolor=vm.ORANGE_FILL, edgecolor=vm.ORANGE, linewidth=0.6, alpha=0.35))
    ax.text(x0 + 1.5, y0 + 1.5, f"腕 {arm} に付けた Ca", fontsize=vm.BODY, weight="bold", va="top", color=vm.ORANGE)
    # 1 段目：V を経由する 4 候補
    cy = y0 + 11
    vm.box(ax, x0 + 2, cy - 3.5, 8, 7, r"$\hat V_k$", edge=vm.BLUE, face=vm.BLUE_FILL, lw=1.1)
    vm.arrow(ax, (x0 + 10, cy), (x0 + 15.5, cy), color=vm.ORANGE, lw=1.1)
    ax.text(x0 + 18, cy, r"$J_k$", ha="center", va="center", fontsize=vm.BODY)
    vm.state(ax, x0 + 27, cy, 3.0, r"$C$", "other")
    vm.arrow(ax, (x0 + 20.3, cy), (x0 + 24, cy))
    vm.state(ax, x0 + 36, cy, 3.0, r"$y$", "other")
    vm.arrow(ax, (x0 + 30, cy), (x0 + 33, cy))
    vm.box(ax, x0 + 45, cy - 3.5, 8, 7, r"$\hat F_k$", edge=vm.BLACK, face="white", lw=1.2)
    vm.arrow(ax, (x0 + 39, cy), (x0 + 45, cy))
    ax.text(x0 + 2, cy + 4.6, "V を経由する 4 候補：" + spec["v"], fontsize=vm.SMALL - 0.9, va="top")
    # 2 段目：直接 Ca
    cy2 = y0 + 25
    vm.box(ax, x0 + 2, cy2 - 3.5, 12, 7, r"$x_k$", size=vm.SMALL)
    vm.box(ax, x0 + 20, cy2 - 3.5, 11, 7, r"$K$（各列）", size=vm.SMALL - 0.4)
    vm.arrow(ax, (x0 + 14, cy2), (x0 + 20, cy2), color=vm.GRAY)
    vm.box(ax, x0 + 45, cy2 - 3.5, 8, 7, r"$\hat F_k$", edge=vm.BLACK, face="white", lw=1.2)
    vm.arrow(ax, (x0 + 31, cy2), (x0 + 45, cy2), color=vm.ORANGE, lw=1.1, label=r"$w$", label_color=vm.ORANGE)
    ax.text(x0 + 2, cy2 + 4.4, "直接 Ca：" + spec["x"], fontsize=vm.SMALL - 0.9, va="top")
    ax.text(x0 + 2, cy2 + 7.6, spec["note"], fontsize=vm.SMALL - 1.0, va="top", color=vm.GRAY)


def legend(ax, x0, y0):
    ax.add_patch(Rectangle((x0, y0), PW, CELL_H, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
    ax.text(x0 + 1.5, y0 + 1.8, "Ca の付け方（全腕で共通）", fontsize=vm.TITLE, weight="bold", va="top")
    vm.lines(ax, x0 + 2, y0 + 10, [
        ("V の構造（上段）は、V の検証で fold ごとに凍結", vm.TEXT),
        ("したもの。Ca のためには学び直さない。", vm.TEXT),
        ("", vm.TEXT),
        (r"V を経由する 4 候補は、その腕の出力 $\hat V$ だけを入力にする。", vm.BLUE),
        (r"C・D1・D2 では $\hat V = v$ で、$m$・$r$ は Ca に渡さない。", vm.BLUE),
        (r"流入 $J$ の形（線形・整流版・ゲートつき・exp）と、", vm.BLUE),
        (r"$\tau_C$ などの係数は、Ca の外側学習 48 で推定する。", vm.BLUE),
        ("", vm.TEXT),
        (r"直接 Ca は、その腕自身の上流の状態 $x$ を読む", vm.GRAY),
        ("（V の段を通らない）。", vm.GRAY),
        (r"B は後段 $x^V$（128）、他は単段 256 ノード。", vm.GRAY),
        ("β は Ca の内側 3 分割で選ぶ。", vm.GRAY),
        ("", vm.TEXT),
        ("Ca は V に戻らない（帰還なし）。Ca → V は段階 B の問い。", vm.TEXT),
        ("", vm.TEXT),
        ("分類（直接 − ゲートつき）は腕 A だけ。", vm.TEXT),
        ("B・C・D1・D2 は感度（検出力を確かめていない）。", vm.TEXT),
        ("E（遅延入力）は Ca の腕に入れていない", vm.GRAY),
        ("（理由は計画書に記載なし）。", vm.GRAY),
        ("", vm.TEXT),
        ("診断の腕（観測 V・摂動）は、腕 A の V̂ を置き換え、", vm.TEXT),
        ("直接 Ca は腕 A の x を共有する。", vm.TEXT)], size=vm.SMALL - 0.6, step=3.6)


def figure(out: str) -> None:
    vm.setup()
    fig, ax = vm.canvas(3 * PW + 2 * GAP + 2, 2 * CELL_H + GAP + 2)
    cells = [("A", 0, 0), ("B", 1, 0), ("C", 2, 0), ("D1", 0, 1), ("D2", 1, 1)]
    for arm, col, row in cells:
        x0, y0 = 1 + col * (PW + GAP), 1 + row * (CELL_H + GAP)
        ARMS[arm]["draw"](ax, x0, y0)
        ca_panel(ax, x0, y0 + PH + 1, arm, ARMS[arm])
    legend(ax, 1 + 2 * (PW + GAP), 1 + CELL_H + GAP)
    vm.save(fig, out, "ca_v_arms")


def main() -> int:
    with run_folder("ca_v_arm_figure", "V の各構造（腕 A〜D2）に Ca をどう付けたかの図（計算なし、データは読まない）") as out:
        figure(out)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# V の各構造に付けた Ca の図\n\n- 図：`ca_v_arms.png`（300 dpi）・`.svg`・`.pdf`。上段は V の方法図の図 1 のパネル、下段はその腕に付けた Ca。\n"
                    "- 出典：`awa_vca/ca_stage_a_inputs.py`（upstream_states）、`awa_vca/ca_stage_a.py`（arm_inputs）。計算なし。\n")
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
