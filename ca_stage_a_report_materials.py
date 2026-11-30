"""Ca 段階 A のレポート用の材料（新しい当てはめ・採点なし。凍結・採点済みのファイルを読むだけ）。

1. v_inheritance.csv：fold ごとに、V の検証の凍結（models.json）から Ca が引き継いだ上流の点と V の係数（腕 A・B・C・D1・D2）。
2. v_link.png：V の検証と Ca 段階 A の接続図（何を引き継ぎ、何を Ca で新たに作るか）。V の方法図と同じ形式。
3. fold_results.png：fold ごとの J_Ca（腕 A・主の行）と ΔJ（直接 − ゲートつき、直接 − 学習平均）。
使い方：python ca_stage_a_report_materials.py <fold_summary.csv>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as vm  # noqa: E402

from awa_vca import ca_data as cd  # noqa: E402
from awa_vca import ca_stage_a_inputs as inp  # noqa: E402
from awa_vca.check_folder import run_folder  # noqa: E402

CONFIG = "configs/ca_stage_a.json"
ARMS = ["A", "B", "C", "D1", "D2"]


# ---------------------------------------------------------------- 1. 引き継いだパラメータ
def inheritance_rows(config: dict) -> pd.DataFrame:
    folders = cd.score_folders(config["frozen"]["fold_1_1_score_folder"], config["frozen"]["score_index"], inp.FOLDS)
    rows = []
    for (s, f) in inp.FOLDS:
        with open(os.path.join(folders[(s, f)], "meta.json")) as fh:
            refit = json.load(fh)["refit_folder"]
        with open(cd.checked_frozen(refit, "models.json")) as fh:
            models = json.load(fh)
        for arm in ARMS:
            phi = models[arm]["phi"]
            rows.append(dict(split_set=s, outer_fold=f, arm=arm, refit_folder=refit, h=phi["h"], alpha=phi["alpha"], input_scale=phi["input_scale"],
                             alpha_s=phi["alpha_s"], alpha_v=phi["alpha_v"], inter_scale=phi["inter_scale"], tau_v=phi["tau_v"],
                             beta_v=phi["beta"], same_upstream_as_a=(phi["h"] == models["A"]["phi"]["h"] and arm != "B")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. 接続図
def v_link(out: str) -> None:
    fig, ax = vm.canvas(182, 128)
    ax.text(2, 2, "V の検証（凍結）と Ca 段階 A の接続", fontsize=vm.TITLE + 0.5, weight="bold", va="top")
    # 左：V の検証
    ax.add_patch(FancyBboxPatch((2, 9), 74, 62, boxstyle="round,pad=0,rounding_size=1.5", facecolor="none", edgecolor=vm.BLUE, linewidth=1.0))
    ax.text(4, 11, "V の検証：fold ごとに外側学習 48 の V で選び・学習・凍結（腕 A の例）", fontsize=vm.SMALL, color=vm.BLUE, weight="bold", va="top")
    cy = 25
    vm.input_box(ax, 5, cy)
    vm.box(ax, 17, cy - 6, 15, 12, "リザバー\n" + r"$x_k$（256）", size=vm.SMALL + 0.3)
    vm.self_loop(ax, 24.5, cy - 6)
    vm.arrow(ax, (12, cy), (17, cy), color=vm.GRAY, label=r"$W_{in}$", label_color=vm.GRAY)
    vm.arrow(ax, (32, cy), (50, cy), color=vm.ORANGE, lw=1.2, label=r"$w_V$", label_color=vm.ORANGE)
    vm.output_box(ax, 50, cy)
    vm.lines(ax, 5, 42, [
        (r"固定：$W$・$W_{in}$（行列 seed 1 個、256 ノード、密度 0.2、$\rho_W$ = 0.9）", vm.GRAY),
        (r"選択 φ（V の内側 3 分割）：$h=(\alpha,$ input_scale$)$ × $\beta_V$", vm.PINK),
        (r"学習（V の外側学習 48）：$w_V$（256 係数、リッジ）", vm.ORANGE),
        (r"凍結：$\hat V$ (5 × 600)・φ・$w_V$（sha256 を台帳に記録）", vm.BLUE),
        ("腕 B・C・D1・D2 も同じ fold で、それぞれの φ・係数を凍結", vm.TEXT),
        (r"（C は $\tau_v$、D1・D2 は非線形の 261・263 係数を含む）", vm.TEXT)], size=vm.SMALL - 0.3, step=3.6)
    # 中：渡すもの
    vm.arrow(ax, (59, cy), (98, 22), color=vm.BLUE, lw=1.2)
    ax.plot([24.5, 24.5, 70], [cy + 6, 36.5, 36.5], color=vm.GRAY, lw=1.0)
    vm.arrow(ax, (70, 36.5), (98, 52), color=vm.GRAY, lw=1.0)
    ax.text(87, 14.5, r"凍結 $\hat V$（5 × 600）", fontsize=vm.SMALL - 0.4, color=vm.BLUE, ha="center")
    ax.text(87, 18, "sha256 で照合", fontsize=vm.SMALL - 0.8, color=vm.GRAY, ha="center")
    ax.text(87, 55.5, r"上流の状態 $x$", fontsize=vm.SMALL - 0.4, color=vm.GRAY, ha="center")
    ax.text(87, 58.8, r"（5 × 600 × 256）", fontsize=vm.SMALL - 0.8, color=vm.GRAY, ha="center")
    ax.text(87, 62, r"$h$ から再生成し", fontsize=vm.SMALL - 0.8, color=vm.GRAY, ha="center")
    ax.text(87, 65.2, "state_sha256 で照合", fontsize=vm.SMALL - 0.8, color=vm.GRAY, ha="center")
    # 右：Ca 段階 A
    ax.add_patch(FancyBboxPatch((98, 9), 82, 62, boxstyle="round,pad=0,rounding_size=1.5", facecolor="none", edgecolor=vm.ORANGE, linewidth=1.0))
    ax.text(100, 11, "Ca 段階 A：同じ fold の外側学習 48 の Ca だけで学習", fontsize=vm.SMALL, color=vm.ORANGE, weight="bold", va="top")
    vm.box(ax, 100, 17, 78, 10, r"V を経由する候補：$\hat V$ → 流入 $J$ → 蓄積 $C$（$\tau_C$）→ $K$（$\tau_K$）→ $\hat F$" + "\n" +
           "線形・整流版・ゲートつき・exp（係数は Ca の外側学習 48 で推定）", edge=vm.BLUE, face=vm.BLUE_FILL, size=vm.SMALL - 0.2)
    vm.box(ax, 100, 47, 78, 10, r"直接 Ca：$x$ → $K$（各列）→ 読み出し $w$ → $\hat F$" + "\n" +
           "（V の段を通らない。β は Ca の内側 3 分割で選ぶ）", edge=vm.GRAY, face=vm.GRAY_FILL, size=vm.SMALL - 0.2)
    vm.lines(ax, 100, 30.5, [
        (r"Ca で新たに作る：$\bar y^{T}$・$d^{T}$（Ca から）、Ca の係数、直接 Ca の $w$・β", vm.ORANGE),
        (r"固定：$\tau_K$（行ごと）", vm.GRAY),
        ("V の係数は学び直さない（内側の V̂ の学び直しも実装せず＝逸脱）", vm.TEXT),
        ("腕：A（主）・B・C・D1・D2（感度）。観測 V・摂動（診断）", vm.TEXT)], size=vm.SMALL - 0.3, step=3.6)
    ax.text(100, 61, "直接 Ca の上流は各腕自身の x（B は後段 128 ノード）。", fontsize=vm.SMALL - 0.5, va="top")
    ax.text(100, 64.5, "C は 20 fold 中 11 fold で A と同じ上流の点。", fontsize=vm.SMALL - 0.5, va="top")
    # 下：表
    y0 = 76
    ax.add_patch(Rectangle((2, y0), 178, 49, facecolor="none", edgecolor="#C8C8C8", linewidth=0.5))
    heads = [("引き継ぐもの（V の検証から）", vm.BLUE), ("Ca で新たに作るもの", vm.ORANGE), ("V と共通の規則", vm.TEXT)]
    cols = [
        ["分割表（同じ 20 fold、外側 48・16、内側 3 分割）", "行列 seed・ノード数・密度・スペクトル半径",
         r"上流の点 $h$（$\alpha$・input_scale。B は $\alpha_S$・$\alpha_V$・inter_scale）", r"V の読み出し $w_V$ と $\beta_V$（$\hat V$ として）",
         r"C の $\tau_v$、D1・D2 の非線形係数（$\hat V$ として）", "観測 V′（基準補正済み、診断の腕だけ）"],
        [r"濃度別平均 $\bar y^{T}_c$ と分母 $d^{T}_c$（Ca から）", r"V → Ca の係数（$a$・$\theta$・$s$・$g$・$\log A$・$\tau_C$）",
         r"直接 Ca の $w$ と β（Ca の内側 3 分割）", r"$\tau_K$ は固定（主 0.4 s、感度 0.2・0.8 s）", "境界（主・広げた版）、開始点 Sobol 16"],
        ["窓 W = 200〜599", r"分母の関数（$\max$(振幅, 刺激前 RMS の中央値)）", r"$J = \frac{1}{5}\sum_c M_c / d_c^2$ の形",
         "分類の規則（15/20・平均・4/5 セット）", "凍結と採点の分離（台帳の照合）"]]
    for i, ((head, color), items) in enumerate(zip(heads, cols)):
        x = 4 + i * 59
        ax.text(x, y0 + 3, head, fontsize=vm.SMALL + 0.2, weight="bold", color=color, va="top")
        vm.lines(ax, x, y0 + 9, [("・" + t, vm.TEXT) for t in items], size=vm.SMALL - 0.7, step=5.6)
    vm.save(fig, out, "v_link")


# ---------------------------------------------------------------- 3. fold ごとの結果
def fold_results(table: pd.DataFrame, out: str) -> None:
    fig, ax = vm.canvas(182, 118)
    ax.axis("off")
    plt = vm.plt
    labels = [f"{s}-{f}" for s, f in zip(table.split_set, table.outer_fold)]
    x = np.arange(len(table)) + 0.4 * (table.split_set.to_numpy() - 1)
    top = fig.add_axes([0.08, 0.56, 0.9, 0.36])
    for name, color, marker in [("train_mean", vm.GRAY, "s"), ("direct", vm.TEXT, "o"), ("gated", vm.ORANGE, "^"), ("linear", vm.PINK, "v")]:
        jp = dict(train_mean="学習平均", direct="直接 Ca", gated="ゲートつき", linear="線形")[name]
        top.scatter(x, table[name], s=14, color=color, marker=marker, label=jp, zorder=3)
    top.set_ylabel(r"$J_{Ca}$（腕 A・主の行）")
    top.set_xticks(x, labels, fontsize=vm.SMALL - 0.8)
    top.legend(fontsize=vm.SMALL - 0.6, ncol=4, loc="upper left", frameon=False)
    top.set_title("a　fold ごとの取り置き誤差 J_Ca（値が小さいほど良い）", fontsize=vm.BODY, loc="left")
    bottom = fig.add_axes([0.08, 0.1, 0.9, 0.34])
    d = table.delta_direct_gated.to_numpy()
    colors = [vm.TEXT if v < 0 else vm.ORANGE for v in d]
    bottom.bar(x - 0.18, d, width=0.36, color=colors, label="直接 − ゲートつき")
    bottom.bar(x + 0.18, table.delta_direct_train_mean, width=0.36, color=vm.GRAY, label="直接 − 学習平均")
    bottom.axhline(0, color=vm.TEXT, lw=0.6)
    for xi, end in zip(x, table.beta_at_grid_end):
        if end:
            bottom.text(xi, bottom.get_ylim()[1] * 0.92, "β端", fontsize=vm.SMALL - 1.4, ha="center", color=vm.PINK)
    bottom.set_ylabel(r"$\Delta J_{Ca}$（負＝直接が低い）")
    bottom.set_xticks(x, labels, fontsize=vm.SMALL - 0.8)
    bottom.set_xlabel("fold（分割セット − 外側 fold）")
    bottom.legend(fontsize=vm.SMALL - 0.6, ncol=2, loc="lower left", frameon=False)
    bottom.set_title("b　ΔJ（黒＝直接が低い、橙＝ゲートつきが低い）。β端＝直接 Ca の β が格子の下端 10⁻¹²", fontsize=vm.BODY, loc="left")
    for a in (top, bottom):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=vm.SMALL - 0.6)
    vm.save(fig, out, "fold_results")


def main(argv: list) -> int:
    if len(argv) != 2:
        raise ValueError("使い方: python ca_stage_a_report_materials.py <fold_summary.csv>")
    with open(CONFIG) as f:
        config = json.load(f)
    table = pd.read_csv(argv[1])
    inheritance = inheritance_rows(config)
    with run_folder("ca_stage_a_report_materials", f"Ca 段階 A のレポート用の材料（V からの引き継ぎの表・接続図・fold ごとの結果の図。{argv[1]} を読む）") as out:
        vm.setup()
        vm.plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
        inheritance.to_csv(os.path.join(out, "v_inheritance.csv"), index=False)
        v_link(out)
        fold_results(table, out)
        a = inheritance[inheritance.arm == "A"]
        c_same = int(inheritance[(inheritance.arm == "C")].same_upstream_as_a.sum())
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("# Ca 段階 A のレポート用の材料\n\n- `v_inheritance.csv`：fold ごとの、V の凍結から引き継いだ上流の点と係数（腕 A〜D2）。\n"
                    "- `v_link.png`：接続図。`fold_results.png`：fold ごとの結果。\n"
                    f"- 腕 A の上流の点：α {a.alpha.min():.3g}〜{a.alpha.max():.3g}、input_scale {a.input_scale.min():.3g}〜{a.input_scale.max():.3g}、"
                    f"β_V 10^{np.log10(a.beta_v.min()):.1f}〜10^{np.log10(a.beta_v.max()):.1f}。C が A と同じ上流の点の fold：{c_same}/20。\n")
        print(inheritance[inheritance.arm.isin(["A", "C"])][["split_set", "outer_fold", "arm", "h", "alpha", "input_scale", "tau_v", "beta_v", "same_upstream_as_a"]].to_string(index=False))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
