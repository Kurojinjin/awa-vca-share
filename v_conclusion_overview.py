"""V の記録単位 CV（20 fold）の比較構成と、結果から言える範囲の概観図（2026-11-25、利用者の依頼）。

保存済みの CSV だけを読む。新しい学習・探索・CV・再採点・検定はしない。計算するのは、保存値の件数の読み出しと、
学習平均との差の濃度別の寄与（reference_difference_by_concentration.csv の delta_q/5 の fold 平均）だけ。
図の数値は、依頼文の照合値（EXPECTED）と保存 CSV の両方に一致することを確かめてから描く（不一致なら止まる）。

入力（読み込みのみ）：
- 集計 115611：primary_common_fold_summary.csv、primary_reference_counts.csv、reference_difference_by_concentration.csv、denominators_by_fold.csv
- 図表 140450：paired_summary.csv、worse_than_zero_counts.csv、representative_kinds.csv
- 補足 115746：special_rates_by_prediction.csv
描画の部品・色は figures/v_method/make_method_figures.py（方法図）を使う。

使い方：python v_conclusion_overview.py <集計の結果フォルダ> <補足の結果フォルダ> <図表の結果フォルダ>
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "v_method"))
import make_method_figures as base  # noqa: E402  （描画の部品だけ。import では描画・保存をしない）
from matplotlib.patches import Rectangle  # noqa: E402

from awa_vca import data  # noqa: E402
from awa_vca.check_folder import run_folder  # noqa: E402

PURPOSE = "V の記録単位 CV（20 fold）の比較構成と、結果から言える範囲の概観図（保存済みの CSV だけを読む）"
MAIN5 = ("A", "B", "C", "D1", "D2")
FORMER, LATTER, TIE_FACE = "#8FA3BF", "#D9C28F", "white"     # 帯の色（優劣の意味を持たせない 2 色）
S, XS, TINY = 6.0, 5.5, 5.0                                  # 文字の大きさ（pt）

# 図に描く比較（番号、前者、後者、区画）。順は設計上の順で、得点順ではない。
COMPARISONS = [
    (1, "A", "B", "axis1"), (2, "A", "E", "axis1"),
    (3, "A", "C", "axis2"), (4, "C", "D1", "axis2"), (5, "D1", "D2", "axis2"), (6, "C", "D2", "axis2"),
    (7, "A", "A_aux", "search"), (8, "C", "C_aux", "search"), (9, "D1", "A_aux", "search"), (10, "D1", "C_aux", "search"),
    (11, "D2", "A_aux", "search"), (12, "D2", "C_aux", "search"),
    (13, "D1", "D1_sens", "adoption"), (14, "D2", "D2_sens", "adoption"),
]
# 依頼文の照合値（前者が低い、引き分け、後者が低い、平均差：None は照合しない）
EXPECTED = {
    ("A", "B"): (10, 0, 10, None), ("A", "E"): (15, 0, 5, -0.146), ("A", "C"): (12, 0, 8, -0.003),
    ("C", "D1"): (14, 0, 6, -0.029), ("D1", "D2"): (8, 1, 11, 0.020), ("C", "D2"): (12, 0, 8, -0.009),
    ("A", "A_aux"): (20, 0, 0, None), ("C", "C_aux"): (20, 0, 0, None),
    ("D1", "D1_sens"): (7, 5, 8, None), ("D2", "D2_sens"): (9, 3, 8, None),
}
INPUTS = {
    "aggregate": ("primary_common_fold_summary.csv", "primary_reference_counts.csv", "reference_difference_by_concentration.csv",
                  "denominators_by_fold.csv", "scores_by_fold.csv"),
    "figures": ("paired_summary.csv", "worse_than_zero_counts.csv", "representative_kinds.csv"),
    "supplement": ("special_rates_by_prediction.csv",),
}


# ================================================================ 数値の読み出しと照合
def read_tables(folders: dict) -> dict:
    tables = {}
    for key, names in INPUTS.items():
        for name in names:
            table = pd.read_csv(os.path.join(folders[key], name))
            if table.empty:
                raise ValueError(f"空の表: {folders[key]}/{name}")
            tables[name] = table
    return tables


def comparison_rows(t: dict) -> pd.DataFrame:
    """各比較の件数と平均差（140450 の paired_summary）。115611 の集計とも照合する。"""
    paired = t["paired_summary.csv"].set_index("label")
    stored = t["primary_common_fold_summary.csv"]
    stored = stored[(stored.group == "全モデル") & (stored.metric == "j_out")].set_index(["model_a", "model_b"])
    rows = []
    for number, a, b, block in COMPARISONS:
        r = paired.loc[f"{a} − {b}"]
        counts = (int(r.n_former_lower), int(r.n_tie), int(r.n_latter_lower))
        if sum(counts) != 20:
            raise ValueError(f"{a}−{b}：件数の和が 20 でない {counts}")
        if int(stored.loc[(a, b), "n_a_lower"]) != counts[0] or abs(stored.loc[(a, b), "mean_delta"] - r.mean_delta_fold) > 1e-12:
            raise ValueError(f"{a}−{b}：140450 と 115611 の値が一致しない")
        if (a, b) in EXPECTED:
            exp_counts, exp_mean = EXPECTED[(a, b)][:3], EXPECTED[(a, b)][3]
            if counts != exp_counts or (exp_mean is not None and round(r.mean_delta_fold, 3) != exp_mean):
                raise ValueError(f"{a}−{b}：依頼文の照合値と保存値が違う（保存 {counts}、{r.mean_delta_fold:.4f}）")
        rows.append(dict(number=number, former=a, latter=b, block=block, n_former_lower=counts[0], n_tie=counts[1],
                         n_latter_lower=counts[2], mean_delta=r.mean_delta_fold))
    return pd.DataFrame(rows)


def reference_summary(t: dict) -> dict:
    """参照との比較の件数と、学習平均との差の濃度別の寄与。"""
    counts = t["primary_reference_counts.csv"]
    counts = counts[counts.metric == "j_out"].set_index(["model", "reference"]).n_lower
    zero = {m: int(counts[(m, "ref_zero")]) for m in MAIN5 + ("E",)}
    train = {m: int(counts[(m, "ref_train_mean")]) for m in MAIN5 + ("E",)}
    if any(zero[m] != 20 for m in MAIN5) or not all(18 <= train[m] <= 20 for m in MAIN5):
        raise ValueError(f"参照の件数が依頼文と違う: 予測 0 {zero}、学習平均 {train}")
    by_conc = t["reference_difference_by_concentration.csv"]
    by_conc = by_conc[(by_conc.reference == "ref_train_mean") & by_conc.model.isin(MAIN5 + ("E",))]
    contrib = by_conc.assign(contribution=by_conc.delta_q / 5).groupby(["model", "log10_concentration"]).contribution.mean().unstack()
    contrib["total"] = contrib.sum(axis=1)
    contrib["share_minus9"] = contrib[-9] / contrib["total"]
    worse = t["worse_than_zero_counts.csv"]
    worse9 = worse[(worse.log10_concentration == -9)].set_index("model").n_worse_than_zero
    floor = t["denominators_by_fold.csv"]
    floor9 = int(floor[floor.log10_concentration == -9].floor_active.sum())
    floor_other = int(floor[floor.log10_concentration != -9].floor_active.sum())
    scores = t["scores_by_fold.csv"]
    scores = scores[scores.model.isin(MAIN5 + ("E",))]
    total = scores.groupby(["fold", "model"]).q.sum()
    minus9 = scores[scores.log10_concentration == -9].set_index(["fold", "model"]).q
    share = (minus9 / total).groupby("model").median()          # J_out に占める 10⁻⁹ の Q の割合の fold 中央値
    return dict(zero=zero, train=train, contribution=contrib, share_jout=share, worse9={m: int(worse9[m]) for m in MAIN5 + ("E",)},
                floor9=floor9, floor_other=floor_other)


# ================================================================ 描画の部品
def text(ax, x, y, s, size=S, color=base.TEXT, ha="left", va="top", weight="normal", style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, style=style, linespacing=1.3)


def model(ax, x, y, name, w=13.0, h=6.0, kind="plain", ls="-"):
    """モデルの箱。kind = "plain"（明示の v なし：灰）か "voltage"（明示の v：青）。方法図と同じ色。"""
    edge, face = (base.BLUE, base.BLUE_FILL) if kind == "voltage" else (base.GRAY, base.GRAY_FILL)
    base.box(ax, x, y, w, h, name, edge=edge, face=face, size=S + 0.5, weight="bold", ls=ls)


def addition(ax, x1, x2, y, label):
    """構造の追加：実線の片矢印。"""
    base.arrow(ax, (x1, y), (x2, y), lw=0.9, label=label, label_at=((x1 + x2) / 2, y - 2.2), size=XS)


def comparison(ax, p, q, number, rad=0.0, at=None):
    """比較の対応：破線の両矢印と番号。"""
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<|-|>", color="#555555", lw=0.6, linestyle=(0, (2.5, 1.5)),
                                                    mutation_scale=5, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    at = at or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    badge(ax, at[0], at[1], number)


def badge(ax, x, y, number):
    ax.text(x, y, str(number), fontsize=TINY, ha="center", va="center", color="white", weight="bold",
            bbox=dict(boxstyle="circle,pad=0.18", facecolor="#555555", edgecolor="none"))


def frame(ax, x, y, w, h, label, title):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor="#B0B0B0", linewidth=0.6))
    text(ax, x + 1.5, y + 1.3, label, size=base.TITLE + 1, weight="bold")
    text(ax, x + 7.5, y + 1.7, title, size=base.TITLE, weight="bold")


def section_label(ax, x, y, s):
    text(ax, x, y, s, size=S + 0.3, weight="bold", color="#333333")


def divider(ax, x, w, y):
    ax.plot([x, x + w], [y, y], color="#D0D0D0", lw=0.5)


def fold_bar(ax, x, y, w, h, row):
    """20 fold を 前者が低い／引き分け／後者が低い に分けた帯。"""
    unit = w / 20
    segments = [(row.n_former_lower, FORMER, None, f"{row.former} {row.n_former_lower}"),
                (row.n_tie, TIE_FACE, "////", f"引分 {row.n_tie}"),
                (row.n_latter_lower, LATTER, None, f"{row.latter} {row.n_latter_lower}")]
    left = x
    for n, face, hatch, label in segments:
        if n == 0:
            continue
        ax.add_patch(Rectangle((left, y), n * unit, h, facecolor=face, edgecolor="#777777", linewidth=0.4, hatch=hatch))
        short = n * unit < 7.5
        ax.text(left + n * unit / 2, y + h / 2, str(n) if short else label, fontsize=XS if not short else TINY, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3) if hatch else None)
        left += n * unit
    ax.plot([x + w / 2, x + w / 2], [y - 0.6, y + h + 0.6], color="#333333", lw=0.4, ls=(0, (1, 1)))


# ================================================================ 図の各部
W, H = 284.0, 201.0
PANEL_TOP, PANEL_BOTTOM = 33.0, 172.0
ROWS = {"refs": (41.0, 70.0), "axis1": (71.0, 94.0), "axis2": (95.0, 127.0), "search": (128.0, 157.0), "adoption": (158.0, 171.0)}
AX, BX, CX = 3.0, 101.0, 194.0
AW, BW, CW = 95.0, 90.0, 87.0


def header(ax):
    text(ax, 3, 2.5, "V 応答モデルの比較構成と、結果から得られる結論の範囲", size=base.TITLE + 2.5, weight="bold")
    base.box(ax, 3, 10.5, W - 6, 9.5, "", edge="#9A9A9A", face="white", lw=0.6)
    text(ax, 5, 11.6, "検証条件", size=S + 0.3, weight="bold")
    text(ax, 20, 11.6, "V 単独・64 記録（Fig1D、N2）・既知の 5 濃度（10⁻⁹〜10⁻⁵）。評価の相手：取り置いた記録の濃度別平均波形（窓 200〜599 フレーム）。"
                       "入れ子の記録単位 CV：外側 4 fold × 分割セット 5 ＝ 20 fold。", size=S)
    text(ax, 20, 15.6, "上流の行列 seed は 1 個。全 20 fold で選択・再学習が完了（240/240 行を採点）。主の指標 J_out = 濃度別の正規化 MSE の 5 濃度平均。", size=S)
    base.box(ax, 3, 21.5, W - 6, 8.5, "", edge="#9A9A9A", face="#F4F4F4", lw=0.6)
    text(ax, 5, 22.6, "確かめていないこと", size=S + 0.3, weight="bold")
    text(ax, 31, 22.6, "未知の濃度への外挿ではない（評価も既知の 5 濃度）。未知の個体への汎化は確かめていない（個体 ID が無く、同じ個体の記録が学習と評価に分かれうる）。", size=S)
    text(ax, 31, 26.2, "20 fold は独立な 20 標本ではない（同じ 64 記録の反復分割）。完全に未見のデータでの確認実験ではない（全記録を過去に解析、fold (1,1) は事前に開封）。", size=S)


def panel_a(ax):
    frame(ax, AX, PANEL_TOP, AW, PANEL_BOTTOM - PANEL_TOP, "A", "何を比較したか")
    x0 = AX + 2
    # 参照
    y0 = ROWS["refs"][0]
    section_label(ax, x0, y0, "参照（全モデルの評価基準。モデルの発展系列ではない）")
    base.box(ax, x0 + 2, y0 + 6, 26, 6, "予測 0", edge=base.BLACK, face="white", ls="--", size=S + 0.3)
    base.box(ax, x0 + 32, y0 + 6, 36, 6, "学習集合の濃度別平均", edge=base.BLACK, face="white", ls="--", size=S + 0.3)
    text(ax, x0 + 2, y0 + 15, "主 6 モデル A・B・C・D1・D2・E の J_out を、それぞれ同じ fold の参照と比べる。", size=XS)
    divider(ax, AX, AW, ROWS["axis1"][0] - 0.5)
    # 軸 1
    y0 = ROWS["axis1"][0]
    section_label(ax, x0, y0, "軸 1：上流の時間履歴表現（読み出しはどれもリッジ）")
    yb = y0 + 5
    model(ax, x0 + 4, yb, "B")
    model(ax, x0 + 36, yb, "A")
    model(ax, x0 + 68, yb, "E")
    comparison(ax, (x0 + 17.3, yb + 3), (x0 + 35.7, yb + 3), 1)
    comparison(ax, (x0 + 49.3, yb + 3), (x0 + 67.7, yb + 3), 2)
    text(ax, x0 + 2, yb + 7.5, "A：単段リザバー 256 ノード。B：二段 128 → 128（計 256）だが、読み出す特徴は後段の 128\n"
                              "　→ 総ノード数は同じでも、同じ容量とは呼ばない。\n"
                              "E：入力の遅延 400 特徴（リザバーなし）。入力は濃度で振幅だけが違うステップなので、\n"
                              "　予測は全濃度で共通の波形の振幅倍に限られる（式から決まる制約）。", size=XS)
    divider(ax, AX, AW, ROWS["axis2"][0] - 0.5)
    # 軸 2
    y0 = ROWS["axis2"][0]
    section_label(ax, x0, y0, "軸 2：下流の電位動態（実線の片矢印＝構造の追加）")
    yb = y0 + 7
    xs = [x0 + 3, x0 + 26, x0 + 49, x0 + 72]
    for x, name, kind in zip(xs, ("A", "C", "D1", "D2"), ("plain", "voltage", "voltage", "voltage")):
        model(ax, x, yb, name, w=15, kind=kind)
    for i, label in enumerate(("＋v", "＋m", "＋r")):
        addition(ax, xs[i] + 15.3, xs[i + 1] - 0.3, yb + 3, label)
    yc = yb + 8.5
    for i, number in enumerate((3, 4, 5)):
        comparison(ax, (xs[i] + 7.5, yc - 1.8), (xs[i + 1] + 7.5, yc - 1.8), number, rad=0.35, at=((xs[i] + xs[i + 1]) / 2 + 7.5, yc + 1.2))
    comparison(ax, (xs[1] + 7.5, yc - 1.8), (xs[3] + 7.5, yc - 1.8), 6, rad=0.3, at=((xs[1] + xs[3]) / 2 + 7.5, yc + 5.2))
    text(ax, x0 + 2, yb + 16.5, "A・C・D1・D2 は同じ上流の状態を共有する（D は U_D の 2 点だけ）。ただし読み出しの w は\n"
                               "各モデルで学習するので、同じ駆動波形 I を固定した比較ではない。v：明示電位、m：電位依存の増幅、\n"
                               "r：回復。破線の両矢印と番号＝比較の対応（B 欄の番号と同じ）。", size=XS)
    divider(ax, AX, AW, ROWS["search"][0] - 0.5)
    # 探索条件
    y0 = ROWS["search"][0]
    section_label(ax, x0, y0, "探索条件（内側で選ぶ候補の集合）")
    yb = y0 + 6
    base.box(ax, x0 + 1, yb - 1, 32, 16, "", edge="#888888", face="white", lw=0.5)
    text(ax, x0 + 2, yb - 0.6, "主探索：上流 128 点 × β 35 点", size=TINY)
    model(ax, x0 + 3, yb + 4.5, "A", w=12, h=5.5)
    model(ax, x0 + 18, yb + 4.5, "C", w=12, h=5.5, kind="voltage")
    base.box(ax, x0 + 41, yb - 1, 50, 16, "", edge="#888888", face="white", lw=0.5)
    text(ax, x0 + 42, yb - 0.6, "限定候補：上流 2 点（U_D）× β 5 点（B_D）", size=TINY)
    for i, name in enumerate(("A_aux", "C_aux", "D1", "D2")):
        model(ax, x0 + 42.5 + i * 12, yb + 4.5, name, w=11, h=5.5, ls="--" if name.endswith("aux") else "-",
              kind="plain" if name == "A_aux" else "voltage")
    comparison(ax, (x0 + 30.3, yb + 7.2), (x0 + 42.2, yb + 7.2), "7–8", at=(x0 + 37, yb + 7.2))
    comparison(ax, (x0 + 54, yb + 10.3), (x0 + 78, yb + 10.3), "9–12", rad=0.3, at=(x0 + 66, yb + 13.0))
    text(ax, x0 + 2, yb + 16, "7・8：同じ構造で候補集合だけが違う。9–12：同じ候補部分集合での D と A_aux・C_aux。ただし\n"
                              "推定法（リッジ／非線形）・推定する量の数・C の τ_v 格子・計算予算はそろっていない。", size=XS)
    divider(ax, AX, AW, ROWS["adoption"][0] - 0.5)
    # 採用条件
    y0 = ROWS["adoption"][0]
    section_label(ax, x0, y0, "採用条件（D の代表解の規則）")
    yb = y0 + 5.5
    model(ax, x0 + 3, yb, "D1", w=11, h=5, kind="voltage")
    model(ax, x0 + 26, yb, "D1_sens", w=15, h=5, ls="--", kind="voltage")
    model(ax, x0 + 47, yb, "D2", w=11, h=5, kind="voltage")
    model(ax, x0 + 70, yb, "D2_sens", w=15, h=5, ls="--", kind="voltage")
    comparison(ax, (x0 + 14.3, yb + 2.5), (x0 + 25.7, yb + 2.5), 13)
    comparison(ax, (x0 + 58.3, yb + 2.5), (x0 + 69.7, yb + 2.5), 14)
    text(ax, x0 + 2, yb + 5.8, "感度版：有効・未達の点も代表解に許し、内側の φ も選び直す → 差は採用条件だけの効果ではない。", size=XS)


def panel_b(ax, comps: pd.DataFrame, ref: dict):
    frame(ax, BX, PANEL_TOP, BW, PANEL_BOTTOM - PANEL_TOP, "B", "比較結果はどうだったか")
    x0 = BX + 2
    text(ax, x0, PANEL_TOP + 6.0, "「低い」＝誤差が小さい。帯：20 fold を、左＝前者の誤差が小さい／斜線＝引き分け／右＝後者の誤差が\n"
                                  "小さい、の件数で分けた（点線＝10 fold）。右の数字：ΔJ = J_前者 − J_後者 の fold 平均。", size=TINY, color="#333333")
    # 参照
    y0 = ROWS["refs"][0] + 6.5
    c = ref["contribution"]
    text(ax, x0, y0, f"A・B・C・D1・D2 − 予測 0：モデルが低い 20/20 fold（E は {ref['zero']['E']}/20）", size=S)
    lo, hi = min(ref["train"][m] for m in MAIN5), max(ref["train"][m] for m in MAIN5)
    text(ax, x0, y0 + 4, f"A・B・C・D1・D2 − 学習平均：モデルが低い {lo}〜{hi}/20 fold（E は {ref['train']['E']}/20）", size=S)
    shares = [c.loc[m, "share_minus9"] for m in MAIN5]
    worse = [ref["worse9"][m] for m in MAIN5]
    base.box(ax, x0, y0 + 8.5, BW - 4, 13.5, "", edge=base.BLACK, face="#FFF8E8", lw=1.0)
    text(ax, x0 + 1.5, y0 + 9.3, "注意：低濃度 10⁻⁹", size=S, weight="bold")
    text(ax, x0 + 1.5, y0 + 13.0,
         f"・学習平均との差（fold 平均）のうち 10⁻⁹ の寄与は {min(shares):.0%}〜{max(shares):.0%}（例：A は {c.loc['A', -9]:+.3f}／{c.loc['A', 'total']:+.3f}）。\n"
         f"・10⁻⁹ では A〜D2 も、予測 0 より誤差が大きい fold が {min(worse)}〜{max(worse)}/20。\n"
         f"・分母の下限が効いたのは 10⁻⁹ の {ref['floor9']}/20 fold（他の濃度は {ref['floor_other']}/80）。", size=XS)
    # 比較の帯
    bar_x, bar_w, h = x0 + 17, 50, 3.6
    starts = {"axis1": ROWS["axis1"][0] + 4, "axis2": ROWS["axis2"][0] + 4, "search": ROWS["search"][0] + 4, "adoption": ROWS["adoption"][0] + 4}
    steps = {"axis1": 6.5, "axis2": 6.0, "search": 4.2, "adoption": 5.0}
    for block, g in comps.groupby("block", sort=False):
        for i, row in enumerate(g.itertuples()):
            y = starts[block] + i * steps[block]
            badge(ax, x0 + 1.6, y + h / 2, row.number)
            text(ax, x0 + 4, y + h / 2, f"{row.former} − {row.latter}", size=XS, va="center")
            fold_bar(ax, bar_x, y, bar_w, h if block != "search" else 3.2, row)
            text(ax, bar_x + bar_w + 1.5, y + h / 2, f"{row.mean_delta:+.3f}", size=XS, va="center")
    text(ax, x0, ROWS["axis1"][0] + 17.5, "1：一貫した向きなし（10 対 10）。2：A が低い fold が多い。", size=XS, color="#333333")
    text(ax, x0, ROWS["axis2"][0] + 26.3, "3〜6：どの対も向きが fold によって分かれる（平均差の大きさ 0.003〜0.029）。\n5：引き分けの 1 fold（4-1）は、D2 の代表解が S_D1 で予測が D1 と一致した。",
         size=XS, color="#333333")
    text(ax, x0, ROWS["search"][0] + 4 + 6 * 4.2 - 0.6, "7・8：主探索の版が 20/20 で低い。9–12：D が 15〜18/20 で低い（両方向とも省かない）。", size=XS, color="#333333")


def bullet_box(ax, x, y, w, h, title, items, edge, face, ls, title_color=base.TEXT, item_color=base.TEXT, style="normal", hatch=None, lw=1.0):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls, hatch=hatch))
    text(ax, x + 1.8, y + 1.5, title, size=S + 0.5, weight="bold", color=title_color)
    yy = y + 6.5
    for item in items:
        lines = item.count("\n") + 1
        text(ax, x + 1.8, yy, "・" + item.replace("\n", "\n　"), size=XS, color=item_color, style=style)
        yy += 3.15 * lines + 0.9


def panel_c(ax, ref: dict, comps: pd.DataFrame):
    frame(ax, CX, PANEL_TOP, CW, PANEL_BOTTOM - PANEL_TOP, "C", "何を主張できるか／できないか")
    x0, w = CX + 2, CW - 4
    observed = [
        "総合指標 J_out では、A〜D2 は予測 0 より全 20 fold で誤差が小さい。",
        "学習平均に対する差の大半は 10⁻⁹ に由来する。10⁻⁹ ではモデルも\n予測 0 を安定して下回らない。",
        "主探索の比較（3〜6）では、下流構造の追加による一貫した誤差の\n低下は確認されない（向きが fold で分かれる）。",
        "限定候補（9–12）では、D が A_aux・C_aux より誤差の小さい fold が多い。",
        "探索範囲（7・8）と採用規則（13・14）によって結果が変わる。",
        f"10⁻⁹ が総合指標に大きく寄与する（主 6 モデルの J_out の {ref['share_jout'].min():.0%}〜{ref['share_jout'].max():.0%}、\nfold 中央値）。",
    ]
    bullet_box(ax, x0, PANEL_TOP + 7, w, 46, "観察された結果（保存値）", observed, edge=base.BLACK, face="white", ls="-", lw=1.2)
    hypotheses = [
        "共通のパラメータで全濃度を学習・正則化したことが、不安定な濃度別\n平均より控えめな予測を生んだ可能性（主に 10⁻⁹）。",
        "限られた上流候補を、下流の時定数・非線形性の柔軟さが補った可能性。",
        "E の「共通波形の振幅倍」という制約が、成績に関わった可能性。",
    ]
    bullet_box(ax, x0, PANEL_TOP + 56, w, 31, "結果と整合するが、未検証の解釈", hypotheses, edge="#777777", face="#FAFAFA", ls="--",
               title_color="#555555", item_color="#555555", style="italic", lw=0.8)
    cannot = [
        "明示電位・増幅・回復が一般に不要であること。",
        "生物学的な機構の有無や同定。Ca 帰還の妥当性（今回は V 単独）。",
        "未知の濃度・未知の個体への汎化。",
        "10⁻⁹ が本質的に予測できないこと。",
        "目的関数が平坦、パラメータの同定性が低い、という確定判断\n（第 1 段の達成率・継続率は数えていない）。",
        "リザバーの一般的な優位性（行列 seed 1 個、入力はステップだけ）。",
    ]
    bullet_box(ax, x0, PANEL_TOP + 90, w, 48.5, "今回は結論できないこと", cannot, edge="#555555", face="#F2F2F2", ls=":",
               hatch=None, lw=1.2)


def footer(ax):
    base.box(ax, 3, 175, W - 6, 24, "", edge=base.BLACK, face="white", lw=0.9)
    text(ax, 5, 176.5, "結論の要約", size=S + 0.8, weight="bold")
    text(ax, 5, 181.5, "今回の条件（この 64 記録・候補集合・推定予算・評価指標）では、下流構造の追加による一貫した予測の利得は確認されなかった。\n"
                       "一方、候補を限定した補助比較では、D に有利な結果が見られた。構造の価値は、探索・推定・評価の条件と切り離して結論できない。", size=S + 0.3)
    text(ax, 5, 190.5, "限界：構造の差の平均、探索の差の平均、セット間の幅は、それぞれ別の要約量で、大きさの単純な比較から要因の重要さを順位付けしない。"
                       "個体 ID なし・行列 seed 1 個・\n全記録を過去に解析・20 fold は独立でない・10⁻⁷ の 16 記録は旧リポジトリの test・Fig1D の 4.5 Hz 成分は補正せず誤差に含む。"
                       "検定・信頼区間は出していない。", size=XS, color="#333333")


def figure(out: str, comps: pd.DataFrame, ref: dict) -> None:
    fig, ax = base.canvas(W, H)
    header(ax)
    panel_a(ax)
    panel_b(ax, comps, ref)
    panel_c(ax, ref, comps)
    footer(ax)
    base.save(fig, out, "v_conclusion_overview")


# ================================================================ 主処理
def main(aggregate: str, supplement: str, figures: str) -> int:
    folders = dict(aggregate=aggregate, supplement=supplement, figures=figures)
    t = read_tables(folders)
    comps = comparison_rows(t)
    ref = reference_summary(t)
    special = t["special_rates_by_prediction.csv"].set_index("model").n_special
    if list(special[["D1", "D2", "D1_sens", "D2_sens"]]) != [2, 2, 0, 0]:
        raise ValueError(f"特殊解の数が正式の値と違う: {dict(special)}")
    with run_folder("v_conclusion_overview", PURPOSE) as out:
        print("結果フォルダ:", out, flush=True)
        base.setup()
        figure(out, comps, ref)
        comps.to_csv(os.path.join(out, "comparison_counts.csv"), index=False)
        ref["share_jout"].rename("share_minus9_of_jout_fold_median").reset_index().to_csv(os.path.join(out, "minus9_share_of_jout.csv"), index=False)
        ref["contribution"].reset_index().to_csv(os.path.join(out, "train_mean_contribution_by_concentration.csv"), index=False)
        pd.DataFrame(dict(model=list(ref["zero"]), lower_than_zero=list(ref["zero"].values()), lower_than_train_mean=list(ref["train"].values()),
                          worse_than_zero_at_minus9=[ref["worse9"][m] for m in ref["zero"]])).to_csv(os.path.join(out, "reference_counts.csv"), index=False)
        inputs = dict(folders=folders,
                      input_sha256={os.path.join(folders[k], n): data.file_sha256(os.path.join(folders[k], n)) for k, names in INPUTS.items() for n in names},
                      code_sha256={p: data.file_sha256(p) for p in ("v_conclusion_overview.py", "figures/v_method/make_method_figures.py")},
                      floor_active=dict(minus9=ref["floor9"], other=ref["floor_other"]))
        with open(os.path.join(out, "inputs.json"), "w") as f:
            json.dump(inputs, f, ensure_ascii=False, indent=1)
    print(out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("使い方: python v_conclusion_overview.py <集計の結果フォルダ> <補足の結果フォルダ> <図表の結果フォルダ>")
    sys.exit(main(*sys.argv[1:]))
