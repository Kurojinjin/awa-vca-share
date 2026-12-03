"""V の結論ページ（Notion、2026-11-27）の数値を、保存済みの CSV と照合する（新しい計算・学習なし）。

ページの各数値を、2026-11-25 の集計・補足・図・概観図の CSV から計算し直し、ページの値と並べる。
一致は、ページの表記の桁で丸めた値が一致すること（件数は完全一致）。
使い方：python v_conclusion_csv_check.py
"""
import json
import os

import pandas as pd

from awa_vca import data
from awa_vca.check_folder import run_folder

DAY = "results/2026-11-25"
AGG = f"{DAY}/record_cv_expansion_aggregate/115611"
SUP = f"{DAY}/record_cv_expansion_supplement/115746"
FIG = f"{DAY}/record_cv_expansion_figures/140450"
OVR = f"{DAY}/v_conclusion_overview/164253"
MAIN5 = ["A", "B", "C", "D1", "D2"]


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def paired(label: str) -> pd.Series:
    table = read(f"{FIG}/paired_summary.csv")
    row = table[(table.label == label) & (table.metric == "j_out")]
    if len(row) != 1:
        raise ValueError(f"paired_summary に {label} が 1 行でない")
    return row.iloc[0]


def counts_text(row: pd.Series) -> str:
    return f"{int(row.n_former_lower)}/{int(row.n_tie)}/{int(row.n_latter_lower)}"


def range_text(values) -> str:
    low, high = min(values), max(values)
    return f"{low}" if low == high else f"{low}〜{high}"


def reference_claims() -> list:
    ref = read(f"{AGG}/primary_reference_counts.csv").set_index(["model", "reference"])
    zero = [int(ref.loc[(m, "ref_zero"), "n_lower"]) for m in MAIN5]
    train = [int(ref.loc[(m, "ref_train_mean"), "n_lower"]) for m in MAIN5]
    contrib = read(f"{OVR}/train_mean_contribution_by_concentration.csv").set_index("model")
    return [
        ("4 参照", "A〜D2 が予測 0 より低い fold", "20/20", f"{range_text(zero)}/20"),
        ("4 参照", "A〜D2 が学習平均より低い fold", "18〜20/20", f"{range_text(train)}/20"),
        ("4 参照", "E が学習平均より低い fold", "9/20", f"{int(ref.loc[('E', 'ref_train_mean'), 'n_lower'])}/20"),
        ("4 参照", "A の学習平均との差の合計（fold 平均）", "−0.166", f"{contrib.loc['A', 'total']:.3f}"),
        ("4 参照", "A の 10⁻⁹ の寄与", "−0.133", f"{contrib.loc['A', '-9']:.3f}"),
        ("4 参照", "D2 の学習平均との差の合計", "−0.152", f"{contrib.loc['D2', 'total']:.3f}"),
        ("4 参照", "D2 の 10⁻⁹ の寄与", "−0.142", f"{contrib.loc['D2', '-9']:.3f}"),
    ]


def structure_claims() -> list:
    rows = []
    for label, page_counts, page_mean in [("A − B", "10/0/10", "+0.007"), ("A − E", "15/0/5", "−0.146"), ("A − C", "12/0/8", "−0.003"),
                                          ("C − D1", "14/0/6", "−0.029"), ("D1 − D2", "8/1/11", "+0.020"), ("C − D2", "12/0/8", "−0.009"),
                                          ("A − A_aux", "20/0/0", "−0.087"), ("C − C_aux", "20/0/0", "−0.078"),
                                          ("D1 − A_aux", "15/0/5", ""), ("D1 − C_aux", "15/0/5", ""),
                                          ("D2 − A_aux", "18/0/2", ""), ("D2 − C_aux", "17/0/3", ""),
                                          ("D1 − D1_sens", "7/5/8", "+0.029"), ("D2 − D2_sens", "9/3/8", "+0.003")]:
        row = paired(label)
        rows.append(("4 構造・探索", f"{label} 前者が低い/引き分け/後者が低い", page_counts, counts_text(row)))
        if page_mean:
            rows.append(("4 構造・探索", f"{label} 差の平均", page_mean, f"{row.mean_delta_fold:+.3f}"))
    return rows


def sensitivity_used_claims() -> list:
    kinds = read(f"{FIG}/representative_kinds.csv")
    unachieved = kinds.kind == "有効・一次最適性は未達（感度版の採用）"
    return [("4 探索", f"{m} で予測に使った有効・一次最適性未達の点", page, f"{int((unachieved & (kinds.model == m)).sum())}/20")
            for m, page in (("D1_sens", "11/20"), ("D2_sens", "14/20"))]


def set_claims() -> list:
    sets = read(f"{AGG}/primary_set_summary.csv").set_index("model")
    a = sets.loc["A"]
    widths = [sets.loc[m, "max"] - sets.loc[m, "min"] for m in MAIN5 + ["E"]]
    highest = sorted({sets.loc[m, ["set1", "set2", "set3", "set4", "set5"]].astype(float).idxmax() for m in sets.index})
    return [
        ("4 セット", "A のセット平均の範囲", "0.906〜1.294", f"{a['min']:.3f}〜{a['max']:.3f}"),
        ("4 セット", "主 6 モデルのセット平均の幅", "約 0.3〜0.4", f"{min(widths):.3f}〜{max(widths):.3f}"),
        ("4 セット", "セット平均が最大のセット（全モデル・参照）", "set2", ",".join(highest)),
    ]


def minus9_claims() -> list:
    scores = read(f"{AGG}/reference_difference_by_concentration.csv")
    m9 = scores[scores.log10_concentration == -9]
    zero = m9[m9.reference == "ref_zero"]
    train_vs_zero = m9[m9.reference == "ref_train_mean"].drop_duplicates("fold")
    # 学習平均の q と予測 0 の q を fold ごとに比べる（同じ fold の ref 行から）
    q_ref = m9.drop_duplicates(["fold", "reference"]).pivot(index="fold", columns="reference", values="q_reference")
    train_worse = int((q_ref.ref_train_mean > q_ref.ref_zero).sum())
    worse = zero[zero.model.isin(MAIN5)].groupby("model").apply(lambda t: int((t.delta_q > 0).sum()))
    better = zero[zero.model.isin(MAIN5)].groupby("model").apply(lambda t: int((t.delta_q < 0).sum()))
    flags = read(f"{AGG}/denominator_flags_by_fold.csv")
    floor = int(flags.floor_active.astype(str).str.contains("-9").sum())
    share = read(f"{OVR}/minus9_share_of_jout.csv").share_minus9_of_jout_fold_median * 100
    if len(train_vs_zero) != 20:
        raise ValueError("10⁻⁹ の学習平均の行が 20 fold でない")
    return [
        ("5 10⁻⁹", "学習平均が予測 0 より誤差が大きい fold", "19/20", f"{train_worse}/20"),
        ("5 10⁻⁹", "主モデル（A〜D2）が予測 0 より誤差が大きい fold", "16〜17/20", f"{range_text(worse.tolist())}/20"),
        ("5 10⁻⁹", "主モデルが予測 0 より誤差が小さい fold", "3〜4/20", f"{range_text(better.tolist())}/20"),
        ("5 10⁻⁹", "分母の下限が効いた fold", "15/20", f"{floor}/20"),
        ("5 10⁻⁹", "J_out に占める 10⁻⁹ の割合（fold 中央値、主 6）", "58〜65%", f"{share.min():.0f}〜{share.max():.0f}%"),
    ]


def correction_claims() -> list:
    fixed = read(f"{AGG}/special_rates.csv").set_index("model")
    used = read(f"{SUP}/special_rates_by_prediction.csv").set_index("model")
    return [
        ("8 訂正", "固定集計の特殊解の採用率 D1_sens・D2_sens", "7/20・4/20", f"{fixed.loc['D1_sens', 'rate']}・{fixed.loc['D2_sens', 'rate']}"),
        ("8 訂正", "感度予測に使った代表解での特殊解 D1_sens・D2_sens", "0/20・0/20", f"{used.loc['D1_sens', 'rate']}・{used.loc['D2_sens', 'rate']}"),
    ]


def normalized(text: str) -> str:
    return text.replace("−", "-").replace(" ", "").replace("約", "").replace("set", "set")


def main() -> int:
    claims = reference_claims() + structure_claims() + sensitivity_used_claims() + set_claims() + minus9_claims() + correction_claims()
    table = pd.DataFrame(claims, columns=["section", "item", "page", "csv"])
    table["match"] = [normalized(p) == normalized(c) for p, c in zip(table.page, table.csv)]
    inputs = sorted({f"{AGG}/{n}" for n in ("primary_reference_counts.csv", "primary_set_summary.csv", "reference_difference_by_concentration.csv",
                                            "denominator_flags_by_fold.csv", "special_rates.csv")}
                    | {f"{FIG}/paired_summary.csv", f"{FIG}/representative_kinds.csv", f"{SUP}/special_rates_by_prediction.csv",
                       f"{OVR}/minus9_share_of_jout.csv", f"{OVR}/train_mean_contribution_by_concentration.csv"})
    with run_folder("v_conclusion_csv_check", "V の結論ページ（Notion）の数値と保存 CSV の照合（新しい計算なし）") as out:
        table.to_csv(os.path.join(out, "claims_vs_csv.csv"), index=False)
        with open(os.path.join(out, "inputs.json"), "w") as f:
            json.dump({p: data.file_sha256(p) for p in inputs} | {"script": data.file_sha256(__file__)}, f, indent=1, ensure_ascii=False)
        print(out)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
