"""段階 0.5（第 4.0 版）full 203639 の保存結果だけで、critic の指摘のうち確かめられる点を確かめる（新しい計算・学習なし）。

1. 偽陽性の 40 組で、ΔJ の符号や件数が片側に偏っていないか（false_positive_sets.csv）。
2. fold ごとの「真の候補が低い」の割合（組で平均）を、真の候補・当てた候補・行ごとに出す（power.csv）。
3. 2 を、直接 Ca の β* が格子の下端 10⁻¹² の fold とそれ以外に分ける（direct_alternate.csv）。
4. J の中央値と比 J_当てた / J_真 を、雑音の行ごとに並べる（power.csv）。
5. 検出力の閾値を 0.75・0.80・0.85 にしたときの「検出力あり」の対（power_pairs.csv。0.80 以外は報告だけ）。
外側評価側の Ca は読まない（保存済みの合成の結果だけを読む）。
使い方：python ca_v4_power_checks.py
"""
import os

import pandas as pd

from awa_vca.check_folder import run_folder

RUN = "results/2026-11-29/ca_prior_sensitivity_v4/203639"
THRESHOLDS = [0.75, 0.80, 0.85]
FILE_NAMES = ["false_positive_balance.csv", "beta_low_split.csv", "j_scaling.csv", "threshold_pairs.csv"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(RUN, name))


def false_positive_balance(sets: pd.DataFrame) -> pd.DataFrame:
    """候補ごとの n_前・n_後 の中央値、平均 ΔJ > 0 の組の数、n ≥ 15 の組の数（40 組）。"""
    grouped = sets.groupby(["row", "candidate"])
    return pd.DataFrame(dict(
        n_sets=grouped.size(),
        n_front_median=grouped.n_front.median(),
        n_back_median=grouped.n_back.median(),
        mean_delta_positive=grouped.mean_delta.apply(lambda x: int((x > 0).sum())),
        front_ge15=grouped.n_front.apply(lambda x: int((x >= 15).sum())),
        back_ge15=grouped.n_back.apply(lambda x: int((x >= 15).sum())),
    )).reset_index()


def fold_win_rates(power: pd.DataFrame) -> pd.DataFrame:
    """fold ごとに、真の候補の J が当てた候補の J より低い組の割合。"""
    table = power.assign(truth_lower=power.j_truth < power.j_fitted)
    return table.groupby(["row", "truth", "fitted", "split_set", "outer_fold"]).truth_lower.mean().reset_index()


def beta_low_split(rates: pd.DataFrame, alternate: pd.DataFrame) -> pd.DataFrame:
    """fold の割合を、β* が格子の下端（番号 0）の fold とそれ以外で平均する。"""
    low = alternate.loc[alternate.beta_star_index == 0, ["split_set", "outer_fold"]].assign(beta_star_low=True)
    merged = rates.merge(low, on=["split_set", "outer_fold"], how="left")
    merged["beta_star_low"] = merged.beta_star_low.eq(True)
    summary = merged.groupby(["row", "truth", "fitted", "beta_star_low"]).agg(
        n_folds=("truth_lower", "size"), truth_lower_mean=("truth_lower", "mean"))
    return summary.reset_index()


def j_scaling(power: pd.DataFrame) -> pd.DataFrame:
    """J_真・J_当てた の中央値と、比 J_当てた / J_真 の中央値（組 × fold で）。"""
    table = power.assign(ratio=power.j_fitted / power.j_truth)
    return table.groupby(["truth", "fitted", "row"]).agg(
        j_truth_median=("j_truth", "median"), j_fitted_median=("j_fitted", "median"),
        ratio_median=("ratio", "median")).reset_index()


def threshold_table(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, pair in pairs.iterrows():
        for threshold in THRESHOLDS:
            rows.append(dict(row=pair.row, pair=pair.pair, forward=pair.forward, backward=pair.backward,
                             threshold=threshold, has_power=bool(min(pair.forward, pair.backward) >= threshold)))
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame) -> str:
    header = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in table.itertuples(index=False)]
    return "\n".join([header, rule] + body)


def report(out: str, tables: dict) -> None:
    lines = [
        "# 段階 0.5（第 4.0 版）full 203639 の保存結果での確かめ（critic の指摘への対応）",
        "",
        f"- 入力：`{RUN}` の CSV だけ（新しい当てはめ・合成なし。外側評価側の Ca は読まない）。",
        "- 判定の規則は変えない。この確かめは報告と読み方のためで、段階 A を開くかの判定には使わない。",
        "",
    ]
    for title, table in tables.items():
        lines += [f"## {title}", "", markdown(table), ""]
    with open(os.path.join(out, "REPORT.md"), "w") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    power = read("power.csv")
    rates = fold_win_rates(power)
    tables = {
        "1. 偽陽性の偏り（40 組）": false_positive_balance(read("false_positive_sets.csv")),
        "2. β* が下端の fold とそれ以外での、真の候補が低い割合": beta_low_split(rates, read("direct_alternate.csv")),
        "3. J の中央値と比（雑音の行ごと）": j_scaling(power[power.row != "alternate_truth"]),
        "4. 検出力の閾値を変えたとき（0.80 が規則、他は報告だけ）": threshold_table(read("power_pairs.csv")),
    }
    with run_folder("ca_v4_power_checks", "Ca 段階 0.5 第 4.0 版 full 203639 の保存結果での確かめ（critic 対応、新しい計算なし）") as out:
        rates.to_csv(os.path.join(out, "fold_win_rates.csv"), index=False)
        for name, table in zip(FILE_NAMES, tables.values()):
            table.to_csv(os.path.join(out, name), index=False)
        report(out, tables)
        print(out)


if __name__ == "__main__":
    main()
