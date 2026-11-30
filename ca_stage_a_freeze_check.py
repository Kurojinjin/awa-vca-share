"""段階 A の凍結の段の結果を確かめる（新しい計算・当てはめなし。外側評価の Ca は読まない）。

確かめること（利用者の指示 2026-11-30）：
1. 台帳：freeze_manifest.json の sha256 が freeze_sha256.txt と一致し、台帳の全ファイルの sha256 が今のファイルと一致する。
2. 予測の数：fold ごとの予測の名前の集合が、設定から決まる単位（sa.units ＋ σ の入れ替え ＋ 参照）と一致する。除外した組が無い。
3. NaN：全ての予測 (5, 600) が有限。表の数値の列の NaN の数。
4. 行数：表ごとの行数と、fold ごとの行数がそろっているか。
5. 逸脱の記録：run_info・台帳の deviations と、exp の溢れの点検の要約。
6. 境界解・σ の下限解・未達・直接 Ca の β が格子の端：行・腕・候補ごとの数。
使い方：python ca_stage_a_freeze_check.py results/YYYY-MM-DD/ca_stage_a/HHMMSS
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from awa_vca import ca_stage_a as sa
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import data
from awa_vca.check_folder import run_folder


def ledger_rows(folder: str) -> tuple:
    """台帳の照合。返り値：(台帳, 照合の行)。"""
    path = os.path.join(folder, "freeze_manifest.json")
    with open(path) as f:
        manifest = json.load(f)
    with open(os.path.join(folder, "freeze_sha256.txt")) as f:
        recorded = f.read().strip()
    rows = [dict(item="freeze_manifest.json", recorded=recorded, actual=data.file_sha256(path))]
    rows += [dict(item=name, recorded=sha, actual=data.file_sha256(os.path.join(folder, name))) for name, sha in manifest["files"].items()]
    rows += [dict(item=name, recorded=sha, actual=data.file_sha256(name)) for name, sha in {**manifest["scoring_code"], **manifest["freeze_code"]}.items()]
    table = pd.DataFrame(rows).assign(match=lambda t: t.recorded == t.actual)
    return manifest, table


def expected_names(config: dict) -> set:
    """1 fold の予測の名前（σ の入れ替えは、入れ替えの解がある腕・候補だけなので別に数える）。"""
    names = {sa.key_of(row, arm, candidate) for row, arm, candidate in sa.units(config)}
    return names | {sa.ZERO, sa.TRAIN_MEAN}


def prediction_rows(folder: str, config: dict) -> pd.DataFrame:
    expected = expected_names(config)
    rows = []
    for split_set, outer_fold in inp.FOLDS:
        with np.load(os.path.join(folder, "frozen", "predictions", f"{split_set}-{outer_fold}.npz")) as z:
            names = set(z.files)
            arrays = {n: z[n] for n in names}
        swaps = {n for n in names if n.startswith("sigma_swap:")}
        rows.append(dict(split_set=split_set, outer_fold=outer_fold, n_predictions=len(names), n_expected=len(expected), n_sigma_swap=len(swaps),
                         missing=len(expected - names), unexpected=len(names - expected - swaps),
                         excluded_present=sum(n.startswith("wide_bounds:") and n.endswith(":exp") for n in names),
                         bad_shape=sum(a.shape != (5, 600) for a in arrays.values()), non_finite=sum(not np.isfinite(a).all() for a in arrays.values())))
    return pd.DataFrame(rows)


def table_rows(folder: str) -> pd.DataFrame:
    rows = []
    for name in sorted(os.listdir(os.path.join(folder, "frozen"))):
        if not name.endswith(".csv"):
            continue
        t = pd.read_csv(os.path.join(folder, "frozen", name))
        per_fold = t.groupby(["split_set", "outer_fold"]).size() if {"split_set", "outer_fold"} <= set(t.columns) else pd.Series(dtype=int)
        numeric = t.select_dtypes("number")
        rows.append(dict(table=name, rows=len(t), folds=len(per_fold), rows_per_fold_min=int(per_fold.min()) if len(per_fold) else None,
                         rows_per_fold_max=int(per_fold.max()) if len(per_fold) else None, numeric_nan=int(numeric.isna().sum().sum())))
    return pd.DataFrame(rows)


def fit_counts(folder: str) -> pd.DataFrame:
    """行・腕・候補ごとの、境界解・σ の下限解・未達・β が格子の端の数（20 fold 中）。"""
    fits = pd.read_csv(os.path.join(folder, "frozen", "fits.csv"))
    fits = fits.assign(boundary=fits.at_bound.fillna("").astype(str).str.len() > 0)
    nonlinear = fits[fits.candidate != "direct"]
    a = nonlinear.groupby(["row", "candidate"]).agg(units=("boundary", "size"), boundary=("boundary", "sum"),
                                                    sigma_at_lower=("sigma_at_lower", lambda x: int((x == True).sum())),
                                                    unmet=("met", lambda x: int((x == False).sum()))).reset_index()
    direct = fits[fits.candidate == "direct"].groupby(["row", "arm"]).agg(units=("at_grid_end", "size"), beta_grid_end=("at_grid_end", "sum")).reset_index()
    return a, direct


def markdown(table: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, table.columns)) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, rule] + body)


def main(argv: list) -> int:
    if len(argv) != 2:
        raise ValueError("使い方: python ca_stage_a_freeze_check.py <凍結の結果フォルダ>")
    folder = argv[1]
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(folder, "run_info.json")) as f:
        info = json.load(f)
    manifest, ledger = ledger_rows(folder)
    predictions = prediction_rows(folder, config)
    tables = table_rows(folder)
    nonlinear, direct = fit_counts(folder)
    with run_folder("ca_stage_a_freeze_check", f"段階 A の凍結 {folder} の確認（台帳・予測の数・NaN・行数・逸脱・境界解。新しい計算なし、外側評価の Ca は読まない）") as out:
        for name, t in dict(ledger=ledger, predictions=predictions, tables=tables, nonlinear_fits=nonlinear, direct_fits=direct).items():
            t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        lines = [f"# 段階 A の凍結の確認：{folder}", "",
                 f"- 台帳の sha256：`{ledger.iloc[0].actual}`（freeze_sha256.txt と一致：{bool(ledger.iloc[0].match)}）。照合 {len(ledger)} 件、不一致 {int((~ledger.match).sum())} 件。",
                 f"- 外側評価の Ca：読んだ = {manifest['eval_calcium']['read']}、読んだ列の合計 = {manifest['eval_calcium']['columns_read_total']}（{manifest['eval_calcium']['folds']} fold）。",
                 f"- 予測：fold ごとに {predictions.n_predictions.min()}〜{predictions.n_predictions.max()} 本（設定から決まる {predictions.n_expected.iloc[0]} 本 ＋ σ の入れ替え {predictions.n_sigma_swap.min()}〜{predictions.n_sigma_swap.max()} 本）。"
                 f"欠け {predictions.missing.sum()}、想定外 {predictions.unexpected.sum()}、除外した組 {predictions.excluded_present.sum()}、形の違い {predictions.bad_shape.sum()}、非有限 {predictions.non_finite.sum()}。", "",
                 "## 表の行数と NaN", markdown(tables), "",
                 "## 当てはめ（線形・ゲートつき・exp・整流版）：20 fold × 腕の延べ数のうち、境界解・σ の下限解・未達の数", markdown(nonlinear), "",
                 "## 直接 Ca：β が格子の端（10⁻¹² か 10⁵）の fold の数", markdown(direct), "",
                 "## 逸脱の記録（台帳）", *[f"- {d['item']}" for d in manifest["deviations"]], "",
                 "## exp の指数の溢れの点検（run_info）",
                 f"- {info['exp_overflow_check']['rule']}",
                 f"- 点検 {info['exp_overflow_check']['n_checked']} 件（{info['exp_overflow_check']['n_combinations']} 組）、限界を超えうる {info['exp_overflow_check']['n_overflow']} 件"
                 f"（すべて exclusions の組）。除外しない組での最大 {info['exp_overflow_check']['exponent_max_not_excluded']:.1f}。", ""]
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write("\n".join(lines))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
