"""段階 A：直接 Ca の β が格子の端の fold と、そうでない fold に分けた、直接 − ゲートつきの数（記述。判定には使わない）。

採点の前に固定した読み方の注意（docs/ca_stage_a_reading_notes.md の 2 節）の表を作る。
保存済みの採点の scores.csv と、凍結の fits.csv だけを読む（新しい計算・外側評価の Ca の読み直しなし）。
主の行・モデル V の腕（A・B・C・D1・D2）ごとに、
  端の fold の数、そのうち直接の J_Ca が低かった数、端でない fold の数、そのうち直接が低かった数、
  それぞれの平均 ΔJ（直接 − ゲートつき）。
使い方：python ca_stage_a_grid_end_split.py <採点の結果フォルダ> <凍結の結果フォルダ>
"""
import os
import sys

import pandas as pd

from awa_vca.check_folder import run_folder

MODEL_ARMS = ["A", "B", "C", "D1", "D2"]
KEYS = ["split_set", "outer_fold", "arm"]


def fold_deltas(scores: pd.DataFrame) -> pd.DataFrame:
    """主の行の fold ごとの ΔJ = J_直接 − J_ゲートつき。返り値：(fold × 腕) の行。"""
    main = scores[(scores.row == "main") & scores.arm.isin(MODEL_ARMS)]
    wide = main.pivot_table(index=KEYS, columns="candidate", values="j").reset_index()
    return wide.assign(delta=wide["direct"] - wide["gated"])[KEYS + ["delta"]]


def grid_end_flags(fits: pd.DataFrame) -> pd.DataFrame:
    """主の行の直接 Ca の β が格子の端か（fold × 腕）。"""
    direct = fits[(fits.row == "main") & (fits.candidate == "direct") & fits.arm.isin(MODEL_ARMS)]
    return direct[KEYS + ["at_grid_end"]].assign(at_grid_end=lambda t: t.at_grid_end.astype(bool))


def split_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in MODEL_ARMS:
        for end in (True, False):
            part = table[(table.arm == arm) & (table.at_grid_end == end)]
            rows.append(dict(arm=arm, beta_at_grid_end=end, n_folds=len(part), n_direct_lower=int((part.delta < 0).sum()),
                             mean_delta=part.delta.mean() if len(part) else float("nan")))
    return pd.DataFrame(rows)


def main(argv: list) -> int:
    if len(argv) != 3:
        raise ValueError("使い方: python ca_stage_a_grid_end_split.py <採点の結果フォルダ> <凍結の結果フォルダ>")
    scores = pd.read_csv(os.path.join(argv[1], "scores.csv"), dtype={"split_set": int, "outer_fold": int})
    fits = pd.read_csv(os.path.join(argv[2], "frozen", "fits.csv"), dtype={"split_set": int, "outer_fold": int})
    table = fold_deltas(scores).merge(grid_end_flags(fits), on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if (table["_merge"] != "both").any() or len(table) != 20 * len(MODEL_ARMS):
        raise ValueError(f"fold × 腕の対応が取れない：{table['_merge'].value_counts().to_dict()}、{len(table)} 行")
    split = split_table(table.drop(columns="_merge"))
    with run_folder("ca_stage_a_grid_end_split", f"直接 Ca の β が格子の端かどうかで分けた直接 − ゲートつき（記述。採点 {argv[1]}・凍結 {argv[2]}）") as out:
        table.drop(columns="_merge").to_csv(os.path.join(out, "fold_deltas.csv"), index=False)
        split.to_csv(os.path.join(out, "grid_end_split.csv"), index=False)
        print(split.to_string(index=False))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
