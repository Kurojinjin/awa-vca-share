"""Ca 段階 A の報告ページ用の数値（採点の scores.csv を並べ直すだけ。新しい計算・採点・分類なし）。

出力 page_data.json：
  folds：20 fold の名前（"1-1" など、分割セット順）
  j：{腕: {候補: [20 fold の J_Ca]}}（主の行、腕 A〜D2、候補 direct・linear・linear_relu・gated・exp）
  train_mean・zero：[20 fold の J_Ca]（参照）
使い方：python ca_stage_a_page_data.py <採点の結果フォルダ>
"""
import json
import os
import sys

import pandas as pd

from awa_vca.check_folder import run_folder

ARMS = ["A", "B", "C", "D1", "D2"]
CANDIDATES = ["direct", "linear", "linear_relu", "gated", "exp"]


def main(argv: list) -> int:
    if len(argv) != 2:
        raise ValueError("使い方: python ca_stage_a_page_data.py <採点の結果フォルダ>")
    s = pd.read_csv(os.path.join(argv[1], "scores.csv")).sort_values(["split_set", "outer_fold"])
    main_row = s[s.row == "main"]
    folds = [f"{a}-{b}" for a, b in main_row[["split_set", "outer_fold"]].drop_duplicates().itertuples(index=False)]
    if len(folds) != 20:
        raise ValueError(f"fold の数が 20 でない: {len(folds)}")
    j = {arm: {c: [round(float(v), 5) for v in main_row[(main_row.arm == arm) & (main_row.candidate == c)].j] for c in CANDIDATES} for arm in ARMS}
    if any(len(v) != 20 for arm in j.values() for v in arm.values()):
        raise ValueError("腕・候補の fold の数が 20 でない")
    ref = {name: [round(float(v), 5) for v in s[(s.row == "reference") & (s.candidate == name)].j] for name in ("train_mean", "zero")}
    data = dict(folds=folds, j=j, **ref)
    with run_folder("ca_stage_a_page_data", f"Ca 段階 A の報告ページ用の数値（{argv[1]} の scores.csv を並べ直すだけ）") as out:
        with open(os.path.join(out, "page_data.json"), "w") as f:
            json.dump(data, f, separators=(",", ":"))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
