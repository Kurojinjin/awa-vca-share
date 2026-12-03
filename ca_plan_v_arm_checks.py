"""Ca 計画（docs/ca_record_cv_plan.md 第 1 版）への critic の指摘 1-1・4-3 を、凍結した V の予測だけで確かめる（Ca は読まない）。

1-1：V の腕（A・B・D1・D2）の予測が互いにどれだけ違うか。fold・濃度ごとに、窓 W = 200〜599 での RMS(V̂_X − V̂_A) / d_c^T。
4-3：刺激前（0〜199）の V̂ が 0 か。fold・腕・濃度ごとの max |V̂|。
入力：各 fold の凍結 frozen/predictions.npz・preprocessing.npz（sha256 を freeze_manifest と照合）。
使い方：python ca_plan_v_arm_checks.py
"""
import os

import numpy as np
import pandas as pd

import v_waveform_comparison as w
from awa_vca.check_folder import run_folder

ARMS = ["A", "B", "D1", "D2"]


def fold_rows(split_set: int, outer_fold: int, score_folder: str) -> tuple:
    import json
    with open(os.path.join(score_folder, "meta.json")) as f:
        refit = json.load(f)["refit_folder"]
    with np.load(w.checked_frozen(refit, "predictions.npz")) as z:
        pred = {k: z[k] for k in ARMS}
    with np.load(w.checked_frozen(refit, "preprocessing.npz")) as z:
        d = z["d"]
    diff, pre = [], []
    for i, c in enumerate([-9, -8, -7, -6, -5]):
        for arm in ARMS:
            pre.append(dict(split_set=split_set, outer_fold=outer_fold, log10_concentration=c, arm=arm,
                            max_abs_prestim=float(np.max(np.abs(pred[arm][i, :200])))))
            if arm != "A":
                rms = float(np.sqrt(np.mean((pred[arm][i, 200:] - pred["A"][i, 200:]) ** 2)))
                diff.append(dict(split_set=split_set, outer_fold=outer_fold, log10_concentration=c, arm=arm, rms_diff_vs_A=rms,
                                 d=float(d[i]), rms_diff_over_d=rms / float(d[i])))
    return diff, pre


def main() -> int:
    folders = w.score_folders()
    diff, pre = [], []
    for s, f in w.FOLDS:
        a, b = fold_rows(s, f, folders[(s, f)])
        diff += a
        pre += b
    diff, pre = pd.DataFrame(diff), pd.DataFrame(pre)
    summary = diff.groupby(["arm", "log10_concentration"]).rms_diff_over_d.describe()[["min", "50%", "max"]]
    with run_folder("ca_plan_v_arm_checks", "Ca 計画の critic 指摘 1-1・4-3 の確認（凍結 V の予測だけ、Ca は読まない）") as out:
        diff.to_csv(os.path.join(out, "arm_difference_by_fold.csv"), index=False)
        pre.to_csv(os.path.join(out, "prestim_max_abs.csv"), index=False)
        summary.to_csv(os.path.join(out, "arm_difference_summary.csv"))
        print(out)
        print(summary.round(3).to_string())
        print("prestim max |V̂| overall:", pre.max_abs_prestim.max())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
