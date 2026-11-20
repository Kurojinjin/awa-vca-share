"""保存済みの B1（pilot・search_selected）の train の損失を、濃度と局面に分解する。学習はしない。

使い方（リポジトリの根から）:
    python loss_breakdown.py

学習の損失は train の全個体・全フレームの二乗誤差の和で、濃度 c ごとに次のように分かれる。
    Σ_{i∈c} ‖y_i − ŷ_c‖² = n_c ‖ȳ_c − ŷ_c‖²（between：係数で変わる部分） + Σ_{i∈c} ‖y_i − ȳ_c‖²（within：係数で変わらない部分）
ŷ_c はその濃度の予測 (T,)、ȳ_c は実測の個体平均 (T,)。between の濃度間の割合が、最適化での実質の重みになる。
結果は results/YYYY-MM-DD/HHMMSS_b1_loss_breakdown/loss_breakdown.csv に保存する。
"""
import os

import numpy as np
import pandas as pd

from awa_vca import data, evaluate, output
from inspect_b1 import RUNS
from run import check_source_hashes

PHASES = {"pre": (0, 10), "stim": (10, 20), "post": (20, 30)}     # 名目の刺激区間で 3 つに分ける [s]


def breakdown(observed: np.ndarray, prediction: np.ndarray) -> dict:
    """1 濃度の実測 (recordings, T) と予測 (T,) → SSE、between、within、局面ごとの SSE。"""
    mean = observed.mean(0)
    residual = observed - prediction[None]
    row = dict(n=len(observed), sse=float((residual ** 2).sum()),
               between=float(len(observed) * ((mean - prediction) ** 2).sum()),
               within=float(((observed - mean) ** 2).sum()))
    for phase, window in PHASES.items():
        row[f"sse_{phase}"] = float((residual[:, evaluate._frames(*window)] ** 2).sum())
    return row


def main():
    with output.run_folder("b1_loss_breakdown", "保存済みの B1 の train の損失を濃度・局面に分解（学習しない）") as folder:
        build(folder)


def build(folder: str) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    check_source_hashes(recordings)
    voltage, calcium_obs, log10_c = data.load_traces(recordings)
    train_concentrations = sorted(set(log10_c[(recordings.role == "train").to_numpy()]))

    rows = []
    for name, run_path in RUNS.items():
        saved = np.load(os.path.join(run_path, "predictions.npz"))
        for channel, observed in (("voltage", voltage), ("calcium", calcium_obs)):
            for c in train_concentrations:
                row = breakdown(observed[log10_c == c], saved[f"{channel}_c{c:g}"])
                rows.append(dict(model=name, channel=channel, log10_c=c, **row))
    table = pd.DataFrame(rows)
    group = table.groupby(["model", "channel"])
    table["share_of_between"] = table.between / group.between.transform("sum")
    table["share_of_sse"] = table.sse / group.sse.transform("sum")
    table["mean_loss_total"] = group.sse.transform("sum") / (group.n.transform("sum") * data.N_FRAMES)

    table.to_csv(os.path.join(folder, "loss_breakdown.csv"), index=False)
    print(folder)
    print(table[["model", "channel", "log10_c", "n", "share_of_between", "share_of_sse", "mean_loss_total"]].round(3).to_string())


if __name__ == "__main__":
    main()
