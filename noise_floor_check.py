"""主の採点（1/d²、4 濃度）での雑音の床と、学習平均・0 の得点（2026-12-02、利用者の指示）。

当てはめはしない。比較の判定の閾値を置く前に、モデルが良くなれる余地の大きさを fold ごと・組ごとに残す。
- 目標：V′ はそのまま。Ca′ は fold ごとの ρ で褪色を除く（concentration_weight_check と同じ）。
- 得点：J = (1/4) Σ_c MSE_c/d_c²、c は 10⁻⁸〜10⁻⁵、d_c = 学習側の濃度平均の窓の RMS（4 濃度では下限は効かない）。
- 床（真の平均を当てたときの期待値）：floor = (1/4) Σ_c (σ_c²/m_c)/d_c²。σ_c² は学習側の記録の窓の分散の平均、m_c は評価側の記録数。
- 学習平均の期待値：(1/4) Σ_c σ_c²(1/m_c + 1/n_c)/d_c²（n_c は学習側の記録数）。
- 余地：学習平均の得点（観測）− 床。組（split_set）ごとの値は、4 fold の平均。
"""
import os

import numpy as np
import pandas as pd

from awa_vca import check_folder
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.record_cv_data import load_splits, select_split
from concentration_weight_check import FOUR, SPLITS, T, T_PRE, WINDOW, pre_slope, rms, spread
from v_ca_record_covariation import load


def fold_row(output: str, train: np.ndarray, train_c: np.ndarray, ev: np.ndarray, ev_c: np.ndarray) -> dict:
    """train・ev (records, 600) → 床・学習平均・0 の得点。"""
    terms = dict(floor=[], expected=[], train_mean=[], zero=[])
    for c in FOUR:
        records = train[train_c == c]
        mean, d2 = records.mean(axis=0), rms(records.mean(axis=0)) ** 2
        sigma2, n, m = spread(records), len(records), int(np.sum(ev_c == c))
        ev_mean = ev[ev_c == c].mean(axis=0)[WINDOW]
        terms["floor"].append(sigma2 / m / d2)
        terms["expected"].append(sigma2 * (1 / m + 1 / n) / d2)
        terms["train_mean"].append(np.mean((mean[WINDOW] - ev_mean) ** 2) / d2)
        terms["zero"].append(np.mean(ev_mean ** 2) / d2)
    row = {k: float(np.mean(v)) for k, v in terms.items()}
    row["room"] = row["train_mean"] - row["floor"]
    return dict(output=output) | row


def quantiles(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    rows = []
    for output, part in frame.groupby("output"):
        for col in columns:
            q = part[col].quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_numpy()
            rows.append(dict(output=output, quantity=col, min=q[0], q25=q[1], median=q[2], q75=q[3], max=q[4]))
    return pd.DataFrame(rows)


def report(fold_q: pd.DataFrame, set_table: pd.DataFrame) -> str:
    return "\n".join([
        "# 主の採点（1/d²、4 濃度）での雑音の床と余地",
        "",
        "- 20 fold（data/record_cv/splits.csv）。当てはめなし。Ca′ は fold ごとの ρ で褪色を除いた目標。σ_c²・d_c は学習側だけから。",
        "- floor：真の平均を当てたときの得点の期待値。expected：学習平均の得点の期待値。train_mean・zero：実際の得点。room = train_mean − floor。",
        "",
        "## fold 単位（20 fold の分位）",
        "",
        markdown_table(fold_q),
        "",
        "## 組単位（split_set ごとに 4 fold を平均）",
        "",
        markdown_table(set_table),
        "",
        "## 限界",
        "",
        "- 床は記録のばらつきが濃度内で同じ分布という前提の期待値。σ_c² は学習側の 6〜12 記録からの推定で揺れる。",
        "- 20 fold は同じ 64 記録の使い回しで、独立ではない。",
    ])


def main() -> None:
    v, ca, log10_c, ids = load()
    index = {rid: i for i, rid in enumerate(ids)}
    splits = load_splits(SPLITS)
    with check_folder.run_folder("noise_floor_check", "主の採点（1/d²、4 濃度）での雑音の床と学習平均・0 の得点（fold・組ごと）") as folder:
        rows = []
        for s in [1, 2, 3, 4, 5]:
            for o in [1, 2, 3, 4]:
                split = select_split(splits, s, o)
                ti = [index[p] for p in split[split.role == "outer_train"].pair_id]
                ei = [index[p] for p in split[split.role == "outer_eval"].pair_id]
                rho = float(np.median([pre_slope(r) for r in ca[ti]]))
                for output, y in [("V", v), ("Ca", ca - rho * (T - T_PRE))]:
                    rows.append(dict(split_set=s, outer_fold=o) | fold_row(output, y[ti], log10_c[ti], y[ei], log10_c[ei]))
        folds = pd.DataFrame(rows)
        columns = ["floor", "expected", "train_mean", "zero", "room"]
        fold_q = quantiles(folds, columns)
        set_table = folds.groupby(["output", "split_set"])[columns].mean().reset_index()
        folds.to_csv(os.path.join(folder, "fold_floor.csv"), index=False)
        set_table.to_csv(os.path.join(folder, "set_floor.csv"), index=False)
        fold_q.to_csv(os.path.join(folder, "floor_quantiles.csv"), index=False)
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report(fold_q, set_table) + "\n")
        print(folder)


if __name__ == "__main__":
    main()
