"""4 濃度の J の重み n_c/σ_c² の fold 間の揺れと、10⁻⁹ の基準の候補の数値（2026-12-02、利用者の指示）。

当てはめはしない。20 fold（data/record_cv/splits.csv）の外側学習 48 だけから重みを作る。
- 目標：V′ はそのまま。Ca′ は褪色の項を除く：Ca′ − ρ(t − t̄_pre)。ρ は fold ごとに、学習側の全記録の刺激前（フレーム 0〜199）の直線の傾きの中央値 [1/s]。
- 重み：w_c = n_c/σ_c²。σ_c² は学習側のその濃度の記録の、窓（200〜599）の各フレームの分散（ddof=1）の平均。濃度は 10⁻⁸〜10⁻⁵。
  - weight_share = w_c/Σw。influence = w_c·a_c²（振幅に対する相対誤差の効き方）を 10⁻⁵ で割ったもの。
- 揺れの仮の基準（主が実行の前に置いた。利用者の確認待ち）：各濃度の weight_share の、20 fold での最大/最小 ≤ 2。
- 10⁻⁹ の基準の候補
  - 案 a：観測の 10⁻⁹ の窓の RMS ÷ 雑音の大きさ √(σ_9²/m_9)（m_9 は評価側の 10⁻⁹ の記録数）。
  - 案 b：観測の 10⁻⁹ の窓の RMS ÷ 学習側の 10⁻⁸ の a。
  - 観測は学習側の平均と評価側の平均の両方。観測自身が満たさない基準は使えない。
- 基準線：学習平均と 0 を予測にしたときの、評価の得点 J = (1/4) Σ_c MSE_c/(σ_c²/m_c)（1 なら雑音の床と同じ水準）と、1/d² の 4 濃度の J。
"""
import os

import numpy as np
import pandas as pd

from awa_vca import check_folder
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.record_cv_data import load_splits, select_split
from v_ca_record_covariation import load

FS = 20.0
PRE = slice(0, 200)
WINDOW = slice(200, 600)
FOUR = [-8, -7, -6, -5]
SPLITS = "data/record_cv/splits.csv"
SHARE_RATIO_LIMIT = 2.0        # 仮の基準：weight_share の fold 間の最大/最小
T = np.arange(600) / FS
T_PRE = T[PRE].mean()          # 4.975 s


def pre_slope(trace: np.ndarray) -> float:
    """trace (600,) の刺激前の直線の傾き [1/s]。"""
    return float(np.polyfit(T[PRE], trace[PRE], 1)[0])


def rms(trace: np.ndarray) -> float:
    return float(np.sqrt(np.mean(trace[WINDOW] ** 2)))


def spread(records: np.ndarray) -> float:
    """records (n, 600) → σ²（窓の各フレームの分散の平均）。"""
    if len(records) < 2:
        raise ValueError(f"分散に記録が 2 本以上要る: {len(records)}")
    return float(records[:, WINDOW].var(axis=0, ddof=1).mean())


def fold_rows(fold: str, output: str, train: np.ndarray, train_c: np.ndarray, ev: np.ndarray, ev_c: np.ndarray) -> tuple:
    """1 fold・1 出力の重みの行、10⁻⁹ の行、基準線の行。"""
    sigma2 = {c: spread(train[train_c == c]) for c in FOUR + [-9]}
    n = {c: int(np.sum(train_c == c)) for c in FOUR}
    m = {c: int(np.sum(ev_c == c)) for c in FOUR + [-9]}
    mean = {c: train[train_c == c].mean(axis=0) for c in FOUR + [-9]}
    a = {c: rms(mean[c]) for c in FOUR}
    w = {c: n[c] / sigma2[c] for c in FOUR}
    weights = [dict(fold=fold, output=output, log10_c=c, n_train=n[c], sigma2=sigma2[c], a=a[c],
                    weight_share=w[c] / sum(w.values()), influence=w[c] * a[c] ** 2 / (w[-5] * a[-5] ** 2),
                    inverse_d2_influence=1.0) for c in FOUR]
    ev_mean9 = ev[ev_c == -9].mean(axis=0)
    noise9 = np.sqrt(sigma2[-9] / m[-9])
    low = dict(fold=fold, output=output, train_rms9=rms(mean[-9]), eval_rms9=rms(ev_mean9), noise9=noise9, a8=a[-8],
               a_train=rms(mean[-9]) / noise9, a_eval=rms(ev_mean9) / noise9,
               b_train=rms(mean[-9]) / a[-8], b_eval=rms(ev_mean9) / a[-8])
    refs = []
    for name, prediction in [("train_mean", mean), ("zero", {c: np.zeros(600) for c in FOUR})]:
        mse = {c: np.mean((prediction[c][WINDOW] - ev[ev_c == c].mean(axis=0)[WINDOW]) ** 2) for c in FOUR}
        refs.append(dict(fold=fold, output=output, reference=name,
                         j_noise=np.mean([mse[c] / (sigma2[c] / m[c]) for c in FOUR]),
                         j_inverse_d2=np.mean([mse[c] / a[c] ** 2 for c in FOUR])))
    return weights, low, refs


def summary(weights: pd.DataFrame) -> pd.DataFrame:
    g = weights.groupby(["output", "log10_c"])
    out = g.agg(share_min=("weight_share", "min"), share_median=("weight_share", "median"), share_max=("weight_share", "max"),
                influence_min=("influence", "min"), influence_median=("influence", "median"), influence_max=("influence", "max")).reset_index()
    out["share_ratio"] = out.share_max / out.share_min
    out["within_limit"] = out.share_ratio <= SHARE_RATIO_LIMIT
    return out


def quantiles(frame: pd.DataFrame, columns: list, by: list) -> pd.DataFrame:
    rows = []
    for key, part in frame.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        for col in columns:
            q = part[col].quantile([0.0, 0.5, 1.0]).to_numpy()
            rows.append(dict(zip(by, key)) | dict(quantity=col, min=q[0], median=q[1], max=q[2]))
    return pd.DataFrame(rows)


def report(summ: pd.DataFrame, low_q: pd.DataFrame, ref_q: pd.DataFrame, rho: pd.Series) -> str:
    return "\n".join([
        "# 4 濃度の J の重み n_c/σ_c² の揺れと、10⁻⁹ の基準の候補",
        "",
        "- 20 fold の外側学習 48 だけから計算。当てはめなし。Ca′ は fold ごとの ρ で褪色を除いた目標。",
        f"- ρ [1/s] の 20 fold の範囲：{rho.min():.4f}〜{rho.max():.4f}（中央値 {rho.median():.4f}）。",
        f"- 揺れの仮の基準（実行の前に主が置いた。利用者の確認待ち）：weight_share の最大/最小 ≤ {SHARE_RATIO_LIMIT}。",
        "",
        "## 重みの揺れ（weight_share = w_c/Σw、influence = 相対誤差の効き方の 10⁻⁵ 比。1/d² ではすべて 1）",
        "",
        markdown_table(summ),
        "",
        "## 10⁻⁹ の基準の候補（観測自身の値。基準はこれより上に置かないと観測が満たさない）",
        "",
        "- a_*：観測の 10⁻⁹ の窓の RMS ÷ √(σ_9²/m_9)。b_*：同じ RMS ÷ 学習側の 10⁻⁸ の a。train は学習側の平均、eval は評価側の平均。",
        "",
        markdown_table(low_q),
        "",
        "## 基準線（評価側。j_noise = (1/4) Σ MSE_c/(σ_c²/m_c)、j_inverse_d2 = (1/4) Σ MSE_c/a_c²）",
        "",
        markdown_table(ref_q),
        "",
        "## 限界",
        "",
        "- σ_c² は学習側の 6〜12 記録から。窓全体で 1 つの値にしたので、時間で一様に重みづけている。",
        "- 評価側の 10⁻⁹ は 2 記録で、eval の比は揺れが大きい。",
    ])


def main() -> None:
    v, ca, log10_c, ids = load()
    index = {rid: i for i, rid in enumerate(ids)}
    splits = load_splits(SPLITS)
    with check_folder.run_folder("concentration_weight_check", "4 濃度の J の重み n_c/σ_c² の fold 間の揺れと 10⁻⁹ の基準の候補") as folder:
        weights, lows, refs, rhos = [], [], [], {}
        for s in [1, 2, 3, 4, 5]:
            for o in [1, 2, 3, 4]:
                split = select_split(splits, s, o)
                ti = [index[p] for p in split[split.role == "outer_train"].pair_id]
                ei = [index[p] for p in split[split.role == "outer_eval"].pair_id]
                fold = f"{s}-{o}"
                rho = float(np.median([pre_slope(r) for r in ca[ti]]))
                rhos[fold] = rho
                ca_target = ca - rho * (T - T_PRE)
                for output, y in [("V", v), ("Ca", ca_target)]:
                    w_rows, low, ref = fold_rows(fold, output, y[ti], log10_c[ti], y[ei], log10_c[ei])
                    weights += w_rows
                    lows.append(low)
                    refs += ref
        weights, lows, refs = pd.DataFrame(weights), pd.DataFrame(lows), pd.DataFrame(refs)
        rho = pd.Series(rhos)
        summ = summary(weights)
        low_q = quantiles(lows, ["a_train", "a_eval", "b_train", "b_eval"], ["output"])
        ref_q = quantiles(refs, ["j_noise", "j_inverse_d2"], ["output", "reference"])
        weights.to_csv(os.path.join(folder, "fold_weights.csv"), index=False)
        summ.to_csv(os.path.join(folder, "weight_summary.csv"), index=False)
        lows.to_csv(os.path.join(folder, "low_concentration.csv"), index=False)
        refs.to_csv(os.path.join(folder, "references.csv"), index=False)
        rho.rename("rho").to_csv(os.path.join(folder, "rho.csv"), index_label="fold")
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report(summ, low_q, ref_q, rho) + "\n")
        print(folder)


if __name__ == "__main__":
    main()
