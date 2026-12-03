"""リザバーの上位の主成分だけを読み出したときの、V と Ca の濃度別平均の再現（docs/reservoir_reduction_plan.md 付録）。

- 主成分：5 濃度の刺激での状態 X (3000, N) を中心化せずに特異値分解し、右特異ベクトルの上位 r 本 P_r (N, r)。観測は使わない。
  特徴 F = X P_r（尺度はそのまま、白色化しない）。r = N（主成分にせず生の X）も並べる。
- 読み出し：ŷ_c = F_c w。濃度別平均への重みつきリッジ（record_cv_objective.ridge_weights、ω_c は学習側の尺度）。
- β：外側学習 48 の内側 3 fold（T_k 32 で学習、V_k 16 で採点）の J_sel が最小の β。同値は大きい β（罰則の強い方）を取る。
- 採点：外側評価 16 の濃度別平均への Q_c = M_c / d_c²（d は外側学習の尺度）の 5 濃度の平均 = J_out。分割表の 20 fold。
- 対照：外側学習の平均（train_mean）と 0（zero）。V と Ca は同じ手順で別々に読む（どちらも結合モデルではない）。
使い方：python pc_readout_reconstruction.py
"""
import json
import multiprocessing
import os
import sys

import numpy as np
import pandas as pd

from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_scoring as rs
from awa_vca import single_reservoir
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.data import stimulus
from awa_vca.plot import _pyplot
from awa_vca.record_cv_data import load_splits, select_split
import v_ca_record_covariation as covariation

CONFIG = dict(
    n_nodes=[64, 128, 256],
    matrix_seeds=[20261201, 20261202, 20261203],
    points=[dict(alpha=0.3, input_scale=0.3), dict(alpha=0.03, input_scale=0.3),
            dict(alpha=0.3, input_scale=0.03), dict(alpha=0.03, input_scale=0.03)],
    density=0.2, spectral_radius=0.9,
    ranks=list(range(1, 21)),
    concentrations=[-9, -8, -7, -6, -5],
    splits="data/record_cv/splits.csv",
    split_sets=[1, 2, 3, 4, 5], outer_folds=[1, 2, 3, 4],
    w2_coefficient=0.5, w3_ratio=100.0,
)
PROCESSES = 12
CONFIG["betas"] = json.load(open("configs/record_cv_outer.json"))["candidates"]["beta_main"]


# ---------------------------------------------------------------- 特徴
def reservoir_states(n: int, seed: int, alpha: float, input_scale: float) -> np.ndarray:
    """状態 X (C, 600, n)。"""
    m = single_reservoir.make_matrices(seed, n, CONFIG["density"], CONFIG["spectral_radius"], input_scale)
    return np.array([single_reservoir.run(m, stimulus(c), alpha) for c in CONFIG["concentrations"]])


def pc_features(x: np.ndarray, ranks: list) -> dict:
    """X (C, 600, n) → {r: F = X P_r (C, 600, r)}。P_r は中心化しない特異値分解の上位 r 本。"""
    _, _, vt = np.linalg.svd(x.reshape(-1, x.shape[2]), full_matrices=False)
    return {r: x @ vt[:r].T for r in ranks}


# ---------------------------------------------------------------- 学習と採点
def scales_for(records: np.ndarray, log10_c: np.ndarray) -> dict:
    return ro.denominators(records, log10_c, CONFIG["concentrations"], CONFIG["w2_coefficient"], CONFIG["w3_ratio"])


def j_score(prediction: np.ndarray, records: np.ndarray, log10_c: np.ndarray, d: np.ndarray) -> float:
    """(1/C) Σ_c M_c / d_c²。prediction (C, 600)、records は採点側の記録。"""
    mean = rs.concentration_means(records, log10_c, CONFIG["concentrations"])
    return rs.fold_score(rs.normalized_mse(rs.window_mse(prediction, mean), d))


def choose_beta(f: np.ndarray, records: np.ndarray, log10_c: np.ndarray, inner: np.ndarray) -> float:
    """内側 3 fold の J_sel が最小の β（同値は大きい β）。inner (48,) は内側の番号 1〜3。"""
    j = np.zeros(len(CONFIG["betas"]))
    for k in (1, 2, 3):
        train, val = inner != k, inner == k
        scales = scales_for(records[train], log10_c[train])
        for i, w in enumerate(ro.ridge_weights(f, scales, CONFIG["betas"])):
            j[i] += j_score(f @ w, records[val], log10_c[val], scales["d"]) / 3
    best = np.flatnonzero(np.isclose(j, j.min(), rtol=1e-9, atol=1e-12))
    return float(CONFIG["betas"][best.max()])


def fit_and_score(f: np.ndarray, data: dict) -> dict:
    beta = choose_beta(f, data["train"], data["train_c"], data["inner"])
    scales = scales_for(data["train"], data["train_c"])
    w = ro.ridge_weights(f, scales, [beta])[0]
    return dict(beta=beta, j_train=j_score(f @ w, data["train"], data["train_c"], scales["d"]),
                j_out=j_score(f @ w, data["eval"], data["eval_c"], scales["d"]))


def fold_data(split: pd.DataFrame, traces: np.ndarray, ids: list, log10_c: np.ndarray) -> dict:
    index = {rid: i for i, rid in enumerate(ids)}
    train = split[split.role == "outer_train"]
    ev = split[split.role == "outer_eval"]
    ti, ei = [index[p] for p in train.pair_id], [index[p] for p in ev.pair_id]
    return dict(train=traces[ti], train_c=log10_c[ti], inner=train.inner_fold.to_numpy(int),
                eval=traces[ei], eval_c=log10_c[ei])


def references(data: dict) -> dict:
    scales = scales_for(data["train"], data["train_c"])
    zero = np.zeros((len(CONFIG["concentrations"]), 600))
    return dict(train_mean=j_score(scales["mean"], data["eval"], data["eval_c"], scales["d"]),
                zero=j_score(zero, data["eval"], data["eval_c"], scales["d"]))


def run_combo(args: tuple) -> list:
    """1 つの (N, seed, 点) で、V・Ca × 20 fold × 全 r を学習・採点した行のリスト。"""
    n, seed, p, fold_sets = args
    x = reservoir_states(n, seed, p["alpha"], p["input_scale"])
    if not np.isfinite(x).all():
        raise ValueError(f"状態に非有限値: n={n} seed={seed} {p}")
    features = pc_features(x, CONFIG["ranks"])
    features[n] = x
    rows = []
    for target, sets in fold_sets.items():
        for s, o, data in sets:
            for r, f in features.items():
                rows.append(dict(target=target, n=n, seed=seed, alpha=p["alpha"], input_scale=p["input_scale"],
                                 split_set=s, outer_fold=o, r=r, **fit_and_score(f, data)))
    return rows


# ---------------------------------------------------------------- 報告
def figure(path: str, summary: pd.DataFrame, refs: pd.DataFrame) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    colors = dict(zip(CONFIG["n_nodes"], ["#4c72b0", "#55a868", "#c44e52"]))
    for row, target in enumerate(["V", "Ca"]):
        ref = refs[refs.target == target].groupby("reference").j_out.median()
        for col, p in enumerate(CONFIG["points"]):
            ax = axes[row, col]
            for n in CONFIG["n_nodes"]:
                s = summary[(summary.target == target) & (summary.n == n) & (summary.alpha == p["alpha"]) & (summary.input_scale == p["input_scale"])]
                pcs = s[s.r != n].sort_values("r")
                ax.plot(pcs.r, pcs.j_out_median, ".-", color=colors[n], label=f"N={n}（上位 r 本）")
                ax.axhline(float(s[s.r == n].j_out_median.iloc[0]), color=colors[n], ls=":", lw=1, label=f"N={n}（生の X）")
            ax.axhline(ref["train_mean"], color="0.4", ls="--", lw=1, label="学習平均")
            ax.set_title(f"{target}：α={p['alpha']}, input_scale={p['input_scale']}", fontsize=9)
            ax.set_ylim(0, min(2.0, ref["zero"] * 1.1))
            if row == 1:
                ax.set_xlabel("主成分の本数 r")
        axes[row, 0].set_ylabel("J_out（20 fold の中央値、seed 間の中央値）")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> int:
    with run_folder("pc_readout_reconstruction", "リザバーの上位の主成分の読み出しで V・Ca の濃度別平均を再現（20 fold、リッジ）") as folder:
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump(CONFIG, f, ensure_ascii=False, indent=1)
        v, ca, log10_c, ids = covariation.load()
        splits = load_splits(CONFIG["splits"])
        folds = [(s, o, select_split(splits, s, o)) for s in CONFIG["split_sets"] for o in CONFIG["outer_folds"]]
        rows, ref_rows = [], []
        for target, traces in (("V", v), ("Ca", ca)):
            for s, o, split in folds:
                ref_rows += [dict(target=target, split_set=s, outer_fold=o, reference=k, j_out=x)
                             for k, x in references(fold_data(split, traces, ids, log10_c)).items()]
        fold_sets = {target: [(s, o, fold_data(split, traces, ids, log10_c)) for s, o, split in folds]
                     for target, traces in (("V", v), ("Ca", ca))}
        combos = [(n, seed, p, fold_sets) for n in CONFIG["n_nodes"] for seed in CONFIG["matrix_seeds"] for p in CONFIG["points"]]
        with multiprocessing.Pool(PROCESSES) as pool:
            for combo_rows in pool.imap_unordered(run_combo, combos):
                rows += combo_rows
                print(f"{len(rows) // len(combo_rows)}/{len(combos)} 完了", flush=True)
        scores, refs = pd.DataFrame(rows), pd.DataFrame(ref_rows)
        scores.to_csv(os.path.join(folder, "scores.csv"), index=False)
        refs.to_csv(os.path.join(folder, "references.csv"), index=False)

        keys = ["target", "n", "alpha", "input_scale", "r"]
        per_seed = scores.groupby(keys + ["seed"]).agg(j_out=("j_out", "median"), j_train=("j_train", "median")).reset_index()
        summary = per_seed.groupby(keys).agg(j_out_median=("j_out", "median"), j_out_seed_min=("j_out", "min"),
                                             j_out_seed_max=("j_out", "max"), j_train_median=("j_train", "median")).reset_index()
        summary.to_csv(os.path.join(folder, "summary.csv"), index=False)
        ref_summary = refs.groupby(["target", "reference"]).j_out.median().reset_index()
        figure(os.path.join(folder, "j_out_by_rank.png"), summary, refs)

        best = summary.loc[summary.groupby(["target", "n", "alpha", "input_scale"]).j_out_median.idxmin()]
        raw = summary[summary.r == summary.n]
        short = summary[summary.r.isin([1, 2, 3, 5, 10, 20]) | (summary.r == summary.n)]
        wide = short.pivot_table(index=["target", "alpha", "input_scale", "n"], columns="r", values="j_out_median").reset_index()
        wide.columns = [str(c) if not isinstance(c, (int, np.integer)) else f"r={c}" for c in wide.columns]
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write("\n".join([
                "# リザバーの上位の主成分の読み出しによる、V・Ca の濃度別平均の再現",
                "",
                "- 計画：docs/reservoir_reduction_plan.md 付録（2026-12-02、利用者の指示）。段階 0（results/2026-12-01/reservoir_effective_dim/151347/）の続き。",
                f"- 格子：N {CONFIG['n_nodes']} × 行列 seed {CONFIG['matrix_seeds']} × (α, input_scale) 4 点 × r 1〜20 と生の X（r = N の行）。分割表の 20 fold。",
                "- 読み出し：濃度別平均への重みつきリッジ。β は外側学習の内側 3 fold で選ぶ（同値は大きい β）。J_out = 外側評価 16 の濃度別平均への (1/5) Σ_c M_c/d_c²。",
                "- 値：fold の中央値を seed ごとに取り、seed の中央値・最小・最大。V と Ca は別々の読み出し（結合モデルではない）。",
                "",
                "## 対照（20 fold の中央値）",
                markdown_table(ref_summary, 3),
                "",
                "## J_out（seed の中央値）：r ごと（r = N の列は生の X）",
                markdown_table(wide, 3),
                "",
                "## J_out が最小の r（seed の中央値で）",
                markdown_table(best[keys + ["j_out_median", "j_out_seed_min", "j_out_seed_max", "j_train_median"]], 3),
                "",
                "## 生の X（全ノード）",
                markdown_table(raw[keys + ["j_out_median", "j_out_seed_min", "j_out_seed_max", "j_train_median"]], 3),
                "",
                "## 解釈",
                "（案を利用者に見せたあとに追記する）",
                "",
            ]))
        print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
