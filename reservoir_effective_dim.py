"""リザバーの状態の有効な次元（docs/reservoir_reduction_plan.md の段階 0）。観測は使わない。

5 濃度の刺激を入れた状態を縦に並べた X (3000, N) を、中心化せずに特異値分解する。
- 累積の寄与 Σ_{i≤r} σ_i² / Σ σ_i² が 90・99・99.9 % に達する最小の r（r90・r99・r999）。
- 時間の基底の近さ：X = U S Vᵀ の U の上位 r 列（読み出しが作れる時間の形の空間）を、
  同じ seed・同じ点の N = 256 と比べた主角度の cos の最小値（r = N = 256 の r99 と r999）。
反復刺激の入力は含めない（計画の決めてほしい点 4 は未決）。
使い方：python reservoir_effective_dim.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from awa_vca import single_reservoir
from awa_vca.plot import _pyplot
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.data import stimulus

CONFIG = dict(
    n_nodes=[16, 32, 64, 128, 256],
    matrix_seeds=[20261201, 20261202, 20261203, 20261204, 20261205],
    points=[dict(alpha=0.3, input_scale=0.3), dict(alpha=0.03, input_scale=0.3),
            dict(alpha=0.3, input_scale=0.03), dict(alpha=0.03, input_scale=0.03)],
    density=0.2, spectral_radius=0.9,
    log10_concentrations=[-9, -8, -7, -6, -5],
)
REFERENCE_N = 256


def states(n: int, seed: int, alpha: float, input_scale: float) -> np.ndarray:
    """5 濃度の状態を縦に並べた X (5·600, n)。"""
    m = single_reservoir.make_matrices(seed, n, CONFIG["density"], CONFIG["spectral_radius"], input_scale)
    return np.vstack([single_reservoir.run(m, stimulus(c), alpha) for c in CONFIG["log10_concentrations"]])


def rank_for(singular: np.ndarray, level: float) -> int:
    """累積の寄与が level 以上になる最小の r。"""
    share = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    return int(np.searchsorted(share, level) + 1)


def min_cos(u_a: np.ndarray, u_b: np.ndarray) -> float:
    """正規直交の列 u_a・u_b が張る空間の主角度の cos の最小値。"""
    return float(np.linalg.svd(u_a.T @ u_b, compute_uv=False).min())


def main() -> int:
    with run_folder("reservoir_effective_dim", "リザバーの状態の有効な次元（ノード数・seed・α/input_scale、観測なし）") as folder:
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump(CONFIG, f, ensure_ascii=False, indent=1)
        rows, spectra = [], {}
        for p in CONFIG["points"]:
            for seed in CONFIG["matrix_seeds"]:
                svd = {}
                for n in CONFIG["n_nodes"]:
                    x = states(n, seed, p["alpha"], p["input_scale"])
                    if not np.all(np.isfinite(x)):
                        raise ValueError(f"状態に非有限値: n={n} seed={seed} {p}")
                    u, s, _ = np.linalg.svd(x, full_matrices=False)
                    svd[n] = (u, s)
                    spectra[(p["alpha"], p["input_scale"], seed, n)] = s
                u_ref, s_ref = svd[REFERENCE_N]
                r_ref = {lv: rank_for(s_ref, lv) for lv in (0.99, 0.999)}
                for n, (u, s) in svd.items():
                    row = dict(alpha=p["alpha"], input_scale=p["input_scale"], seed=seed, n=n)
                    row.update(r90=rank_for(s, 0.90), r99=rank_for(s, 0.99), r999=rank_for(s, 0.999))
                    for lv, r in r_ref.items():
                        tag = "r99" if lv == 0.99 else "r999"
                        row[f"cos_vs256_{tag}"] = min_cos(u[:, :r], u_ref[:, :r]) if r <= n else np.nan
                        row[f"ref256_{tag}"] = r
                    rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(folder, "effective_dim.csv"), index=False)

        summary = table.groupby(["alpha", "input_scale", "n"]).agg(
            r90_min=("r90", "min"), r90_max=("r90", "max"), r99_min=("r99", "min"), r99_max=("r99", "max"),
            r999_min=("r999", "min"), r999_max=("r999", "max"),
            cos_r99_min=("cos_vs256_r99", "min"), cos_r999_min=("cos_vs256_r999", "min")).reset_index()
        summary.to_csv(os.path.join(folder, "summary.csv"), index=False)

        ref = table[table.n == REFERENCE_N].set_index(["alpha", "input_scale", "seed"]).r999
        table["r999_minus_256"] = [r.r999 - ref[(r.alpha, r.input_scale, r.seed)] for r in table.itertuples()]
        within = table.groupby("n").r999_minus_256.apply(lambda d: bool((d.abs() <= 1).all()))
        n_star = int(min(n for n, ok in within.items() if ok and all(within[m] for m in within.index if m >= n)))
        table.to_csv(os.path.join(folder, "effective_dim.csv"), index=False)
        diff = table.groupby(["alpha", "input_scale", "n"]).r999_minus_256.agg(["min", "max"]).reset_index()

        plt = _pyplot()
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
        for ax, p in zip(axes, CONFIG["points"]):
            for n, color in zip(CONFIG["n_nodes"], plt.cm.viridis(np.linspace(0, 0.9, len(CONFIG["n_nodes"])))):
                s = spectra[(p["alpha"], p["input_scale"], CONFIG["matrix_seeds"][0], n)]
                ax.semilogy(np.arange(1, len(s) + 1)[:40], (s ** 2 / np.sum(s ** 2))[:40], ".-", color=color, label=f"N={n}")
            ax.set_title(f"α={p['alpha']}, input_scale={p['input_scale']}")
            ax.set_xlabel("主成分の番号")
        axes[0].set_ylabel("寄与（σ²/Σσ²）")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "spectra_seed1.png"), dpi=120)

        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write("\n".join([
                "# リザバーの状態の有効な次元（段階 0）",
                "",
                "- 計画：docs/reservoir_reduction_plan.md の段階 0（2026-12-01、利用者の指示で実行）。観測は使わない。反復刺激の入力は含めない（未決）。",
                f"- 格子：N {CONFIG['n_nodes']} × 行列 seed {len(CONFIG['matrix_seeds'])} 個 × (α, input_scale) 4 点。X = 5 濃度 × 600 フレームの状態 (3000, N)、中心化しない特異値分解。",
                "- r90・r99・r999：累積の寄与が 90・99・99.9 % に達する最小の本数。cos：U の上位 r 列が張る時間の基底と、同じ seed・点の N = 256 のものとの主角度の cos の最小（r は N = 256 の r99・r999。r > N は空欄）。",
                "",
                "## seed 5 個の範囲",
                markdown_table(summary, 3),
                "",
                "## 計画の基準：r999 の、同じ seed・点の N = 256 との差（全 seed・全点で |差| ≤ 1 になる最小の N が N*）",
                markdown_table(diff, 0),
                "",
                f"- N* = {n_star}（それ以上のすべての N でも基準を満たす最小の N）。",
                "",
                "## 解釈",
                "（案を利用者に見せたあとに追記する）",
                "",
            ]))
        print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
