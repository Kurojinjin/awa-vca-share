"""段階 A の探索の点の配置を図示する（説明用。評価・選択はしない）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python sobol_illustration.py

- Sobol の点：nested_selection.sobol_unit（scramble、seed は v_search.scramble_seed）→ unit_to_params（対数で一様）。
  探索の記録（evaluations.jsonl の z）と、作り直した点が完全に一致することを照合する。
- 例：current S128 rep1（2 次元：α・input_scale）と current T128 rep1（4 次元のうち 2 つの射影）。
- 比較のため、同じ数の一様乱数（Generator、seed 0）の点も描く。
- TPE の点：同じ stream の TPE の記録（129〜1,024 番）を、Sobol の共有 128 点と並べて描く。
"""
import os
import json

import numpy as np

import v_search as vs
from awa_vca.nested_selection import STRUCTURES, search_space, sobol_unit, unit_to_params
from awa_vca.output import run_folder
from awa_vca.plot import _pyplot

SEARCH = "results/2026-11-12/155550_v_search"
N_INIT = 128
CASES = [("current", "S128", 1, ("alpha", "input_scale")), ("current", "T128", 1, ("alpha_s", "input_scale"))]


def records(series: str, structure: str, rep: int, method: str) -> list:
    path = os.path.join(vs.stream_dir(SEARCH, series, structure, rep, method), "evaluations.jsonl")
    return [json.loads(line) for line in open(path)]


def sobol_points(series: str, structure: str, rep: int, n: int) -> tuple:
    """(z (n, D), params のリスト)。記録の z と完全に一致しなければ止まる。"""
    kind, _ = STRUCTURES[structure]
    space = search_space(kind, series)
    z = sobol_unit(len(space), vs.scramble_seed(series, rep), n)
    rows = records(series, structure, rep, "sobol")
    recorded = np.array([r["z"] for r in sorted(rows, key=lambda r: r["trial"])][:n])
    if not np.array_equal(recorded, z):
        raise ValueError(f"Sobol の点が記録と違う: {series} {structure} rep{rep}")
    return z, [unit_to_params(v, space) for v in z], space


def panel(ax, xs, ys, space, keys, title, color, size=6) -> None:
    ax.scatter(xs, ys, s=size, color=color, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*space[keys[0]])
    ax.set_ylim(*space[keys[1]])
    ax.set_xlabel(keys[0])
    ax.set_ylabel(keys[1])
    ax.set_title(title, fontsize=10, loc="left")


def main() -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(len(CASES), 4, figsize=(18, 9.5))
    rng = np.random.default_rng(0)
    for r, (series, structure, rep, keys) in enumerate(CASES):
        z, params, space = sobol_points(series, structure, rep, 1024)
        idx = [list(space).index(k) for k in keys]
        lo = np.array([space[k][0] for k in keys])
        hi = np.array([space[k][1] for k in keys])
        to_x = lambda u: lo * (hi / lo) ** u
        first = to_x(z[:N_INIT][:, idx])
        panel(axes[r, 0], first[:, 0], first[:, 1], space, keys, f"{series} {structure} rep{rep}：Sobol の最初の 128 点（TPE と共有）", "#1f77b4", 10)
        allp = to_x(z[:, idx])
        panel(axes[r, 1], allp[:, 0], allp[:, 1], space, keys, "Sobol の 1,024 点", "#1f77b4", 4)
        rand = to_x(rng.random((N_INIT, 2)))
        panel(axes[r, 2], rand[:, 0], rand[:, 1], space, keys, "比較：一様乱数 128 点（対数で一様）", "0.4", 10)
        tpe = [row for row in records(series, structure, rep, "tpe") if row["trial"] > N_INIT]
        tx = np.array([[row["params"][k] for k in keys] for row in tpe])
        panel(axes[r, 3], tx[:, 0], tx[:, 1], space, keys, f"TPE の提案 {len(tpe)} 点（129〜1,024 番、色は順番）", "#d62728", 4)
        axes[r, 3].scatter(tx[:, 0], tx[:, 1], s=4, c=np.arange(len(tx)), cmap="viridis", lw=0)
    note = ("各パラメータは 下限 ×（上限 ÷ 下限）^z で、z ∈ [0, 1) は連続値（対数で一様。とびとびの格子ではない）。"
            "Sobol は低食い違い列で、乱数より隙間と重なりが少なく空間を埋める。scramble の seed は current が反復番号、wide が 100 + 反復番号。"
            "T128 は 4 次元（α_S・α_V・input_scale・inter_scale）のうち 2 次元への射影。")
    fig.text(0.01, 0.005, note, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    with run_folder("sobol_illustration", "探索の点の配置の図（Sobol・一様乱数・TPE。説明用）") as folder:
        for ext, kw in (("png", dict(dpi=200)), ("pdf", {})):
            p = os.path.join(folder, f"search_points.{ext}")
            fig.savefig(p, **kw)
            print(p)


if __name__ == "__main__":
    main()
