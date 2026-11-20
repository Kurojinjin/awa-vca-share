"""基本構造の比較：T100・S100・S200（主）と T100-both・T100-tied（補助）（docs/structure_comparison_design.md 第 2 版）。

使い方（リポジトリの根から）:
    python structure_compare.py --searches 1 2 3 --budget 128 --name structure_compare
    python structure_compare.py --searches 1 --budget 8 --name structure_compare_smoke      # 短い確認

流れ:
  1. train の 48 記録だけを読む（test の行は読み込み前に除く）
  2. 実行前の照合：T100 の経路で旧 Sobol の候補 0〜15 の S1 を計算し、旧 scores.npz と相対差 1e−10 以内か確かめる（違えば止まる）
  3. 候補 × 探索（Sobol の scramble seed）ごとに、budget 点を選択用の行列 seed で評価する（評価のたびに追記）
  4. 全候補・全探索の選択が終わってから、(h*, β*) を固定し、fresh の行列 seed で S1 を評価する。選び直さない
  5. 探索ごと・fresh seed ごとの S1、対の差、評価回数ごとの最良値、参照、図を保存する
S1(h, β) = mean_seed mean_fold MSE(V̂_held, ȳ_held)。f(h) = min_β S1(h, β)（同点は大きい β）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"                     # numpy を読む前に BLAS を 1 スレッドにする

import argparse
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
from scipy.stats import qmc

from awa_vca import data, output, plot, reservoir, single_reservoir, train
from awa_vca.data import file_sha256
from run import check_source_hashes
from search_compare import BETAS, MARGIN, OLD_CONFIG, OLD_KEYS, OLD_SCORES, append_csv, objective_from_scores

SELECTION_SEEDS = [20261109, 20261110, 20261111, 20261112, 20261113]
FRESH_SEEDS = [20261114, 20261115, 20261116, 20261117, 20261118]
DENSITY, SPECTRAL_RADIUS = 0.2, 0.9
T_SPACE = {"alpha_s": (0.01, 0.5), "alpha_v": (0.02, 1.0), "input_scale": (0.01, 1.0), "inter_scale": (0.03, 1.0)}
S_SPACE = {"alpha": (0.01, 1.0), "input_scale": (0.01, 1.0)}
MODELS = {
    "T100": dict(role="主", space=T_SPACE),
    "S100": dict(role="主", space=S_SPACE, n=100),
    "S200": dict(role="主", space=S_SPACE, n=200),
    "T100-both": dict(role="補助", space=T_SPACE),
    "T100-tied": dict(role="補助", space={"alpha": (0.02, 0.5), "input_scale": (0.01, 1.0), "inter_scale": (0.03, 1.0)}),
}
PAIRS = [("T100", "S100"), ("T100", "S200"), ("S100", "S200"), ("T100-both", "T100"), ("T100-both", "S200"), ("T100-tied", "T100")]
SEQUENCE_LENGTH = 128
MAX_DIMENSION = max(len(v["space"]) for v in MODELS.values())
REPRODUCTION_TOLERANCE = 1e-10
CODE_FILES = ["structure_compare.py", "search_compare.py", "run.py", "awa_vca/single_reservoir.py", "awa_vca/reservoir.py",
              "awa_vca/train.py", "awa_vca/data.py", "awa_vca/output.py", "docs/structure_comparison_design.md",
              "data/recordings.csv", OLD_SCORES, OLD_CONFIG]


# ---------------------------------------------------------------- 状態と S1
def to_params(z: np.ndarray, space: dict) -> dict:
    """[0, 1]^d → 変数（対数で一様）。"""
    return {key: float(np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo)))) for v, (key, (lo, hi)) in zip(z, space.items())}


def sobol_unit(d: int, seed: int, n: int) -> np.ndarray:
    """Sobol(d, scramble, seed) の先頭 n 点 (n, d)。128 点を作って先頭を使う。"""
    if n > SEQUENCE_LENGTH:
        raise ValueError(f"n ≤ {SEQUENCE_LENGTH}")
    return qmc.Sobol(d, scramble=True, seed=seed).random(SEQUENCE_LENGTH)[:n]


def readout_features(model: str, params: dict, seed: int, concentrations: list) -> dict:
    """候補の読み出しに入る状態 {c: X_c (600, P)}。"""
    if model in ("S100", "S200"):
        m = single_reservoir.make_matrices(seed, MODELS[model]["n"], DENSITY, SPECTRAL_RADIUS, params["input_scale"])
        return {c: single_reservoir.run(m, data.stimulus(c), params["alpha"]) for c in concentrations}
    m = reservoir.make_matrices(seed, 100, 100, DENSITY, SPECTRAL_RADIUS, params["input_scale"], params["inter_scale"])
    if model == "T100-tied":
        alpha_s = alpha_v = params["alpha"]
    else:
        alpha_s, alpha_v = params["alpha_s"], params["alpha_v"]
    states = {c: reservoir.run(m, data.stimulus(c), alpha_s, alpha_v) for c in concentrations}
    if model == "T100-both":
        return {c: np.hstack([xs, xv]) for c, (xs, xv) in states.items()}
    return {c: xv for c, (_, xv) in states.items()}


def s1_scores(model: str, params: dict, seeds: list, betas: list, voltage: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """MSE(seed, fold, β) (len(seeds), 4, len(betas))。fold は train の濃度の昇順。"""
    concentrations = sorted(set(log10_c))
    scores = np.empty((len(seeds), len(concentrations), len(betas)))
    for s, seed in enumerate(seeds):
        states = readout_features(model, params, seed, concentrations)
        terms = train.gram_terms(states, voltage, log10_c)
        for f, held in enumerate(concentrations):
            mean = voltage[log10_c == held].mean(0)
            for b, beta in enumerate(betas):
                w = train.solve_readout(terms, [c for c in concentrations if c != held], beta)
                scores[s, f, b] = np.mean((states[held] @ w - mean) ** 2)
    if not np.isfinite(scores).all():
        raise ValueError(f"S1 に有限でない値がある: {model} {params}")
    return scores


# ---------------------------------------------------------------- 探索・選択・fresh
def search(folder, model, search_seed, budget, voltage, log10_c) -> None:
    space = MODELS[model]["space"]
    for n, z in enumerate(sobol_unit(len(space), search_seed, budget), start=1):
        params = to_params(z, space)
        perf, cpu = time.perf_counter(), time.process_time()
        scores = s1_scores(model, params, SELECTION_SEEDS, BETAS, voltage, log10_c)
        f, beta = objective_from_scores(scores)
        z_columns = {f"z{j}": float(z[j]) if j < len(z) else np.nan for j in range(MAX_DIMENSION)}   # 列を全候補でそろえる
        row = dict(model=model, search=search_seed, n=n, **z_columns, f=f, beta=beta,
                   eval_seconds=time.perf_counter() - perf, eval_cpu_seconds=time.process_time() - cpu,
                   params=json.dumps(params))
        append_csv(os.path.join(folder, "evaluations.csv"), row)
        flat = {f"s{s}_f{k}_b{b}": float(scores[s, k, b])
                for s in range(scores.shape[0]) for k in range(scores.shape[1]) for b in range(len(BETAS))}
        append_csv(os.path.join(folder, "scores.csv"), dict(model=model, search=search_seed, n=n, **flat))


def select(evaluations: pd.DataFrame) -> pd.DataFrame:
    """探索ごとに (h*, β*)：小さい f → 大きい β → 小さい n。"""
    rows = []
    for (model, search_seed), e in evaluations.groupby(["model", "search"], sort=False):
        best = e.sort_values(["f", "beta", "n"], ascending=[True, False, True]).iloc[0]
        d = len(MODELS[model]["space"])
        z = np.array([best[f"z{j}"] for j in range(d)])
        rows.append(dict(model=model, role=MODELS[model]["role"], search=int(search_seed), n=int(best.n), f_selection=best.f,
                         beta=best.beta, params=best.params,
                         z_at_edge=";".join(k for k, v in zip(MODELS[model]["space"], z) if v < 0.05 or v > 0.95),
                         beta_at_grid_edge=best.beta in (BETAS[0], BETAS[-1])))
    return pd.DataFrame(rows)


def fresh(folder, selected: pd.DataFrame, voltage, log10_c) -> pd.DataFrame:
    """選んだ (h*, β*) を固定し、fresh の行列 seed で評価する。返り値：fresh seed ごとの S1。"""
    rows = []
    for _, sel in selected.iterrows():
        scores = s1_scores(sel.model, json.loads(sel.params), FRESH_SEEDS, [sel.beta], voltage, log10_c)[:, :, 0]
        for s, seed in enumerate(FRESH_SEEDS):
            for k in range(scores.shape[1]):
                append_csv(os.path.join(folder, "fresh_scores.csv"),
                           dict(model=sel.model, search=sel.search, fresh_seed=seed, fold=k, beta=sel.beta, mse=float(scores[s, k])))
            rows.append(dict(model=sel.model, role=sel.role, search=sel.search, fresh_seed=seed, s1_fresh=float(scores[s].mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 集計
def differences(per_seed: pd.DataFrame) -> pd.DataFrame:
    """対の差 Δ = S1_fresh(a) − S1_fresh(b)。探索の番号ごとに、fresh seed ごとと 5 seed の平均。"""
    rows = []
    table = per_seed.pivot_table(index=["search", "fresh_seed"], columns="model", values="s1_fresh")
    for a, b in PAIRS:
        if a not in table or b not in table:
            continue
        delta = table[a] - table[b]
        for (search_seed, seed), value in delta.items():
            rows.append(dict(pair=f"{a} − {b}", search=search_seed, fresh_seed=seed, delta=value, label=label(value, a, b)))
        for search_seed, value in delta.groupby(level=0).mean().items():
            rows.append(dict(pair=f"{a} − {b}", search=search_seed, fresh_seed="平均", delta=value, label=label(value, a, b)))
    return pd.DataFrame(rows)


def label(delta: float, a: str, b: str) -> str:
    if abs(delta) < MARGIN:
        return "差が指定幅内"
    return f"{a} が幅を超えて小さい" if delta < 0 else f"{b} が幅を超えて小さい"


def references(voltage: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    """train の平均だけから作る、外した濃度の参照波形の MSE（内側は両隣の内挿、全 fold で最も近い濃度）。"""
    concentrations = sorted(set(log10_c))
    means = {c: voltage[log10_c == c].mean(0) for c in concentrations}
    rows = []
    for held in concentrations:
        rest = [c for c in concentrations if c != held]
        nearest = min(rest, key=lambda c: (abs(c - held), c))
        rows.append(dict(held_out=held, reference="nearest", mse=float(np.mean((means[nearest] - means[held]) ** 2))))
        lower, upper = [c for c in rest if c < held], [c for c in rest if c > held]
        if lower and upper:
            a, b = max(lower), min(upper)
            w = (held - a) / (b - a)
            rows.append(dict(held_out=held, reference="interp", mse=float(np.mean(((1 - w) * means[a] + w * means[b] - means[held]) ** 2))))
    return pd.DataFrame(rows)


def check_reproduction(voltage, log10_c) -> dict:
    old = np.load(OLD_SCORES)["mse"]
    candidates = json.load(open(OLD_CONFIG))["search"]["candidates"]
    worst = 0.0
    for i in range(16):
        params = {key: candidates[i][old_key] for key, old_key in OLD_KEYS.items()}
        worst = max(worst, float(np.max(np.abs(s1_scores("T100", params, SELECTION_SEEDS, BETAS, voltage, log10_c) / old[i] - 1))))
    if worst > REPRODUCTION_TOLERANCE:
        raise ValueError(f"旧 S1 の再現が基準を満たさない: {worst:.3g}")
    return dict(check="実行前：T100 の経路で旧候補 0〜15 の S1", max_rel_diff=worst, passed=True)


def plot_results(folder: str, evaluations: pd.DataFrame, per_seed: pd.DataFrame) -> None:
    plt = plot._pyplot()
    colors = dict(zip(MODELS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for (model, _), e in evaluations.groupby(["model", "search"], sort=False):
        e = e.sort_values("n")
        axes[0].plot(e.n, e.f.cummin(), color=colors[model], lw=1)
    for model, color in colors.items():
        axes[0].plot([], [], color=color, label=model)
    axes[0].set_xlabel("評価回数 n")
    axes[0].set_ylabel("その時点までの最良の S1（選択用の seed）")
    axes[0].legend(fontsize=7)
    for i, model in enumerate(MODELS):
        p = per_seed[per_seed.model == model]
        for k, (search_seed, g) in enumerate(p.groupby("search")):
            axes[1].scatter(np.full(len(g), i + (k - 1) * 0.15), g.s1_fresh, s=12, color=colors[model],
                            marker=["o", "s", "^"][k % 3])
    axes[1].set_xticks(range(len(MODELS)))
    axes[1].set_xticklabels(list(MODELS), fontsize=8)
    axes[1].set_ylabel("S1_fresh（fresh seed ごと。記号 = 探索）")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "figures", "structure_compare.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--searches", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not 1 <= args.budget <= SEQUENCE_LENGTH:
        raise ValueError(f"budget は 1〜{SEQUENCE_LENGTH}")
    with output.run_folder(args.name, f"基本構造の比較（探索 {args.searches}、予算 {args.budget}）") as folder:
        build(folder, args.searches, args.budget)


def build(folder: str, searches: list, budget: int) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, _, log10_c = data.load_traces(recordings)
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    json.dump(dict(design="docs/structure_comparison_design.md 第 2 版", searches=searches, budget=budget, betas=BETAS,
                   selection_seeds=SELECTION_SEEDS, fresh_seeds=FRESH_SEEDS, density=DENSITY, spectral_radius=SPECTRAL_RADIUS,
                   models={k: dict(role=v["role"], space=v["space"], n=v.get("n")) for k, v in MODELS.items()}, pairs=PAIRS,
                   margin=MARGIN, run_order="候補（MODELS の順）× 探索 → 全選択の後に fresh",
                   environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                                    threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
    pd.DataFrame([check_reproduction(voltage, log10_c)]).to_csv(os.path.join(folder, "old_reproduction.csv"), index=False)
    references(voltage, log10_c).to_csv(os.path.join(folder, "references.csv"), index=False)

    for model in MODELS:
        for search_seed in searches:
            print(f"{model} 探索 {search_seed} 開始 {time.strftime('%H:%M:%S')}", flush=True)
            search(folder, model, search_seed, budget, voltage, log10_c)

    evaluations = pd.read_csv(os.path.join(folder, "evaluations.csv"))
    selected = select(evaluations)
    selected.to_csv(os.path.join(folder, "selected.csv"), index=False)
    print(f"fresh 開始 {time.strftime('%H:%M:%S')}", flush=True)
    per_seed = fresh(folder, selected, voltage, log10_c)
    per_seed.to_csv(os.path.join(folder, "fresh_summary.csv"), index=False)
    differences(per_seed).to_csv(os.path.join(folder, "differences.csv"), index=False)
    best = [dict(model=m, search=s, n=int(r.n), best_f=float(b)) for (m, s), e in evaluations.groupby(["model", "search"], sort=False)
            for (_, r), b in zip(e.sort_values("n").iterrows(), e.sort_values("n").f.cummin())]
    pd.DataFrame(best).to_csv(os.path.join(folder, "best_so_far.csv"), index=False)
    os.makedirs(os.path.join(folder, "figures"))
    plot_results(folder, evaluations, per_seed)
    print(folder)


if __name__ == "__main__":
    main()
