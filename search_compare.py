"""リザバー 4 変数の探索方法の比較：Sobol 継続 対 BO（docs/search_comparison_plan.md 第 3 版）。

使い方（リポジトリの根から）:
    python search_compare.py --replicates 0 1 2 3 4 5 6 7 8 9 10 --budget 128 --name search_method_compare
    python search_compare.py --replicates 0 1 --budget 24 --name search_method_smoke      # 短い確認

流れ:
  1. train の 48 記録だけを読む（test の行は読み込み前に除く）
  2. 実行前の照合：旧 Sobol の候補 0〜15 の S1 を計算し、旧 scores.npz と相対差 1e−10 以内か確かめる（違えば止まる）
  3. 反復 s ごとに：共通の初期点 16（Sobol seed s）→ Sobol 継続（同じ列の 17 点目〜）→ BO（16 点から逐次）→ 補助の腕（Sobol seed s + 100 の 1 点目〜）
     評価・S1 の配列・BO の記録は、評価のたびに CSV に追記する
  4. 反復 0 があれば、Sobol 継続の S1 を旧 scores.npz と照合する
  5. 最良値の推移、比較 1・2、損益分岐、図を保存する
S1(h, β) = mean_seed mean_fold MSE(V̂_held, ȳ_held)。f(h) = min_β S1(h, β)（同点は大きい β）。BO は y = log f を学習する。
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
import sklearn
from scipy.stats import qmc

from awa_vca import bo, data, output, plot, reservoir, train
from awa_vca.data import file_sha256
from run import check_source_hashes

SPACE = {"alpha_s": (0.01, 0.5), "alpha_v": (0.02, 1.0), "input_scale": (0.01, 1.0), "inter_scale": (0.03, 1.0)}
OLD_KEYS = {"alpha_s": "alphaS", "alpha_v": "alphaV", "input_scale": "input_scale", "inter_scale": "inter_scale"}
BETAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
SEEDS = [20261109, 20261110, 20261111, 20261112, 20261113]
RESERVOIR = dict(n_upstream=100, n_voltage=100, density=0.2, spectral_radius=0.9)
N_INITIAL = 16
SEQUENCE_LENGTH = 128                          # Sobol は 2 のべきで作り、先頭から使う
AUX_SEED_OFFSET = 100
MARGIN = 0.0011
RELATIVE_MARGIN = 0.03
T_FIX = 0.0337
OLD_SCORES = "legacy/old_output/search_v/scores.npz"
OLD_CONFIG = "legacy/experiments/reservoir_ca_b1/configs/search.json"
CHECKPOINTS = [32, 64, 128]
ARM_ORDER = ["shared", "sobol", "bo", "aux_sobol"]       # 反復の中で腕を実行する順（run_replicate と同じ）
CODE_FILES = ["search_compare.py", "run.py", "awa_vca/bo.py", "awa_vca/data.py", "awa_vca/reservoir.py", "awa_vca/train.py",
              "awa_vca/output.py", "docs/search_comparison_plan.md", "data/recordings.csv", OLD_SCORES, OLD_CONFIG]
ARM_LABELS = {"bo": "BO ", "aux_sobol": "補助の Sobol "}
REPRODUCTION_TOLERANCE = 1e-10


# ---------------------------------------------------------------- S1
def to_params(z: np.ndarray) -> dict:
    """[0, 1]^4 → 4 変数（対数で一様）。"""
    out = {}
    for value, (key, (lo, hi)) in zip(z, SPACE.items()):
        out[key] = float(np.exp(np.log(lo) + value * (np.log(hi) - np.log(lo))))
    return out


def sobol_unit(seed: int, n: int) -> np.ndarray:
    """Sobol(d=4, scramble, seed) の先頭 n 点 (n, 4)。"""
    if n > SEQUENCE_LENGTH:
        raise ValueError(f"n ≤ {SEQUENCE_LENGTH}")
    return qmc.Sobol(4, scramble=True, seed=seed).random(SEQUENCE_LENGTH)[:n]


def s1_scores(params: dict, voltage: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """S1 の材料：MSE(seed, fold, β) (5, 4, 10)。fold は train の濃度の昇順。"""
    concentrations = sorted(set(log10_c))
    scores = np.empty((len(SEEDS), len(concentrations), len(BETAS)))
    for s, seed in enumerate(SEEDS):
        matrices = reservoir.make_matrices(seed, input_scale=params["input_scale"], inter_scale=params["inter_scale"], **RESERVOIR)
        states = {c: reservoir.run(matrices, data.stimulus(c), params["alpha_s"], params["alpha_v"])[1] for c in concentrations}
        terms = train.gram_terms(states, voltage, log10_c)
        for f, held in enumerate(concentrations):
            mean = voltage[log10_c == held].mean(0)
            for b, beta in enumerate(BETAS):
                w = train.solve_readout(terms, [c for c in concentrations if c != held], beta)
                scores[s, f, b] = np.mean((states[held] @ w - mean) ** 2)
    if not np.isfinite(scores).all():
        raise ValueError(f"S1 に有限でない値がある: {params}")
    return scores


def objective_from_scores(scores: np.ndarray) -> tuple:
    """f = min_β S1（fold → seed の順に平均）と、そのときの β（同点は大きい β）。"""
    s1 = scores.mean(axis=1).mean(axis=0)
    index = int(np.flatnonzero(s1 == s1.min()).max())
    return float(s1[index]), BETAS[index]


# ---------------------------------------------------------------- 記録
def append_csv(path: str, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def evaluate(objective, z: np.ndarray) -> dict:
    """objective(z) → dict(f=…, その他)。評価の時間を足して返す。"""
    perf, cpu = time.perf_counter(), time.process_time()
    result = objective(z)
    result.update(eval_seconds=time.perf_counter() - perf, eval_cpu_seconds=time.process_time() - cpu)
    return result


def record(folder: str, replicate: int, arm: str, n: int, z: np.ndarray, result: dict, propose: dict) -> dict:
    """1 評価の行を evaluations.csv に、S1 の配列があれば scores.csv に追記する。返り値はその行。"""
    row = dict(replicate=replicate, arm=arm, n=n, **{f"z{j}": float(v) for j, v in enumerate(z)},
               f=result["f"], beta=result.get("beta", np.nan), eval_seconds=result["eval_seconds"],
               eval_cpu_seconds=result["eval_cpu_seconds"], propose_seconds=propose.get("seconds", 0.0),
               propose_cpu_seconds=propose.get("cpu_seconds", 0.0), duplicates_skipped=propose.get("duplicates_skipped", 0),
               **result.get("params", {}))
    append_csv(os.path.join(folder, "evaluations.csv"), row)
    if "scores" in result:
        flat = {f"s{s}_f{f}_b{b}": float(result["scores"][s, f, b])
                for s in range(result["scores"].shape[0]) for f in range(result["scores"].shape[1]) for b in range(len(BETAS))}
        append_csv(os.path.join(folder, "scores.csv"), dict(replicate=replicate, arm=arm, n=n, **flat))
    return row


# ---------------------------------------------------------------- 腕
def run_fixed(folder, replicate, arm, points, objective, first_n) -> list:
    """決まった点の列を順に評価する（共通の初期点、Sobol 継続、補助の腕）。"""
    rows = []
    for k, z in enumerate(points):
        rows.append(record(folder, replicate, arm, first_n + k, z, evaluate(objective, z), {}))
    return rows


def run_bo(folder, replicate, initial_rows, objective, transform, budget, random_state, pool_seed_base) -> list:
    """共通の初期点の評価から、1 点ずつ提案して budget 点まで評価する。transform は f → y（log か恒等）。"""
    z = np.array([[r[f"z{j}"] for j in range(4)] for r in initial_rows])
    f = np.array([r["f"] for r in initial_rows])
    rows = []
    for n in range(len(initial_rows) + 1, budget + 1):
        perf, cpu = time.perf_counter(), time.process_time()
        z_next, info = bo.propose(z, transform(f), random_state, pool_seed_base * 1000 + n)
        propose = dict(seconds=time.perf_counter() - perf, cpu_seconds=time.process_time() - cpu,
                       duplicates_skipped=info["duplicates_skipped"])
        append_csv(os.path.join(folder, "bo_trace.csv"), dict(replicate=replicate, n=n, **info))
        result = evaluate(objective, z_next)
        rows.append(record(folder, replicate, "bo", n, z_next, result, propose))
        z, f = np.vstack([z, z_next]), np.append(f, result["f"])
    return rows


def run_replicate(folder, replicate, objective, transform, budget) -> None:
    sequence = sobol_unit(replicate, budget)
    shared = run_fixed(folder, replicate, "shared", sequence[:N_INITIAL], objective, 1)
    run_fixed(folder, replicate, "sobol", sequence[N_INITIAL:], objective, N_INITIAL + 1)
    run_bo(folder, replicate, shared, objective, transform, budget, random_state=replicate, pool_seed_base=replicate)
    run_fixed(folder, replicate, "aux_sobol", sobol_unit(replicate + AUX_SEED_OFFSET, budget), objective, 1)


# ---------------------------------------------------------------- 照合
def old_candidate_params(indices) -> list:
    candidates = json.load(open(OLD_CONFIG))["search"]["candidates"]
    return [{key: candidates[i][old] for key, old in OLD_KEYS.items()} for i in indices]


def check_reproduction(voltage, log10_c) -> dict:
    old = np.load(OLD_SCORES)["mse"]                       # (candidate, seed, fold, beta)
    worst = 0.0
    for i, params in enumerate(old_candidate_params(range(N_INITIAL))):
        worst = max(worst, float(np.max(np.abs(s1_scores(params, voltage, log10_c) / old[i] - 1))))
    z_worst = float(np.max(np.abs(np.array([list(to_params(z).values()) for z in sobol_unit(0, N_INITIAL)])
                                  / np.array([list(p.values()) for p in old_candidate_params(range(N_INITIAL))]) - 1)))
    if worst > REPRODUCTION_TOLERANCE or z_worst > REPRODUCTION_TOLERANCE:
        raise ValueError(f"旧 S1 の再現が基準を満たさない: S1 {worst:.3g}、候補点 {z_worst:.3g}")
    return dict(check="実行前：旧候補 0〜15 の S1 と候補点", max_rel_diff_s1=worst, max_rel_diff_points=z_worst, passed=True)


def check_replicate_zero(folder, budget) -> dict:
    old = np.load(OLD_SCORES)["mse"]
    scores = pd.read_csv(os.path.join(folder, "scores.csv"))
    rows = scores[(scores.replicate == 0) & scores.arm.isin(["shared", "sobol"])].sort_values("n")
    values = rows.drop(columns=["replicate", "arm", "n"]).to_numpy().reshape(len(rows), len(SEEDS), 4, len(BETAS))
    worst = float(np.max(np.abs(values / old[:len(rows)] - 1)))
    return dict(check=f"反復 0：Sobol 継続の {len(rows)} 点と旧候補 0〜{len(rows) - 1}", max_rel_diff_s1=worst,
                max_rel_diff_points=np.nan, passed=worst <= REPRODUCTION_TOLERANCE)


# ---------------------------------------------------------------- 比較
def arm_series(evaluations: pd.DataFrame, replicate: int) -> dict:
    """腕ごとの表（n の昇順）。BO と Sobol 継続は共通の初期点を含む。累積時間を足す。"""
    e = evaluations[evaluations.replicate == replicate]
    series = {"bo": pd.concat([e[e.arm == "shared"], e[e.arm == "bo"]]),
              "sobol": pd.concat([e[e.arm == "shared"], e[e.arm == "sobol"]]),
              "aux_sobol": e[e.arm == "aux_sobol"]}
    for arm, s in series.items():
        s = s.sort_values("n").reset_index(drop=True)
        s["best_f"] = s.f.cummin()
        s["cumulative_seconds"] = (s.eval_seconds + s.propose_seconds).cumsum()
        s["cumulative_cpu_seconds"] = (s.eval_cpu_seconds + s.propose_cpu_seconds).cumsum()
        series[arm] = s
    return series


def reach(series: pd.DataFrame, threshold: float):
    hit = series[series.best_f <= threshold]
    return None if hit.empty else int(hit.n.iloc[0])


def classify(n_a, n_b, arm: str) -> str:
    """腕 a（BO または補助の Sobol）と Sobol 継続 b の到達の分類。"""
    if n_a is None and n_b is None:
        return "両方とも未到達"
    if n_a is not None and n_b is not None and n_a <= N_INITIAL and n_b <= N_INITIAL:
        return "共通の初期段階で到達"
    if n_b is None or (n_a is not None and n_a < n_b):
        return f"{ARM_LABELS[arm]}の勝ち"
    if n_a is None or n_b < n_a:
        return "Sobol 継続の勝ち"
    return "引き分け"


def compare(evaluations: pd.DataFrame, replicates: list, budget: int) -> tuple:
    best_rows, diff_rows, reach_rows, breakeven_rows = [], [], [], []
    for s in replicates:
        series = arm_series(evaluations, s)
        for arm, t in series.items():
            for _, r in t.iterrows():
                best_rows.append(dict(replicate=s, arm=arm, n=int(r.n), best_f=r.best_f,
                                      cumulative_seconds=r.cumulative_seconds, cumulative_cpu_seconds=r.cumulative_cpu_seconds))
        sobol = series["sobol"].set_index("n")
        for other in ("bo", "aux_sobol"):
            t = series[other].set_index("n")
            for n in sorted(set([c for c in CHECKPOINTS if c <= budget] + [budget])):   # 予算そのものも比べる
                delta = t.best_f[n] - sobol.best_f[n]
                diff_rows.append(dict(replicate=s, arm=other, n=n, best_f=t.best_f[n], best_f_sobol=sobol.best_f[n], delta=delta,
                                      class_absolute="差が指定幅内" if abs(delta) < MARGIN else (f"{ARM_LABELS[other]}が小さい" if delta < 0 else "Sobol 継続が小さい"),
                                      class_relative="差が指定幅内" if abs(delta) < RELATIVE_MARGIN * sobol.best_f[n]
                                      else (f"{ARM_LABELS[other]}が小さい" if delta < 0 else "Sobol 継続が小さい")))
        t_s = min(series["bo"].best_f.iloc[-1], series["sobol"].best_f.iloc[-1]) + MARGIN
        for label, threshold in (("T_fix", T_FIX), ("T_s", t_s)):
            n_sobol = reach(series["sobol"], threshold)
            for other in ("bo", "aux_sobol"):
                n_other = reach(series[other], threshold)
                row = dict(replicate=s, arm=other, threshold=label, threshold_value=threshold, n_arm=n_other, n_sobol=n_sobol,
                           category=classify(n_other, n_sobol, other))
                for name, n_value, t in ((other, n_other, series[other]), ("sobol", n_sobol, series["sobol"])):
                    row[f"seconds_{'arm' if name == other else 'sobol'}"] = (
                        float(t.set_index("n").cumulative_seconds[n_value]) if n_value is not None else np.nan)
                reach_rows.append(row)
                if other == "bo" and label == "T_fix" and n_other is not None and n_sobol is not None and n_other < n_sobol:
                    bo_rows = series["bo"]
                    proposal = float(bo_rows[(bo_rows.n > N_INITIAL) & (bo_rows.n <= n_other)].propose_seconds.sum())
                    breakeven_rows.append(dict(replicate=s, n_bo=n_other, n_sobol=n_sobol, proposal_seconds_total=proposal,
                                               breakeven_eval_seconds=proposal / (n_sobol - n_other),
                                               median_eval_seconds=float(evaluations.eval_seconds.median())))
    breakeven_columns = ["replicate", "n_bo", "n_sobol", "proposal_seconds_total", "breakeven_eval_seconds", "median_eval_seconds"]
    return (pd.DataFrame(best_rows), pd.DataFrame(diff_rows), pd.DataFrame(reach_rows), pd.DataFrame(breakeven_rows, columns=breakeven_columns))


def edge_rows(evaluations: pd.DataFrame, replicates: list) -> pd.DataFrame:
    rows = []
    for s in replicates:
        for arm, t in arm_series(evaluations, s).items():
            best = t.loc[t.f.idxmin()]
            z = np.array([best[f"z{j}"] for j in range(4)])
            rows.append(dict(replicate=s, arm=arm, n=int(best.n), f=best.f, beta=best.beta,
                             z_at_edge=";".join(k for k, v in zip(SPACE, z) if v < 0.05 or v > 0.95),
                             beta_at_grid_edge=best.beta in (BETAS[0], BETAS[-1]), **{f"z{j}": z[j] for j in range(4)}))
    return pd.DataFrame(rows)


def plot_best(path: str, best: pd.DataFrame, x: str, xlabel: str) -> None:
    plt = plot._pyplot()
    colors = {"bo": "#d62728", "sobol": "#1f77b4", "aux_sobol": "#7f7f7f"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arm, color in colors.items():
        b = best[best.arm == arm]
        for _, g in b.groupby("replicate"):
            ax.plot(g[x], g.best_f, color=color, lw=0.6, alpha=0.35)
        median = b.groupby("n")[[x, "best_f"]].median()
        ax.plot(median[x], median.best_f, color=color, lw=2, label=f"{arm}（中央値）")
    ax.axhline(T_FIX, color="k", ls=":", lw=1, label="T_fix")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("その時点までの最良の f")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not N_INITIAL < args.budget <= SEQUENCE_LENGTH:
        raise ValueError(f"budget は {N_INITIAL + 1}〜{SEQUENCE_LENGTH}")
    with output.run_folder(args.name, f"探索方法の比較 Sobol 継続 対 BO（反復 {args.replicates}、予算 {args.budget}）") as folder:
        build(folder, args.replicates, args.budget)


def build(folder: str, replicates: list, budget: int) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, _, log10_c = data.load_traces(recordings)
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)

    json.dump(dict(arm_order=ARM_ORDER, plan="docs/search_comparison_plan.md 第 3 版", replicates=replicates, budget=budget, n_initial=N_INITIAL,
                   space=SPACE, betas=BETAS, seeds=SEEDS, reservoir=RESERVOIR, margin=MARGIN, relative_margin=RELATIVE_MARGIN,
                   t_fix=T_FIX, checkpoints=CHECKPOINTS, bo=dict(alpha=bo.ALPHA, restarts=bo.N_RESTARTS, constant_bounds=bo.CONSTANT_BOUNDS,
                   length_bounds=bo.LENGTH_BOUNDS, length_start=bo.LENGTH_START, pool_size=bo.POOL_SIZE, xi=0.0, transform="log"),
                   random_seeds={str(s): dict(sobol=s, aux_sobol=s + AUX_SEED_OFFSET, gp_random_state=s,
                                              pool_seed=f"{s}*1000+n") for s in replicates}),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                   sklearn=sklearn.__version__, pandas=pd.__version__,
                   threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
              open(os.path.join(folder, "environment.json"), "w"), indent=1)

    checks = [check_reproduction(voltage, log10_c)]
    pd.DataFrame(checks).to_csv(os.path.join(folder, "old_reproduction.csv"), index=False)

    def objective(z):
        params = to_params(z)
        scores = s1_scores(params, voltage, log10_c)
        f, beta = objective_from_scores(scores)
        return dict(f=f, beta=beta, scores=scores, params=params)

    for s in replicates:
        print(f"反復 {s} 開始 {time.strftime('%H:%M:%S')}", flush=True)
        run_replicate(folder, s, objective, np.log, budget)

    if 0 in replicates:
        checks.append(check_replicate_zero(folder, budget))
        pd.DataFrame(checks).to_csv(os.path.join(folder, "old_reproduction.csv"), index=False)

    evaluations = pd.read_csv(os.path.join(folder, "evaluations.csv"))
    main_replicates = [s for s in replicates if s != 0]
    best, diffs, reaches, breakeven = compare(evaluations, replicates, budget)
    best.to_csv(os.path.join(folder, "best_so_far.csv"), index=False)
    diffs.to_csv(os.path.join(folder, "comparison.csv"), index=False)
    reaches.to_csv(os.path.join(folder, "reach.csv"), index=False)
    breakeven.to_csv(os.path.join(folder, "breakeven.csv"), index=False)
    edge_rows(evaluations, replicates).to_csv(os.path.join(folder, "best_points.csv"), index=False)
    os.makedirs(os.path.join(folder, "figures"))
    main_best = best[best.replicate.isin(main_replicates)] if main_replicates else best
    plot_best(os.path.join(folder, "figures", "best_vs_evaluations.png"), main_best, "n", "評価回数 n（共通の 16 点を含む）")
    plot_best(os.path.join(folder, "figures", "best_vs_seconds.png"), main_best, "cumulative_seconds", "累積の実時間 [s]")
    if not all(c["passed"] for c in checks):
        raise ValueError("反復 0 の照合が基準を満たさない（old_reproduction.csv）")
    print(folder)


if __name__ == "__main__":
    main()
