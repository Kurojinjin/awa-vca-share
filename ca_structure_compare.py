"""共通の現行 Ca 変換を付けた構造比較（docs/ca_structure_plan.md 第 2 版）。

使い方（リポジトリの根から）:
    python ca_structure_compare.py --name ca_structure_compare                                  # 本実行（15 組 × 5 seed × 4 fold）
    python ca_structure_compare.py --models T100 S200 --searches 1 --seeds 0 1 --name ca_structure_smoke   # 短い確認

各 fold（held = 外した濃度）で:
  1. train3（残り 3 濃度）の個体の V で、β* 固定のリッジ → wV
  2. train3 の V̂ と観測 Ca（個体）で、Ca 係数を推定（train.fit_calcium と同じ式・開始点・設定。開始点ごとの記録を足した版）
  3. held の V̂ から Ca を予測し、held の個体平均の Ca 波形と比べる。held の V・Ca で選び直さない
実行前の照合（通らなければ止める）：B1 search_selected の Ca を推定し直し、開始点ごとの loss と Ca 予測波形が保存値と一致すること。
各推定の後に：held の V の MSE を構造比較の fresh_scores.csv と照合する。
train の 48 記録だけを読む（test の行は読み込み前に除く）。現行の train.fit_calcium・checkpoint は変更しない。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa_vca import data, evaluate, model, output, plot, train
from awa_vca.data import file_sha256
from run import check_source_hashes
from search_compare import append_csv
from structure_compare import FRESH_SEEDS, MODELS, readout_features

STRUCTURE = "results/2026-11-09/213015_structure_compare"
B1_FOLDER = "results/2026-11-09/175614_search_selected"
CONFIG = "configs/search_selected.json"
TAU_K = 0.4
N_STARTS, START_SEED = 16, 0
NMSE_WINDOW = (10, 30)                     # 秒。分子と分母で同じ窓
B1_LOSS_TOLERANCE = 1e-9
B1_WAVE_TOLERANCE = 1e-6
V_CHECK_TOLERANCE = 1e-10
PAIRS = [("T100", "S100"), ("T100", "S200"), ("S100", "S200"), ("T100-both", "T100"), ("T100-both", "S200"), ("T100-tied", "T100")]


# ---------------------------------------------------------------- Ca の推定（train.fit_calcium と同じ式。記録を足した版）
def fit_calcium_logged(voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, bounds: dict) -> tuple:
    """voltage_hat {c: (T,)}、calcium_obs (recordings, T)。返り値：採用した係数、開始点ごとの表。"""
    concentrations = sorted(voltage_hat)
    rows_of = {c: np.flatnonzero(log10_c == c) for c in concentrations}

    def residual(p):
        ca = train._to_params(p)
        return np.concatenate([(model.predict_calcium(voltage_hat[c], ca, TAU_K)["calcium"][None] - calcium_obs[rows_of[c]]).ravel()
                               for c in concentrations])

    lower, upper = train._search_bounds(bounds)
    starts = lower + qmc.Sobol(4, scramble=True, seed=START_SEED).random(N_STARTS) * (upper - lower)
    rows = []
    for i, start in enumerate(starts):
        perf = time.perf_counter()
        result = least_squares(residual, start, bounds=(lower, upper), method="trf")
        seconds = time.perf_counter() - perf
        position = (result.x - lower) / (upper - lower)
        start_params, params = train._to_params(start), train._to_params(result.x)
        rows.append(dict(start=i, **{f"start_{k}": float(v) for k, v in vars(start_params).items()},
                         cost=float(result.cost), loss=float(np.mean(result.fun ** 2)), n_residuals=int(result.fun.size),
                         status=int(result.status), message=result.message, nfev=int(result.nfev),
                         njev=int(result.njev) if result.njev is not None else -1, optimality=float(result.optimality),
                         active_mask=" ".join(str(int(a)) for a in result.active_mask),
                         at_bound=";".join(n for n, z in zip(train.CA_NAMES, position) if z < 0.01 or z > 0.99),
                         seconds=seconds, **{k: float(v) for k, v in vars(params).items()}))
    table = pd.DataFrame(rows)
    best = table.loc[table.loss.idxmin()]
    return model.CalciumParams(**{k: float(best[k]) for k in train.CA_NAMES}), table


def loss_split(voltage_hat: dict, calcium_obs, log10_c, ca: model.CalciumParams) -> list:
    """採用解の、train の濃度ごとの SSE・between・within。"""
    rows = []
    for c in sorted(voltage_hat):
        obs = calcium_obs[log10_c == c]
        pred = model.predict_calcium(voltage_hat[c], ca, TAU_K)["calcium"]
        mean = obs.mean(0)
        rows.append(dict(train_concentration=c, n=len(obs), sse=float(((obs - pred) ** 2).sum()),
                         between=float(len(obs) * ((mean - pred) ** 2).sum()), within=float(((obs - mean) ** 2).sum())))
    return rows


# ---------------------------------------------------------------- 指標
def nmse(prediction: np.ndarray, mean: np.ndarray) -> tuple:
    """10〜30 s の窓で mean(pred − ȳ)² / mean ȳ²。分母が 0 なら NaN。返り値：NMSE、分母。"""
    window = evaluate._frames(*NMSE_WINDOW)
    denominator = float(np.mean(mean[window] ** 2))
    numerator = float(np.mean((prediction[window] - mean[window]) ** 2))
    return (numerator / denominator if denominator > 0 else np.nan), denominator


def held_metrics(prediction: np.ndarray, observed: np.ndarray, prefix: str) -> dict:
    """予測 (T,) と held の個体 (recordings, T) の Ca の指標。"""
    mean = observed.mean(0)
    value, denominator = nmse(prediction, mean)
    row = {f"{prefix}mse": float(np.mean((prediction - mean) ** 2)), f"{prefix}nmse": value, f"{prefix}nmse_denominator": denominator,
           f"{prefix}individual_rmse_median": float(np.median(np.sqrt(np.mean((observed - prediction) ** 2, axis=1))))}
    for name, v in evaluate.features(prediction, "calcium").items():
        row[f"{prefix}{name}_predicted"] = v
    for name, v in evaluate.features(mean, "calcium").items():
        row[f"{prefix}{name}_observed"] = v
    window = evaluate._frames(*evaluate.PEAK_WINDOW["calcium"])
    row[f"{prefix}peak_time_predicted"] = (window.start + int(np.argmax(prediction[window]))) / data.FS
    row[f"{prefix}peak_time_observed"] = (window.start + int(np.argmax(mean[window]))) / data.FS
    for phase, w in evaluate.PHASES.items():
        frames = evaluate._frames(*w)
        row[f"{prefix}mse_{phase}"] = float(np.mean((prediction[frames] - mean[frames]) ** 2))
    return row


def references(calcium, log10_c) -> pd.DataFrame:
    """train の平均の Ca 波形から作る、held の参照（内側は log 濃度で両隣の内挿、全 fold で最近傍）の指標。"""
    concentrations = sorted(set(log10_c))
    means = {c: calcium[log10_c == c].mean(0) for c in concentrations}
    rows = []
    for held in concentrations:
        rest = [c for c in concentrations if c != held]
        nearest = min(rest, key=lambda c: (abs(c - held), c))
        waves = {"nearest": means[nearest], "pooled_train3": np.mean([means[c] for c in rest], axis=0)}   # 濃度に依らない参照
        lower, upper = [c for c in rest if c < held], [c for c in rest if c > held]
        if lower and upper:
            a, b = max(lower), min(upper)
            w = (held - a) / (b - a)
            waves["interp"] = (1 - w) * means[a] + w * means[b]
        for name, wave in waves.items():
            kind = "外挿の fold（端の濃度）" if not (lower and upper) else "内側の fold"
            rows.append(dict(held_out=held, reference=name, fold_kind=kind, **held_metrics(wave, calcium[log10_c == held], "ca_")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 照合
def check_b1(voltage, calcium, log10_c) -> dict:
    """B1 search_selected の Ca を推定し直し、開始点ごとの loss と Ca 予測波形を保存値と比べる。"""
    concentrations = sorted(set(log10_c))
    saved = np.load(os.path.join(B1_FOLDER, "predictions.npz"))
    voltage_hat = {c: saved[f"voltage_c{c:g}"] for c in concentrations}
    bounds = json.load(open(CONFIG))["calcium"]["bounds"]
    ca, table = fit_calcium_logged(voltage_hat, calcium, log10_c, bounds)
    saved_starts = pd.read_csv(os.path.join(B1_FOLDER, "calcium_starts.csv")).set_index("start").loss
    loss_diff = float(np.max(np.abs(table.set_index("start").loss / saved_starts - 1)))
    wave_diff = max(float(np.max(np.abs(model.predict_calcium(voltage_hat[c], ca, TAU_K)["calcium"] - saved[f"calcium_c{c:g}"]))
                          / np.max(np.abs(saved[f"calcium_c{c:g}"]))) for c in concentrations)
    saved_ca = model.load(os.path.join(B1_FOLDER, "model")).ca
    row = dict(check="B1 search_selected の Ca の推定し直し（train 4 濃度）", max_rel_diff_start_loss=loss_diff,
               max_rel_diff_ca_waveform=wave_diff, **{f"refit_{k}": v for k, v in vars(ca).items()},
               **{f"saved_{k}": v for k, v in vars(saved_ca).items()},
               passed=loss_diff <= B1_LOSS_TOLERANCE and wave_diff <= B1_WAVE_TOLERANCE)
    if not row["passed"]:
        raise ValueError(f"B1 の照合が基準を満たさない：loss {loss_diff:.3g}、波形 {wave_diff:.3g}")
    return row


# ---------------------------------------------------------------- 1 組・1 seed の 4 fold
def run_folds(folder, sel, seed, voltage, calcium, log10_c, bounds, fresh) -> None:
    concentrations = sorted(set(log10_c))
    states = readout_features(sel.model, json.loads(sel.params), seed, concentrations)
    for f, held in enumerate(concentrations):
        train3 = [c for c in concentrations if c != held]
        mask = np.isin(log10_c, train3)
        terms = train.gram_terms({c: states[c] for c in train3}, voltage[mask], log10_c[mask])
        w = train.solve_readout(terms, train3, sel.beta)
        voltage_hat = {c: states[c] @ w for c in train3}
        perf = time.perf_counter()
        ca, table = fit_calcium_logged(voltage_hat, calcium[mask], log10_c[mask], bounds)
        seconds = time.perf_counter() - perf
        key = dict(model=sel.model, search=int(sel.search), fresh_seed=seed, held_out=held)

        v_held = states[held] @ w
        v_mse = float(np.mean((v_held - voltage[log10_c == held].mean(0)) ** 2))
        saved_v = fresh.query("model == @sel.model and search == @sel.search and fresh_seed == @seed and fold == @f").mse.iloc[0]
        if abs(v_mse / saved_v - 1) > V_CHECK_TOLERANCE:
            raise ValueError(f"held の V の MSE が fresh_scores.csv と一致しない：{key}")
        ca_held = model.predict_calcium(v_held, ca, TAU_K)["calcium"]

        held_mean = calcium[log10_c == held].mean(0)
        for _, r in table.iterrows():
            start_ca = model.CalciumParams(**{k: float(r[k]) for k in train.CA_NAMES})
            start_held = model.predict_calcium(v_held, start_ca, TAU_K)["calcium"]       # 開始点ごとの解での held の予測（記述用）
            append_csv(os.path.join(folder, "fit_starts.csv"),
                       dict(**key, **r.to_dict(), held_ca_mse=float(np.mean((start_held - held_mean) ** 2))))
        best = table.loc[table.loss.idxmin()]
        near = table[table.loss <= 1.01 * best.loss]
        append_csv(os.path.join(folder, "fits.csv"), dict(**key, **vars(ca), A=ca.g0 * np.exp(-ca.theta / ca.sigma),
                                                          train_mse=float(best.loss), status=int(best.status), at_bound=best.at_bound,
                                                          n_starts_nonconverged=int((table.status == 0).sum()),
                                                          status_counts=json.dumps(table.status.value_counts().sort_index().to_dict()),
                                                          vhat_train_min=float(min(v.min() for v in voltage_hat.values())),
                                                          vhat_train_max=float(max(v.max() for v in voltage_hat.values())),
                                                          vhat_held_min=float(v_held.min()), vhat_held_max=float(v_held.max()),
                                                          n_starts_within_1pct=len(near), seconds=seconds))
        for r in loss_split(voltage_hat, calcium[mask], log10_c[mask], ca):
            append_csv(os.path.join(folder, "train_loss_split.csv"), dict(**key, **r))
        append_csv(os.path.join(folder, "fold_metrics.csv"),
                   dict(**key, v_mse=v_mse, v_mse_saved=saved_v, **held_metrics(ca_held, calcium[log10_c == held], "ca_")))
        for kind, wave in (("V", v_held), ("Ca", ca_held)):
            append_csv(os.path.join(folder, "held_predictions.csv"), dict(**key, kind=kind, **{f"t{k}": float(x) for k, x in enumerate(wave)}))


# ---------------------------------------------------------------- 集計と図
def differences(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    table = metrics.pivot_table(index=["search", "fresh_seed", "held_out"], columns="model", values="ca_mse")
    for a, b in PAIRS:
        if a not in table or b not in table:
            continue
        delta = (table[a] - table[b]).dropna()
        for (search, seed, held), value in delta.items():
            rows.append(dict(pair=f"{a} − {b}", search=search, fresh_seed=seed, held_out=held, delta_ca_mse=value))
        for (search, seed), value in delta.groupby(level=[0, 1]).mean().items():
            rows.append(dict(pair=f"{a} − {b}", search=search, fresh_seed=seed, held_out="4 fold 平均", delta_ca_mse=value))
    return pd.DataFrame(rows)


def plot_held(folder, predictions: pd.DataFrame, calcium, log10_c):
    plt = plot._pyplot()
    t = data.time_axis()
    concentrations = sorted(set(log10_c))
    models = [m for m in MODELS if m in set(predictions.model)]
    wave_cols = [f"t{k}" for k in range(data.N_FRAMES)]
    for search in sorted(set(predictions.search)):
        fig, axes = plt.subplots(len(concentrations), len(models), figsize=(3.3 * len(models), 2.5 * len(concentrations)),
                                 sharex=True, sharey="row", squeeze=False)
        for i, held in enumerate(concentrations):
            obs = calcium[log10_c == held]
            for j, m in enumerate(models):
                ax = axes[i, j]
                ax.plot(t, obs.T, color="0.85", lw=0.4)
                ax.plot(t, obs.mean(0), color="k", lw=1.4)
                p = predictions[(predictions.model == m) & (predictions.search == search) & (predictions.held_out == held)
                                & (predictions.kind == "Ca")][wave_cols].to_numpy()
                if len(p):
                    ax.plot(t, p.T, color="#d62728", lw=0.5, alpha=0.5)
                    ax.plot(t, p.mean(0), color="#d62728", lw=1.6)
                ax.axvspan(10, 20, color="y", alpha=0.12, lw=0)
                if i == 0:
                    ax.set_title(m, fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"外した 10^{held:g}\nCa %ΔF/F0")
        for ax in axes[-1]:
            ax.set_xlabel("時刻 [s]")
        fig.suptitle(f"探索 {search}：外した濃度の Ca の予測（赤 = seed ごとと平均）、黒 = 実測の平均、灰 = 個体")
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "figures", f"held_ca_search{search}.png"), dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------- 実行
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--searches", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(len(FRESH_SEEDS))), help="FRESH_SEEDS の添字")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not set(args.models) <= set(MODELS):
        raise ValueError(f"models は {list(MODELS)} から")
    with output.run_folder(args.name, f"共通の現行 Ca 変換を付けた構造比較（{args.models}、探索 {args.searches}、seed 添字 {args.seeds}）") as folder:
        build(folder, args.models, args.searches, [FRESH_SEEDS[i] for i in args.seeds])


def build(folder: str, models: list, searches: list, seeds: list) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, calcium, log10_c = data.load_traces(recordings)
    files = ["ca_structure_compare.py", "structure_compare.py", "search_compare.py", "awa_vca/model.py", "awa_vca/calcium.py",
             "awa_vca/train.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "docs/ca_structure_plan.md", CONFIG,
             os.path.join(STRUCTURE, "selected.csv"), os.path.join(STRUCTURE, "fresh_scores.csv"),
             os.path.join(B1_FOLDER, "predictions.npz"), os.path.join(B1_FOLDER, "calcium_starts.csv")]
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in files]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    bounds = json.load(open(CONFIG))["calcium"]["bounds"]
    json.dump(dict(plan="docs/ca_structure_plan.md 第 2 版", models=models, searches=searches, fresh_seeds=seeds, tau_k=TAU_K,
                   bounds=bounds, n_starts=N_STARTS, start_seed=START_SEED, nmse_window=NMSE_WINDOW,
                   run_order="B1 の照合 → 候補 × 探索 × seed × fold（held の昇順）",
                   solver=dict(method="trf", ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev="既定（100 × 変数の数 = 400）", jac="2-point",
                               scipy=scipy.__version__, numpy=np.__version__),
                   selection_seeds_not_used=[20261109, 20261110, 20261111, 20261112, 20261113], adoption_rule="train の MSE が最小の開始点（同値は番号の小さい点）"),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)

    pd.DataFrame([check_b1(voltage, calcium, log10_c)]).to_csv(os.path.join(folder, "b1_check.csv"), index=False)
    references(calcium, log10_c).to_csv(os.path.join(folder, "references.csv"), index=False)

    selected = pd.read_csv(os.path.join(STRUCTURE, "selected.csv"))
    fresh = pd.read_csv(os.path.join(STRUCTURE, "fresh_scores.csv"))
    for m in models:
        for search in searches:
            sel = selected[(selected.model == m) & (selected.search == search)].iloc[0]
            for seed in seeds:
                print(f"{m} 探索 {search} seed {seed} 開始 {time.strftime('%H:%M:%S')}", flush=True)
                run_folds(folder, sel, seed, voltage, calcium, log10_c, bounds, fresh)

    metrics = pd.read_csv(os.path.join(folder, "fold_metrics.csv"))
    differences(metrics).to_csv(os.path.join(folder, "differences.csv"), index=False)
    os.makedirs(os.path.join(folder, "figures"))
    plot_held(folder, pd.read_csv(os.path.join(folder, "held_predictions.csv")), calcium, log10_c)
    print(folder)


if __name__ == "__main__":
    main()
