"""10⁻⁶ の鋭い V の山についての、固定状態での表現能力の診断 A〜C（docs/peak_representation_plan.md、条件付き承認の修正 6 点を反映）。

使い方（リポジトリの根から）:
    python peak_representation.py

状態は固定し、読み出しだけを解き直す（診断用。現行の solver・checkpoint は変えない）。
  A：10⁻⁶ の 8 個体だけ   Σ_i ‖v_i − X w‖² + β‖w‖² = 8‖v̄ − X w‖² + β‖w‖² + 定数
  B：train 4 濃度の全個体  Σ_c n_c ‖v̄_c − X_c w‖² + β‖w‖² + 定数
  C：β を 1e−6〜1e3 の 10 点で振る。主の B1 だけ、βB = 6 βA の B も足す（βB が既存の範囲 ≤ 1e3 に入るものだけ）
リッジの解：重み付き集約行列 M = [√n_c X_c]（縦に積む）、t = [√n_c v̄_c] の SVD M = U S Vᵀ で、w = V diag(s/(s² + β)) Uᵀ t。
条件数：実際の重み付き正規行列（A：8XᵀX + βI、B：Σ n_c X_cᵀX_c + βI）の (s_max² + β)/(s_min² + β)。
データ数が違うので、同じ β でも平均誤差の尺度での罰則は A と B で違う。β/(個体数 × 600) を一緒に保存する。
主の状態は B1（search_selected）。補助は構造比較の T100・S100・S200（3 探索 × fresh seed 5）。train の 48 記録だけ。test・Ca は使わない。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import numpy as np
import pandas as pd

from awa_vca import data, evaluate, model, output, plot, reservoir
from awa_vca.data import file_sha256
from peak_description import half_width, peak
from run import check_source_hashes
from structure_compare import FRESH_SEEDS, readout_features

B1_FOLDER = "results/2026-11-09/175614_search_selected"
B1_BETA = 10.0
STRUCTURE = "results/2026-11-09/213015_structure_compare"
AUX_MODELS = ["T100", "S100", "S200"]
BETAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
TARGET = -6.0
HEIGHT_TOLERANCE = 0.10        # 観測の平均の山の ±10 %
WIDTH_TOLERANCE = 0.25         # 観測の半値幅の ±0.25 s
CHECK_TOLERANCE = 1e-8         # B1 の現行 β での、既存の予測との一致（最大絶対差 / 予測の最大絶対値）


# ---------------------------------------------------------------- リッジ（診断用、SVD）
def weighted_svd(states: dict, means: dict, weights: dict, concentrations: list) -> tuple:
    """M = [√n_c X_c]、t = [√n_c v̄_c] → (U, s, Vt, t)。"""
    m = np.vstack([np.sqrt(weights[c]) * states[c] for c in concentrations])
    t = np.concatenate([np.sqrt(weights[c]) * means[c] for c in concentrations])
    u, s, vt = np.linalg.svd(m, full_matrices=False)
    return u, s, vt, t


def ridge_from_svd(u, s, vt, t, beta: float) -> np.ndarray:
    return vt.T @ ((s / (s ** 2 + beta)) * (u.T @ t))


def condition_number(s: np.ndarray, beta: float) -> float:
    """重み付き正規行列 MᵀM + βI の条件数（MᵀM の固有値は s²。M の列数 ≤ 行数）。"""
    return float((s.max() ** 2 + beta) / (s.min() ** 2 + beta))


# ---------------------------------------------------------------- 指標
def waveform_metrics(fitted: np.ndarray, observed_mean: np.ndarray, reference: dict) -> dict:
    height, time = peak(fitted)
    width = half_width(fitted)
    window = evaluate._frames(*evaluate.PEAK_WINDOW["voltage"])
    row = dict(peak_height=height, peak_time=time, half_width=width, peak_time_diff=time - reference["time"],
               height_met=abs(height - reference["height"]) <= HEIGHT_TOLERANCE * reference["height"],
               width_met=abs(width - reference["width"]) <= WIDTH_TOLERANCE,
               mse_peak_window=float(np.mean((fitted[window] - observed_mean[window]) ** 2)),
               mse_total=float(np.mean((fitted - observed_mean) ** 2)))
    row["both_met"] = bool(row["height_met"] and row["width_met"])
    for phase, w in evaluate.PHASES.items():
        frames = evaluate._frames(*w)
        row[f"mse_{phase}"] = float(np.mean((fitted[frames] - observed_mean[frames]) ** 2))
    return row


def diagnose(label: dict, states: dict, voltage, log10_c, reference, betas_a, betas_b) -> tuple:
    """1 つの固定状態で A と B を β ごとに解き、指標の行と 10⁻⁶ の当てはめ波形を返す。"""
    concentrations = sorted(set(log10_c))
    means = {c: voltage[log10_c == c].mean(0) for c in concentrations}
    counts = {c: int((log10_c == c).sum()) for c in concentrations}
    rows, waves = [], {}
    setups = {"A": ([TARGET], betas_a), "B": (concentrations, betas_b)}
    for diag, (used, betas) in setups.items():
        u, s, vt, t = weighted_svd(states, means, counts, used)
        n_individuals = sum(counts[c] for c in used)
        for beta in betas:
            w = ridge_from_svd(u, s, vt, t, beta)
            fitted = states[TARGET] @ w
            row = dict(**label, diagnosis=diag, beta=beta, beta_per_point=beta / (n_individuals * data.N_FRAMES),
                       n_individuals=n_individuals, weight_norm=float(np.linalg.norm(w)), condition_number=condition_number(s, beta),
                       **waveform_metrics(fitted, means[TARGET], reference))
            for c in concentrations:
                row[f"mse_total_c{c:g}"] = float(np.mean((states[c] @ w - means[c]) ** 2))
            rows.append(row)
            waves[(diag, beta)] = fitted
    return rows, waves


# ---------------------------------------------------------------- 状態
def b1_states(concentrations) -> dict:
    m = model.load(os.path.join(B1_FOLDER, "model"))
    return {c: reservoir.run(m.matrices, data.stimulus(c), m.alpha_s, m.alpha_v)[1] for c in concentrations}


def check_b1_against_saved(states, voltage, log10_c) -> dict:
    """B1 の現行 β で、SVD の解の予測が保存済みの予測（既存の解法）と一致するか。違えば止める。"""
    concentrations = sorted(set(log10_c))
    means = {c: voltage[log10_c == c].mean(0) for c in concentrations}
    counts = {c: int((log10_c == c).sum()) for c in concentrations}
    w = ridge_from_svd(*weighted_svd(states, means, counts, concentrations), B1_BETA)
    saved = np.load(os.path.join(B1_FOLDER, "predictions.npz"))
    worst = max(float(np.max(np.abs(states[c] @ w - saved[f"voltage_c{c:g}"])) / np.max(np.abs(saved[f"voltage_c{c:g}"])))
                for c in concentrations)
    if worst > CHECK_TOLERANCE:
        raise ValueError(f"B1 の現行 β で、SVD の解と既存の予測が一致しない（{worst:.3g}）")
    return dict(check="B1 現行 β = 10：SVD の解の予測 対 保存済みの予測（train 4 濃度）", max_rel_diff=worst, passed=True)


# ---------------------------------------------------------------- 図
def plot_b1(folder, waves, observed_mean, reference, metrics):
    plt = plot._pyplot()
    t = data.time_axis()
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, diag in zip(axes[:2], ["A", "B"]):
        ax.plot(t, observed_mean, color="k", lw=1.8, label="10^-6 の実測の平均")
        for k, beta in enumerate(BETAS):
            ax.plot(t, waves[(diag, beta)], color=cmap(k / (len(BETAS) - 1)), lw=1, label=f"β = {beta:g}")
        ax.axvspan(10, 20, color="y", alpha=0.12, lw=0)
        ax.set_xlim(8, 24)
        ax.set_title({"A": "A：10^-6 だけに当てはめ", "B": "B：全濃度で同時に当てはめ"}[diag])
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel("V %ΔF/F0")
    axes[0].legend(fontsize=6, ncol=2)
    ax = axes[2]
    for diag, style in (("A", "o-"), ("B", "s-"), ("B_scaled", "^--")):
        m = metrics[metrics.diagnosis == diag].sort_values("beta_per_point")
        ax.plot(m.beta_per_point, m.peak_height, style, label=f"{diag} の山の高さ")
    ax.axhspan(reference["height"] * (1 - HEIGHT_TOLERANCE), reference["height"] * (1 + HEIGHT_TOLERANCE), color="g", alpha=0.15,
               label="高さの基準")
    ax.set_xscale("log")
    ax.set_xlabel("β /（個体数 × 600）")
    ax.set_ylabel("当てはめ波形の山の高さ")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "figures", "b1_fits.png"), dpi=130)
    plt.close(fig)


def plot_aux(folder, metrics, reference):
    plt = plot._pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"T100": "#1f77b4", "S100": "#ff7f0e", "S200": "#2ca02c"}
    for ax, quantity, ref, tol in ((axes[0], "peak_height", reference["height"], reference["height"] * HEIGHT_TOLERANCE),
                                   (axes[1], "half_width", reference["width"], WIDTH_TOLERANCE)):
        for model_name, color in colors.items():
            for diag, marker in (("A", "o"), ("B", "s")):
                m = metrics[(metrics.state == model_name) & (metrics.diagnosis == diag)]
                g = m.groupby("beta")[quantity]
                ax.fill_between(g.min().index, g.min(), g.max(), color=color, alpha=0.12)
                ax.plot(g.median().index, g.median(), marker=marker, color=color, lw=1, label=f"{model_name} {diag}（中央値と範囲）")
        ax.axhspan(ref - tol, ref + tol, color="g", alpha=0.12)
        ax.set_xscale("log")
        ax.set_xlabel("β")
        ax.set_ylabel(quantity)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "figures", "aux_fits.png"), dpi=130)
    plt.close(fig)


def main():
    with output.run_folder("peak_representation", "10⁻⁶ の山についての固定状態での表現の診断 A〜C（読み出しだけ解き直す）") as folder:
        build(folder)


def build(folder: str) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, _, log10_c = data.load_traces(recordings)
    concentrations = sorted(set(log10_c))
    files = ["peak_representation.py", "peak_description.py", "structure_compare.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py",
             "awa_vca/model.py", "awa_vca/evaluate.py", "docs/peak_representation_plan.md", os.path.join(B1_FOLDER, "model/model.npz"),
             os.path.join(B1_FOLDER, "model/model.json"), os.path.join(STRUCTURE, "selected.csv")]
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in files]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)

    observed_mean = voltage[log10_c == TARGET].mean(0)
    height, time = peak(observed_mean)
    reference = dict(height=height, time=time, width=half_width(observed_mean))     # 丸める前の観測値
    json.dump(dict(reference=reference, height_range=[height * (1 - HEIGHT_TOLERANCE), height * (1 + HEIGHT_TOLERANCE)],
                   width_range=[reference["width"] - WIDTH_TOLERANCE, reference["width"] + WIDTH_TOLERANCE], betas=BETAS,
                   b1_scaled_pairs=[[b, 6 * b] for b in BETAS if 6 * b <= BETAS[-1]], fresh_seeds=FRESH_SEEDS),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)

    states = b1_states(concentrations)
    pd.DataFrame([check_b1_against_saved(states, voltage, log10_c)]).to_csv(os.path.join(folder, "solver_check.csv"), index=False)

    rows, waves = diagnose(dict(state="B1", search=np.nan, fresh_seed=np.nan), states, voltage, log10_c, reference, BETAS, BETAS)
    scaled_rows, scaled_waves = diagnose(dict(state="B1", search=np.nan, fresh_seed=np.nan), states, voltage, log10_c, reference,
                                         [], [6 * b for b in BETAS if 6 * b <= BETAS[-1]])
    for r in scaled_rows:
        r["diagnosis"] = "B_scaled"
        r["paired_beta_A"] = r["beta"] / 6
    rows += scaled_rows
    np.savez(os.path.join(folder, "b1_fitted_waveforms.npz"), **{f"{d}_beta{b:g}": w for (d, b), w in waves.items()},
             **{f"B_scaled_beta{b:g}": w for (_, b), w in scaled_waves.items()}, observed_mean=observed_mean)

    selected = pd.read_csv(os.path.join(STRUCTURE, "selected.csv"))
    for _, sel in selected[selected.model.isin(AUX_MODELS)].iterrows():
        for seed in FRESH_SEEDS:
            aux_states = readout_features(sel.model, json.loads(sel.params), seed, concentrations)
            aux_rows, _ = diagnose(dict(state=sel.model, search=int(sel.search), fresh_seed=seed), aux_states, voltage, log10_c,
                                   reference, BETAS, BETAS)
            rows += aux_rows
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(folder, "metrics.csv"), index=False)

    os.makedirs(os.path.join(folder, "figures"))
    plot_b1(folder, waves, observed_mean, reference, metrics[metrics.state == "B1"])
    plot_aux(folder, metrics[metrics.state != "B1"], reference)
    print(folder)


if __name__ == "__main__":
    main()
