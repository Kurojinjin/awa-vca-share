"""構造比較の再現波形：外した濃度の予測（S1 の中身）を、選んだ (h*, β*) を固定して作り直し、図と局面別の MSE にする。

使い方（リポジトリの根から）:
    python structure_waveforms.py

- 入力：results/2026-11-09/213015_structure_compare/ の selected.csv（h*, β*）と fresh_scores.csv（照合用）
- 予測：候補 × 探索 × fresh seed × 外した濃度ごとに、残りの 3 濃度で読み出しを解き（β* 固定）、外した濃度の V を予測する
- 照合：予測の MSE（外した濃度の個体平均の波形に対して）が fresh_scores.csv と相対差 1e−10 以内でなければ止める
- train の 48 記録だけを読む。test・Ca は使わない。探索・選び直しはしない
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import numpy as np
import pandas as pd

from awa_vca import data, evaluate, output, plot, train
from awa_vca.data import file_sha256
from run import check_source_hashes
from structure_compare import FRESH_SEEDS, MODELS, readout_features

SOURCE = "results/2026-11-09/213015_structure_compare"
TOLERANCE = 1e-10
COLORS = {"T100": "#1f77b4", "S100": "#ff7f0e", "S200": "#2ca02c", "T100-both": "#9467bd", "T100-tied": "#8c564b"}
SEARCH_COLORS = {1: "#d62728", 2: "#1f77b4", 3: "#2ca02c"}
PHASES = evaluate.PHASES


def held_out_predictions(selected, voltage, log10_c) -> dict:
    """{(model, search): (seeds, folds, 600)} の外した濃度の予測。"""
    concentrations = sorted(set(log10_c))
    out = {}
    for _, sel in selected.iterrows():
        params = json.loads(sel.params)
        preds = np.empty((len(FRESH_SEEDS), len(concentrations), data.N_FRAMES))
        for s, seed in enumerate(FRESH_SEEDS):
            states = readout_features(sel.model, params, seed, concentrations)
            terms = train.gram_terms(states, voltage, log10_c)
            for f, held in enumerate(concentrations):
                w = train.solve_readout(terms, [c for c in concentrations if c != held], sel.beta)
                preds[s, f] = states[held] @ w
        out[(sel.model, int(sel.search))] = preds
    return out


def reference_waveforms(voltage, log10_c) -> dict:
    """{held: {"nearest": (600,), "interp": (600,) or None}}（train の平均だけから）。"""
    concentrations = sorted(set(log10_c))
    means = {c: voltage[log10_c == c].mean(0) for c in concentrations}
    out = {}
    for held in concentrations:
        rest = [c for c in concentrations if c != held]
        nearest = min(rest, key=lambda c: (abs(c - held), c))
        lower, upper = [c for c in rest if c < held], [c for c in rest if c > held]
        interp = None
        if lower and upper:
            a, b = max(lower), min(upper)
            w = (held - a) / (b - a)
            interp = (1 - w) * means[a] + w * means[b]
        out[held] = {"nearest": means[nearest], "interp": interp}
    return out


def check_against_fresh(preds, means, concentrations) -> pd.DataFrame:
    fresh = pd.read_csv(os.path.join(SOURCE, "fresh_scores.csv"))
    rows, worst = [], 0.0
    for (model, search), p in preds.items():
        for s, seed in enumerate(FRESH_SEEDS):
            for f, held in enumerate(concentrations):
                mse = float(np.mean((p[s, f] - means[held]) ** 2))
                saved = fresh.query("model == @model and search == @search and fresh_seed == @seed and fold == @f").mse.iloc[0]
                rel = abs(mse / saved - 1)
                worst = max(worst, rel)
                rows.append(dict(model=model, search=search, fresh_seed=seed, fold=f, held_out=held, mse=mse, saved_mse=saved, rel_diff=rel))
    if worst > TOLERANCE:
        raise ValueError(f"予測の MSE が fresh_scores.csv と一致しない（最大相対差 {worst:.3g}）")
    return pd.DataFrame(rows)


def phase_mse(preds, means, concentrations) -> pd.DataFrame:
    rows = []
    for (model, search), p in preds.items():
        for s, seed in enumerate(FRESH_SEEDS):
            for f, held in enumerate(concentrations):
                for phase, window in PHASES.items():
                    frames = evaluate._frames(*window)
                    rows.append(dict(model=model, search=search, fresh_seed=seed, held_out=held, phase=phase,
                                     mse=float(np.mean((p[s, f, frames] - means[held][frames]) ** 2))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def shade(ax):
    ax.axvspan(10, 20, color="y", alpha=0.12, lw=0)


def plot_grid(path, search, preds, voltage, log10_c, concentrations):
    """行 = 外した濃度、列 = 候補。細線 = fresh seed ごと、太線 = seed の平均、黒 = 実測の平均、灰 = 個体。"""
    plt = plot._pyplot()
    t = data.time_axis()
    models = list(MODELS)
    fig, axes = plt.subplots(len(concentrations), len(models), figsize=(3.3 * len(models), 2.5 * len(concentrations)),
                             sharex=True, sharey="row")
    for i, held in enumerate(concentrations):
        obs = voltage[log10_c == held]
        for j, model in enumerate(models):
            ax = axes[i, j]
            ax.plot(t, obs.T, color="0.85", lw=0.4)
            ax.plot(t, obs.mean(0), color="k", lw=1.4)
            p = preds[(model, search)][:, i]
            ax.plot(t, p.T, color=COLORS[model], lw=0.5, alpha=0.5)
            ax.plot(t, p.mean(0), color=COLORS[model], lw=1.6)
            shade(ax)
            if i == 0:
                ax.set_title(f"{model}（{MODELS[model]['role']}）", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"外した 10^{held:g}\nV %ΔF/F0")
    for ax in axes[-1]:
        ax.set_xlabel("時刻 [s]")
    fig.suptitle(f"探索 {search}：外した濃度の予測（fresh seed 5 本と平均）。黒 = 実測の平均、灰 = 個体、黄 = 名目の刺激")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_overlay(path, search, models, preds, voltage, log10_c, concentrations, title):
    """外した濃度ごとに、候補の seed 平均の予測を重ねる。"""
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(1, len(concentrations), figsize=(4.2 * len(concentrations), 3.4))
    for ax, (i, held) in zip(axes, enumerate(concentrations)):
        ax.plot(t, voltage[log10_c == held].mean(0), color="k", lw=1.6, label="実測の平均")
        for model in models:
            ax.plot(t, preds[(model, search)][:, i].mean(0), color=COLORS[model], lw=1.3, label=model)
        shade(ax)
        ax.set_title(f"外した 10^{held:g}")
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel("V %ΔF/F0")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"探索 {search}：{title}（fresh seed 5 本の予測の平均）")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_residuals(path, search, preds, references, voltage, log10_c, concentrations):
    """予測（seed 平均）− 実測の平均。破線 = train の平均から作った参照の残差。"""
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(1, len(concentrations), figsize=(4.2 * len(concentrations), 3.4), sharey=True)
    for ax, (i, held) in zip(axes, enumerate(concentrations)):
        mean = voltage[log10_c == held].mean(0)
        ax.axhline(0, color="k", lw=0.6)
        for model in MODELS:
            ax.plot(t, preds[(model, search)][:, i].mean(0) - mean, color=COLORS[model], lw=1.0, label=model)
        for name, style in (("interp", "--"), ("nearest", ":")):
            if references[held][name] is not None:
                ax.plot(t, references[held][name] - mean, color="0.3", ls=style, lw=1.0, label=f"参照 {name}")
        shade(ax)
        ax.set_title(f"外した 10^{held:g}")
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel("予測 − 実測の平均")
    axes[0].legend(fontsize=6)
    fig.suptitle(f"探索 {search}：残差（seed 平均の予測）と参照の残差")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    with output.run_folder("structure_waveforms", "構造比較の再現波形（外した濃度の予測、fresh seed、h*・β* 固定）") as folder:
        build(folder)


def build(folder: str) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, _, log10_c = data.load_traces(recordings)
    concentrations = sorted(set(log10_c))
    means = {c: voltage[log10_c == c].mean(0) for c in concentrations}
    files = ["structure_waveforms.py", "structure_compare.py", "awa_vca/single_reservoir.py", "awa_vca/reservoir.py", "awa_vca/train.py",
             os.path.join(SOURCE, "selected.csv"), os.path.join(SOURCE, "fresh_scores.csv")]
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in files]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)

    selected = pd.read_csv(os.path.join(SOURCE, "selected.csv"))
    preds = held_out_predictions(selected, voltage, log10_c)
    check_against_fresh(preds, means, concentrations).to_csv(os.path.join(folder, "mse_check.csv"), index=False)
    np.savez(os.path.join(folder, "held_out_predictions.npz"),
             **{f"{model}_search{search}": p for (model, search), p in preds.items()},
             fresh_seeds=np.array(FRESH_SEEDS), held_out=np.array(concentrations))
    phase_mse(preds, means, concentrations).to_csv(os.path.join(folder, "phase_mse.csv"), index=False)
    references = reference_waveforms(voltage, log10_c)

    fig = os.path.join(folder, "figures")
    os.makedirs(fig)
    for search in sorted(selected.search.unique()):
        plot_grid(os.path.join(fig, f"grid_search{search}.png"), search, preds, voltage, log10_c, concentrations)
        plot_overlay(os.path.join(fig, f"main_search{search}.png"), search, ["T100", "S100", "S200"], preds, voltage, log10_c,
                     concentrations, "主比較 T100・S100・S200")
        plot_overlay(os.path.join(fig, f"aux_search{search}.png"), search, ["T100", "T100-both", "T100-tied"], preds, voltage, log10_c,
                     concentrations, "補助比較 T100・T100-both・T100-tied")
        plot_residuals(os.path.join(fig, f"residuals_search{search}.png"), search, preds, references, voltage, log10_c, concentrations)
    print(folder)


if __name__ == "__main__":
    main()
