"""保存済みの B1（pilot と search_selected）の係数と再現波形を、確認用に整理する。学習・探索・係数の変更はしない。

使い方（リポジトリの根から）:
    python inspect_b1.py

流れ:
  1. 2 つの結果フォルダから config・model・predictions.npz を読む
  2. 保存した model から刺激だけで予測を作り直し、predictions.npz と一致するか確かめる（一致しなければ止まる）
  3. 実測（data/recordings.csv に載った 64 記録、hash を台帳と照合）を読む
  4. 係数の表、V・Ca の実測と予測、内部変換、平均波形の残差の図を results/YYYY-MM-DD/HHMMSS_b1_inspection/ に保存する
"""
import json
import os

import numpy as np
import pandas as pd

from awa_vca import calcium, data, evaluate, model, output, plot
from run import check_source_hashes

RUNS = {"pilot": "results/2026-11-09/175603_pilot",
        "search_selected": "results/2026-11-09/175614_search_selected"}
MODEL_STYLE = {"pilot": dict(color="#d62728", ls="--"), "search_selected": dict(color="#2ca02c", ls="-")}
CONC_COLORS = {-9.0: "#c6dbef", -8.0: "#6baed6", -7.0: "#eb6834", -6.0: "#2171b5", -5.0: "#08306b"}
STAGE_KEYS = ["voltage", "phi", "influx", "latent_minus_rest", "calcium"]
STAGE_LABELS = {"voltage": "V̂ [%ΔF/F0]", "phi": "ゲート φ", "influx": "流入 J = G0 φ [任意単位/s]",
                "latent_minus_rest": "C − C_rest [任意単位]", "calcium": "K 後の F̂Ca = y − y_rest [%ΔF/F0]"}


# ---------------------------------------------------------------- 読み込み
def load_run(folder: str) -> dict:
    """結果フォルダ → config、model、保存された予測 {c: {key: (T,)}}、β の表、Ca の開始点の表。"""
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)
    saved = np.load(os.path.join(folder, "predictions.npz"))
    predictions = {}
    for name in saved.files:
        key, c = name.rsplit("_c", 1)
        predictions.setdefault(float(c), {})[key] = saved[name]
    return dict(config=config, model=model.load(os.path.join(folder, "model")), predictions=predictions,
                beta_table=pd.read_csv(os.path.join(folder, "beta_selection.csv")),
                starts=pd.read_csv(os.path.join(folder, "calcium_starts.csv")))


def check_recomputed(run: dict, name: str) -> float:
    """保存した model から刺激だけで作り直した予測と、保存された予測の最大絶対差。1e-9 を超えたら止まる。"""
    worst = 0.0
    for c, saved in run["predictions"].items():
        fresh = model.predict(run["model"], data.stimulus(c))
        for key, values in saved.items():
            worst = max(worst, float(np.max(np.abs(fresh[key] - values))))
    if worst > 1e-9:
        raise ValueError(f"{name}: 作り直した予測が保存値と一致しない（最大差 {worst:.3g}）")
    return worst


def add_latent_minus_rest(run: dict) -> None:
    """各濃度の予測に C − C_rest を足す。"""
    ca = run["model"].ca
    c_rest = calcium.rest_level(ca.theta, ca.sigma, ca.g0, ca.tau_c)
    for p in run["predictions"].values():
        p["latent_minus_rest"] = p["latent_calcium"] - c_rest


# ---------------------------------------------------------------- 係数の表
def position_in_bounds(value: float, bounds: list, log_scale: bool) -> float:
    """範囲の中の位置 0〜1（train.py と同じく σ・G0・τC は対数で測る）。"""
    lo, hi = bounds
    if log_scale:
        value, lo, hi = np.log(value), np.log(lo), np.log(hi)
    return float((value - lo) / (hi - lo))


def parameter_rows(name: str, run: dict) -> list:
    """1 つのモデルの係数を、固定・選択・推定・導出に分けて並べる。"""
    config, m = run["config"], run["model"]
    r, ca, bounds = config["reservoir"], m.ca, config["calcium"]["bounds"]
    beta_grid = config["readout"]["beta_grid"]
    rows = []

    def add(group, key, value, unit="", note=""):
        rows.append(dict(model=name, group=group, name=key, value=value, unit=unit, note=note))

    search_note = "旧リポジトリの探索で選択" if name == "search_selected" else "pilot で固定"
    add("fixed", "seed", r["seed"])
    add("fixed", "NS, NV", f"{r['n_upstream']}, {r['n_voltage']}")
    add("fixed", "density", r["density"])
    add("fixed", "spectral_radius", r["spectral_radius"])
    add("fixed", "tau_k", m.tau_k, "s", "pilot 用の近似、出典未確認")
    add("fixed", "dt", 1 / data.FS, "s")
    for key in ("alpha_s", "alpha_v", "input_scale", "inter_scale"):
        add("selected" if name == "search_selected" else "fixed", key, r[key], "", search_note)
    if len(beta_grid) == 1:
        add("selected", "beta", beta_grid[0], "", "探索で選んだ値で固定")
    else:
        add("selected", "beta", _chosen_beta(run), "", f"train 内で濃度を 1 つ外す検証で選択（候補 {beta_grid}）")
    add("selected", "time_constant_S = dt/αS", (1 / data.FS) / r["alpha_s"], "s", "漏れの時定数（線形近似）")
    add("selected", "time_constant_V = dt/αV", (1 / data.FS) / r["alpha_v"], "s", "漏れの時定数（線形近似）")

    add("estimated", "|wV|", float(np.linalg.norm(m.w_v)), "", "V の読み出しのノルム（リッジ）")
    for key in ("theta", "sigma", "g0", "tau_c"):
        value = getattr(ca, key)
        pos = position_in_bounds(value, bounds[key], key != "theta")
        hit = "上限に到達" if pos > 0.99 else "下限に到達" if pos < 0.01 else ""
        unit = {"theta": "%ΔF/F0", "sigma": "%ΔF/F0", "g0": "任意単位/s", "tau_c": "s"}[key]
        add("estimated", key, value, unit, f"範囲 {bounds[key]}、位置 {pos:.3f} {hit}".strip())
    n_hit = int((run["starts"].at_bound.fillna("") != "").sum())
    add("estimated", "開始点の終了状態", f"{len(run['starts'])} 点中 {n_hit} 点が境界", "",
        "; ".join(sorted(set(run["starts"].at_bound.dropna()))))

    phi_rest = float(calcium.gate(np.array([0.0]), ca.theta, ca.sigma)[0])
    add("derived", "基礎ゲート φ(0)", phi_rest, "", "V = 0 のとき")
    add("derived", "基礎流入 J_rest = G0 φ(0)", ca.g0 * phi_rest, "任意単位/s")
    add("derived", "基礎 Ca  C_rest = y_rest = τC J_rest", calcium.rest_level(ca.theta, ca.sigma, ca.g0, ca.tau_c), "任意単位")
    add("derived", "θ − σ ln G0", ca.theta - ca.sigma * np.log(ca.g0), "%ΔF/F0", "裾近似 J ≈ exp((V − (θ − σ ln G0))/σ)")
    add("derived", "G0 exp(−θ/σ)", ca.g0 * np.exp(-ca.theta / ca.sigma), "任意単位/s", "裾近似で決まる量")
    for c, p in sorted(run["predictions"].items()):
        add("derived", f"φ の最大（10^{c:g}）", float(p["phi"].max()), "", "ゲートがどこまで開くか")
    return rows


def _chosen_beta(run: dict) -> float:
    table = run["beta_table"]
    score = table.groupby("beta").rmse.mean()
    return float(score[score == score.min()].index.max())


# ---------------------------------------------------------------- 図
def mean_sem(traces: np.ndarray) -> tuple:
    """個体 (recordings, T) → 平均 (T,)、平均の標準誤差 (T,)（フレーム間の相関は考えない）。"""
    return traces.mean(0), traces.std(0, ddof=1) / np.sqrt(len(traces))


def shade_stimulus(ax) -> None:
    ax.axvspan(10, 20, color="y", alpha=0.12, lw=0)


def plot_observed_vs_models(path, observed, log10_c, roles, runs, key, ylabel, title):
    """5 濃度 × 1 行。灰 = 個体、太線 = 実測平均、破線・実線 = 2 モデル。縦軸は全濃度で共通。"""
    plt = plot._pyplot()
    t = data.time_axis()
    concentrations = sorted(roles)
    fig, axes = plt.subplots(1, len(concentrations), figsize=(3.6 * len(concentrations), 3.6), sharey=True)
    for ax, c in zip(axes, concentrations):
        traces = observed[log10_c == c]
        ax.plot(t, traces.T, color="0.82", lw=0.5)
        ax.plot(t, traces.mean(0), color="k", lw=1.8, label="実測の平均")
        for name, run in runs.items():
            ax.plot(t, run["predictions"][c][key], lw=1.3, label=name, **MODEL_STYLE[name])
        shade_stimulus(ax)
        role = roles[c]
        ax.set_title(f"10^{c:g}  {role.upper()}  n={len(traces)}", color=plot.ROLE_COLOR[role], fontweight="bold")
        ax.set_xlabel("時刻 [s]（黄 = 名目の刺激 10〜20 s）")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_calcium_overlay(path, observed, log10_c, roles, runs):
    """1 枚に全濃度を重ねる（振幅の濃度依存を比べる）＋ 山の値の濃度依存。"""
    plt = plot._pyplot()
    t = data.time_axis()
    concentrations = sorted(roles)
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.8]))
    panels = [("実測の平均", None)] + [(name, name) for name in runs]
    for ax, (title, name) in zip(axes[:3], panels):
        for c in concentrations:
            trace = observed[log10_c == c].mean(0) if name is None else runs[name]["predictions"][c]["calcium"]
            ax.plot(t, trace, color=CONC_COLORS[c], lw=1.5, label=f"10^{c:g} ({roles[c]})")
        shade_stimulus(ax)
        ax.set_title(title)
        ax.set_xlabel("時刻 [s]")
    for ax in axes[1:3]:
        ax.sharey(axes[0])
    axes[0].set_ylabel("Ca %ΔF/F0")
    axes[0].legend(fontsize=7)

    ax = axes[3]
    window = evaluate._frames(*evaluate.PEAK_WINDOW["calcium"])
    obs_peak = [observed[log10_c == c].mean(0)[window].max() for c in concentrations]
    ax.plot(concentrations, obs_peak, "ko-", label="実測の平均")
    for name, run in runs.items():
        ax.plot(concentrations, [run["predictions"][c]["calcium"][window].max() for c in concentrations],
                marker="s", label=name, **MODEL_STYLE[name])
    ax.axvline(-7, color=plot.ROLE_COLOR["test"], lw=0.8, ls=":")
    ax.set_xlabel("log10 濃度（点線 = test）")
    ax.set_ylabel("山（10〜20 s の最大）")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_internal_stages(path, runs, roles):
    """行 = V̂ → φ → J → C − C_rest → F̂Ca、列 = モデル。各パネルに 5 濃度を重ねる。"""
    plt = plot._pyplot()
    t = data.time_axis()
    fig, axes = plt.subplots(len(STAGE_KEYS), len(runs), figsize=(6.5 * len(runs), 2.3 * len(STAGE_KEYS)),
                             sharex=True, sharey="row")
    for j, (name, run) in enumerate(runs.items()):
        ca = run["model"].ca
        for i, key in enumerate(STAGE_KEYS):
            ax = axes[i, j]
            for c in sorted(roles):
                ax.plot(t, run["predictions"][c][key], color=CONC_COLORS[c], lw=1.3, label=f"10^{c:g}")
            shade_stimulus(ax)
            if key == "voltage":
                ax.axhline(ca.theta, color="0.4", ls=":", lw=1)
                ax.text(0.3, ca.theta, f" θ = {ca.theta:.2f}", va="bottom", fontsize=7, color="0.3")
            if j == 0:
                ax.set_ylabel(STAGE_LABELS[key])
        axes[0, j].set_title(f"{name}  (θ={ca.theta:.2f}, σ={ca.sigma:.3f}, G0={ca.g0:.0f}, τC={ca.tau_c:.2f} s)")
        axes[-1, j].set_xlabel("時刻 [s]")
    axes[0, 0].legend(fontsize=7, ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_mean_residuals(path, voltage, calcium_obs, log10_c, roles, runs):
    """実測の平均 − 予測。行 = V・Ca、列 = 濃度。灰帯 = 実測平均の ±2 標準誤差（フレーム間の相関は考えない）。"""
    plt = plot._pyplot()
    t = data.time_axis()
    concentrations = sorted(roles)
    fig, axes = plt.subplots(2, len(concentrations), figsize=(3.6 * len(concentrations), 6.2), sharex=True, sharey="row")
    for i, (observed, key, label) in enumerate([(voltage, "voltage", "V 残差（実測平均 − 予測）"),
                                                (calcium_obs, "calcium", "Ca 残差（実測平均 − 予測）")]):
        for ax, c in zip(axes[i], concentrations):
            mean, sem = mean_sem(observed[log10_c == c])
            ax.fill_between(t, -2 * sem, 2 * sem, color="0.85", lw=0, label="±2 SE")
            ax.axhline(0, color="k", lw=0.6)
            for name, run in runs.items():
                ax.plot(t, mean - run["predictions"][c][key], lw=1.1, label=name, **MODEL_STYLE[name])
            shade_stimulus(ax)
            if i == 0:
                ax.set_title(f"10^{c:g}  {roles[c].upper()}", color=plot.ROLE_COLOR[roles[c]], fontweight="bold")
        axes[i, 0].set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("時刻 [s]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 表
def waveform_features(voltage, calcium_obs, log10_c, runs) -> pd.DataFrame:
    """濃度 × 系列（実測平均・各モデル）の特徴量。山の時刻 [s] を evaluate.features に足す。"""
    rows = []
    for c in sorted(set(log10_c)):
        for channel, observed in (("voltage", voltage), ("calcium", calcium_obs)):
            series = {"observed_mean": observed[log10_c == c].mean(0)}
            series.update({name: run["predictions"][c][channel] for name, run in runs.items()})
            window = evaluate._frames(*evaluate.PEAK_WINDOW[channel])
            for source, trace in series.items():
                peak_time = (window.start + int(np.argmax(trace[window]))) / data.FS
                rows.append(dict(log10_c=c, channel=channel, source=source, peak_time_s=peak_time,
                                 **evaluate.features(trace, channel)))
    return pd.DataFrame(rows)


def main():
    with output.run_folder("b1_inspection", "保存済みの B1（pilot・search_selected）の係数と再現波形の確認（学習しない）") as folder:
        build(folder)


def build(folder: str) -> None:
    runs = {name: load_run(folder) for name, folder in RUNS.items()}
    recomputed = {name: check_recomputed(run, name) for name, run in runs.items()}
    for run in runs.values():
        add_latent_minus_rest(run)

    recordings_path = runs["pilot"]["config"]["recordings"]
    if any(run["config"]["recordings"] != recordings_path for run in runs.values()):
        raise ValueError("2 つの結果で記録の対応表が違う")
    recordings = data.load_recordings(recordings_path)
    hashes = check_source_hashes(recordings)
    voltage, calcium_obs, log10_c = data.load_traces(recordings)
    roles = {float(c): role for c, role in recordings.groupby("log10_concentration").role.first().items()}

    os.makedirs(os.path.join(folder, "figures"))

    params = pd.DataFrame([row for name, run in runs.items() for row in parameter_rows(name, run)])
    params.to_csv(os.path.join(folder, "parameters.csv"), index=False)
    feats = waveform_features(voltage, calcium_obs, log10_c, runs)
    feats.to_csv(os.path.join(folder, "waveform_features.csv"), index=False)
    hashes.to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    pd.DataFrame([dict(model=k, folder=RUNS[k], max_abs_diff=v) for k, v in recomputed.items()]) \
        .to_csv(os.path.join(folder, "recompute_check.csv"), index=False)

    fig = os.path.join(folder, "figures")
    plot_observed_vs_models(os.path.join(fig, "voltage_all.png"), voltage, log10_c, roles, runs, "voltage",
                            "V %ΔF/F0", "V：実測（灰 = 個体、黒 = 平均）と 2 モデルの予測（刺激だけから生成）")
    plot_observed_vs_models(os.path.join(fig, "calcium_all.png"), calcium_obs, log10_c, roles, runs, "calcium",
                            "Ca %ΔF/F0", "Ca 蛍光：実測と 2 モデルの予測（縦軸は全濃度で共通）")
    plot_calcium_overlay(os.path.join(fig, "calcium_amplitude.png"), calcium_obs, log10_c, roles, runs)
    plot_internal_stages(os.path.join(fig, "internal_stages.png"), runs, roles)
    plot_mean_residuals(os.path.join(fig, "mean_residuals.png"), voltage, calcium_obs, log10_c, roles, runs)
    print(folder)
    print(recomputed)


if __name__ == "__main__":
    main()
