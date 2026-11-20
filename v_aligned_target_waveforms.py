"""山の時刻をそろえた目標（A_end）での、段階 A の代表候補の LOCO 予測波形の図（段階 A の図 1〜3 と同じ形。可視化だけ）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_aligned_target_waveforms.py

入力：results/2026-11-18/v_aligned_target/004650（j_n_by_condition.csv の A_end の β*、n0_by_seed.csv の N0）。
- 予測は保存していないので、v_aligned_target と同じ関数・同じ β* で作り直す。seed × 濃度の N0 400 件を、保存値と相対差 1e-12 以内で照合する。
  外れれば図を作らずに止まる。
- 観測：各記録の V の山をそろえた後の、濃度ごとの平均と記録間 SD（ddof = 1）。全記録がそろわないフレームは描かない（NaN）。
- 参考に、そろえない観測の平均を灰色の点線で重ねる。
- 評価窓は 0〜17.45 s（フレーム 200〜549）。図の文字は段階 A の図と同じく日本語。
"""
import os
import textwrap

import numpy as np
import pandas as pd

import v_aligned_target as at
import v_metrics as vm
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import STRUCTURES as KINDS, readout_states
from awa_vca.plot import _pyplot

SOURCE = "results/2026-11-18/v_aligned_target/004650"
CONC = at.CONC
STRUCTURES = vsa.STRUCTURES
SERIES = vsa.SERIES
TIME = vsa.TIME
RTOL = 1e-12
CAPTION = ("段階 A の代表候補（h 固定）の LOCO 予測を、各記録の V の山（10〜14 s の最大）を濃度ごとの中央値の時刻へ平行移動した目標で解き直したもの。"
           "β は 4 濃度 LOCO の得点で選び直した。独立な性能評価ではない。黒線はそろえた観測の平均、灰色帯は記録間 SD、茶色の一点鎖線はそろえない観測の平均（参考）。"
           "色付きの帯は 10 seed 平均の予測 ± 行列 seed 間の SD（ddof = 1）。時間はフレーム 200 を 0 s とし、名目の刺激区間は 0〜10 s（薄い背景）、"
           "評価窓は 0〜17.45 s（上部のバー。全記録がそろう範囲に合わせて短くした）。そろえた観測は全記録がそろわない時刻を描いていない。"
           "パネルの NRMSE は評価窓での RMSE（刺激中と刺激後を等しい重み）を、そろえた観測の応答の RMS で割った値（下限 0.103）の 10 seed 平均。"
           "そろえた平均の山には、雑音の最大をそろえた分も含まれる。")


def predictions(cand: dict, beta: float, seeds: list, sums: dict, counts: dict, rows: slice) -> np.ndarray:
    """(seeds, 4, 600)。"""
    kind, n_nodes = KINDS[cand["structure"]]
    out = np.empty((len(seeds), len(CONC), 600))
    for s, seed in enumerate(seeds):
        states = readout_states(kind, n_nodes, cand["params"], seed, CONC)
        for f, held in enumerate(CONC):
            out[s, f] = at.fold_predictions(states, sums, counts, rows, held, [beta])[0, :, 0]
    return out


def check(pred: np.ndarray, cand: dict, targets: dict, saved: pd.DataFrame, seeds: list, t_end: int, a_floor: float) -> np.ndarray:
    n0 = np.empty(pred.shape[:2])
    for f, c in enumerate(CONC):
        n0[:, f] = at.fold_scores(pred[:, f].T[None], np.repeat(targets[c][None], len(seeds), 0), t_end, a_floor)["nrmse"][0]
    rows = saved[(saved.series == cand["series"]) & (saved.structure == cand["structure"]) & (saved.condition == "A_end")]
    ref = rows.pivot(index="seed", columns="concentration", values="nrmse").loc[seeds, CONC].to_numpy()
    rel = np.abs(n0 - ref) / ref
    if rel.max() > RTOL:
        raise ValueError(f"保存した N0 を再現しない: {cand['series']} {cand['structure']}、最大相対差 {rel.max()}")
    return n0


def ylims(preds: dict, obs: dict) -> tuple:
    wave, resid = {}, {}
    for k, c in enumerate(CONC):
        mean, sd, _, plain = obs[c]
        lo = min([0.0, np.nanmin(mean - sd), plain.min()] + [p[:, k].min() for p in preds.values()])
        hi = max([0.0, np.nanmax(mean + sd), plain.max()] + [p[:, k].max() for p in preds.values()])
        pad = 0.05 * (hi - lo)
        wave[c] = (lo - pad, hi + pad)
        m = 1.05 * max(np.nanmax(np.abs(p[:, k].mean(0) - mean)) for p in preds.values())
        resid[c] = (-m, m)
    return wave, resid


def decorate(ax, ylim, t_end: int) -> None:
    ax.axvspan(0, 10, color="#fff2cc", zorder=0)
    ax.set_xlim(TIME[0], TIME[-1])
    ax.set_ylim(*ylim)
    ax.plot([0, TIME[t_end]], [ylim[1] - 0.02 * (ylim[1] - ylim[0])] * 2, color="#9467bd", lw=3, solid_capstyle="butt", zorder=5)
    ax.axhline(0, color="0.75", lw=0.5, zorder=1)


def wave_panel(ax, c, obs, pred, structure, ylim, n0_model, t_end, band=True) -> None:
    mean, sd, _, plain = obs[c]
    k = CONC.index(c)
    decorate(ax, ylim, t_end)
    ax.fill_between(TIME, mean - sd, mean + sd, color="0.85", lw=0, zorder=2)
    ax.plot(TIME, plain, color="#b07a4a", ls="-.", lw=0.9, zorder=3)
    if band:
        m, sdev = pred[:, k].mean(0), pred[:, k].std(0, ddof=1)
        ax.fill_between(TIME, m - sdev, m + sdev, color=vsa.COLORS[structure], alpha=0.3, lw=0, zorder=3)
    ax.plot(TIME, pred[:, k].mean(0), color=vsa.COLORS[structure], ls=vsa.STYLES[structure], lw=2.0, zorder=4)
    ax.plot(TIME, mean, color="k", lw=1.3, zorder=6)
    if n0_model is not None:
        ax.text(0.98, 0.04, f"NRMSE {n0_model:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.8, lw=0))


def legend(fig, structures, band=True) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="k", lw=1.3, label="そろえた観測の平均"), Patch(color="0.85", label="± 記録間 SD"),
               Line2D([], [], color="#b07a4a", ls="-.", label="そろえない観測の平均（参考）")]
    handles += [Line2D([], [], color=vsa.COLORS[s], ls=vsa.STYLES[s], lw=2, label=f"{s}（10 seed 平均）") for s in structures]
    if band:
        handles.append(Patch(color="0.5", alpha=0.3, label="予測 ± 行列 seed 間の SD"))
    handles += [Patch(color="#fff2cc", label="名目の刺激区間 0〜10 s"), Line2D([], [], color="#9467bd", lw=3, label="評価窓 0〜17.45 s")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=min(len(handles), 5), fontsize=9, frameon=False)


def finish(plt, fig, folder, name, width, rect, caption=CAPTION) -> str:
    fig.text(0.01, 0.005, textwrap.fill(caption, width), ha="left", va="bottom", fontsize=8)
    fig.tight_layout(rect=rect)
    vsa.save(fig, folder, name)
    plt.close(fig)
    return name + ".png"


def figure1(plt, folder, series, preds, n0s, obs, lim, t_end, suffix, caption=CAPTION) -> str:
    fig, axes = plt.subplots(len(CONC), len(STRUCTURES), figsize=(19, 13), sharex=True)
    for k, c in enumerate(CONC):
        for r, s in enumerate(STRUCTURES):
            wave_panel(axes[k, r], c, obs, preds[(series, s)], s, lim[c], n0s[(series, s)][:, k].mean(), t_end)
            if k == 0:
                axes[k, r].set_title(s, fontsize=12)
        axes[k, 0].set_ylabel(f"外した濃度 {vsa.LABEL[c]}（n = {obs[c][2]}）\nV の変化（%ΔF/F0）", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("刺激開始からの時間（s）")
    fig.suptitle(f"図 1（{series}）：山をそろえた目標での LOCO 予測と観測（列：構造、行：外した濃度）", fontsize=14, y=0.995)
    legend(fig, STRUCTURES)
    return finish(plt, fig, folder, f"fig1_waveforms_{series}{suffix}", 150, (0, 0.05, 1, 0.925), caption)


def figure2(plt, folder, series, preds, obs, lim, t_end, suffix, caption=CAPTION) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for k, c in enumerate(CONC):
        ax = axes.flat[k]
        for s in STRUCTURES:
            wave_panel(ax, c, obs, preds[(series, s)], s, lim[c], None, t_end, band=False)
        ax.set_title(f"外した濃度 {vsa.LABEL[c]}（n = {obs[c][2]}）", fontsize=11)
        ax.set_ylabel("V の変化（%ΔF/F0）")
    for ax in axes[-1]:
        ax.set_xlabel("刺激開始からの時間（s）")
    fig.suptitle(f"図 2（{series}）：山をそろえた目標での濃度別の構造間比較（10 seed 平均の予測）", fontsize=14, y=0.995)
    legend(fig, STRUCTURES, band=False)
    return finish(plt, fig, folder, f"fig2_concentrations_{series}{suffix}", 105, (0, 0.1, 1, 0.88), caption)


def figure3(plt, folder, series, structure, pred, n0, obs, lim, rlim, t_end, suffix, caption=CAPTION) -> str:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    for k, c in enumerate(CONC):
        wave_panel(axes[0, k], c, obs, pred, structure, lim[c], n0[:, k].mean(), t_end)
        axes[0, k].set_title(f"外した濃度 {vsa.LABEL[c]}（n = {obs[c][2]}）", fontsize=11)
        ax = axes[1, k]
        decorate(ax, rlim[c], t_end)
        ax.plot(TIME, pred[:, k].mean(0) - obs[c][0], color=vsa.COLORS[structure], ls=vsa.STYLES[structure], lw=1.5, zorder=4)
        ax.axhline(0, color="k", lw=0.8, zorder=5)
        ax.set_xlabel("刺激開始からの時間（s）")
    axes[0, 0].set_ylabel("V の変化（%ΔF/F0）")
    axes[1, 0].set_ylabel("残差（平均予測 − そろえた観測平均）")
    fig.suptitle(f"図 3（{series}・{structure}）：山をそろえた目標での LOCO 予測と残差", fontsize=14, y=0.995)
    legend(fig, [structure])
    return finish(plt, fig, folder, f"fig3_{series}_{structure}{suffix}", 130, (0, 0.11, 1, 0.88), caption)


def main():
    plan = vsa.load_plan_checked()
    a_floor, seeds = float(plan["a_floor"]), plan["selection_seeds"]
    voltage, log10_c = vs.load_train()
    corrected = vm.baseline_correct(voltage)
    records = {c: corrected[log10_c == c] for c in CONC}
    counts = {c: len(records[c]) for c in CONC}
    aligned = {c: at.shifted(records[c], at.median_shifts(records[c])) for c in CONC}
    t_end = min(at.valid_range(aligned[c])[1] for c in CONC)
    sums = {c: aligned[c].sum(0)[None] for c in CONC}
    targets = {c: sums[c][0] / counts[c] for c in CONC}
    obs = {c: (aligned[c].mean(0), aligned[c].std(0, ddof=1), counts[c], records[c].mean(0)) for c in CONC}
    choice = pd.read_csv(os.path.join(SOURCE, "j_n_by_condition.csv"))
    saved = pd.read_csv(os.path.join(SOURCE, "n0_by_seed.csv"))
    preds, n0s = {}, {}
    for cand in vsa.candidates():
        key = (cand["series"], cand["structure"])
        beta = float(choice[(choice.series == key[0]) & (choice.structure == key[1]) & (choice.condition == "A_end")].beta.iloc[0])
        preds[key] = predictions(cand, beta, seeds, sums, counts, slice(200, t_end + 1))
        n0s[key] = check(preds[key], cand, targets, saved, seeds, t_end, a_floor)
        print(f"照合 OK：{key}", flush=True)
    lim, rlim = ylims(preds, obs)
    shared = (min(v[0] for v in lim.values()), max(v[1] for v in lim.values()))
    shared_r = (min(v[0] for v in rlim.values()), max(v[1] for v in rlim.values()))
    with run_folder("v_aligned_target_waveforms", "山をそろえた目標での段階 A の代表候補の LOCO 予測波形の図（段階 A の図 1〜3 と同じ形、照合 400 件）") as folder:
        plt = _pyplot()
        figures = []
        for suffix, wl, rl in [("", lim, rlim), ("_shared_y", {c: shared for c in CONC}, {c: shared_r for c in CONC})]:
            for series in SERIES:
                figures.append(figure1(plt, folder, series, preds, n0s, obs, wl, t_end, suffix))
                figures.append(figure2(plt, folder, series, preds, obs, wl, t_end, suffix))
                for s in STRUCTURES:
                    figures.append(figure3(plt, folder, series, s, preds[(series, s)], n0s[(series, s)], obs, wl, rl, t_end, suffix))
        rows = [pd.DataFrame(dict(series=k[0], structure=k[1], concentration=c, seed=seed, frame=np.arange(600), prediction=p[s, f]))
                for k, p in preds.items() for f, c in enumerate(CONC) for s, seed in enumerate(seeds)]
        pd.concat(rows).to_csv(os.path.join(folder, "predictions.csv"), index=False)
        with open(os.path.join(folder, "README.md"), "w") as fh:
            fh.write("# 山をそろえた目標での LOCO 予測波形（段階 A の図と同じ形）\n\n"
                     f"- スクリプト：`v_aligned_target_waveforms.py`。元の解析：`{SOURCE}`（REPORT.md）。\n"
                     f"- 予測は A_end の β* で作り直し、seed × 濃度の N0 400 件を `n0_by_seed.csv` と照合した（相対差 {RTOL} 以内、全件一致）。\n"
                     f"- 評価窓はフレーム 200〜{t_end}（0〜{TIME[t_end]:.2f} s）。そろえた観測は、全記録がそろわない時刻を描いていない。\n"
                     "- 図 1：列＝構造、行＝外した濃度。図 2：濃度別の構造間比較。図 3：候補ごとの予測と残差。`_shared_y` は縦軸を全濃度で共通にした版。\n"
                     "- 茶色の一点鎖線はそろえない観測の平均（参考）。そろえた平均の山には、雑音の最大をそろえた分も含まれる。\n")
        print(folder)


if __name__ == "__main__":
    main()
