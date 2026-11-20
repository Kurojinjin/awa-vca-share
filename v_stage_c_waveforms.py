"""段階 A の代表候補を train 4 濃度で解き直して 10⁻⁷ を予測した波形（段階 C、保存済みの予測の可視化。新しい予測・選択・調整はしない）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_stage_c_waveforms.py

入力：results/2026-11-13/020144_v_final_eval
  predictions.npz：(10 候補, 2 条件 [main = β*, sensitivity = β*×4/3], 5 seed, 600) と対照（予測 0・train4 の平均波形・隣接 2 濃度の平均波形）
  scores_seed.csv・references.csv：保存済みの N0（照合に使う）
観測：10⁻⁷ の 16 記録（v_final_eval.load_test、台帳の hash を照合して読む。既に評価済みのデータで、設定は何も変えない）。%ΔF/F0。
- predictions.npz の sha256 を config.json の記録と照合し、候補・条件・seed の並びを確かめる。
- 照合：保存済みの予測から seed ごとの N0 を計算し直し、scores_seed.csv（2 条件 × 10 候補 × 5 seed = 100 行）と相対差 1e-12 以内、
  対照の N0 を references.csv と相対差 1e-12 以内で照合する。外れれば図を作らずに止まる。
- 図は主条件（β*）。感度条件（β*×4/3）は CSV に保存し、REPORT に差を書く。
- 観測：記録ごとに刺激前の平均を引き、平均と記録間 SD（ddof = 1）。平滑化・倍率合わせ・時間ずらし・正規化はしない。
- 縦軸：2 つの版。(1) 10⁻⁷ の中で共通（全構造・両範囲）。(2) 段階 A の図（v_stage_a_waveforms）の全濃度で共通の範囲と同じ（並べて比べるため）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import shlex
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import v_final_eval as fe
import v_metrics as vm
from v_stage_a_waveforms import COLORS, STRUCTURES, STYLES, TIME, caption, decorate, save
from awa_vca.data import file_sha256
from awa_vca.check_folder import run_folder
from awa_vca.plot import _pyplot

FINAL = "results/2026-11-13/020144_v_final_eval"
STAGE_A_SHARED = "results/2026-11-17/005247_v_stage_a_waveforms/axis_limits.csv"
SERIES = ["current", "wide"]
RTOL = 1e-12
REF_STYLE = {"train4_mean": dict(color="#e377c2", ls=(0, (2, 2)), label="train4 の平均波形"),
             "adjacent_mean": dict(color="#17becf", ls=(0, (4, 2, 1, 2)), label="隣接濃度（10$^{-8}$・10$^{-6}$）の平均波形")}
CAPTION = ("段階 A で選択した候補（h・β* は 4 濃度 LOCO 得点で選択）を、train 4 濃度（10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵）の全記録で読み出しを解き直し、"
           "10⁻⁷ を予測した波形（段階 C、最終評価用の行列 seed 5 個、主条件 β*）。10⁻⁷ は今回の探索には使っていないが、旧研究で何度も評価した既知のデータで、"
           "独立なテストではない（既知データとの整合の確認）。灰色帯は記録間 SD、色付きの帯は 5 seed 平均の予測 ± 行列 seed 間の SD（ddof = 1）で、行列 seed による予測の違い。"
           "時間はフレーム 200 を 0 s、名目の刺激区間 0〜10 s（薄い背景）、評価窓 0〜20 s（上部のバー）。"
           "NRMSE は、評価窓 0〜20 s での予測の RMSE を観測の応答の RMS で割った値（分母の下限 0.103 %ΔF/F0）で、探索で N0 と呼んでいた指標と同じもの。"
           "0 は完全一致、1 は誤差が応答と同じ大きさ。S128 だけ点線、他の構造は実線（色で区別）。")


def mathtext(text: str) -> str:
    """図の中の 10⁻ⁿ を mathtext に直す（日本語フォントに上付き文字が無いため）。HTML はそのまま。"""
    for n in "56789":
        text = text.replace("10⁻" + "⁵⁶⁷⁸⁹"["56789".index(n)], "10$^{-" + n + "}$")
    return text


# ---------------------------------------------------------------- 入力と照合
def load_predictions() -> dict:
    path = os.path.join(FINAL, "predictions.npz")
    recorded = json.load(open(os.path.join(FINAL, "config.json")))["predictions_sha256"]
    if file_sha256(path) != recorded:
        raise ValueError(f"{path} の sha256 が config.json の記録と違う")
    z = np.load(path)
    names = [f"{s} {t}" for s in SERIES for t in STRUCTURES]
    if list(z["candidates"]) != names or list(z["arms"]) != ["main", "sensitivity"] or [int(x) for x in z["seeds"]] != list(fe.EVALUATION_SEEDS):
        raise ValueError(f"predictions.npz の並びが想定と違う: {list(z['candidates'])} {list(z['arms'])} {list(z['seeds'])}")
    if z["predictions"].shape != (10, 2, 5, 600) or not np.isfinite(z["predictions"]).all():
        raise ValueError("predictions の形か有限性が想定と違う")
    return dict(pred=z["predictions"], seeds=[int(s) for s in z["seeds"]], names=names,
                refs={"zero": z["reference_zero"], "train4_mean": z["reference_train4_mean"], "adjacent_mean": z["reference_adjacent_mean"]},
                sha256=recorded)


def check_scores(pz: dict, target: np.ndarray, d: float) -> pd.DataFrame:
    """保存済みの予測から計算し直した seed ごとの N0 を、scores_seed.csv と照合する。"""
    saved = pd.read_csv(os.path.join(FINAL, "scores_seed.csv"), float_precision="round_trip")
    rows = []
    for i, name in enumerate(pz["names"]):
        series, structure = name.split(" ")
        for a, arm in enumerate(["main", "sensitivity"]):
            for s, seed in enumerate(pz["seeds"]):
                n0 = float(np.sqrt(vm.squared_error(pz["pred"][i, a, s], target, 0.0)) / d)
                hit = saved[(saved.series == series) & (saved.structure == structure) & (saved.arm == arm) & (saved.seed == seed)]
                if len(hit) != 1:
                    raise ValueError(f"scores_seed.csv の行が 1 つでない: {name} {arm} {seed}")
                rec = float(hit.nrmse.iloc[0])
                rows.append(dict(kind="model", series=series, structure=structure, arm=arm, seed=seed, n0_recomputed=n0, n0_recorded=rec,
                                 abs_diff=abs(n0 - rec), rel_diff=abs(n0 - rec) / rec))
    refs = pd.read_csv(os.path.join(FINAL, "references.csv"), float_precision="round_trip").set_index("reference")
    for name, pred in pz["refs"].items():
        n0 = float(np.sqrt(vm.squared_error(pred, target, 0.0)) / d)
        rec = float(refs.loc[name, "nrmse"])
        rows.append(dict(kind="reference", series="", structure=name, arm="", seed=-1, n0_recomputed=n0, n0_recorded=rec,
                         abs_diff=abs(n0 - rec), rel_diff=abs(n0 - rec) / rec))
    table = pd.DataFrame(rows)
    table["ok"] = table.rel_diff <= RTOL
    if not table.ok.all():
        raise ValueError(f"保存済みの N0 を再現しない: {table[~table.ok].head()}")
    return table


# ---------------------------------------------------------------- 図
def ylim_c(pz: dict, mean: np.ndarray, sd: np.ndarray) -> tuple:
    m, sdev = pz["pred"][:, 0].mean(1), pz["pred"][:, 0].std(1, ddof=1)
    lo = min(0.0, (mean - sd).min(), pz["pred"][:, 0].min(), (m - sdev).min(), *(r.min() for r in pz["refs"].values()))
    hi = max(0.0, (mean + sd).max(), pz["pred"][:, 0].max(), (m + sdev).max(), *(r.max() for r in pz["refs"].values()))
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def observed_layer(ax, mean, sd, refs, ylim, with_refs=True) -> None:
    decorate(ax, ylim)
    ax.fill_between(TIME, mean - sd, mean + sd, color="0.85", lw=0, zorder=2)
    ax.plot(TIME, np.zeros_like(TIME), color="0.4", ls="--", lw=1.0, zorder=3)
    if with_refs:
        for name, style in REF_STYLE.items():
            ax.plot(TIME, refs[name], color=style["color"], ls=style["ls"], lw=1.2, zorder=3)


def legend(fig, structures, seeds_on=True) -> None:
    handles = [Line2D([], [], color="k", lw=1.3, label="観測の平均（10$^{-7}$）"), Patch(color="0.85", label="観測の平均 ± 記録間 SD"),
               Line2D([], [], color="0.4", ls="--", label="基線（0）")]
    handles += [Line2D([], [], color=s["color"], ls=s["ls"], lw=1.2, label=s["label"]) for s in REF_STYLE.values()]
    handles += [Line2D([], [], color=COLORS[s], ls=STYLES[s], lw=2, label=f"{s}（5 seed 平均）") for s in structures]
    if seeds_on:
        handles.append(Patch(color="0.5", alpha=0.3, label="予測 ± 行列 seed 間の SD（構造の色）"))
    handles += [Patch(color="#fff2cc", label="名目の刺激区間 0〜10 s"), Line2D([], [], color="#9467bd", lw=3, label="評価窓 0〜20 s")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=5, fontsize=9, frameon=False)


def figure_grid(folder, series, pz, obs, n0_model, n0_ref, wave_lim, resid_lim, suffix, note) -> str:
    """2 行（波形・残差）× 5 構造。"""
    plt = _pyplot()
    mean, sd, n = obs
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    for k, structure in enumerate(STRUCTURES):
        i = pz["names"].index(f"{series} {structure}")
        pred = pz["pred"][i, 0]
        ax = axes[0, k]
        observed_layer(ax, mean, sd, pz["refs"], wave_lim)
        ax.fill_between(TIME, pred.mean(0) - pred.std(0, ddof=1), pred.mean(0) + pred.std(0, ddof=1), color=COLORS[structure], alpha=0.3,
                        lw=0, zorder=4)
        ax.plot(TIME, pred.mean(0), color=COLORS[structure], ls=STYLES[structure], lw=2.0, zorder=5)
        ax.plot(TIME, mean, color="k", lw=1.3, zorder=6)
        ax.set_title(f"{structure}（β* = {pz['beta'][i]:.3g}）", fontsize=11)
        ax.text(0.98, 0.04, f"NRMSE {n0_model[(series, structure)]:.3f}\ntrain4 平均 {n0_ref['train4_mean']:.3f}\n"
                            f"隣接平均 {n0_ref['adjacent_mean']:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.8, lw=0))
        ax = axes[1, k]
        decorate(ax, resid_lim)
        ax.plot(TIME, pred.mean(0) - mean, color=COLORS[structure], ls=STYLES[structure], lw=1.5, zorder=4)
        ax.axhline(0, color="k", lw=0.8, zorder=5)
        ax.set_xlabel("刺激開始からの時間（s）")
    axes[0, 0].set_ylabel("V の変化（%ΔF/F0）")
    axes[1, 0].set_ylabel("残差（平均予測 − 観測平均）")
    fig.suptitle(f"10$^{{-7}}$（段階 C、{series}、n = {n}）：段階 A の候補を train 4 濃度で解き直した予測と残差", fontsize=14, y=0.995)
    legend(fig, STRUCTURES)
    caption(fig, mathtext(CAPTION + note) + "下段の残差は 5 seed 平均の予測と観測平均の差で、seed ごとの NRMSE の平均（上段の NRMSE）を分解したものではない。", 160)
    fig.tight_layout(rect=(0, 0.08, 1, 0.86))
    out = save(fig, folder, f"figC_grid_{series}{suffix}")[0]
    plt.close(fig)
    return out


def figure_overlay(folder, pz, obs, n0_ref, wave_lim, suffix, note) -> str:
    """1 行 × 2 範囲。5 構造の 5 seed 平均と対照を重ねる。"""
    plt = _pyplot()
    mean, sd, n = obs
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
    for ax, series in zip(axes, SERIES):
        observed_layer(ax, mean, sd, pz["refs"], wave_lim)
        for structure in STRUCTURES:
            i = pz["names"].index(f"{series} {structure}")
            ax.plot(TIME, pz["pred"][i, 0].mean(0), color=COLORS[structure], ls=STYLES[structure], lw=1.8, zorder=4)
        ax.plot(TIME, mean, color="k", lw=1.4, zorder=6)
        ax.set_title(f"{series}（NRMSE：train4 平均 {n0_ref['train4_mean']:.3f}、隣接平均 {n0_ref['adjacent_mean']:.3f}）",
                     fontsize=10)
        ax.set_xlabel("刺激開始からの時間（s）")
    axes[0].set_ylabel("V の変化（%ΔF/F0）")
    fig.suptitle(f"10$^{{-7}}$（段階 C、n = {n}）：5 構造の予測（5 seed 平均）と対照", fontsize=14, y=0.995)
    legend(fig, STRUCTURES, seeds_on=False)
    caption(fig, mathtext(CAPTION.replace("、色付きの帯は 5 seed 平均の予測 ± 行列 seed 間の SD（ddof = 1）で、行列 seed による予測の違い", "。この図では行列 seed の帯は描いていない") + note), 120)
    fig.tight_layout(rect=(0, 0.1, 1, 0.8))
    out = save(fig, folder, f"figC_overlay{suffix}")[0]
    plt.close(fig)
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    plan = json.load(open(os.path.join(FINAL, "config.json")))
    a_floor = float(plan["a_floor"])
    if a_floor != 0.1025553013399771:
        raise ValueError(f"a_floor が凍結値と違う: {a_floor}")
    pz = load_predictions()
    cands = pd.read_csv(os.path.join(FINAL, "candidates.csv"), float_precision="round_trip")
    pz["beta"] = [float(cands[(cands.series == n.split(" ")[0]) & (cands.structure == n.split(" ")[1])].beta.iloc[0]) for n in pz["names"]]
    test = fe.load_test()
    corrected = vm.baseline_correct(test)
    mean, sd = corrected.mean(0), corrected.std(0, ddof=1)
    target, d = fe.test_target(test, a_floor)
    if not np.allclose(mean, target, rtol=0, atol=1e-12):
        raise ValueError("記録ごとの基準補正の平均と、平均の基準補正が一致しない")
    checks = check_scores(pz, target, d)
    model = checks[(checks.kind == "model") & (checks.arm == "main")]
    n0_model = model.groupby(["series", "structure"]).n0_recomputed.mean().to_dict()
    n0_ref = checks[checks.kind == "reference"].set_index("structure").n0_recomputed.to_dict()
    resid = np.concatenate([pz["pred"][i, 0].mean(0) - mean for i in range(10)])
    own_wave = ylim_c(pz, mean, sd)
    own_resid = (-1.05 * np.abs(resid).max(), 1.05 * np.abs(resid).max())
    a_lim = pd.read_csv(STAGE_A_SHARED)
    a_wave = (min(a_lim.wave_low.min(), own_wave[0]), max(a_lim.wave_high.max(), own_wave[1]))
    a_resid_m = max(a_lim.resid_high.max(), own_resid[1])
    with run_folder("v_stage_c_waveforms", "段階 C（10⁻⁷）の予測波形の図（保存済みの予測の可視化。予測・選択・調整なし）") as folder:
        checks.to_csv(os.path.join(folder, "reproduction.csv"), index=False)
        summary = dict(n_model_rows=int((checks.kind == "model").sum()), n_reference_rows=int((checks.kind == "reference").sum()),
                       n_mismatch=int((~checks.ok).sum()), max_abs_diff=float(checks.abs_diff.max()), max_rel_diff=float(checks.rel_diff.max()),
                       rtol=RTOL, predictions_sha256=pz["sha256"], d_minus7=d, a_floor=a_floor, n_records=len(test), seeds=pz["seeds"],
                       axis_own=list(own_wave), axis_stage_a_shared=list(a_wave),
                       command=" ".join(shlex.quote(a) for a in [sys.executable] + sys.argv))
        json.dump(summary, open(os.path.join(folder, "reproduction_summary.json"), "w"), indent=1, ensure_ascii=False)
        pd.DataFrame(dict(frame=np.arange(600), time_s=TIME, mean=mean, sd_ddof1=sd, n_records=len(test))).to_csv(os.path.join(folder, "observed_minus7.csv"), index=False)
        rows = []
        for i, name in enumerate(pz["names"]):
            series, structure = name.split(" ")
            for a, arm in enumerate(["main", "sensitivity"]):
                for s, seed in enumerate(pz["seeds"]):
                    rows.append(pd.DataFrame(dict(series=series, structure=structure, arm=arm, seed=seed, frame=np.arange(600), time_s=TIME,
                                                  prediction=pz["pred"][i, a, s])))
        for name, ref in pz["refs"].items():
            rows.append(pd.DataFrame(dict(series="", structure=name, arm="reference", seed=-1, frame=np.arange(600), time_s=TIME, prediction=ref)))
        pd.concat(rows).to_csv(os.path.join(folder, "predictions_minus7.csv"), index=False)
        arm_diff = (pz["pred"][:, 1].mean(1) - pz["pred"][:, 0].mean(1))
        pd.DataFrame([dict(series=n.split(" ")[0], structure=n.split(" ")[1], max_abs_mean_prediction_diff=float(np.abs(arm_diff[i]).max()))
                      for i, n in enumerate(pz["names"])]).to_csv(os.path.join(folder, "arm_difference.csv"), index=False)
        figs = []
        versions = [("", own_wave, own_resid, "縦軸は 10⁻⁷ の中で共通（全構造・両範囲）。"),
                    ("_stage_a_axis", a_wave, (-a_resid_m, a_resid_m), "縦軸は段階 A の図の全濃度で共通の範囲と同じ（並べて比べるための版）。")]
        for suffix, wl, rl, note in versions:
            for series in SERIES:
                figs.append(figure_grid(folder, series, pz, (mean, sd, len(test)), n0_model, n0_ref, wl, rl, suffix, note))
            figs.append(figure_overlay(folder, pz, (mean, sd, len(test)), n0_ref, wl, suffix, note))
        items = "\n".join(f'<h2>{os.path.basename(p)}</h2><p><a href="{os.path.basename(p).replace(".png", ".pdf")}">PDF</a></p>'
                          f'<img src="{os.path.basename(p)}" style="max-width:100%">' for p in figs)
        open(os.path.join(folder, "index.html"), "w").write("<!doctype html><html lang='ja'><head><meta charset='utf-8'><title>段階 C の予測波形</title>"
                                                             f"</head><body><h1>段階 C（10⁻⁷）の予測波形</h1><p>{CAPTION}</p>{items}</body></html>")
        print(folder)
        print(json.dumps({k: v for k, v in summary.items() if k not in ("seeds",)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
