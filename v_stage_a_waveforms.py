"""段階 A（4 濃度 LOCO の探索）の代表候補の LOCO 予測波形の図（固定候補の再現・可視化。新しい探索・選択・調整はしない）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_stage_a_waveforms.py

入力：results/2026-11-12/155550_v_search（plan.json・representatives.csv・streams の記録）、train 48 記録（v_search.load_train、%ΔF/F0）。
- 保存済みの予測波形は探索に無い（記録は得点だけ）。そのため、代表候補の h・β*（記録の値）で、選択用の行列 seed 10 個の LOCO 予測を作り直す。
  作り方は v_structure_report.loco_predictions（状態 nested_selection.readout_states、学習 train.design_matrix・train.ridge_svd、
  外す濃度の残り 3 濃度の基準補正した記録で学習）。β は選び直さない。
- 照合：作り直した予測の seed ごと・濃度ごとの N0 を、探索の記録（nrmse_at_beta、(seed, 濃度)）と相対差 1e-12 以内で照合する
  （既存の再現の基準：v_final_eval・v_structure_report の RTOL）。最初に current の S128 だけを照合し、通ってから他の 9 件へ進む。
  1 件でも外れれば図を作らずに止まる。
- 観測：記録ごとに刺激前（フレーム 0〜199）の平均を引き、濃度ごとに平均と SD（ddof = 1、記録間）。
- 予測：seed ごとの予測を保存し、10 seed の算術平均を描く。残差 = seed 平均の予測 − 観測の平均。
- 平滑化・倍率合わせ・時間ずらし・正規化はしない。単位は %ΔF/F0（data.load_traces の to_percent）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import shlex
import textwrap
import sys

import numpy as np
import pandas as pd

import v_metrics as vm
import v_search as vs
from v_structure_report import loco_predictions
from awa_vca.data import file_sha256
from awa_vca.check_folder import run_folder
from awa_vca.plot import _pyplot

SEARCH = "results/2026-11-12/155550_v_search"
CONC = [-9.0, -8.0, -6.0, -5.0]           # 記録の配列と loco_predictions の濃度の順
SERIES = ["current", "wide"]
STRUCTURES = ["S128", "S256", "T128-tied", "T128", "T128-both"]
EXPECTED_SEEDS = [20261109, 20261110, 20261111, 20261112, 20261113, 20261119, 20261120, 20261121, 20261122, 20261123]
RTOL = 1e-12
COLORS = {"S128": "#7f7f7f", "S256": "#d62728", "T128-tied": "#8c564b", "T128": "#1f77b4", "T128-both": "#2ca02c"}
STYLES = {"S128": (0, (1, 1)), "S256": "solid", "T128-tied": "solid", "T128": "solid", "T128-both": "solid"}   # 基準の S128 だけ点線（利用者の指示、2026-11-17）
TIME = (np.arange(600) - 200) / vm.FS      # フレーム 200 を 0 s
LABEL = {-9.0: "10$^{-9}$", -8.0: "10$^{-8}$", -6.0: "10$^{-6}$", -5.0: "10$^{-5}$"}
CAPTION = ("段階 A で選択した候補の LOCO 予測を示す。各対象濃度の読み出しは、残る 3 濃度で学習した。ただし、候補のハイパーパラメータと β は 4 濃度 LOCO 得点で"
           "選択されているため、独立な性能評価ではない。灰色帯は記録間 SD、色付きの帯は 10 seed 平均の予測 ± 行列 seed 間の SD（ddof = 1）で、行列 seed による予測の違いを示す。"
           "時間はフレーム 200 を 0 s とし、名目の刺激区間は 0〜10 s（薄い背景）、評価窓は 0〜20 s（上部のバー）。刺激前は表示するが評価に含まれない。"
           "縦軸は濃度ごとに共通（全構造・current・wide で同じ）で、濃度の間では異なる。"
           "パネルの NRMSE は、評価窓 0〜20 s での予測の RMSE を観測の応答の RMS で割った値（分母の下限 0.103 %ΔF/F0）の 10 seed 平均で、"
           "探索で N0 と呼んでいた指標と同じもの。0 は完全一致、1 は誤差が応答と同じ大きさ。")
CAPTION_SHARED = CAPTION.replace("縦軸は濃度ごとに共通（全構造・current・wide で同じ）で、濃度の間では異なる。",
                                 "縦軸は全濃度・全構造・current・wide で共通（濃度の間の大きさの違いを見るための版）。")


def shared_limits(limits: dict) -> dict:
    """濃度ごとの上下限を、全濃度で共通の 1 つにまとめる（最小の下限と最大の上限）。"""
    lo = min(v[0] for v in limits.values())
    hi = max(v[1] for v in limits.values())
    return {c: (lo, hi) for c in limits}


# ---------------------------------------------------------------- 入力
def load_plan_checked() -> dict:
    plan = json.load(open(os.path.join(SEARCH, "plan.json")))
    if plan["selection_seeds"] != EXPECTED_SEEDS:
        raise ValueError(f"plan.json の選択用 seed が想定と違う: {plan['selection_seeds']}")
    return plan


def find_record(row: pd.Series) -> dict:
    """代表候補の記録（方法の stream、TPE の 128 点以下は Sobol の stream）。ちょうど 1 件で、J が一致しなければ止める。"""
    method = "sobol" if row.method == "sobol" or int(row.trial) <= 128 else "tpe"
    path = os.path.join(SEARCH, "streams", f"{row.series}_{row.structure}_rep{int(row.rep)}_{method}", "evaluations.jsonl")
    hits = [r for r in map(json.loads, open(path)) if r["trial"] == int(row.trial)]
    if len(hits) != 1 or hits[0]["j"] != row.j or hits[0]["structure"] != row.structure or hits[0]["series"] != row.series:
        raise ValueError(f"代表候補の記録が一意に見つからない、または J・構造・範囲が違う: {row.series} {row.structure}")
    return dict(series=row.series, structure=row.structure, rep=int(row.rep), method=row.method, trial=int(row.trial), j=float(row.j),
                params=hits[0]["params"], beta=float(hits[0]["beta"]), nrmse=np.array(hits[0]["nrmse_at_beta"]), d=np.array(hits[0]["d"]),
                stream=path)


def candidates() -> list:
    reps = pd.read_csv(os.path.join(SEARCH, "representatives.csv"), float_precision="round_trip")
    out = {(r.series, r.structure): find_record(r) for _, r in reps.iterrows()}
    if sorted(out) != sorted((s, t) for s in SERIES for t in STRUCTURES):
        raise ValueError(f"代表候補の組が想定と違う: {sorted(out)}")
    return [out[(s, t)] for s in SERIES for t in STRUCTURES]


def observed(voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """{c: (mean (600,), sd (600,), n)}。記録ごとに刺激前の平均を引いてから、平均と記録間 SD（ddof = 1）。"""
    out = {}
    for c in CONC:
        v = vm.baseline_correct(voltage[log10_c == c])
        out[c] = (v.mean(0), v.std(0, ddof=1), len(v))
    return out


# ---------------------------------------------------------------- 照合
def seed_n0(pred: np.ndarray, obs: dict, a_floor: float) -> np.ndarray:
    """(seeds, 4) の N0。目標は観測の平均（記録ごとの基準補正の平均 = 平均の基準補正）。"""
    out = np.empty(pred.shape[:2])
    for k, c in enumerate(CONC):
        y = obs[c][0]
        d = float(vm.denominator(y, a_floor))
        for s in range(pred.shape[0]):
            out[s, k] = np.sqrt(vm.squared_error(pred[s, k], y, 0.0)) / d
    return out


def reproduce(cand: dict, voltage: np.ndarray, log10_c: np.ndarray, seeds: list, obs: dict, a_floor: float) -> tuple:
    """予測 (seeds, 4, 600) と照合の行。外れれば止める。"""
    pred = loco_predictions(cand, voltage, log10_c, seeds)
    if pred.shape != (len(seeds), len(CONC), 600) or not np.isfinite(pred).all():
        raise ValueError(f"予測の形か有限性が想定と違う: {cand['series']} {cand['structure']} {pred.shape}")
    n0 = seed_n0(pred, obs, a_floor)
    if cand["nrmse"].shape != n0.shape:
        raise ValueError(f"記録の N0 の形が違う: {cand['nrmse'].shape}")
    d_rec = cand["d"]
    d_new = np.array([vm.denominator(obs[c][0], a_floor) for c in CONC])
    if not np.allclose(d_new, d_rec, rtol=RTOL, atol=0):
        raise ValueError(f"分母が記録と違う（濃度の並びの取り違えの疑い）: {d_new} {d_rec}")
    rel = np.abs(n0 - cand["nrmse"]) / cand["nrmse"]
    rows = [dict(series=cand["series"], structure=cand["structure"], concentration=c, seed=seed, n0_recomputed=n0[s, k],
                 n0_recorded=cand["nrmse"][s, k], abs_diff=abs(n0[s, k] - cand["nrmse"][s, k]), rel_diff=rel[s, k], ok=bool(rel[s, k] <= RTOL))
            for s, seed in enumerate(seeds) for k, c in enumerate(CONC)]
    if not (rel <= RTOL).all():
        raise ValueError(f"記録の N0 を再現しない: {cand['series']} {cand['structure']}、最大相対差 {rel.max()}")
    j_rel = abs(n0.mean() - cand["j"]) / cand["j"]
    if not j_rel <= RTOL:
        raise ValueError(f"J を再現しない: {cand['series']} {cand['structure']}、相対差 {j_rel}")
    return pred, n0, rows


# ---------------------------------------------------------------- 図
def ylims(preds: dict, obs: dict) -> dict:
    """濃度ごとの共通の縦軸（全構造・両範囲・全 seed・観測 ± SD・0 を含む）と、残差の共通の縦軸。少し余白を足す。"""
    wave, resid = {}, {}
    for k, c in enumerate(CONC):
        mean, sd, _ = obs[c]
        band = [(p[:, k].mean(0) - p[:, k].std(0, ddof=1), p[:, k].mean(0) + p[:, k].std(0, ddof=1)) for p in preds.values()]
        lo = min([0.0, (mean - sd).min()] + [p[:, k].min() for p in preds.values()] + [b[0].min() for b in band])
        hi = max([0.0, (mean + sd).max()] + [p[:, k].max() for p in preds.values()] + [b[1].max() for b in band])
        pad = 0.05 * (hi - lo)
        wave[c] = (lo - pad, hi + pad)
        r = np.concatenate([p[:, k].mean(0) - mean for p in preds.values()])
        m = 1.05 * np.abs(r).max()
        resid[c] = (-m, m)
    return wave, resid


def decorate(ax, ylim) -> None:
    ax.axvspan(0, 10, color="#fff2cc", zorder=0)
    ax.set_xlim(TIME[0], TIME[-1])
    ax.set_ylim(*ylim)
    top = ylim[1]
    ax.plot([0, 20], [top - 0.02 * (ylim[1] - ylim[0])] * 2, color="#9467bd", lw=3, solid_capstyle="butt", zorder=5)
    ax.axhline(0, color="0.75", lw=0.5, zorder=1)


def wave_panel(ax, c, obs, pred, structure, ylim, n0_model, n0_zero, seeds_on=True) -> None:
    mean, sd, _ = obs[c]
    decorate(ax, ylim)
    ax.fill_between(TIME, mean - sd, mean + sd, color="0.85", lw=0, zorder=2)
    ax.plot(TIME, np.zeros_like(TIME), color="0.4", ls="--", lw=1.0, zorder=3)
    if seeds_on:
        m, sdev = pred[:, CONC.index(c)].mean(0), pred[:, CONC.index(c)].std(0, ddof=1)
        ax.fill_between(TIME, m - sdev, m + sdev, color=COLORS[structure], alpha=0.3, lw=0, zorder=3)
    ax.plot(TIME, pred[:, CONC.index(c)].mean(0), color=COLORS[structure], ls=STYLES[structure], lw=2.0, zorder=4)
    ax.plot(TIME, mean, color="k", lw=1.3, zorder=6)
    ax.text(0.98, 0.04, f"NRMSE {n0_model:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, lw=0))


def common_legend(fig, structures, seeds_on=True) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="k", lw=1.3, label="観測の平均"), Patch(color="0.85", label="観測の平均 ± 記録間 SD"),
               Line2D([], [], color="0.4", ls="--", label="基線（0）")]
    handles += [Line2D([], [], color=COLORS[s], ls=STYLES[s], lw=2, label=f"{s}（10 seed 平均）") for s in structures]
    if seeds_on:
        handles.append(Patch(color="0.5", alpha=0.3, label="予測 ± 行列 seed 間の SD（構造の色）"))
    handles += [Patch(color="#fff2cc", label="名目の刺激区間 0〜10 s"), Line2D([], [], color="#9467bd", lw=3, label="評価窓 0〜20 s")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=min(len(handles), 5), fontsize=9, frameon=False)


def caption(fig, text: str, width: int) -> None:
    """図注を図の下端に、折り返して置く。"""
    fig.text(0.01, 0.005, textwrap.fill(text, width), ha="left", va="bottom", fontsize=8)


def save(fig, folder, name) -> list:
    paths = []
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        p = os.path.join(folder, f"{name}.{ext}")
        fig.savefig(p, **kw)
        paths.append(p)
    return paths


def figure1(folder, series, preds, n0s, obs, zero_n0, wave_lim, suffix, text) -> list:
    """行 = 外した濃度、列 = 構造。"""
    plt = _pyplot()
    fig, axes = plt.subplots(len(CONC), len(STRUCTURES), figsize=(19, 13), sharex=True)
    for k, c in enumerate(CONC):
        for r, s in enumerate(STRUCTURES):
            wave_panel(axes[k, r], c, obs, preds[(series, s)], s, wave_lim[c], n0s[(series, s)][:, k].mean(), zero_n0[c])
            if k == 0:
                axes[k, r].set_title(s, fontsize=12)
        axes[k, 0].set_ylabel(f"外した濃度 {LABEL[c]}（n = {obs[c][2]}）\nV の変化（%ΔF/F0）", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("刺激開始からの時間（s）")
    fig.suptitle(f"図 1（{series}）：構造別・濃度別の LOCO 予測と観測（列：構造、行：外した濃度）", fontsize=14, y=0.995)
    common_legend(fig, STRUCTURES)
    caption(fig, text, 150)
    fig.tight_layout(rect=(0, 0.05, 1, 0.925))
    out = save(fig, folder, f"fig1_waveforms_{series}" + suffix)
    plt.close(fig)
    return out


def figure2(folder, series, preds, obs, zero_n0, wave_lim, suffix, text) -> list:
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for k, c in enumerate(CONC):
        ax = axes.flat[k]
        mean, sd, n = obs[c]
        decorate(ax, wave_lim[c])
        ax.fill_between(TIME, mean - sd, mean + sd, color="0.85", lw=0, zorder=2)
        ax.plot(TIME, np.zeros_like(TIME), color="0.4", ls="--", lw=1.0, zorder=3)
        for s in STRUCTURES:
            ax.plot(TIME, preds[(series, s)][:, k].mean(0), color=COLORS[s], ls=STYLES[s], lw=1.8, zorder=4)
        ax.plot(TIME, mean, color="k", lw=1.4, zorder=6)
        ax.set_title(f"外した濃度 {LABEL[c]}（n = {n}）", fontsize=11)
        ax.set_ylabel("V の変化（%ΔF/F0）")
    for ax in axes[-1]:
        ax.set_xlabel("刺激開始からの時間（s）")
    fig.suptitle(f"図 2（{series}）：濃度別の構造間比較（10 seed 平均の予測）", fontsize=14, y=0.995)
    common_legend(fig, STRUCTURES, seeds_on=False)
    caption(fig, text.replace("、色付きの帯は 10 seed 平均の予測 ± 行列 seed 間の SD（ddof = 1）で、行列 seed による予測の違いを示す", "。この図では行列 seed の帯は描いていない"), 105)
    fig.tight_layout(rect=(0, 0.075, 1, 0.88))
    out = save(fig, folder, f"fig2_concentrations_{series}" + suffix)
    plt.close(fig)
    return out


def figure3(folder, series, structure, pred, n0, obs, zero_n0, wave_lim, resid_lim, suffix, text) -> list:
    plt = _pyplot()
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    for k, c in enumerate(CONC):
        wave_panel(axes[0, k], c, obs, pred, structure, wave_lim[c], n0[:, k].mean(), zero_n0[c])
        axes[0, k].set_title(f"外した濃度 {LABEL[c]}（n = {obs[c][2]}）", fontsize=11)
        ax = axes[1, k]
        decorate(ax, resid_lim[c])
        ax.plot(TIME, pred[:, k].mean(0) - obs[c][0], color=COLORS[structure], ls=STYLES[structure], lw=1.5, zorder=4)
        ax.axhline(0, color="k", lw=0.8, zorder=5)
        ax.set_xlabel("刺激開始からの時間（s）")
    axes[0, 0].set_ylabel("V の変化（%ΔF/F0）")
    axes[1, 0].set_ylabel("残差（平均予測 − 観測平均）")
    fig.suptitle(f"図 3（{series}・{structure}）：LOCO 予測と残差", fontsize=14, y=0.995)
    common_legend(fig, [structure])
    caption(fig, text + "下段の残差は 10 seed 平均の予測と観測平均の差で、seed ごとの NRMSE の平均（上段の NRMSE）を分解したものではない。", 130)
    fig.tight_layout(rect=(0, 0.09, 1, 0.88))
    out = save(fig, folder, f"fig3_{series}_{structure}" + suffix)
    plt.close(fig)
    return out


def html_index(folder, figures) -> None:
    items = "\n".join(f'<h2>{os.path.basename(p)}</h2>\n<p><a href="{os.path.basename(p).replace(".png", ".pdf")}">PDF</a></p>\n'
                      f'<img src="{os.path.basename(p)}" style="max-width:100%">' for p in figures)
    open(os.path.join(folder, "index.html"), "w").write(
        "<!doctype html><html lang='ja'><head><meta charset='utf-8'><title>段階 A の LOCO 予測波形</title></head><body>"
        f"<h1>段階 A の LOCO 予測波形</h1><p>{CAPTION}</p>{items}</body></html>")


# ---------------------------------------------------------------- main
def main() -> None:
    plan = load_plan_checked()
    a_floor = float(plan["a_floor"])
    seeds = plan["selection_seeds"]
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(a_floor, voltage, log10_c)
    obs = observed(voltage, log10_c)
    zero_n0 = {c: float(np.sqrt(vm.squared_error(np.zeros(600), obs[c][0], 0.0)) / vm.denominator(obs[c][0], a_floor)) for c in CONC}
    cands = candidates()
    order = sorted(range(len(cands)), key=lambda i: (cands[i]["series"], cands[i]["structure"]) != ("current", "S128"))  # current の S128 を最初に
    preds, n0s, check_rows = {}, {}, []
    for i in order:
        cand = cands[i]
        pred, n0, rows = reproduce(cand, voltage, log10_c, seeds, obs, a_floor)
        preds[(cand["series"], cand["structure"])], n0s[(cand["series"], cand["structure"])] = pred, n0
        check_rows += rows
        print(f"照合 OK：{cand['series']} {cand['structure']}（最大相対差 {max(r['rel_diff'] for r in rows):.2e}）", flush=True)
    wave_lim, resid_lim = ylims(preds, obs)
    with run_folder("v_stage_a_waveforms", "段階 A の代表候補の LOCO 予測波形の図（固定候補の再現・可視化。探索・選択・調整なし）") as folder:
        checks = pd.DataFrame(check_rows)
        checks.to_csv(os.path.join(folder, "reproduction.csv"), index=False)
        summary = dict(n_compared=len(checks), n_mismatch=int((~checks.ok).sum()), max_abs_diff=float(checks.abs_diff.max()),
                       max_rel_diff=float(checks.rel_diff.max()), rtol=RTOL, tolerance_basis="v_final_eval・v_structure_report の再現の基準（相対 1e-12）",
                       first_checked="current S128", n_candidates=len(cands), seeds=seeds, a_floor=a_floor, frames=600,
                       command=" ".join(shlex.quote(a) for a in [sys.executable] + sys.argv))
        json.dump(summary, open(os.path.join(folder, "reproduction_summary.json"), "w"), indent=1, ensure_ascii=False)
        pd.DataFrame([dict(series=c["series"], structure=c["structure"], rep=c["rep"], method=c["method"], trial=c["trial"], j=c["j"], beta=c["beta"],
                           params=json.dumps(c["params"]), seeds=" ".join(map(str, seeds)), record_file=c["stream"],
                           representatives_sha256=file_sha256(os.path.join(SEARCH, "representatives.csv"))) for c in cands]
                     ).to_csv(os.path.join(folder, "candidates_ledger.csv"), index=False)
        pd.DataFrame([dict(concentration=c, frame=f, time_s=TIME[f], mean=obs[c][0][f], sd_ddof1=obs[c][1][f], n_records=obs[c][2])
                      for c in CONC for f in range(600)]).to_csv(os.path.join(folder, "observed.csv"), index=False)
        rows = []
        for (series, structure), pred in preds.items():
            for k, c in enumerate(CONC):
                for s, seed in enumerate(seeds):
                    rows.append(pd.DataFrame(dict(series=series, structure=structure, concentration=c, seed=seed, frame=np.arange(600),
                                                  time_s=TIME, prediction=pred[s, k])))
        pd.concat(rows).to_csv(os.path.join(folder, "predictions.csv"), index=False)
        pd.DataFrame([dict(concentration=c, wave_low=wave_lim[c][0], wave_high=wave_lim[c][1], resid_low=resid_lim[c][0], resid_high=resid_lim[c][1])
                      for c in CONC]).to_csv(os.path.join(folder, "axis_limits.csv"), index=False)
        figs = []
        versions = [("", wave_lim, resid_lim, CAPTION), ("_shared_y", shared_limits(wave_lim), shared_limits(resid_lim), CAPTION_SHARED)]
        for suffix, wl, rl, text in versions:
            for series in SERIES:
                figs.append(figure1(folder, series, preds, n0s, obs, zero_n0, wl, suffix, text)[0])
            for series in SERIES:
                figs.append(figure2(folder, series, preds, obs, zero_n0, wl, suffix, text)[0])
            for series in SERIES:
                for structure in STRUCTURES:
                    figs.append(figure3(folder, series, structure, preds[(series, structure)], n0s[(series, structure)], obs, zero_n0, wl, rl,
                                        suffix, text)[0])
        html_index(folder, figs)
        print(folder)
        print(json.dumps({k: v for k, v in summary.items() if k != "seeds"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
