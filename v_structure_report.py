"""V の構造比較のレポート：代表候補 10 件の再現波形・選択済みのパラメータ・3 段階の濃度別 N0 を、既存の結果から 1 つにまとめる。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_structure_report.py

- 代表候補：探索 155550_v_search の記録から選び直し、representatives.csv と照合（v_final_eval.representative_candidates）。選び直し・探索はしない
- LOCO の波形（10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵）：h*・β* を固定し、選択用の行列 seed（plan.json の 10 個）で作り直す。
  照合：作り直した予測の N0 の平均（J_N）と濃度別 N0 が、探索の記録（候補の j）と rescore.csv の n0_select と相対差 1e-12 以内でなければ止める
- 10⁻⁷ の波形：020144_v_final_eval の predictions.npz（主条件 β*、最終評価用 seed 5 個）。sha256 を config.json の記録と照合する。
  観測の 10⁻⁷ は図に重ねるためだけに読む（既に評価済み。設定は何も変えない）
- 保存：waveforms.npz、report_data.json（HTML 用）、parameters.csv、n0_by_stage.csv、reproduction.csv、図 3 枚、REPORT.md
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import v_final_eval as fe
import v_metrics as vm
import v_search as vs
from awa_vca import train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import STRUCTURES, params_to_unit, readout_states, search_space
from awa_vca.output import run_folder

SEARCH = "results/2026-11-12/155550_v_search"
RESCORE = "results/2026-11-13/000239_v_search_rescore"
FINAL = "results/2026-11-13/020144_v_final_eval"
CONCENTRATIONS = [-9.0, -8.0, -7.0, -6.0, -5.0]
RTOL = 1e-12
EDGE = 0.05                      # 探索範囲の端から、対数の単位区間で 5% 以内を「境界に近い」とする（記述だけ）
COLORS = {"S128": "#7f7f7f", "S256": "#d62728", "T128-tied": "#8c564b", "T128": "#1f77b4", "T128-both": "#2ca02c"}


# ---------------------------------------------------------------- LOCO の予測
def loco_predictions(candidate: dict, voltage: np.ndarray, log10_c: np.ndarray, seeds: list) -> np.ndarray:
    """外した濃度の予測 (seeds, 4, 600)。4 は TRAIN_C の昇順。残り 3 濃度の基準補正した記録で読み出しを解く（β* 固定）。"""
    kind, n_nodes = STRUCTURES[candidate["structure"]]
    corrected = vm.baseline_correct(voltage)
    out = np.empty((len(seeds), len(fe.TRAIN_C), 600))
    for s, seed in enumerate(seeds):
        states = readout_states(kind, n_nodes, candidate["params"], seed, fe.TRAIN_C)
        for f, held in enumerate(fe.TRAIN_C):
            rest = [c for c in fe.TRAIN_C if c != held]
            z, y = train.design_matrix(states, corrected, log10_c, rest)
            w = train.ridge_svd(z, y, [candidate["beta"]])[0]
            out[s, f] = states[held] @ w
    return out


def loco_n0(predictions: np.ndarray, targets: dict) -> np.ndarray:
    """N0 (seeds, 4) = RMS_W(ŷ − y′_c) ÷ d_c。"""
    out = np.empty(predictions.shape[:2])
    for f, c in enumerate(fe.TRAIN_C):
        y, d = targets[c]
        for s in range(predictions.shape[0]):
            out[s, f] = np.sqrt(vm.squared_error(predictions[s, f], y, 0.0)) / d
    return out


def check_loco(candidate: dict, n0: np.ndarray, rescore: pd.DataFrame) -> dict:
    """J_N と濃度別 N0（seed 平均）を、探索の記録・rescore.csv の n0_select と照合する。"""
    row = rescore[(rescore.series == candidate["series"]) & (rescore.structure == candidate["structure"]) & rescore.representative]
    if len(row) != 1:
        raise ValueError(f"rescore.csv に代表候補が 1 行でない: {candidate['series']} {candidate['structure']}")
    row = row.iloc[0]
    if (int(row.rep), row.method, int(row.trial)) != (candidate["rep"], candidate["method"], candidate["trial"]):
        raise ValueError(f"rescore.csv の代表候補が探索の代表候補と違う: {candidate['series']} {candidate['structure']}")
    pairs = [("j", float(n0.mean()), candidate["j"])]
    pairs += [(f"n0_c{int(c)}", float(n0[:, f].mean()), float(row[f"n0_select_c{int(c)}"])) for f, c in enumerate(fe.TRAIN_C)]
    out = dict(series=candidate["series"], structure=candidate["structure"])
    for name, recomputed, recorded in pairs:
        rel = abs(recomputed - recorded) / recorded
        if not rel <= RTOL:
            raise ValueError(f"LOCO の予測が記録の得点を再現しない（{name}、相対差 {rel}）: {candidate['series']} {candidate['structure']}")
        out[f"{name}_rel_diff"] = rel
    return out


# ---------------------------------------------------------------- 10⁻⁷ の予測（保存済み）
def final_predictions(candidates: list) -> tuple:
    """predictions.npz の主条件 (10, 5, 600) と最終評価用 seed。sha256 と候補の並びを照合する。"""
    path = os.path.join(FINAL, "predictions.npz")
    recorded = json.load(open(os.path.join(FINAL, "config.json")))["predictions_sha256"]
    if file_sha256(path) != recorded:
        raise ValueError(f"{path} の sha256 が config.json の記録と違う")
    z = np.load(path)
    names = [f"{c['series']} {c['structure']}" for c in candidates]
    if list(z["candidates"]) != names or list(z["arms"]) != list(fe.ARMS):
        raise ValueError(f"predictions.npz の候補・条件の並びが違う: {list(z['candidates'])} {list(z['arms'])}")
    return z["predictions"][:, 0], [int(s) for s in z["seeds"]]


# ---------------------------------------------------------------- 表
def parameter_table(candidates: list) -> pd.DataFrame:
    """選択済みの h*・β* と、探索範囲の中の位置 z（対数で 0〜1）。"""
    rows = []
    for c in candidates:
        kind, n_nodes = STRUCTURES[c["structure"]]
        space = search_space(kind, c["series"])
        z = params_to_unit(c["params"], space)
        for (name, (lo, hi)), position in zip(space.items(), z):
            rows.append(dict(series=c["series"], structure=c["structure"], parameter=name, value=c["params"][name], low=lo, high=hi,
                             z=float(position), near_edge=bool(position < EDGE or position > 1 - EDGE)))
        rows.append(dict(series=c["series"], structure=c["structure"], parameter="beta", value=c["beta"], low=np.nan, high=np.nan,
                         z=np.nan, near_edge=False))
    return pd.DataFrame(rows)


def n0_by_stage(candidates: list, loco: dict, rescore: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    """候補 × 段階の濃度別 N0。select は作り直した値（記録と照合済み）、rescore は rescore.csv、minus7 は scores.csv（主条件）。"""
    rows = []
    for c in candidates:
        key = (c["series"], c["structure"])
        r = rescore[(rescore.series == key[0]) & (rescore.structure == key[1]) & rescore.representative].iloc[0]
        f = final[(final.series == key[0]) & (final.structure == key[1]) & (final.arm == "main")].iloc[0]
        n0 = loco[key]["n0"].mean(axis=0)
        rows.append(dict(series=key[0], structure=key[1], stage="select", j=float(n0.mean()),
                         **{f"n0_c{int(cc)}": float(n0[k]) for k, cc in enumerate(fe.TRAIN_C)}, n0_c_7=np.nan))
        rows.append(dict(series=key[0], structure=key[1], stage="rescore", j=float(r.j_rescore),
                         **{f"n0_c{int(cc)}": float(r[f"n0_rescore_c{int(cc)}"]) for cc in fe.TRAIN_C}, n0_c_7=np.nan))
        rows.append(dict(series=key[0], structure=key[1], stage="minus7", j=np.nan, **{f"n0_c{int(cc)}": np.nan for cc in fe.TRAIN_C},
                         n0_c_7=float(f.j)))
    return pd.DataFrame(rows)


def observed_summary(voltage: np.ndarray, log10_c: np.ndarray, test_voltage: np.ndarray) -> dict:
    """濃度ごとの基準補正した観測の {c: (mean (600,), sd (600,), n)}。"""
    out = {}
    for c in CONCENTRATIONS:
        v = vm.baseline_correct(test_voltage if c == fe.TEST_C else voltage[log10_c == c])
        out[c] = (v.mean(0), v.std(0, ddof=1), len(v))
    return out


# ---------------------------------------------------------------- 図
def waveform_grid(path: str, candidates: list, loco: dict, minus7: np.ndarray, observed: dict) -> None:
    """2 行（範囲）× 5 列（濃度）。観測の平均 ± SD と、5 構造の予測の seed 平均。"""
    t = np.arange(600) / vm.FS
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
    for r, series in enumerate(fe.SERIES_ORDER):
        for k, c in enumerate(CONCENTRATIONS):
            ax = axes[r, k]
            mean, sd, n = observed[c]
            ax.fill_between(t, mean - sd, mean + sd, color="0.85", lw=0)
            ax.plot(t, mean, color="k", lw=1.6, label=f"observed (n={n})")
            for i, cand in enumerate(candidates):
                if cand["series"] != series:
                    continue
                pred = minus7[i].mean(0) if c == fe.TEST_C else loco[(series, cand["structure"])]["pred"][:, fe.TRAIN_C.index(c)].mean(0)
                ax.plot(t, pred, color=COLORS[cand["structure"]], lw=1.1, label=cand["structure"])
            ax.axvspan(10, 20, color="0.95", zorder=0)
            ax.axhline(0, color="0.6", lw=0.5)
            label = "10$^{%d}$ (held-out LOCO)" % int(c) if c != fe.TEST_C else "10$^{-7}$ (known data, train4 refit)"
            ax.set_title(f"{series}  {label}", fontsize=9)
        axes[r, 0].set_ylabel("V change (baseline-corrected)")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def seed_spread(path: str, candidates: list, loco: dict, minus7: np.ndarray, observed: dict) -> None:
    """10 行（候補）× 5 列（濃度）。seed ごとの予測を細い線で描く。"""
    t = np.arange(600) / vm.FS
    fig, axes = plt.subplots(len(candidates), 5, figsize=(20, 2.0 * len(candidates)), sharex=True, sharey="col")
    for i, cand in enumerate(candidates):
        for k, c in enumerate(CONCENTRATIONS):
            ax = axes[i, k]
            preds = minus7[i] if c == fe.TEST_C else loco[(cand["series"], cand["structure"])]["pred"][:, fe.TRAIN_C.index(c)]
            ax.plot(t, observed[c][0], color="k", lw=1.2)
            ax.plot(t, preds.T, color=COLORS[cand["structure"]], lw=0.5, alpha=0.6)
            ax.axvspan(10, 20, color="0.95", zorder=0)
            if i == 0:
                ax.set_title("10$^{%d}$" % int(c), fontsize=9)
        axes[i, 0].set_ylabel(f"{cand['series']}\n{cand['structure']}", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def parameter_figure(path: str, params: pd.DataFrame) -> None:
    """探索範囲の中の位置 z（対数で 0〜1）。範囲ごとに 1 パネル。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    names = ["alpha", "alpha_s", "alpha_v", "input_scale", "inter_scale"]
    for ax, series in zip(axes, fe.SERIES_ORDER):
        sub = params[(params.series == series) & (params.parameter != "beta")]
        for k, structure in enumerate(fe.STRUCTURE_ORDER):
            s = sub[sub.structure == structure]
            ax.scatter(s.z, [names.index(p) + (k - 2) * 0.12 for p in s.parameter], color=COLORS[structure], label=structure, s=30)
        ax.axvspan(0, EDGE, color="0.9")
        ax.axvspan(1 - EDGE, 1, color="0.9")
        ax.set_xlim(0, 1)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("position in search range (log scale, 0 = low, 1 = high)")
        ax.set_title(series)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- HTML 用のデータ・報告
def report_data(candidates: list, loco: dict, minus7: np.ndarray, observed: dict, params: pd.DataFrame, stages: pd.DataFrame,
                selection_seeds: list, final_seeds: list) -> dict:
    """seed 平均・seed ごとの予測と観測の平均・SD（小数 4 桁）。"""
    def r(a):
        return np.round(np.asarray(a, dtype=float), 4).tolist()
    models = []
    for i, c in enumerate(candidates):
        key = (c["series"], c["structure"])
        per_c = {}
        for cc in CONCENTRATIONS:
            preds = minus7[i] if cc == fe.TEST_C else loco[key]["pred"][:, fe.TRAIN_C.index(cc)]
            per_c[str(int(cc))] = dict(mean=r(preds.mean(0)), seeds=[r(p) for p in preds])
        models.append(dict(series=c["series"], structure=c["structure"], rep=c["rep"], method=c["method"], trial=c["trial"],
                           beta=c["beta"], params=c["params"], j_select=c["j"], predictions=per_c))
    return dict(time_s=r(np.arange(600) / vm.FS), concentrations=[int(c) for c in CONCENTRATIONS],
                observed={str(int(c)): dict(mean=r(m), sd=r(s), n=n) for c, (m, s, n) in observed.items()},
                models=models, parameters=json.loads(params.to_json(orient="records")), n0_by_stage=json.loads(stages.to_json(orient="records")),
                selection_seeds=selection_seeds, final_seeds=final_seeds, stim_s=[10, 20])


def write_report(out: str, params: pd.DataFrame, stages: pd.DataFrame, reproduction: pd.DataFrame, selection_seeds: list, final_seeds: list) -> None:
    lines = ["# V の構造比較のレポート（再現波形・選択済みのパラメータ）", "",
             f"- 探索：{SEARCH}。再採点：{RESCORE}。10⁻⁷：{FINAL}（凍結 003609、manifest 6f7e7e6d…）。",
             f"- LOCO の波形：h*・β* を固定し、選択用の行列 seed {len(selection_seeds)} 個で作り直した。J_N・濃度別 N0 は記録と相対差 {RTOL} 以内で一致（reproduction.csv）。",
             f"- 10⁻⁷ の波形：保存済みの予測（主条件 β*、最終評価用 seed {len(final_seeds)} 個、train 4 濃度で再適合）。10⁻⁷ は既知データで、独立なテストではない。",
             "- 解釈と限界は docs/v_validation_conclusion.md（第 3 版）による。このレポートは新しい主張を足さない。",
             f"- near_edge：探索範囲の端から対数の単位区間で {EDGE} 以内（記述だけ）。", "",
             "## 選択済みのパラメータ", "", "```", params.to_string(index=False), "```", "",
             "## 段階別の N0", "", "```", stages.to_string(index=False), "```", "",
             "## 再現の照合", "", "```", reproduction.to_string(index=False), "```", "",
             "## 図", "", "- waveforms_by_concentration.png：範囲 × 濃度。観測の平均 ± SD と 5 構造の予測（seed 平均）",
             "- waveforms_seed_spread.png：候補 × 濃度。seed ごとの予測", "- parameter_positions.png：探索範囲の中の位置"]
    open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main() -> None:
    plan = vs.load_plan(SEARCH)
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(plan["a_floor"], voltage, log10_c)
    candidates = fe.representative_candidates(SEARCH)
    rescore = pd.read_csv(os.path.join(RESCORE, "rescore.csv"), float_precision="round_trip")
    final = pd.read_csv(os.path.join(FINAL, "scores.csv"), float_precision="round_trip")
    targets = vs.held_targets(voltage, log10_c, plan["a_floor"])
    seeds = list(plan["selection_seeds"])
    loco, checks = {}, []
    for c in candidates:
        pred = loco_predictions(c, voltage, log10_c, seeds)
        n0 = loco_n0(pred, targets)
        checks.append(check_loco(c, n0, rescore))
        loco[(c["series"], c["structure"])] = dict(pred=pred, n0=n0)
    minus7, final_seeds = final_predictions(candidates)
    test_voltage = fe.load_test()
    observed = observed_summary(voltage, log10_c, test_voltage)
    params = parameter_table(candidates)
    stages = n0_by_stage(candidates, loco, rescore, final)
    reproduction = pd.DataFrame(checks)
    with run_folder("v_structure_report", "V の構造比較のレポート（再現波形・選択済みのパラメータ。既存の結果から。選び直し・評価の変更なし）") as out:
        np.savez_compressed(os.path.join(out, "waveforms.npz"), loco=np.stack([loco[(c["series"], c["structure"])]["pred"] for c in candidates]),
                            minus7=minus7, selection_seeds=np.array(seeds), final_seeds=np.array(final_seeds),
                            candidates=np.array([f"{c['series']} {c['structure']}" for c in candidates]), train_c=np.array(fe.TRAIN_C))
        params.to_csv(os.path.join(out, "parameters.csv"), index=False)
        stages.to_csv(os.path.join(out, "n0_by_stage.csv"), index=False)
        reproduction.to_csv(os.path.join(out, "reproduction.csv"), index=False)
        json.dump(report_data(candidates, loco, minus7, observed, params, stages, seeds, final_seeds),
                  open(os.path.join(out, "report_data.json"), "w"), ensure_ascii=False)
        waveform_grid(os.path.join(out, "waveforms_by_concentration.png"), candidates, loco, minus7, observed)
        seed_spread(os.path.join(out, "waveforms_seed_spread.png"), candidates, loco, minus7, observed)
        parameter_figure(os.path.join(out, "parameter_positions.png"), params)
        write_report(out, params, stages, reproduction, seeds, final_seeds)
        print(out, float(reproduction.filter(like="rel_diff").to_numpy().max()))


if __name__ == "__main__":
    main()
