"""山の時刻をそろえた目標での、段階 A の代表候補の読み出しの解き直し（計画：docs/v_aligned_target_plan.md 第 2 版）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_aligned_target.py

train 4 濃度・48 記録の V（基準補正、平滑化なし）。h は段階 A の代表候補 10 件に固定、行列 seed は選択用 10 個。
条件：R600（段階 A の再現）、R_end、A_end、R_end_fixbeta、A_end_fixbeta、入れ替え 1,000 回。
そろえ方：各記録の V の山（フレーム 200〜279 の最大）を、その濃度の中央値（切り捨て）へ平行移動する。
窓と学習の行は 200〜T_end（全記録の値がそろう範囲の終わりの、4 濃度での最小）。E = (E_stim + E_post) / 2、d = max(RMS_W(y′), a_floor)。
配列：記録 (records, 600)、記録の和 {c: (P, 600)}（P は目標の本数）、予測 (β, フレーム, P)。単位は %ΔF/F0。
"""
import json
import os

import numpy as np
import pandas as pd

import v_metrics as vm
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca import train
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import STRUCTURES, readout_states
from awa_vca.plot import _pyplot

CONC = [-9.0, -8.0, -6.0, -5.0]
PEAK = slice(200, 280)            # 山の窓：10〜14 s
STIM_END = 400
N_PERMUTATIONS = 1000
PERMUTATION_SEED = 5              # SeedSequence(20261117) の child 5
PEAK_HALF = 20                    # 山の周りの RMSE：目標の山 ± 1 s
JUDGED = -6.0
PERCENTILE = 95
MIN_CANDIDATES = 8
RTOL = 1e-10


# ---------------------------------------------------------------- 前処理
def peak_frames(records: np.ndarray) -> np.ndarray:
    return PEAK.start + np.argmax(records[:, PEAK], axis=1)


def median_shifts(records: np.ndarray) -> np.ndarray:
    """各記録の山を、濃度の中央値（切り捨て）へそろえる移動量 [フレーム] (records,)。"""
    top = peak_frames(records)
    return int(np.floor(np.median(top))) - top


def shifted(records: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """記録 (n, 600) を shift フレームずつ平行移動する。はみ出た所は NaN（埋めない）。"""
    out = np.full(records.shape, np.nan)
    for i, s in enumerate(shift):
        if s >= 0:
            out[i, s:] = records[i, :600 - s]
        else:
            out[i, :600 + s] = records[i, -s:]
    return out


def valid_range(records: np.ndarray) -> tuple:
    """全記録の値がそろうフレームの最初と最後。"""
    ok = np.flatnonzero(np.isfinite(records).all(axis=0))
    if len(ok) == 0 or not np.all(np.diff(ok) == 1):
        raise ValueError("全記録がそろうフレームが連続していない")
    return int(ok[0]), int(ok[-1])


def permutations(counts: dict) -> dict:
    """濃度ごとの並べ替え {c: (P, n_c)}。4 濃度に同時に当てる。"""
    rng = np.random.default_rng(np.random.SeedSequence(20261117).spawn(PERMUTATION_SEED + 1)[PERMUTATION_SEED])
    return {c: np.stack([rng.permutation(counts[c]) for _ in range(N_PERMUTATIONS)]) for c in CONC}


# ---------------------------------------------------------------- 学習と採点
def fold_predictions(states: dict, sums: dict, counts: dict, rows: slice, held: float, betas: list) -> np.ndarray:
    """held を外した読み出しの予測 (B, 600, P)。sums[c] は記録の和 (P, 600)。学習は rows の行だけ（design_matrix と同じ √n の重み）。"""
    rest = [c for c in CONC if c != held]
    z = np.vstack([np.sqrt(counts[c]) * states[c][rows] for c in rest])
    y = np.vstack([(sums[c][:, rows] / np.sqrt(counts[c])).T for c in rest])
    if not np.isfinite(y).all():
        raise ValueError("学習の目標に有限でない値がある（行の範囲が有効範囲を超えている）")
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    uy = u.T @ y
    projected = states[held] @ vt.T
    return np.stack([projected @ ((s / (s ** 2 + beta))[:, None] * uy) for beta in betas])


def fold_scores(pred: np.ndarray, target: np.ndarray, window_end: int, a_floor: float) -> dict:
    """pred (B, 600, P)、target (P, 600)。E = (E_stim + E_post) / 2。返り値の各値は (B, P)、d は (P,)。"""
    diff2 = (pred - target.T[None]) ** 2
    e_stim = diff2[:, 200:STIM_END].mean(axis=1)
    e_post = diff2[:, STIM_END:window_end + 1].mean(axis=1)
    e = (e_stim + e_post) / 2
    d = np.maximum(np.sqrt(np.mean(target[:, 200:window_end + 1] ** 2, axis=1)), a_floor)
    return dict(nrmse=np.sqrt(e) / d[None], e=e, e_stim=e_stim, e_post=e_post, d=d)


def choose_beta(nrmse: np.ndarray) -> np.ndarray:
    """nrmse (S, F, B, P) → β の番号 (P,)。J_N = S × F の平均の最小、同値は大きい β。"""
    j = nrmse.mean(axis=(0, 1))
    if not np.isfinite(j).all():
        raise ValueError("J_N に有限でない値がある")
    return np.array([int(np.flatnonzero(j[:, p] == j[:, p].min()).max()) for p in range(j.shape[1])])


def run_candidate(cand: dict, seeds: list, sums: dict, counts: dict, rows: slice, window_end: int, a_floor: float,
                  betas: list, keep_waves: bool) -> dict:
    """1 候補・目標 P 本。返り値：nrmse 等 (S, F, B, P)、山の高さ (S, F, B, P)、keep_waves なら予測 (S, F, B, 600, P)。"""
    kind, n_nodes = STRUCTURES[cand["structure"]]
    targets = {c: sums[c] / counts[c] for c in CONC}
    out = {k: [] for k in ("nrmse", "e", "e_stim", "e_post", "peak", "wave")}
    for seed in seeds:
        states = readout_states(kind, n_nodes, cand["params"], seed, CONC)
        per_fold = {k: [] for k in out}
        for held in CONC:
            pred = fold_predictions(states, sums, counts, rows, held, betas)
            scores = fold_scores(pred, targets[held], window_end, a_floor)
            for k in ("nrmse", "e", "e_stim", "e_post"):
                per_fold[k].append(scores[k])
            per_fold["peak"].append(pred[:, PEAK].max(axis=1))
            if keep_waves:
                per_fold["wave"].append(pred)
        for k in out:
            if per_fold[k]:
                out[k].append(np.stack(per_fold[k]))
    return {k: np.stack(v) for k, v in out.items() if v}


# ---------------------------------------------------------------- 記述
def shape_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """1 本の予測 (600,) と目標 (600,) の、山の窓での記述。"""
    p_top, t_top = PEAK.start + int(np.argmax(pred[PEAK])), PEAK.start + int(np.argmax(target[PEAK]))
    around = slice(t_top - PEAK_HALF, t_top + PEAK_HALF + 1)
    return dict(pred_peak=float(pred[p_top]), pred_peak_time_s=p_top / vm.FS, target_peak=float(target[t_top]), target_peak_time_s=t_top / vm.FS,
                peak_time_diff_s=(p_top - t_top) / vm.FS, corr_peak_window=float(np.corrcoef(pred[PEAK], target[PEAK])[0, 1]),
                rmse_around_peak=float(np.sqrt(np.mean((pred[around] - target[around]) ** 2))))


def reference_rows(name: str, targets: dict, window_end: int, a_floor: float) -> list:
    """予測 0 と train3 の平均（濃度に等しい重み）の N0。"""
    rows = []
    for held in CONC:
        y = targets[held][None]
        mean3 = np.mean([targets[c] for c in CONC if c != held], axis=0)
        for ref, pred in [("zero", np.zeros(600)), ("train3_mean", mean3)]:
            s = fold_scores(pred[None, :, None], y, window_end, a_floor)
            rows.append(dict(condition=name, reference=ref, concentration=held, n0=float(s["nrmse"][0, 0]), **shape_metrics(pred, targets[held])))
    return rows


# ---------------------------------------------------------------- 図
def figure_waves(plt, folder, waves: dict, targets: dict, cands: list, window_end: int) -> None:
    t = np.arange(600) / vm.FS
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.6), sharex=True)
    for r, name in enumerate(["R_end", "A_end"]):
        for ax, (f, c) in zip(axes[r], enumerate(CONC)):
            ax.axvspan(10, 20, color="#f2e6a6", alpha=0.35, lw=0)
            ax.axvline(window_end / vm.FS, color="0.6", ls=":", lw=1)
            for cand in cands:
                key = (cand["series"], cand["structure"])
                ax.plot(t, waves[name][key][f], color=vsa.COLORS[cand["structure"]], lw=0.9, alpha=0.85,
                        ls="--" if cand["series"] == "wide" else "-", label=f"{cand['series']} {cand['structure']}")
            ax.plot(t, targets[name][c], color="k", lw=1.6, label="target")
            ax.set_xlim(8, 30)
            ax.set_title(f"{name}, held-out {vsa.LABEL[c]}", fontsize=10)
        axes[r, 0].set_ylabel(("not aligned" if name == "R_end" else "V-peak aligned") + " target, V [%dF/F0]")
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.suptitle("LOCO predictions of the stage-A candidates (seed mean, beta reselected). Black: target. Solid: current, dashed: wide. "
                 f"Dotted line: end of scoring window (frame {window_end}). Yellow: stimulus.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "waves_not_aligned_vs_aligned.png"), dpi=150)
    plt.close(fig)


def figure_null(plt, folder, decision: pd.DataFrame, null: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.6), sharex=True)
    for ax, (_, row) in zip(axes.ravel(), decision.iterrows()):
        values = null[(null.series == row.series) & (null.structure == row.structure)].delta_pred
        ax.hist(values, bins=40, color="0.7")
        ax.axvline(row.null_p95, color="0.3", ls=":", lw=1.2, label="null 95th percentile")
        ax.axvline(row.delta_pred, color="#d62728", lw=1.8, label="observed")
        ax.set_title(f"{row.series} {row.structure}", fontsize=9.5)
        ax.set_xlabel("delta of predicted peak at $10^{-6}$")
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Change of the predicted $10^{-6}$ peak (aligned target minus not-aligned target, seed mean). "
                 f"Grey: {N_PERMUTATIONS} targets with shifts permuted among recordings of the same concentration.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "null_delta_pred.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 本体
def main():
    plan = vsa.load_plan_checked()
    a_floor, seeds, betas = float(plan["a_floor"]), plan["selection_seeds"], list(plan["betas"])
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(a_floor, voltage, log10_c)
    corrected = vm.baseline_correct(voltage)
    records = {c: corrected[log10_c == c] for c in CONC}
    counts = {c: len(records[c]) for c in CONC}
    shifts = {c: median_shifts(records[c]) for c in CONC}
    aligned = {c: shifted(records[c], shifts[c]) for c in CONC}
    ranges = {c: valid_range(aligned[c]) for c in CONC}
    t_start, t_end = max(r[0] for r in ranges.values()), min(r[1] for r in ranges.values())
    if t_start > 200:
        raise ValueError(f"有効範囲の始まりが 200 を超える: {t_start}")
    perms = permutations(counts)
    for p in range(N_PERMUTATIONS):            # 入れ替えても移動量の集合は同じなので有効範囲も同じはず
        for c in CONC:
            first, last = valid_range(shifted(records[c], shifts[c][perms[c][p]]))
            if first > t_start or last < t_end:
                raise ValueError(f"入れ替えの目標の有効範囲が狭い: {c} {p}")
    rows_end = slice(200, t_end + 1)
    raw_sums = {c: records[c].sum(0)[None] for c in CONC}
    aligned_sums = {c: aligned[c].sum(0)[None] for c in CONC}
    targets = dict(R_end={c: raw_sums[c][0] / counts[c] for c in CONC}, A_end={c: aligned_sums[c][0] / counts[c] for c in CONC})
    cands = vsa.candidates()
    print(f"T_start {t_start}、T_end {t_end}", flush=True)

    long_rows, choice_rows, shape_rows, null_rows, waves = [], [], [], [], {"R_end": {}, "A_end": {}}
    for cand in cands:
        key = (cand["series"], cand["structure"])
        fixed = int(np.flatnonzero(np.isclose(betas, cand["beta"], rtol=1e-12))[0])
        r600 = run_candidate(cand, seeds, raw_sums, counts, slice(0, 600), 599, a_floor, betas, False)
        b600 = int(choose_beta(r600["nrmse"])[0])
        rel = np.abs(r600["nrmse"][:, :, b600, 0] - cand["nrmse"]) / cand["nrmse"]
        if b600 != fixed or rel.max() > RTOL:
            raise ValueError(f"段階 A を再現しない: {key} β 番号 {b600} / {fixed}、最大相対差 {rel.max()}")
        observed = {name: run_candidate(cand, seeds, sums, counts, rows_end, t_end, a_floor, betas, True)
                    for name, sums in [("R_end", raw_sums), ("A_end", aligned_sums)]}
        conditions = dict(R600=(r600, b600), R_end=(observed["R_end"], int(choose_beta(observed["R_end"]["nrmse"])[0])),
                          A_end=(observed["A_end"], int(choose_beta(observed["A_end"]["nrmse"])[0])),
                          R_end_fixbeta=(observed["R_end"], fixed), A_end_fixbeta=(observed["A_end"], fixed))
        for name, (res, b) in conditions.items():
            choice_rows.append(dict(series=key[0], structure=key[1], condition=name, beta=betas[b], beta_stage_a=cand["beta"],
                                    j_n=float(res["nrmse"][:, :, b, 0].mean()), max_rel_diff_stage_a=float(rel.max()) if name == "R600" else np.nan))
            for s, seed in enumerate(seeds):
                for f, c in enumerate(CONC):
                    long_rows.append(dict(series=key[0], structure=key[1], condition=name, seed=seed, concentration=c,
                                          **{k: float(res[k][s, f, b, 0]) for k in ("nrmse", "e", "e_stim", "e_post")}))
                    if name != "R600":
                        target = targets[name[:5]][c]
                        shape_rows.append(dict(series=key[0], structure=key[1], condition=name, seed=seed, concentration=c,
                                               **shape_metrics(res["wave"][s, f, b, :, 0], target)))
            if name in ("R_end", "A_end"):
                waves[name][key] = res["wave"][:, :, b, :, 0].mean(axis=0)

        perm_sums = {c: np.stack([shifted(records[c], shifts[c][perms[c][p]]).sum(0) for p in range(N_PERMUTATIONS)]) for c in CONC}
        null = run_candidate(cand, seeds, perm_sums, counts, rows_end, t_end, a_floor, betas, False)
        chosen = choose_beta(null["nrmse"])
        f6 = CONC.index(JUDGED)
        base_peak = observed["R_end"]["peak"][:, f6, conditions["R_end"][1], 0].mean()
        null_peak = np.array([null["peak"][:, f6, chosen[p], p].mean() for p in range(N_PERMUTATIONS)])
        null_rows += [dict(series=key[0], structure=key[1], permutation=p, beta=betas[chosen[p]], delta_pred=float(null_peak[p] - base_peak))
                      for p in range(N_PERMUTATIONS)]
        print(f"完了：{key}（段階 A の再現 最大相対差 {rel.max():.1e}）", flush=True)

    long = pd.DataFrame(long_rows)
    shapes = pd.DataFrame(shape_rows)
    null = pd.DataFrame(null_rows)
    decision = decide(cands, shapes, null, seeds)
    loo = target_leave_one_out(records[JUDGED], t_end)
    refs = pd.DataFrame(reference_rows("R_end", targets["R_end"], t_end, a_floor) + reference_rows("A_end", targets["A_end"], t_end, a_floor)
                        + reference_rows("R600", targets["R_end"], 599, a_floor))
    check_reference(refs)

    with run_folder("v_aligned_target", "山の時刻をそろえた目標での段階 A の代表候補の読み出しの解き直し（h 固定、β 選び直し、入れ替えの帰無 1,000 回）") as folder:
        long.to_csv(os.path.join(folder, "n0_by_seed.csv"), index=False)
        pd.DataFrame(choice_rows).to_csv(os.path.join(folder, "j_n_by_condition.csv"), index=False)
        shapes.to_csv(os.path.join(folder, "shape_by_seed.csv"), index=False)
        null.to_csv(os.path.join(folder, "null_delta_pred.csv"), index=False)
        decision.to_csv(os.path.join(folder, "decision.csv"), index=False)
        loo.to_csv(os.path.join(folder, "target_leave_one_out.csv"), index=False)
        refs.to_csv(os.path.join(folder, "references.csv"), index=False)
        pd.DataFrame([dict(concentration=c, record=i, peak_frame=int(PEAK.start + np.argmax(records[c][i, PEAK])), shift_frames=int(shifts[c][i]),
                           valid_first=ranges[c][0], valid_last=ranges[c][1]) for c in CONC for i in range(counts[c])]
                     ).to_csv(os.path.join(folder, "shifts.csv"), index=False)
        summary = dict(t_start=t_start, t_end=t_end, n_permutations=N_PERMUTATIONS, permutation_seed=f"SeedSequence(20261117) child {PERMUTATION_SEED}",
                       seeds=seeds, a_floor=a_floor, percentile=PERCENTILE, min_candidates=MIN_CANDIDATES,
                       n_pass=int(decision.passes.sum()), consistent=bool(decision.passes.sum() >= MIN_CANDIDATES),
                       plan="docs/v_aligned_target_plan.md 第 2 版")
        json.dump(summary, open(os.path.join(folder, "summary.json"), "w"), indent=1, ensure_ascii=False)
        plt = _pyplot()
        figure_waves(plt, folder, waves, targets, cands, t_end)
        figure_null(plt, folder, decision, null)
        print(folder)
        print(json.dumps(summary, ensure_ascii=False))


def decide(cands: list, shapes: pd.DataFrame, null: pd.DataFrame, seeds: list) -> pd.DataFrame:
    """候補ごとの判定：Δpred > 入れ替えの 95 パーセンタイル、かつ 差（目標 − 予測）が R_end より小さい。"""
    rows = []
    at = shapes[shapes.concentration == JUDGED]
    for cand in cands:
        pick = lambda name: at[(at.series == cand["series"]) & (at.structure == cand["structure"]) & (at.condition == name)].sort_values("seed")
        r, a = pick("R_end"), pick("A_end")
        if len(r) != len(seeds) or len(a) != len(seeds):
            raise ValueError("判定の行数が seed 数と合わない")
        per_seed = a.pred_peak.to_numpy() - r.pred_peak.to_numpy()
        gap_r = float((r.target_peak - r.pred_peak).mean())
        gap_a = float((a.target_peak - a.pred_peak).mean())
        values = null[(null.series == cand["series"]) & (null.structure == cand["structure"])].delta_pred
        p95 = float(np.percentile(values, PERCENTILE))
        delta = float(per_seed.mean())
        rows.append(dict(series=cand["series"], structure=cand["structure"], delta_pred=delta, delta_pred_seed_sd=float(per_seed.std(ddof=1)),
                         null_p95=p95, null_median=float(values.median()), null_fraction_ge=float((values >= delta).mean()),
                         gap_r_end=gap_r, gap_a_end=gap_a, target_peak_r_end=float(r.target_peak.iloc[0]), target_peak_a_end=float(a.target_peak.iloc[0]),
                         passes=bool(delta > p95 and gap_a < gap_r)))
    return pd.DataFrame(rows)


def target_leave_one_out(records: np.ndarray, t_end: int) -> pd.DataFrame:
    """10⁻⁶ の記録を 1 本ずつ除いて目標を作り直す（予測は 10⁻⁶ の記録に依存しない）。山の窓が有効であることを確かめる。"""
    rows = []
    for j in range(len(records)):
        rest = np.delete(records, j, axis=0)
        aligned = shifted(rest, median_shifts(rest))
        first, last = valid_range(aligned)
        if first > PEAK.start or last < PEAK.stop - 1:
            raise ValueError(f"除外 {j} で山の窓が有効範囲から外れる")
        rows.append(dict(removed_record=j, raw_peak=float(rest.mean(0)[PEAK].max()), aligned_peak=float(aligned.mean(0)[PEAK].max()),
                         aligned_valid_last=last, covers_t_end=bool(last >= t_end)))
    return pd.DataFrame(rows)


def check_reference(refs: pd.DataFrame) -> None:
    """R600 の対照の J_N を、段階 A の記録（予測 0：0.987、train3 の平均：1.837）と照合する（3 桁）。"""
    r600 = refs[refs.condition == "R600"].groupby("reference").n0.mean()
    for ref, expected in [("zero", 0.987), ("train3_mean", 1.837)]:
        if abs(r600[ref] - expected) > 0.0005:
            raise ValueError(f"対照 {ref} の J_N が段階 A の記録と違う: {r600[ref]:.4f}（記録 {expected}）")


if __name__ == "__main__":
    main()
