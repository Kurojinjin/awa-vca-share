"""同じ目標・同じ条件での、β による in-sample（4 濃度）と LOCO の山の対応（計画：docs/v_beta_tradeoff_plan.md 第 3 版）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_beta_tradeoff.py

データ：train 48 記録の V（基準補正、平滑化なし）。10⁻⁷ は読まない。
目標：R_end（主。学習の行と採点の窓は 200〜549）と R600（照合だけ。行 0〜599、窓 200〜599）。A_end は今回は実施しない。
候補：段階 A の代表候補 10 件（主の判定は current の 5 件。wide は in-sample の山を補助として記録）。行列 seed は選択用 10 個、β は 35 点。
方式：insample（4 濃度で学習）と、各濃度を外した LOCO（4 fold）。各方式で 4 濃度すべての予測を記録する（外した濃度と学習側）。
読み出しは train.design_matrix と同じ √n の重み、train.ridge_svd と同じ SVD の手順（照合をビット近くで一致させるため）。
配列：記録 (records, 600)、状態 {c: (600, NV)}、予測 (B, 600)。単位は %ΔF/F0。
BLAS のスレッド数は 1 に固定する（peak_1e6_diagnostics と同じ）。多スレッドでは足し算の順が変わり、小さい β で 062052 との照合が 1e-8 を超えた（2026-11-19 の 1 回目の実行。山 4.4e-7）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import numpy as np
import pandas as pd

import v_aligned_target as at
import v_metrics as vm
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca import train
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import STRUCTURES, readout_states
from awa_vca.plot import _pyplot

CONC = at.CONC
PEAK = at.PEAK
FS = vm.FS
TARGETS = dict(R_end=(slice(200, 550), 549), R600=(slice(0, 600), 599))     # 学習の行、窓の終わり
CHECK_FILE = "results/2026-11-17/062052_peak_1e6_diagnostics/peak_by_beta.csv"
CHECK_RTOL = 1e-8
SACRIFICE = 1.2                    # 主基準
SACRIFICE_SENS = [1.1, 1.5]        # 感度
LARGE_OVER = 2.0                   # 大幅過大予測：観測平均の山の 2 倍超
MAIN = "R_end"
FOCAL = [-8.0, -6.0, -5.0]         # 主の対象。10⁻⁹ は補助
SCHEMES = ["insample"] + [f"held{c:+.0f}" for c in CONC]


# ---------------------------------------------------------------- 山の指標
def half_width(trace: np.ndarray, top: int) -> float:
    """top の高さの半分を超えている連続区間の長さ [s]（peak_1e6_diagnostics と同じ定義）。高さが 0 以下なら NaN。"""
    if trace[top] <= 0:
        return np.nan
    level = trace[top] / 2
    left, right = top, top
    while left > 0 and trace[left - 1] > level:
        left -= 1
    while right < len(trace) - 1 and trace[right + 1] > level:
        right += 1
    return (right - left + 1) / FS


def wave_features(pred: np.ndarray, window_end: int) -> dict:
    """予測 (B, 600) → 山の高さ・時刻 [s]・半値幅 [s]、評価窓の最小と最大絶対値、数値異常の印。各 (B,)。"""
    top = PEAK.start + np.argmax(pred[:, PEAK], axis=1)
    rows = np.arange(len(pred))
    window = pred[:, 200:window_end + 1]
    return dict(peak=pred[rows, top], peak_time=top / FS, half_width=np.array([half_width(p, t) for p, t in zip(pred, top)]),
                window_min=window.min(axis=1), window_max_abs=np.abs(window).max(axis=1), nonfinite=~np.isfinite(pred).all(axis=1))


# ---------------------------------------------------------------- 学習
def fit(states: dict, corrected: np.ndarray, log10_c: np.ndarray, rows: slice, train_conc: list, betas: list) -> tuple:
    """train_conc の記録で読み出しを解く。w (B, NV)、df (B,) = Σ s² / (s² + β)。手順は train.ridge_svd と同じ。"""
    z, y = train.design_matrix({c: states[c][rows] for c in train_conc}, corrected[:, rows], log10_c, train_conc)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    u = np.asfortranarray(u)
    uy = u.T @ y
    w = np.stack([vt.T @ (s / (s ** 2 + beta) * uy) for beta in betas])
    df = np.array([np.sum(s ** 2 / (s ** 2 + beta)) for beta in betas])
    return w, df


def run_seed(cand: dict, seed: int, corrected, log10_c, targets: dict, betas: list, a_floor: float) -> list:
    """1 候補・1 seed の、目標 × 方式 × 予測する濃度 × β の行。"""
    kind, n_nodes = STRUCTURES[cand["structure"]]
    states = readout_states(kind, n_nodes, cand["params"], seed, CONC)
    frames = []
    for name, (rows, window_end) in TARGETS.items():
        for scheme in SCHEMES:
            train_conc = CONC if scheme == "insample" else [c for c in CONC if f"held{c:+.0f}" != scheme]
            w, df = fit(states, corrected, log10_c, rows, train_conc, betas)
            norm = np.linalg.norm(w, axis=1)
            for c in CONC:
                pred = states[c] @ w.T                                     # (600, B)
                scores = at.fold_scores(pred[:, :, None].transpose(1, 0, 2), targets[name][c][None], window_end, a_floor)
                feats = wave_features(pred.T, window_end)
                role = "insample" if scheme == "insample" else ("held" if c not in train_conc else "train")
                frames.append(pd.DataFrame(dict(target=name, series=cand["series"], structure=cand["structure"], seed=seed, scheme=scheme,
                                                log10_c=c, role=role, beta_index=np.arange(len(betas)), beta=betas,
                                                n0=scores["nrmse"][:, 0], e_stim=scores["e_stim"][:, 0], e_post=scores["e_post"][:, 0],
                                                coef_norm=norm, df=df, **feats)))
    return frames


# ---------------------------------------------------------------- 参照
def references(corrected: np.ndarray, log10_c: np.ndarray, targets: dict, a_floor: float) -> pd.DataFrame:
    """濃度ごとの観測平均の山、1 記録除外の範囲（参照帯）、記録数、予測 0 の N0（目標ごと）。"""
    rows = []
    for c in CONC:
        rec = corrected[log10_c == c]
        loo = [np.delete(rec, i, axis=0).mean(0)[PEAK].max() for i in range(len(rec))]
        row = dict(log10_c=c, n_records=len(rec), observed_peak=float(rec.mean(0)[PEAK].max()), band_low=float(min(loo)), band_high=float(max(loo)))
        for name, (_, window_end) in TARGETS.items():
            row[f"zero_n0_{name}"] = float(at.fold_scores(np.zeros((1, 600, 1)), targets[name][c][None], window_end, a_floor)["nrmse"][0, 0])
        rows.append(row)
    return pd.DataFrame(rows)


def check_against_062052(long: pd.DataFrame) -> pd.DataFrame:
    """R600 の insample と LOCO の外した濃度の、seed 平均の山と N0 を 062052 の peak_by_beta.csv と照合する。一致しなければ止める。"""
    saved = pd.read_csv(CHECK_FILE, float_precision="round_trip")
    saved = saved[saved.scheme.isin(["insample", "loco"])]
    r = long[(long.target == "R600") & long.role.isin(["insample", "held"])].copy()
    r["scheme"] = np.where(r.role == "insample", "insample", "loco")
    mine = r.groupby(["series", "structure", "log10_c", "scheme", "beta_index"])[["peak", "n0"]].mean().reset_index()
    both = saved.merge(mine, on=["series", "structure", "log10_c", "scheme", "beta_index"], how="outer", indicator=True)
    if not (both._merge == "both").all() or len(both) != len(saved):
        raise ValueError("062052 の表と行が対応しない")
    rel_peak = np.abs(both.peak - both.peak_mean) / np.abs(both.peak_mean)
    rel_n0 = np.abs(both.n0 - both.n0_mean) / both.n0_mean
    summary = pd.DataFrame([dict(rows=len(both), max_rel_peak=float(rel_peak.max()), max_rel_n0=float(rel_n0.max()), rtol=CHECK_RTOL)])
    if rel_peak.max() > CHECK_RTOL or rel_n0.max() > CHECK_RTOL:
        raise ValueError(f"062052 の R600 を再現しない: 山 {rel_peak.max()}、N0 {rel_n0.max()}")
    return summary


# ---------------------------------------------------------------- 判定（seed ごと）
def beta_star(long: pd.DataFrame) -> pd.DataFrame:
    """候補ごとの R_end の LOCO の J_N と β*（同値は大きい β）。"""
    held = long[(long.target == MAIN) & (long.role == "held")]
    j = held.groupby(["series", "structure", "beta_index"]).n0.mean().reset_index(name="j_n")
    rows = []
    for (series, structure), part in j.groupby(["series", "structure"]):
        best = part[part.j_n == part.j_n.min()].beta_index.max()
        rows.append(dict(series=series, structure=structure, beta_star_index=int(best), j_n_star=float(part.j_n.min())))
    return pd.DataFrame(rows)


def classify(peak: pd.Series, ref: pd.DataFrame) -> pd.Series:
    low, high = peak.index.map(ref.band_low), peak.index.map(ref.band_high)
    return pd.Series(np.where(peak.values < low, "under", np.where(peak.values > high, "over", "in")), index=peak.index)


def judgments(long: pd.DataFrame, ref: pd.DataFrame, star: pd.DataFrame) -> pd.DataFrame:
    """R_end・current。対象の濃度 f × 候補 × seed × β の判定の表。"""
    r = ref.set_index("log10_c")
    d = long[(long.target == MAIN) & (long.series == "current")]
    ins = d[d.role == "insample"].set_index(["structure", "seed", "beta_index", "log10_c"])
    held = d[d.role == "held"].set_index(["structure", "seed", "beta_index", "log10_c"])
    j = d[d.role == "held"].groupby(["structure", "seed", "beta_index"]).n0.mean()
    rows = []
    for structure in star[star.series == "current"].structure:
        b_star = int(star[(star.series == "current") & (star.structure == structure)].beta_star_index.iloc[0])
        for seed in sorted(d.seed.unique()):
            for f in CONC:
                for b in range(d.beta_index.max() + 1):
                    i_f, h_f = ins.loc[(structure, seed, b, f)], held.loc[(structure, seed, b, f)]
                    row = dict(structure=structure, seed=seed, focal=f, beta_index=b, beta=float(i_f.beta), beta_star_index=b_star,
                               insample_peak=float(i_f.peak), insample_peak_class=classify(pd.Series([i_f.peak], index=[f]), r).iloc[0],
                               insample_df=float(i_f.df), insample_coef_norm=float(i_f.coef_norm),
                               held_peak=float(h_f.peak), held_peak_class=classify(pd.Series([h_f.peak], index=[f]), r).iloc[0],
                               held_large_over=bool(h_f.peak > LARGE_OVER * r.loc[f, "observed_peak"]), held_nonfinite=bool(h_f.nonfinite),
                               held_n0=float(h_f.n0), held_n0_star=float(held.loc[(structure, seed, b_star, f)].n0),
                               zero_n0=float(r.loc[f, f"zero_n0_{MAIN}"]), held_df=float(h_f.df), held_coef_norm=float(h_f.coef_norm),
                               held_window_min=float(h_f.window_min), j_seed=float(j.loc[(structure, seed, b)]), j_seed_star=float(j.loc[(structure, seed, b_star)]))
                    worst = {}
                    for k in CONC:
                        if k == f:
                            continue
                        n0, n0_star = float(ins.loc[(structure, seed, b, k)].n0), float(ins.loc[(structure, seed, b_star, k)].n0)
                        row[f"insample_n0{k:+.0f}"], row[f"insample_n0{k:+.0f}_star"] = n0, n0_star
                        worst[k] = n0 / n0_star
                    row["worst_ratio"] = max(worst.values())
                    row["worst_ratio_conc"] = max(worst, key=worst.get)
                    for factor in [SACRIFICE] + SACRIFICE_SENS:
                        row[f"makes_{factor}"] = row["insample_peak_class"] == "in" and row["worst_ratio"] <= factor
                    row["held_ok"] = row["held_peak_class"] == "in" and row["held_n0"] < row["zero_n0"] and not row["held_nonfinite"]
                    for factor in [SACRIFICE] + SACRIFICE_SENS:
                        row[f"both_{factor}"] = row[f"makes_{factor}"] and row["held_ok"]
                    rows.append(row)
    return pd.DataFrame(rows)


def runs(indices: list) -> list:
    """格子の番号の集合 → 連続する範囲のリスト [(最初, 最後), ...]。"""
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def seed_sets(judge: pd.DataFrame, n_beta: int) -> pd.DataFrame:
    """seed ごとの、作れる β・両方を満たす β の集合（格子の上の連続範囲、点数、端に接するか）。"""
    rows = []
    for (structure, focal, seed), part in judge.groupby(["structure", "focal", "seed"]):
        row = dict(structure=structure, focal=focal, seed=seed)
        for factor in [SACRIFICE] + SACRIFICE_SENS:
            for kind in ("makes", "both"):
                idx = part[part[f"{kind}_{factor}"]].beta_index.tolist()
                rr = runs(idx)
                row[f"{kind}_{factor}_n"] = len(idx)
                row[f"{kind}_{factor}_runs"] = " ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in rr)
                row[f"{kind}_{factor}_touches_edge"] = bool(idx) and (min(idx) == 0 or max(idx) == n_beta - 1)
        made = part[part[f"makes_{SACRIFICE}"]]
        row["held_class_in_makes"] = " ".join(f"{k}:{v}" for k, v in made.held_peak_class.value_counts().sort_index().items())
        row["held_large_over_in_makes"] = int(made.held_large_over.sum())
        row["held_n0_ge_zero_in_makes"] = int((made.held_n0 >= made.zero_n0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_summary(sets: pd.DataFrame) -> pd.DataFrame:
    """候補 × 対象の濃度：作れる β がある seed の数・両方を満たす β がある seed の数（各基準）。"""
    rows = []
    for (structure, focal), part in sets.groupby(["structure", "focal"]):
        row = dict(structure=structure, focal=focal, n_seeds=len(part))
        for factor in [SACRIFICE] + SACRIFICE_SENS:
            row[f"seeds_with_makes_{factor}"] = int((part[f"makes_{factor}_n"] > 0).sum())
            row[f"seeds_with_both_{factor}"] = int((part[f"both_{factor}_n"] > 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def beta_table(judge: pd.DataFrame) -> pd.DataFrame:
    """候補 × 対象の濃度 × β：seed の数（作れる、LOCO の山の区分、大幅過大予測、fold の N0 が予測 0 以上、両方）と seed 平均・SD。"""
    g = judge.groupby(["structure", "focal", "beta_index"])
    out = g.agg(beta=("beta", "first"), insample_peak_mean=("insample_peak", "mean"), insample_peak_sd=("insample_peak", "std"),
                held_peak_mean=("held_peak", "mean"), held_peak_sd=("held_peak", "std"), held_n0_mean=("held_n0", "mean"),
                held_n0_star_mean=("held_n0_star", "mean"), j_mean=("j_seed", "mean"), j_star_mean=("j_seed_star", "mean"),
                worst_ratio_mean=("worst_ratio", "mean"), insample_df_mean=("insample_df", "mean"), held_df_mean=("held_df", "mean"),
                insample_coef_norm_mean=("insample_coef_norm", "mean"), held_coef_norm_mean=("held_coef_norm", "mean"),
                seeds_makes=(f"makes_{SACRIFICE}", "sum"), seeds_held_in=("held_peak_class", lambda s: int((s == "in").sum())),
                seeds_held_under=("held_peak_class", lambda s: int((s == "under").sum())), seeds_held_over=("held_peak_class", lambda s: int((s == "over").sum())),
                seeds_held_large_over=("held_large_over", "sum"), seeds_held_n0_ge_zero=("held_n0", lambda s: 0),
                seeds_both=(f"both_{SACRIFICE}", "sum")).reset_index()
    out["seeds_held_n0_ge_zero"] = g.apply(lambda p: int((p.held_n0 >= p.zero_n0).sum())).values
    return out


def three_conc_table(long: pd.DataFrame) -> pd.DataFrame:
    """R_end・current：10⁻⁶ の山を、in-sample（4 濃度）・10⁻⁶ を含む 3 濃度の当てはめ（他を外した fold の学習側）・外した LOCO で、β ごとに。"""
    d = long[(long.target == MAIN) & (long.series == "current") & (long.log10_c == -6.0)]
    d = d.assign(fit=np.where(d.role == "train", "train3_" + d.scheme, d.role))
    return d.groupby(["structure", "fit", "beta_index"]).agg(beta=("beta", "first"), peak_mean=("peak", "mean"), peak_sd=("peak", "std"),
                                                             df_mean=("df", "mean")).reset_index()


# ---------------------------------------------------------------- 図
def figure_peaks(plt, folder, long: pd.DataFrame, ref: pd.DataFrame, star: pd.DataFrame, x: str) -> None:
    """行 = 候補（current）、列 = 濃度。in-sample・外した LOCO・3 濃度の学習側の山（seed 平均 ± seed SD）。x は beta か df。"""
    d = long[(long.target == MAIN) & (long.series == "current")]
    structures = list(star[star.series == "current"].structure)
    fig, axes = plt.subplots(len(structures), len(CONC), figsize=(16, 3.0 * len(structures)), squeeze=False)
    styles = dict(insample=("#000000", "in-sample (4 conc.)"), held=("#d62728", "LOCO (held out)"), train=("#1f77b4", "3-conc. fit incl. this conc."))
    for i, s in enumerate(structures):
        for k, c in enumerate(CONC):
            ax = axes[i, k]
            r = ref[ref.log10_c == c].iloc[0]
            ax.axhspan(r.band_low, r.band_high, color="#2ca02c", alpha=0.2, lw=0, label="leave-one-record-out band")
            ax.axhline(r.observed_peak, color="#2ca02c", lw=1)
            for role, (color, label) in styles.items():
                part = d[(d.structure == s) & (d.log10_c == c) & (d.role == role)]
                if role == "train":
                    part = part.groupby(["seed", "beta_index"])[["peak", "df", "beta"]].mean().reset_index()
                m = part.groupby("beta_index")[["peak", x]].mean()
                sd = part.groupby("beta_index").peak.std()
                ax.plot(m[x], m.peak, color=color, lw=1.2, label=label)
                ax.fill_between(m[x], m.peak - sd, m.peak + sd, color=color, alpha=0.15, lw=0)
            b = star[(star.series == "current") & (star.structure == s)].beta_star_index.iloc[0]
            if x == "beta":
                ax.axvline(d.beta[d.beta_index == b].iloc[0], color="0.5", ls=":", lw=1)
            ax.set_xscale("log")
            ax.set_ylim(min(-0.5, r.band_low - 1), max(3 * r.observed_peak, 1.5))
            ax.set_title(f"{s}  10$^{{{int(c)}}}$ (n = {int(r.n_records)})", fontsize=9)
            if i == len(structures) - 1:
                ax.set_xlabel("beta" if x == "beta" else "effective df")
            if k == 0:
                ax.set_ylabel("peak (10-14 s) [%dF/F0]")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"R_end: peak vs {x}. Line = seed mean, band = seed SD. Green = observed mean peak and leave-one-record-out band. Dotted = LOCO J_N beta*.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(folder, f"peaks_vs_{x}.png"), dpi=150)
    plt.close(fig)


def figure_errors(plt, folder, long: pd.DataFrame, ref: pd.DataFrame) -> None:
    """行 = 候補（current）。列：in-sample の濃度ごとの N0、外した濃度ごとの LOCO の N0、‖w‖、df。"""
    d = long[(long.target == MAIN) & (long.series == "current")]
    structures = sorted(d.structure.unique(), key=list(STRUCTURES).index)
    colors = {-9.0: "#9467bd", -8.0: "#1f77b4", -6.0: "#d62728", -5.0: "#2ca02c"}
    fig, axes = plt.subplots(len(structures), 4, figsize=(16, 2.8 * len(structures)), squeeze=False)
    for i, s in enumerate(structures):
        p = d[d.structure == s]
        for c in CONC:
            for col, role in ((0, "insample"), (1, "held")):
                m = p[(p.role == role) & (p.log10_c == c)].groupby("beta").n0.mean()
                axes[i, col].plot(m.index, m.values, color=colors[c], lw=1.2, label=f"10^{int(c)}")
                if col == 1:
                    axes[i, 1].axhline(ref[ref.log10_c == c][f"zero_n0_{MAIN}"].iloc[0], color=colors[c], ls=":", lw=0.8)
        for col, (q, label) in ((2, ("coef_norm", "||w||")), (3, ("df", "effective df"))):
            for scheme, ls in (("insample", "-"), ("held-6", "--")):
                m = p[(p.scheme == scheme) & (p.log10_c == -6.0)].groupby("beta")[q].mean()
                axes[i, col].plot(m.index, m.values, color="k", ls=ls, lw=1.2, label=scheme)
            axes[i, col].set_ylabel(label)
        axes[i, 0].set_ylabel(f"{s}\nin-sample N0")
        axes[i, 1].set_ylabel("LOCO N0 (held out)")
        axes[i, 1].set_ylim(0, 3)
        axes[i, 0].set_ylim(0, 1.5)
        axes[i, 2].set_yscale("log")
        for ax in axes[i]:
            ax.set_xscale("log")
    axes[0, 0].legend(fontsize=7)
    axes[0, 2].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("beta")
    fig.suptitle("R_end: N0 vs beta (seed mean). Dotted in column 2 = N0 of the zero prediction for that held-out concentration.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(folder, "errors_vs_beta.png"), dpi=150)
    plt.close(fig)


def figure_waves(plt, folder, cand: dict, seed: int, b_star: int, b_make, corrected, log10_c, betas: list) -> None:
    """1 候補・1 seed の、β* と「作れる β の最大」での in-sample と外した LOCO の予測波形（4 濃度）。"""
    kind, n_nodes = STRUCTURES[cand["structure"]]
    states = readout_states(kind, n_nodes, cand["params"], seed, CONC)
    rows = TARGETS[MAIN][0]
    t = (np.arange(600) - 200) / FS
    chosen = [("beta*", b_star)] + ([("largest beta that makes 10^-6", b_make)] if b_make is not None else [])
    fig, axes = plt.subplots(len(chosen), len(CONC), figsize=(16, 3.2 * len(chosen)), squeeze=False)
    w_in, _ = fit(states, corrected, log10_c, rows, CONC, betas)
    for k, c in enumerate(CONC):
        w_held, _ = fit(states, corrected, log10_c, rows, [x for x in CONC if x != c], betas)
        target = corrected[log10_c == c].mean(0)
        for i, (label, b) in enumerate(chosen):
            ax = axes[i, k]
            ax.axvspan(0, 10, color="0.93", lw=0)
            ax.plot(t, target, color="k", lw=1.2, label="observed mean")
            ax.plot(t, states[c] @ w_in[b], color="#1f77b4", lw=1.1, label="in-sample (4 conc.)")
            ax.plot(t, states[c] @ w_held[b], color="#d62728", lw=1.1, label="LOCO (held out)")
            ax.axvline(TARGETS[MAIN][1] / FS - 10, color="0.6", ls=":", lw=0.8)
            ax.set_xlim(-2, 18)
            ax.set_title(f"10$^{{{int(c)}}}$, {label} = {betas[b]:.2g}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time from stimulus onset [s]")
    fig.suptitle(f"{cand['series']} {cand['structure']}, seed {seed}. R_end training rows 200-549 (dotted = window end).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(folder, f"waves_{cand['structure']}.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 本体
def main():
    plan = vsa.load_plan_checked()
    betas, a_floor, seeds = list(plan["betas"]), float(plan["a_floor"]), plan["selection_seeds"]
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(a_floor, voltage, log10_c)
    corrected = vm.baseline_correct(voltage)
    targets = {name: {c: corrected[log10_c == c].mean(0) for c in CONC} for name in TARGETS}
    ref = references(corrected, log10_c, targets, a_floor)
    cands = vsa.candidates()
    frames = []
    for i, cand in enumerate(cands):
        for seed in seeds:
            frames += run_seed(cand, seed, corrected, log10_c, targets, betas, a_floor)
        print(f"候補 {i + 1}/{len(cands)} {cand['series']} {cand['structure']}", flush=True)
    long = pd.concat(frames, ignore_index=True)
    check = check_against_062052(long)
    print(f"062052 との照合 OK：{check.iloc[0].to_dict()}", flush=True)
    star = beta_star(long)
    judge = judgments(long, ref, star)
    sets = seed_sets(judge, len(betas))
    summary = candidate_summary(sets)
    by_beta = beta_table(judge)
    three = three_conc_table(long)
    with run_folder("v_beta_tradeoff", "同じ目標（R_end）での β による in-sample と LOCO の山の対応（docs/v_beta_tradeoff_plan.md 第 3 版）") as folder:
        long.to_csv(os.path.join(folder, "long_table.csv"), index=False)
        for name, table in dict(references=ref, check_062052=check, beta_star=star, judgments=judge, seed_sets=sets, candidate_summary=summary,
                                by_beta=by_beta, three_concentration_fit=three).items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        plt = _pyplot()
        figure_peaks(plt, folder, long, ref, star, "beta")
        figure_peaks(plt, folder, long, ref, star, "df")
        figure_errors(plt, folder, long, ref)
        for cand in [c for c in cands if c["series"] == "current"]:
            b_star = int(star[(star.series == "current") & (star.structure == cand["structure"])].beta_star_index.iloc[0])
            made = judge[(judge.structure == cand["structure"]) & (judge.seed == seeds[0]) & (judge.focal == -6.0) & judge[f"makes_{SACRIFICE}"]]
            figure_waves(plt, folder, cand, seeds[0], b_star, int(made.beta_index.max()) if len(made) else None, corrected, log10_c, betas)
        json.dump(dict(plan="docs/v_beta_tradeoff_plan.md 第 3 版", seeds=seeds, betas=betas, a_floor=a_floor, sacrifice=SACRIFICE,
                       sacrifice_sensitivity=SACRIFICE_SENS, large_over=LARGE_OVER), open(os.path.join(folder, "config.json"), "w"), indent=1)
        print(folder)


if __name__ == "__main__":
    main()
