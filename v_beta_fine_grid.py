"""β 格子の局所的な細分化による、両立領域の取りこぼしの点検（計画：docs/v_beta_fine_grid_plan.md 第 3 版）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_beta_fine_grid.py

データ：train 48 記録の V（基準補正、平滑化なし）。10⁻⁷ は読まない。目標は R_end（学習の行と窓は 200〜549）。
候補：current の代表 5 件 × 選択用 seed 10 個（50 組）。対象の濃度は 10⁻⁶ だけ。
区間：051654 の judgments.csv（10⁻⁶）で、隣り合う格子点 (i, i+1) のうち、次のどれかに当たるもの（重複は除く）。
    1 外した山の区分が違う、2 どちらかの端の山が範囲内、3「作れる」（1.2 倍）の真偽が違う、4「fold の N0 < 予測 0」の真偽が違う。
細かい格子：log10 β で 0.005 桁（元の刻み 0.5 桁の 100 等分）。格子の番号 L で β = 10^(−12 + 0.005 L)、元の番号 i は L = 100 i。
判定は 051654 と同じ。β* は 051654 の値のまま（置き換えない）。J は同じ β で 4 fold すべてを学習した、外した濃度の N0 の平均。
BLAS は 1 スレッドに固定する（051654 との照合のため）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import numpy as np
import pandas as pd

import v_aligned_target as at
import v_beta_tradeoff as bt
import v_metrics as vm
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import STRUCTURES, readout_states
from awa_vca.plot import _pyplot

SOURCE = "results/2026-11-19/v_beta_tradeoff/051654"
FOCAL = -6.0
DIVISIONS = 100                  # 元の区間（0.5 桁）の分割数
STEP = 0.5 / DIVISIONS           # 細かい格子の刻み [桁]
LOG_BETA0 = -12.0                # 格子の番号 0 の log10 β
CHECK_RTOL = 1e-8
SACRIFICE = bt.SACRIFICE
J_FACTOR = 1.2                   # 全体の J の暫定の基準（主の 1 つだけ）
NEAR = 1.1                       # 「境界に近い」：fold の N0 が予測 0 の 1.0〜1.1 倍
CONC = bt.CONC
ROWS, WINDOW_END = bt.TARGETS["R_end"]


# ---------------------------------------------------------------- 区間
def select_intervals(judge: pd.DataFrame) -> pd.DataFrame:
    """051654 の判定（10⁻⁶）→ 細分化する区間の一覧。1 行 = 組 × 区間 (i, i+1)。"""
    rows = []
    for (structure, seed), part in judge[judge.focal == FOCAL].sort_values("beta_index").groupby(["structure", "seed"]):
        cls = part.held_peak_class.values
        makes = part[f"makes_{SACRIFICE}"].values
        below_zero = (part.held_n0 < part.zero_n0).values
        for i in range(len(part) - 1):
            rules = []
            if cls[i] != cls[i + 1]:
                rules.append("class_change")
            if cls[i] == "in" or cls[i + 1] == "in":
                rules.append("in_endpoint")
            if makes[i] != makes[i + 1]:
                rules.append("makes_change")
            if below_zero[i] != below_zero[i + 1]:
                rules.append("n0_change")
            if rules:
                rows.append(dict(structure=structure, seed=int(seed), i=i, i_next=i + 1, rules=" ".join(rules),
                                 class_i=cls[i], class_next=cls[i + 1], makes_i=bool(makes[i]), makes_next=bool(makes[i + 1]),
                                 makes_endpoint=bool(makes[i] or makes[i + 1])))
    return pd.DataFrame(rows)


def fine_indices(intervals: pd.DataFrame) -> list:
    """1 組の区間 → 細かい格子の番号 L の昇順の集合（端点を含む）。"""
    out = set()
    for i in intervals.i:
        out.update(range(DIVISIONS * i, DIVISIONS * (i + 1) + 1))
    return sorted(out)


def fine_betas(indices: list, coarse: list) -> list:
    """細かい格子の番号 → β。元の格子の点は、元の β の値をそのまま使う（照合のため）。"""
    return [coarse[L // DIVISIONS] if L % DIVISIONS == 0 else 10.0 ** (LOG_BETA0 + STEP * L) for L in indices]


# ---------------------------------------------------------------- 計算
def run_pair(cand: dict, seed: int, indices: list, betas: list, corrected, log10_c, targets: dict, a_floor: float) -> pd.DataFrame:
    """1 組。方式（in-sample、4 fold）× 予測する濃度 × 細かい β の行。"""
    kind, n_nodes = STRUCTURES[cand["structure"]]
    states = readout_states(kind, n_nodes, cand["params"], seed, CONC)
    frames = []
    for scheme in bt.SCHEMES:
        train_conc = CONC if scheme == "insample" else [c for c in CONC if f"held{c:+.0f}" != scheme]
        w, df = bt.fit(states, corrected, log10_c, ROWS, train_conc, betas)
        norm = np.linalg.norm(w, axis=1)
        for c in CONC:
            pred = states[c] @ w.T                                         # (600, B)
            scores = at.fold_scores(pred[:, :, None].transpose(1, 0, 2), targets[c][None], WINDOW_END, a_floor)
            feats = bt.wave_features(pred.T, WINDOW_END)
            role = "insample" if scheme == "insample" else ("held" if c not in train_conc else "train")
            frames.append(pd.DataFrame(dict(structure=cand["structure"], seed=seed, scheme=scheme, log10_c=c, role=role,
                                            fine_index=indices, beta=betas, n0=scores["nrmse"][:, 0], coef_norm=norm, df=df, **feats)))
    return pd.concat(frames, ignore_index=True)


def check_against_source(fine: pd.DataFrame, source_long: pd.DataFrame) -> pd.DataFrame:
    """元の格子の点（L が 100 の倍数）を、051654 の long_table（R_end・current）と照合する。外れれば止める。"""
    mine = fine[fine.fine_index % DIVISIONS == 0].assign(beta_index=lambda d: d.fine_index // DIVISIONS)
    src = source_long[(source_long.target == "R_end") & (source_long.series == "current")]
    keys = ["structure", "seed", "scheme", "log10_c", "beta_index"]
    both = mine.merge(src[keys + ["peak", "n0"]], on=keys, how="left", suffixes=("", "_src"))
    if both.peak_src.isna().any():
        raise ValueError("051654 の表に対応しない行がある")
    rel_peak = np.abs(both.peak - both.peak_src) / np.abs(both.peak_src)
    rel_n0 = np.abs(both.n0 - both.n0_src) / both.n0_src
    summary = pd.DataFrame([dict(rows=len(both), max_rel_peak=float(rel_peak.max()), max_rel_n0=float(rel_n0.max()), rtol=CHECK_RTOL)])
    if rel_peak.max() > CHECK_RTOL or rel_n0.max() > CHECK_RTOL:
        raise ValueError(f"051654 を再現しない: 山 {rel_peak.max()}、N0 {rel_n0.max()}")
    return summary


# ---------------------------------------------------------------- 判定
def judge_fine(fine: pd.DataFrame, source_judge: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """細かい点ごとの判定（10⁻⁶）。β* での値は 051654 の判定表から取る。"""
    r = ref.set_index("log10_c")
    keys = ["structure", "seed", "fine_index"]
    ins = fine[fine.role == "insample"].pivot_table(index=keys, columns="log10_c", values=["peak", "n0"])
    held = fine[(fine.role == "held") & (fine.log10_c == FOCAL)].set_index(keys)
    j = fine[fine.role == "held"].groupby(keys).n0.mean()
    star = source_judge[(source_judge.focal == FOCAL)].drop_duplicates(["structure", "seed"]).set_index(["structure", "seed"])
    out = held[["beta", "peak", "n0", "df", "coef_norm", "nonfinite", "window_min"]].rename(
        columns=lambda c: f"held_{c}" if c != "beta" else c).copy()
    out["insample_peak"] = ins[("peak", FOCAL)]
    out["insample_df"] = fine[(fine.role == "insample") & (fine.log10_c == FOCAL)].set_index(keys).df
    out["insample_coef_norm"] = fine[(fine.role == "insample") & (fine.log10_c == FOCAL)].set_index(keys).coef_norm
    out["j_seed"] = j
    out = out.reset_index()
    pair = out.set_index(["structure", "seed"]).index
    out["beta_star_index"] = star.loc[pair, "beta_star_index"].values
    out["j_seed_star"] = star.loc[pair, "j_seed_star"].values
    out["held_n0_star"] = star.loc[pair, "held_n0_star"].values
    out["zero_n0"] = float(r.loc[FOCAL, "zero_n0_R_end"])
    out["insample_peak_class"] = bt.classify(pd.Series(out.insample_peak.values, index=[FOCAL] * len(out)), r).values
    out["held_peak_class"] = bt.classify(pd.Series(out.held_peak.values, index=[FOCAL] * len(out)), r).values
    out["held_large_over"] = out.held_peak > bt.LARGE_OVER * r.loc[FOCAL, "observed_peak"]
    ratios = {}
    for k in CONC:
        if k == FOCAL:
            continue
        n0 = ins[("n0", k)].loc[list(zip(out.structure, out.seed, out.fine_index))].values
        n0_star = star.loc[pair, f"insample_n0{k:+.0f}_star"].values
        out[f"insample_n0{k:+.0f}"], out[f"insample_n0{k:+.0f}_star"] = n0, n0_star
        ratios[k] = n0 / n0_star
    ratio = pd.DataFrame(ratios)
    out["worst_ratio"] = ratio.max(axis=1).values
    out["worst_ratio_conc"] = ratio.idxmax(axis=1).values
    for factor in [SACRIFICE] + bt.SACRIFICE_SENS:
        out[f"makes_{factor}"] = (out.insample_peak_class == "in") & (out.worst_ratio <= factor)
    out["peak_pass"] = out.held_peak_class == "in"
    out["held_ok"] = out.peak_pass & (out.held_n0 < out.zero_n0) & ~out.held_nonfinite
    for factor in [SACRIFICE] + bt.SACRIFICE_SENS:
        out[f"both_{factor}"] = out[f"makes_{factor}"] & out.held_ok
    out["j_ratio"] = out.j_seed / out.j_seed_star
    out["j_diff"] = out.j_seed - out.j_seed_star
    out["j_ok"] = out.j_seed <= J_FACTOR * out.j_seed_star
    out["near_n0"] = out[f"makes_{SACRIFICE}"] & out.peak_pass & (out.held_n0 >= out.zero_n0) & (out.held_n0 <= NEAR * out.zero_n0)
    out["on_coarse"] = out.fine_index % DIVISIONS == 0
    out["log10_beta"] = LOG_BETA0 + STEP * out.fine_index
    return out


def unresolved_flags(part: pd.DataFrame) -> pd.Series:
    """1 組の点（fine_index の昇順）→ 未解像の印。隣り合う細かい点で過小↔過大、または範囲内 1 点だけを挟んで過小↔過大。"""
    idx = part.fine_index.values
    cls = part.held_peak_class.values
    flag = np.zeros(len(part), dtype=bool)
    for a in range(len(part) - 1):
        if idx[a + 1] == idx[a] + 1 and {cls[a], cls[a + 1]} == {"under", "over"}:
            flag[a] = flag[a + 1] = True
        if a + 2 < len(part) and idx[a + 2] == idx[a] + 2 and cls[a + 1] == "in" and {cls[a], cls[a + 2]} == {"under", "over"}:
            flag[a:a + 3] = True
    return pd.Series(flag, index=part.index)


def runs_of(indices: list) -> list:
    """細かい格子の番号の集合 → 0.005 桁の間隔で隣り合う範囲 [(最初, 最後), ...]。"""
    return bt.runs(indices)


def pair_summary(judge: pd.DataFrame) -> pd.DataFrame:
    """組ごと：取りこぼした成立点、範囲の広さ、J への影響、山の通過、印。"""
    rows = []
    for (structure, seed), part in judge.groupby(["structure", "seed"]):
        both = part[part[f"both_{SACRIFICE}"]]
        new = both[~both.on_coarse]
        rr = runs_of(both.fine_index.tolist())
        widest = max((b - a + 1 for a, b in rr), default=0)
        row = dict(structure=structure, seed=int(seed), n_points=len(part), n_new_points=int((~part.on_coarse).sum()),
                   peak_pass_points=int(part.peak_pass.sum()), peak_pass_new=int((part.peak_pass & ~part.on_coarse).sum()),
                   makes_points=int(part[f"makes_{SACRIFICE}"].sum()),
                   both_points=len(both), both_coarse=int(both.on_coarse.sum()), both_new=len(new),
                   both_runs=" ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in rr), both_n_runs=len(rr),
                   both_widest_points=widest, both_single_only=bool(rr) and widest == 1,
                   both_j_ok_points=int(both.j_ok.sum()),
                   both_j_min=float(both.j_seed.min()) if len(both) else np.nan,
                   both_j_ratio_min=float(both.j_ratio.min()) if len(both) else np.nan,
                   j_seed_star=float(part.j_seed_star.iloc[0]),
                   both_held_n0_min=float(both.held_n0.min()) if len(both) else np.nan,
                   both_df_range=f"{both.insample_df.min():.1f}-{both.insample_df.max():.1f}" if len(both) else "",
                   both_coef_norm_range=f"{both.insample_coef_norm.min():.3g}-{both.insample_coef_norm.max():.3g}" if len(both) else "",
                   both_log10_beta=" ".join(f"{LOG_BETA0 + STEP * a:.3f}..{LOG_BETA0 + STEP * b:.3f}" for a, b in rr),
                   unresolved_points=int(part.unresolved.sum()), near_n0_points=int(part.near_n0.sum()))
        for factor in bt.SACRIFICE_SENS:
            row[f"both_points_{factor}"] = int(part[f"both_{factor}"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """候補ごと：各性質を持つ組（seed）の数。"""
    g = pairs.groupby("structure")
    out = g.agg(n_pairs=("seed", "size"),
                seeds_peak_pass=("peak_pass_points", lambda s: int((s > 0).sum())),
                seeds_both_any=("both_points", lambda s: int((s > 0).sum())),
                seeds_both_new=("both_new", lambda s: int((s > 0).sum())),
                seeds_both_adjacent=("both_widest_points", lambda s: int((s >= 2).sum())),
                seeds_both_j_ok=("both_j_ok_points", lambda s: int((s > 0).sum())),
                seeds_unresolved=("unresolved_points", lambda s: int((s > 0).sum())),
                seeds_near_n0=("near_n0_points", lambda s: int((s > 0).sum()))).reset_index()
    total = out.drop(columns="structure").sum().to_dict()
    total["structure"] = "合計"
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


# ---------------------------------------------------------------- 図
def figure_paths(plt, folder: str, judge: pd.DataFrame, ref: pd.DataFrame, intervals: pd.DataFrame) -> None:
    """行 = 候補、列 = (外した 10⁻⁶ の山、seed の J / J(β*))。細かい点を seed ごとの線で。両方を満たす点を印で。"""
    r = ref.set_index("log10_c").loc[FOCAL]
    structures = sorted(judge.structure.unique())
    fig, axes = plt.subplots(len(structures), 2, figsize=(13, 3.0 * len(structures)), squeeze=False)
    for row, structure in enumerate(structures):
        part = judge[judge.structure == structure]
        ax_p, ax_j = axes[row]
        for seed, s in part.groupby("seed"):
            s = s.sort_values("fine_index")
            breaks = np.flatnonzero(np.diff(s.fine_index.values) > 1) + 1      # 区間の切れ目では線を切る
            for seg in np.split(np.arange(len(s)), breaks):
                piece = s.iloc[seg]
                ax_p.plot(piece.log10_beta, piece.held_peak.clip(-1, 6), lw=0.6, alpha=0.7)
                ax_j.plot(piece.log10_beta, piece.j_ratio.clip(0, 50), lw=0.6, alpha=0.7)
            b = s[s[f"both_{SACRIFICE}"]]
            ax_p.scatter(b.log10_beta, b.held_peak, s=12, c="k", zorder=3)
            ax_j.scatter(b.log10_beta, b.j_ratio.clip(0, 50), s=12, c="k", zorder=3)
        ax_p.axhspan(r.band_low, r.band_high, color="0.85", zorder=0)
        ax_p.set_ylim(-1, 6)
        ax_j.axhline(J_FACTOR, color="0.5", ls="--", lw=0.8)
        ax_j.set_yscale("log")
        ax_p.set_title(f"{structure}：外した 10⁻⁶ の山（灰帯 = 参照帯、黒点 = 両方を満たす。−1〜6 で切る）", fontsize=9)
        ax_j.set_title(f"{structure}：seed の J / J(β*)（破線 = {J_FACTOR}。50 で切る）", fontsize=9)
        for ax in (ax_p, ax_j):
            ax.set_xlabel("log10 β")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "fine_paths.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def main():
    plan = vsa.load_plan_checked()
    coarse, a_floor, seeds = list(plan["betas"]), float(plan["a_floor"]), plan["selection_seeds"]
    if not np.allclose(np.log10(coarse), LOG_BETA0 + 0.5 * np.arange(len(coarse)), rtol=0, atol=1e-12):
        raise ValueError("β の格子が 10^(−12 + 0.5 i) でない")
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(a_floor, voltage, log10_c)
    corrected = vm.baseline_correct(voltage)
    targets = {c: corrected[log10_c == c].mean(0) for c in CONC}
    ref = bt.references(corrected, log10_c, {"R_end": targets, "R600": targets}, a_floor)
    source_judge = pd.read_csv(os.path.join(SOURCE, "judgments.csv"))
    source_long = pd.read_csv(os.path.join(SOURCE, "long_table.csv"))
    saved_ref = pd.read_csv(os.path.join(SOURCE, "references.csv"))
    if not np.allclose(saved_ref[["observed_peak", "band_low", "band_high", "zero_n0_R_end"]].values,
                       ref[["observed_peak", "band_low", "band_high", "zero_n0_R_end"]].values, rtol=1e-12, atol=0):
        raise ValueError("参照帯が 051654 と一致しない")
    cands = {c["structure"]: c for c in vsa.candidates() if c["series"] == "current"}
    intervals = select_intervals(source_judge)
    with run_folder("v_beta_fine_grid", "β 格子の局所的な細分化（100 等分）による両立領域の取りこぼしの点検（docs/v_beta_fine_grid_plan.md 第 3 版）") as folder:
        points = {key: fine_indices(part) for key, part in intervals.groupby(["structure", "seed"])}
        n_new = sum(sum(1 for L in idx if L % DIVISIONS) for idx in points.values())
        intervals.to_csv(os.path.join(folder, "intervals.csv"), index=False)
        json.dump(dict(n_intervals=len(intervals), n_pairs=len(points), n_new_points=n_new,
                       n_points_total=sum(len(v) for v in points.values()),
                       by_rule={r: int(intervals.rules.str.contains(r).sum()) for r in ["class_change", "in_endpoint", "makes_change", "n0_change"]},
                       makes_endpoint_intervals=int(intervals.makes_endpoint.sum())),
                  open(os.path.join(folder, "intervals_summary.json"), "w"), indent=1)
        print(f"区間 {len(intervals)}、組 {len(points)}、新しい点 {n_new}（計算の前に保存した）", flush=True)
        frames = []
        for k, ((structure, seed), idx) in enumerate(sorted(points.items())):
            frames.append(run_pair(cands[structure], int(seed), idx, fine_betas(idx, coarse), corrected, log10_c, targets, a_floor))
            if (k + 1) % 10 == 0:
                print(f"組 {k + 1}/{len(points)}", flush=True)
        fine = pd.concat(frames, ignore_index=True)
        check = check_against_source(fine, source_long)
        check.to_csv(os.path.join(folder, "check_051654.csv"), index=False)
        print(f"051654 との照合 OK：{check.iloc[0].to_dict()}", flush=True)
        judge = judge_fine(fine, source_judge, ref)
        judge = judge.sort_values(["structure", "seed", "fine_index"]).reset_index(drop=True)
        judge["unresolved"] = pd.concat([unresolved_flags(p) for _, p in judge.groupby(["structure", "seed"])]).sort_index()
        pairs = pair_summary(judge)
        cand_table = candidate_table(pairs)
        fine.to_csv(os.path.join(folder, "fine_long.csv.gz"), index=False)
        judge.to_csv(os.path.join(folder, "fine_judgments.csv"), index=False)
        pairs.to_csv(os.path.join(folder, "pair_summary.csv"), index=False)
        cand_table.to_csv(os.path.join(folder, "candidate_summary.csv"), index=False)
        figure_paths(_pyplot(), folder, judge, ref, intervals)
        json.dump(dict(plan="docs/v_beta_fine_grid_plan.md 第 3 版", source=SOURCE, divisions=DIVISIONS, step_decades=STEP, seeds=seeds,
                       sacrifice=SACRIFICE, j_factor=J_FACTOR, near=NEAR, a_floor=a_floor),
                  open(os.path.join(folder, "config.json"), "w"), indent=1)
        print(cand_table.to_string())
        print(folder)


if __name__ == "__main__":
    main()
