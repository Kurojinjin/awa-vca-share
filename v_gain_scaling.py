"""倍率だけを変えたときの、ピーク適合と保持予測の対応（計画：docs/v_gain_scaling_plan.md 第 2 版）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_gain_scaling.py

データ：train 48 記録の V（基準補正、平滑化なし）。10⁻⁷ は読まない。目標は R_end（学習の行と窓は 200〜549）。
候補：current の代表 5 件 × 選択用 seed 10 個。行列は作り直さない（同じ seed で倍率だけを変える。make_matrices の一様乱数の幅）。
設定：k は元の値に対する倍数。入力だけ（5 件 × k = 0.25, 0.5, 2, 4）、層間だけ（二段 3 件 × 同じ k）、両方（二段 3 件 × k = 0.5, 2, 4）、元（k = 1）。
β：35 点の格子すべて。判定は 051654 と同じ規則。分母は 2 つ（元の基盤：k = 1・元の β*、その倍率：同じ k・β*_k）。
BLAS は 1 スレッドに固定する（051654 との照合のため）。プロセスを並列にする。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import v_aligned_target as at
import v_beta_tradeoff as bt
import v_metrics as vm
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca import data, reservoir, single_reservoir
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import DENSITY, SPECTRAL_RADIUS, STRUCTURES, raw_states, readout_features
from awa_vca.plot import _pyplot

SOURCE = "results/2026-11-19/v_beta_tradeoff/051654"
FOCAL = -6.0
CONC = bt.CONC
ROWS, WINDOW_END = bt.TARGETS["R_end"]
FACTORS = [0.25, 0.5, 2.0, 4.0]
BOTH_FACTORS = [0.5, 2.0, 4.0]
SACRIFICE = bt.SACRIFICE
J_FACTOR = 1.2
SATURATION = 2.0                 # tanh の前の値の絶対値がこれを超えたら飽和とみなす
STIM = slice(200, 400)
MATRIX_RTOL = 1e-12
CHECK_RTOL = 1e-8
WORKERS = 16


# ---------------------------------------------------------------- 設定
def settings(cands: list) -> list:
    """(axis, structure, k_input, k_inter) のリスト。"""
    out = [("base", c["structure"], 1.0, 1.0) for c in cands]
    out += [("input", c["structure"], k, 1.0) for c in cands for k in FACTORS]
    two = [c["structure"] for c in cands if STRUCTURES[c["structure"]][0] != "single"]
    out += [("inter", s, 1.0, k) for s in two for k in FACTORS]
    out += [("both", s, k, k) for s in two for k in BOTH_FACTORS]
    return out


def scaled_params(params: dict, k_input: float, k_inter: float) -> dict:
    p = dict(params)
    p["input_scale"] = params["input_scale"] * k_input
    if "inter_scale" in params:
        p["inter_scale"] = params["inter_scale"] * k_inter
    return p


def matrices(kind: str, n_nodes: int, params: dict, seed: int) -> dict:
    if kind == "single":
        return single_reservoir.make_matrices(seed, n_nodes, DENSITY, SPECTRAL_RADIUS, params["input_scale"])
    return reservoir.make_matrices(seed, n_nodes, n_nodes, DENSITY, SPECTRAL_RADIUS, params["input_scale"], params["inter_scale"])


def check_matrices(kind: str, n_nodes: int, params: dict, k_input: float, k_inter: float, seed: int) -> float:
    """倍率 k·s で作った行列と、元の行列の k 倍の、最大の相対差。外れれば止める。"""
    base = matrices(kind, n_nodes, params, seed)
    new = matrices(kind, n_nodes, scaled_params(params, k_input, k_inter), seed)
    scale = {"Win": k_input, "WVS": k_inter}
    worst = 0.0
    for key, value in base.items():
        expected = value * scale.get(key, 1.0)
        rel = np.max(np.abs(new[key] - expected)) / np.max(np.abs(expected))
        worst = max(worst, float(rel))
    if worst > MATRIX_RTOL:
        raise ValueError(f"倍率だけを変えた行列が元の k 倍にならない: {worst}")
    return worst


def saturation(kind: str, m: dict, raw: tuple, c: float) -> dict:
    """刺激中（200〜399）の、tanh の前の値の絶対値が SATURATION を超える割合と、状態のユニットごとの SD（200〜599）の平均。層ごと。"""
    u = data.stimulus(c)
    if kind == "single":
        x = raw[0]
        prev = np.vstack([np.zeros(x.shape[1]), x[:-1]])
        pre = {"x": prev @ m["W"].T + np.outer(u, m["Win"])}
        states = {"x": x}
    else:
        xs, xv = raw
        prev_s = np.vstack([np.zeros(xs.shape[1]), xs[:-1]])
        prev_v = np.vstack([np.zeros(xv.shape[1]), xv[:-1]])
        pre = {"S": prev_s @ m["WS"].T + np.outer(u, m["Win"]), "V": prev_v @ m["WV"].T + xs @ m["WVS"].T}
        states = {"S": xs, "V": xv}
    out = {}
    for layer in pre:
        out[f"sat_{layer}"] = float(np.mean(np.abs(pre[layer][STIM]) > SATURATION))
        out[f"sd_{layer}"] = float(np.mean(np.std(states[layer][200:600], axis=0)))
    return out


# ---------------------------------------------------------------- 1 設定 × 1 seed
def run_task(task: tuple) -> tuple:
    (axis, structure, k_input, k_inter), cand, seed, corrected, log10_c, targets, betas, a_floor = task
    kind, n_nodes = STRUCTURES[structure]
    rel = check_matrices(kind, n_nodes, cand["params"], k_input, k_inter, seed)
    params = scaled_params(cand["params"], k_input, k_inter)
    raw = raw_states(kind, n_nodes, params, seed, CONC)
    m = matrices(kind, n_nodes, params, seed)
    states = {c: readout_features(kind, r) for c, r in raw.items()}
    sat = pd.DataFrame([dict(axis=axis, structure=structure, k_input=k_input, k_inter=k_inter, seed=seed, log10_c=c,
                             **saturation(kind, m, raw[c], c)) for c in CONC])
    frames = []
    for scheme in bt.SCHEMES:
        train_conc = CONC if scheme == "insample" else [c for c in CONC if f"held{c:+.0f}" != scheme]
        w, df = bt.fit(states, corrected, log10_c, ROWS, train_conc, betas)
        norm = np.linalg.norm(w, axis=1)
        for c in CONC:
            pred = states[c] @ w.T
            scores = at.fold_scores(pred[:, :, None].transpose(1, 0, 2), targets[c][None], WINDOW_END, a_floor)
            feats = bt.wave_features(pred.T, WINDOW_END)
            role = "insample" if scheme == "insample" else ("held" if c not in train_conc else "train")
            frames.append(pd.DataFrame(dict(axis=axis, structure=structure, k_input=k_input, k_inter=k_inter, seed=seed, scheme=scheme,
                                            log10_c=c, role=role, beta_index=np.arange(len(betas)), beta=betas,
                                            n0=scores["nrmse"][:, 0], coef_norm=norm, df=df, **feats)))
    return pd.concat(frames, ignore_index=True), sat, rel


def check_base(long: pd.DataFrame, source_long: pd.DataFrame) -> pd.DataFrame:
    """k = 1 を 051654（R_end・current）と照合する。外れれば止める。"""
    mine = long[long.axis == "base"]
    src = source_long[(source_long.target == "R_end") & (source_long.series == "current")]
    keys = ["structure", "seed", "scheme", "log10_c", "beta_index"]
    both = mine.merge(src[keys + ["peak", "n0"]], on=keys, how="left", suffixes=("", "_src"))
    if both.peak_src.isna().any() or len(both) != len(src):
        raise ValueError("051654 の表と行が対応しない")
    rel_peak = np.abs(both.peak - both.peak_src) / np.abs(both.peak_src)
    rel_n0 = np.abs(both.n0 - both.n0_src) / both.n0_src
    summary = pd.DataFrame([dict(rows=len(both), max_rel_peak=float(rel_peak.max()), max_rel_n0=float(rel_n0.max()), rtol=CHECK_RTOL)])
    if rel_peak.max() > CHECK_RTOL or rel_n0.max() > CHECK_RTOL:
        raise ValueError(f"051654 を再現しない: 山 {rel_peak.max()}、N0 {rel_n0.max()}")
    return summary


# ---------------------------------------------------------------- 判定
SETTING = ["axis", "structure", "k_input", "k_inter"]


def beta_star_k(long: pd.DataFrame) -> pd.DataFrame:
    """設定ごとの β*_k（LOCO の J_N = 外した濃度の N0 の seed・fold 平均の最小。同値は大きい β）。診断用の参照値。"""
    j = long[long.role == "held"].groupby(SETTING + ["beta_index"]).n0.mean().reset_index(name="j_n")
    rows = []
    for key, part in j.groupby(SETTING):
        best = int(part[part.j_n == part.j_n.min()].beta_index.max())
        rows.append(dict(zip(SETTING, key), beta_star_k=best, j_n_star_k=float(part.j_n.min())))
    return pd.DataFrame(rows)


def judge(long: pd.DataFrame, ref: pd.DataFrame, star_orig: dict, star_k: pd.DataFrame) -> pd.DataFrame:
    """設定 × seed × β の判定（10⁻⁶）。分母は元の基盤（k = 1、元の β*）と、その倍率（同じ k、β*_k）。"""
    r = ref.set_index("log10_c")
    keys = SETTING + ["seed", "beta_index"]
    ins = long[long.role == "insample"].pivot_table(index=keys, columns="log10_c", values="n0")
    ins_peak = long[(long.role == "insample") & (long.log10_c == FOCAL)].set_index(keys)
    held = long[(long.role == "held") & (long.log10_c == FOCAL)].set_index(keys)
    j = long[long.role == "held"].groupby(keys).n0.mean()
    out = held[["beta", "peak", "n0", "df", "coef_norm", "nonfinite", "window_min", "window_max_abs"]].add_prefix("held_").rename(
        columns={"held_beta": "beta"})
    out["insample_peak"] = ins_peak.peak
    out["insample_df"] = ins_peak.df
    out["j_seed"] = j
    for k in CONC:
        out[f"insample_n0{k:+.0f}"] = ins[k]
    out = out.reset_index()
    out["beta_star_orig"] = out.structure.map(star_orig)
    out = out.merge(star_k[SETTING + ["beta_star_k"]], on=SETTING)
    base = out[out.axis == "base"].set_index(["structure", "seed", "beta_index"])
    own = out.set_index(SETTING + ["seed", "beta_index"])
    others = [k for k in CONC if k != FOCAL]
    base_idx = list(zip(out.structure, out.seed, out.beta_star_orig))
    own_idx = list(zip(out.axis, out.structure, out.k_input, out.k_inter, out.seed, out.beta_star_k))
    out["j_base"] = base.loc[base_idx, "j_seed"].values
    out["j_own"] = own.loc[own_idx, "j_seed"].values
    ratio_base = np.column_stack([out[f"insample_n0{k:+.0f}"].values / base.loc[base_idx, f"insample_n0{k:+.0f}"].values for k in others])
    ratio_own = np.column_stack([out[f"insample_n0{k:+.0f}"].values / own.loc[own_idx, f"insample_n0{k:+.0f}"].values for k in others])
    out["worst_ratio_base"] = ratio_base.max(axis=1)
    out["worst_ratio_own"] = ratio_own.max(axis=1)
    out["zero_n0"] = float(r.loc[FOCAL, "zero_n0_R_end"])
    out["insample_peak_class"] = bt.classify(pd.Series(out.insample_peak.values, index=[FOCAL] * len(out)), r).values
    out["held_peak_class"] = bt.classify(pd.Series(out.held_peak.values, index=[FOCAL] * len(out)), r).values
    out["held_large_over"] = out.held_peak > bt.LARGE_OVER * r.loc[FOCAL, "observed_peak"]
    out["makes_base"] = (out.insample_peak_class == "in") & (out.worst_ratio_base <= SACRIFICE)
    out["makes_own"] = (out.insample_peak_class == "in") & (out.worst_ratio_own <= SACRIFICE)
    out["held_ok"] = (out.held_peak_class == "in") & (out.held_n0 < out.zero_n0) & ~out.held_nonfinite
    out["both_base"] = out.makes_base & out.held_ok
    out["both_own"] = out.makes_own & out.held_ok
    out["j_ratio_base"] = out.j_seed / out.j_base
    out["j_ratio_own"] = out.j_seed / out.j_own
    out["j_ok_base"] = out.j_seed <= J_FACTOR * out.j_base
    return out


def fixed_points(jd: pd.DataFrame) -> pd.DataFrame:
    """設定 × seed の、3 つの参照の β（元の β*、β*_k、df を対応させた β）での値。"""
    rows = []
    base_df = jd[(jd.axis == "base") & (jd.beta_index == jd.beta_star_orig)].set_index(["structure", "seed"]).held_df
    for key, part in jd.groupby(SETTING + ["seed"]):
        structure, seed = key[1], key[4]
        ref_df = float(base_df.loc[(structure, seed)])
        matched = int(part.beta_index.values[np.argmin(np.abs(part.held_df.values - ref_df))])
        for name, b in [("orig_star", int(part.beta_star_orig.iloc[0])), ("own_star", int(part.beta_star_k.iloc[0])), ("df_matched", matched)]:
            p = part[part.beta_index == b].iloc[0]
            rows.append(dict(zip(SETTING + ["seed"], key), reference=name, beta_index=b, ref_held_df=ref_df, held_df=p.held_df,
                             df_diff=p.held_df - ref_df, insample_peak=p.insample_peak, insample_peak_class=p.insample_peak_class,
                             held_peak=p.held_peak, held_peak_class=p.held_peak_class, held_n0=p.held_n0, held_ok=p.held_ok,
                             held_large_over=p.held_large_over, held_window_min=p.held_window_min, j_seed=p.j_seed,
                             j_ratio_base=p.j_ratio_base, worst_ratio_base=p.worst_ratio_base, makes_base=p.makes_base,
                             makes_own=p.makes_own, both_base=p.both_base, both_own=p.both_own))
    return pd.DataFrame(rows)


def jump_seeds(part: pd.DataFrame) -> bool:
    cls = part.sort_values("beta_index").held_peak_class.values
    return any({cls[i], cls[i + 1]} == {"under", "over"} for i in range(len(cls) - 1))


def setting_summary(jd: pd.DataFrame, fixed: pd.DataFrame, sat: pd.DataFrame) -> pd.DataFrame:
    """設定ごとの seed の数（各 10）と、補助の量。"""
    rows = []
    for key, part in jd.groupby(SETTING):
        by_seed = part.groupby("seed")
        f = fixed[(fixed[SETTING] == pd.Series(key, index=SETTING)).all(axis=1)]
        s = sat[(sat[SETTING] == pd.Series(key, index=SETTING)).all(axis=1)]
        at_orig = f[f.reference == "orig_star"]
        at_df = f[f.reference == "df_matched"]
        makes = part[part.makes_base]
        row = dict(zip(SETTING, key), n_seeds=part.seed.nunique(), beta_star_k=int(part.beta_star_k.iloc[0]),
                   beta_star_orig=int(part.beta_star_orig.iloc[0]),
                   j_n_star_k=float(part[part.beta_index == part.beta_star_k].groupby("seed").j_seed.first().mean()),
                   orig_star_insample_in=int((at_orig.insample_peak_class == "in").sum()),
                   orig_star_makes_base=int(at_orig.makes_base.sum()), orig_star_held_ok=int(at_orig.held_ok.sum()),
                   orig_star_insample_peak_mean=float(at_orig.insample_peak.mean()), orig_star_held_peak_mean=float(at_orig.held_peak.mean()),
                   orig_star_j_ratio_base_mean=float(at_orig.j_ratio_base.mean()),
                   df_matched_insample_in=int((at_df.insample_peak_class == "in").sum()), df_matched_held_ok=int(at_df.held_ok.sum()),
                   df_matched_insample_peak_mean=float(at_df.insample_peak.mean()), df_matched_abs_df_diff_max=float(at_df.df_diff.abs().max()),
                   seeds_makes_base=int(by_seed.makes_base.any().sum()), seeds_makes_own=int(by_seed.makes_own.any().sum()),
                   seeds_held_ok=int(by_seed.held_ok.any().sum()),
                   seeds_both_base=int(by_seed.both_base.any().sum()), seeds_both_own=int(by_seed.both_own.any().sum()),
                   seeds_both_base_j_ok=int(part[part.both_base & part.j_ok_base].seed.nunique()),
                   both_base_points=int(part.both_base.sum()), both_own_points=int(part.both_own.sum()),
                   both_base_j_ratio_min=float(part[part.both_base].j_ratio_base.min()) if part.both_base.any() else np.nan,
                   seeds_jump=int(sum(jump_seeds(p) for _, p in by_seed)),
                   makes_base_points=len(makes), makes_base_held_large_over=int(makes.held_large_over.sum()),
                   makes_base_held_window_min=float(makes.held_window_min.min()) if len(makes) else np.nan,
                   held_large_over_points=int(part.held_large_over.sum()), nonfinite_points=int(part.held_nonfinite.sum()))
        for col in [c for c in s.columns if c.startswith(("sat_", "sd_"))]:
            row[f"{col}_mean"] = float(s[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 図
def figure_axis(plt, folder: str, jd: pd.DataFrame, ref: pd.DataFrame, axis: str) -> None:
    """行 = 候補、列 = (in-sample の 10⁻⁶ の山、外した 10⁻⁶ の山、J / J(元の基盤))。線 = k（seed 平均）。"""
    r = ref.set_index("log10_c").loc[FOCAL]
    part = jd[(jd.axis == axis) | (jd.axis == "base")]
    structures = sorted(jd[jd.axis == axis].structure.unique())
    fig, axes = plt.subplots(len(structures), 3, figsize=(15, 2.8 * len(structures)), squeeze=False)
    for row, structure in enumerate(structures):
        d = part[part.structure == structure]
        for key, s in d.groupby(["k_input", "k_inter"]):
            k = key[0] if axis == "input" else key[1]
            m = s.groupby("beta_index")[["insample_peak", "held_peak", "j_ratio_base"]].mean()
            lw = 2.0 if key == (1.0, 1.0) else 0.9
            axes[row, 0].plot(m.index, m.insample_peak, lw=lw, label=f"k={k:g}")
            axes[row, 1].plot(m.index, m.held_peak.clip(-2, 8), lw=lw)
            axes[row, 2].plot(m.index, m.j_ratio_base.clip(0.1, 100), lw=lw)
        b = int(d.beta_star_orig.iloc[0])
        for ax in axes[row]:
            ax.axvline(b, color="0.5", ls=":", lw=0.8)
            ax.set_xlabel("β の格子の番号")
        for ax in axes[row, :2]:
            ax.axhspan(r.band_low, r.band_high, color="0.85", zorder=0)
        axes[row, 1].set_ylim(-2, 8)
        axes[row, 2].set_yscale("log")
        axes[row, 2].axhline(J_FACTOR, color="0.5", ls="--", lw=0.8)
        axes[row, 0].set_title(f"{structure}（{axis}）：in-sample の 1e-6 の山（seed 平均）", fontsize=9)
        axes[row, 1].set_title("外した 1e-6 の山（−2〜8 で切る）", fontsize=9)
        axes[row, 2].set_title("J / J(k=1, 元の β*)（破線 1.2）", fontsize=9)
        axes[row, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"paths_{axis}.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def main():
    plan = vsa.load_plan_checked()
    betas, a_floor, seeds = list(plan["betas"]), float(plan["a_floor"]), plan["selection_seeds"]
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(a_floor, voltage, log10_c)
    corrected = vm.baseline_correct(voltage)
    targets = {c: corrected[log10_c == c].mean(0) for c in CONC}
    ref = bt.references(corrected, log10_c, {"R_end": targets, "R600": targets}, a_floor)
    source_long = pd.read_csv(os.path.join(SOURCE, "long_table.csv"))
    star = pd.read_csv(os.path.join(SOURCE, "beta_star.csv"))
    star_orig = star[star.series == "current"].set_index("structure").beta_star_index.astype(int).to_dict()
    cands = {c["structure"]: c for c in vsa.candidates() if c["series"] == "current"}
    sets = settings(list(cands.values()))
    tasks = [(s, cands[s[1]], seed, corrected, log10_c, targets, betas, a_floor) for s in sets for seed in seeds]
    print(f"設定 {len(sets)}、計算 {len(tasks)}", flush=True)
    with Pool(WORKERS) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    long = pd.concat([r[0] for r in results], ignore_index=True)
    sat = pd.concat([r[1] for r in results], ignore_index=True)
    matrix_rel = max(r[2] for r in results)
    print(f"行列の倍率の照合 OK：最大の相対差 {matrix_rel:.2e}", flush=True)
    check = check_base(long, source_long)
    print(f"051654 との照合 OK：{check.iloc[0].to_dict()}", flush=True)
    sk = beta_star_k(long)
    base_sk = sk[sk.axis == "base"].set_index("structure").beta_star_k.to_dict()
    if base_sk != star_orig:
        raise ValueError(f"k = 1 の β* が 051654 と違う: {base_sk} / {star_orig}")
    jd = judge(long, ref, star_orig, sk)
    fixed = fixed_points(jd)
    summary = setting_summary(jd, fixed, sat)
    with run_folder("v_gain_scaling", "倍率だけを変えたときのピーク適合と保持予測の対応（docs/v_gain_scaling_plan.md 第 2 版）") as folder:
        long.to_csv(os.path.join(folder, "long_table.csv.gz"), index=False)
        for name, table in dict(saturation=sat, beta_star_k=sk, judgments=jd, fixed_points=fixed, setting_summary=summary, check_051654=check).items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        plt = _pyplot()
        for axis in ["input", "inter", "both"]:
            figure_axis(plt, folder, jd, ref, axis)
        json.dump(dict(plan="docs/v_gain_scaling_plan.md 第 2 版", source=SOURCE, factors=FACTORS, both_factors=BOTH_FACTORS, seeds=seeds,
                       sacrifice=SACRIFICE, j_factor=J_FACTOR, saturation=SATURATION, matrix_max_rel=matrix_rel, a_floor=a_floor,
                       absolute_scales={s: dict(input_scale=c["params"]["input_scale"], inter_scale=c["params"].get("inter_scale")) for s, c in cands.items()}),
                  open(os.path.join(folder, "config.json"), "w"), indent=1)
        cols = SETTING + ["beta_star_k", "orig_star_insample_in", "orig_star_held_ok", "seeds_makes_base", "seeds_both_base", "seeds_both_own",
                          "seeds_both_base_j_ok", "seeds_jump", "orig_star_insample_peak_mean", "df_matched_insample_in", "sat_V_mean", "sat_x_mean"]
        print(summary[[c for c in cols if c in summary.columns]].to_string())
        print(folder)


if __name__ == "__main__":
    main()
