"""第 1 層の状態診断と、β の格子の候補（docs/structure_search_128_revision_plan.md 3・4 節）。

観測（V・Ca）、MSE、外側 held は使わない。data/recordings.csv からは、train の濃度ごとの記録の数 n_c（G_P の重み）だけを読む。

固定点（事前に固定）
  T128 系：input_scale・inter_scale ∈ SCALES、(αS, αV) ∈ LEAKS²、seed 2 つ（T128-tied・T128-both は T128 の状態から作る）
  S128・S256：input_scale ∈ SCALES、α ∈ LEAKS、seed 2 つ
  基準点：現行の範囲の対数の中点（REFERENCE）
状態は reservoir.run・single_reservoir.run と同じ式で計算し、前活性と入力の各項も返す（テストで状態の一致を確かめる）。

β の格子の規則（3 節）
  q(k, h, s, P) = tr(G_P) / d_k、G_P = Σ_{c∈P} n_c X_cᵀ X_c
  Λ_lo(k) = B_MIN / max_{s,P} q(k, h_ref, s, P)、Λ_hi(k) = B_MAX / min_{s,P} q(k, h_ref, s, P)
  β_lo = min(B_MIN, min_{k, h∈D_k, s, P} Λ_lo(k) q)、β_hi = max(B_MAX, max_{k, h∈D_k, s, P} Λ_hi(k) q)
  格子 = {10^(j/2) : j = floor(2 log10 β_lo), …, ceil(2 log10 β_hi)}
  P は内側の 2 濃度の組 6 つと外側の再適合の 3 濃度の組 4 つ。train 4 濃度は参考として保存するだけ。

出力：state_summary.csv、state_difference.csv、gram_scale.csv、beta_grid.json、REPORT.md

使い方（複製環境、スレッド 1）:
  python state_diagnostics.py --workers 8              # 本実行（結果フォルダ state_diagnostics）
  python state_diagnostics.py --workers 4 --limit 6    # 小規模の時間の確認（各系の最初の 6 点だけ。格子は参考）
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from awa_vca import data
from awa_vca.nested_selection import DENSITY, SELECTION_SEEDS, SPECTRAL_RADIUS
from awa_vca.output import run_folder
from awa_vca.reservoir import make_matrices as make_two
from awa_vca.single_reservoir import make_matrices as make_single

N_NODES = 128
SEEDS = SELECTION_SEEDS[:2]
SCALES = [0.001, 0.01, 0.1, 1.0, 3.0, 10.0]
LEAKS = [0.001, 0.01, 0.1, 1.0]
CONCENTRATIONS = [-9.0, -8.0, -6.0, -5.0]                      # train の 4 濃度（u = 1, 2, 4, 5）
WIDE = {"alpha": (0.001, 1.0), "input_scale": (0.001, 10.0), "inter_scale": (0.001, 10.0)}
RANDOM_SEED, RANDOM_COUNT = 20261120, 30
REFERENCE_SINGLE = dict(alpha=0.1, input_scale=0.1)
REFERENCE_TWO = dict(alpha_s=0.1, alpha_v=0.1, input_scale=0.1, inter_scale=math.sqrt(0.03))
WINDOWS = {"stim_early": (200, 240), "stim_late": (300, 400), "post_early": (400, 440),
           "post_late": (500, 600), "stim": (200, 400), "post": (400, 600)}       # [始め, 終わり)。位相の窓は全時間を覆わない
# 刺激前（0〜199）は状態が厳密に 0 なので集計に入れず、0 であることだけを確かめる（critic 1）
PAIRS = [(-9.0, -8.0), (-6.0, -5.0), (-9.0, -5.0)]           # u の対 (1, 2)、(4, 5)、(1, 5)
QUANTILES = [5, 25, 50, 75, 95]
SATURATION, LINEAR = 2.0, 0.1                                  # |a| > 2 を飽和、|a| < 0.1 を線形域と数える
FLAG_FRACTION, FLAG_DIFFERENCE, FLAG_SMALL = 0.9, 0.01, 1e-6   # 記述の印（除外・性能の判断に使わない）
B_MIN, B_MAX = 1e-6, 1e3
REPORT_POINTS = 40                                             # 格子の点の数がこれを超えたら報告する（切り捨てない）
# 構造 → (状態の系, 読み出しの段, 読み出し幅)
STRUCTURES = {"S128": ("S128", ("x",), 128), "S256": ("S256", ("x",), 256), "T128-tied": ("T128", ("xV",), 128),
              "T128": ("T128", ("xV",), 128), "T128-both": ("T128", ("xS", "xV"), 256)}


# ---------------------------------------------------------------- 状態と前活性
def run_single(m: dict, u: np.ndarray, alpha: float) -> dict:
    """x[k] = (1−α) x[k−1] + α tanh(a[k])、a[k] = W x[k−1] + Win u[k]。各配列 (T, n)。"""
    w, win = m["W"], m["Win"]
    x = np.zeros(w.shape[0])
    out = {key: np.empty((len(u), len(x))) for key in ("x", "a", "direct", "recurrent")}
    for k in range(len(u)):
        recurrent, direct = w @ x, win * u[k]
        a = recurrent + direct
        x = (1 - alpha) * x + alpha * np.tanh(a)
        out["x"][k], out["a"][k], out["direct"][k], out["recurrent"][k] = x, a, direct, recurrent
    return out


def run_two(m: dict, u: np.ndarray, alpha_s: float, alpha_v: float) -> dict:
    """RS：aS[k] = WS xS[k−1] + Win u[k]。RV：aV[k] = WV xV[k−1] + WVS xS[k]。各配列 (T, n)。"""
    ws, wv, win, wvs = m["WS"], m["WV"], m["Win"], m["WVS"]
    xs, xv = np.zeros(ws.shape[0]), np.zeros(wv.shape[0])
    keys = ("xS", "aS", "directS", "recurrentS", "xV", "aV", "interV", "recurrentV")
    out = {key: np.empty((len(u), len(xs))) for key in keys}
    for k in range(len(u)):
        recurrent_s, direct = ws @ xs, win * u[k]
        a_s = recurrent_s + direct
        xs = (1 - alpha_s) * xs + alpha_s * np.tanh(a_s)
        recurrent_v, inter = wv @ xv, wvs @ xs
        a_v = recurrent_v + inter
        xv = (1 - alpha_v) * xv + alpha_v * np.tanh(a_v)
        for key, value in zip(keys, (xs, a_s, direct, recurrent_s, xv, a_v, inter, recurrent_v)):
            out[key][k] = value
    return out


def simulate(family: str, params: dict, seed: int) -> dict:
    """{c: {段: dict(x, a, 入力の各項)}}。family は S128・S256・T128。"""
    result = {}
    if family == "T128":
        m = make_two(seed, N_NODES, N_NODES, DENSITY, SPECTRAL_RADIUS, params["input_scale"], params["inter_scale"])
        for c in CONCENTRATIONS:
            r = run_two(m, data.stimulus(c), params["alpha_s"], params["alpha_v"])
            result[c] = {"xS": dict(x=r["xS"], a=r["aS"], direct=r["directS"], recurrent=r["recurrentS"]),
                         "xV": dict(x=r["xV"], a=r["aV"], inter=r["interV"], recurrent=r["recurrentV"])}
        return result
    n = {"S128": 128, "S256": 256}[family]
    m = make_single(seed, n, DENSITY, SPECTRAL_RADIUS, params["input_scale"])
    for c in CONCENTRATIONS:
        result[c] = {"x": run_single(m, data.stimulus(c), params["alpha"])}
    return result


# ---------------------------------------------------------------- 集計
def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values ** 2)))


def window_summary(stage: dict, start: int, stop: int) -> dict:
    """1 つの段・1 つの濃度・1 つの窓の量。分布は (ユニット, フレーム) をまとめて数える。"""
    x, a = stage["x"][start:stop], stage["a"][start:stop]
    row = {f"rms_{key}": rms(stage[key][start:stop]) for key in ("direct", "recurrent", "inter") if key in stage}
    row.update({f"a_q{q}": float(v) for q, v in zip(QUANTILES, np.percentile(a, QUANTILES))})
    row.update(a_absmax=float(np.max(np.abs(a))), saturated=float(np.mean(np.abs(a) > SATURATION)),
               linear=float(np.mean(np.abs(a) < LINEAR)), unit_sd=float(np.mean(np.std(x, axis=0))),
               mean_abs_x=float(np.mean(np.abs(x))))
    drive = stage["direct"] if "direct" in stage else stage["inter"]          # 段に外から入る項（RS・単一は直接の入力、RV は段の間の入力）
    drive_rms = rms(drive[start:stop])
    row["unit_sd_relative"] = row["unit_sd"] / drive_rms if drive_rms > 0 else float("nan")   # 相対の大きさ（critic 6、記録だけ）
    return row


def persistence(stage: dict) -> float:
    """刺激後の後半の平均 |x| ÷ 刺激の後半の平均 |x|。分母が 0 なら NaN（未定義として記録する）。"""
    late, post = np.mean(np.abs(stage["x"][300:400])), np.mean(np.abs(stage["x"][500:600]))
    return float(post / late) if late > 0 else float("nan")


def difference_ratio(x1: np.ndarray, x2: np.ndarray) -> float:
    """r = sqrt(mean_t ‖x1 − x2‖²) ÷ 平均(sqrt(mean_t ‖x1‖²), sqrt(mean_t ‖x2‖²))。分母が 0 なら NaN（未定義）。"""
    norm = lambda x: math.sqrt(float(np.mean(np.sum(x ** 2, axis=1))))
    denominator = (norm(x1) + norm(x2)) / 2
    return norm(x1 - x2) / denominator if denominator > 0 else float("nan")


def linear_ratio(c1: float, c2: float) -> float:
    """線形域（x ∝ u）での r の理論値 |u1 − u2| ÷ ((u1 + u2)/2)（critic 5）。"""
    u1, u2 = c1 + 10.0, c2 + 10.0
    return abs(u1 - u2) / ((u1 + u2) / 2)


def concentration_sets() -> dict:
    """名前 → 濃度の組 P。内側の 2 濃度の組 6 つ、外側の再適合の 3 濃度の組 4 つ、train 4 濃度（参考）。"""
    sets = {f"pair{a:g}{b:g}": [a, b] for a, b in itertools.combinations(CONCENTRATIONS, 2)}
    sets.update({f"refit_without{o:g}": [c for c in CONCENTRATIONS if c != o] for o in CONCENTRATIONS})
    sets["train4"] = list(CONCENTRATIONS)
    return sets


def gram_rows(states: dict, structure: str, counts: dict) -> list:
    """構造の読み出しの状態で、組 P ごとの q = tr(G_P)/d と G_P の最小・最大の固有値。"""
    _, stages, width = STRUCTURES[structure]
    products = {c: (lambda x: x.T @ x)(np.hstack([states[c][s]["x"] for s in stages])) for c in CONCENTRATIONS}
    rows = []
    for name, members in concentration_sets().items():
        g = sum(counts[c] * products[c] for c in members)
        eig = np.linalg.eigvalsh(g)
        row = dict(structure=structure, set=name, set_kind=name.rstrip("0123456789-.").replace("without", ""),
                   q=float(np.trace(g) / width), eig_min=float(eig[0]), eig_median=float(np.median(eig)), eig_max=float(eig[-1]),
                   rank_1e12=int((eig > 1e-12 * eig[-1]).sum()))                    # G の固有値による数値的な実効のランク（指定の閾値での数。原因は断定しない）
        for i, stage in enumerate(stages):                                    # 段のブロックごとの q（critic 7。both で xS と xV を分ける）
            block = slice(i * N_NODES if structure == "T128-both" else 0, (i + 1) * N_NODES if structure == "T128-both" else width)
            row[f"q_{stage}"] = float(np.trace(g[block, block]) / (block.stop - block.start))
        rows.append(row)
    return rows


def structures_of(family: str, params: dict) -> list:
    if family != "T128":
        return [family]
    tied = params["alpha_s"] == params["alpha_v"]
    return (["T128-tied"] if tied else []) + ["T128", "T128-both"]


def diagnose(task: tuple) -> dict:
    """1 つの (系, 点, seed) の全部の表の行。"""
    family, params, seed, kind, counts = task
    start = time.perf_counter()
    states = simulate(family, params, seed)
    key = dict(family=family, seed=seed, point_kind=kind, is_reference=kind == "reference", alpha_s=params.get("alpha_s", params.get("alpha")),
               alpha_v=params.get("alpha_v", float("nan")), input_scale=params["input_scale"],
               inter_scale=params.get("inter_scale", float("nan")))
    summary, difference = [], []
    for stage in states[CONCENTRATIONS[0]]:
        if not all(np.all(states[c][stage]["x"][:200] == 0) for c in CONCENTRATIONS):
            raise ValueError(f"刺激前の状態が 0 でない：{key}")
        for c in CONCENTRATIONS:
            for window, (a, b) in WINDOWS.items():
                summary.append(dict(key, stage=stage, log10_c=c, window=window, **window_summary(states[c][stage], a, b),
                                    persistence=persistence(states[c][stage])))
        for window in ("stim", "post"):
            a, b = WINDOWS[window]
            for c1, c2 in PAIRS:
                ratio = difference_ratio(states[c1][stage]["x"][a:b], states[c2][stage]["x"][a:b])
                difference.append(dict(key, stage=stage, window=window, pair=f"{c1:g}/{c2:g}", ratio=ratio,
                                       linear_ratio=linear_ratio(c1, c2), ratio_to_linear=ratio / linear_ratio(c1, c2)))
    gram = [dict(key, **row) for s in structures_of(family, params) for row in gram_rows(states, s, counts)]
    return dict(summary=summary, difference=difference, gram=gram, seconds=time.perf_counter() - start)


# ---------------------------------------------------------------- 点と格子
def fixed_points(limit: int = None) -> list:
    """(系, params, 点の種類 grid・reference・random) の一覧。limit は各系の最初の limit 点だけ（小規模の確認用）。"""
    two = [dict(alpha_s=a, alpha_v=b, input_scale=s, inter_scale=t) for a in LEAKS for b in LEAKS for s in SCALES for t in SCALES]
    single = [dict(alpha=a, input_scale=s) for a in LEAKS for s in SCALES]
    points = [("T128", p, "grid") for p in two[:limit]]
    points += [(f, p, "grid") for f in ("S128", "S256") for p in single[:limit]]
    points += [("T128", REFERENCE_TWO, "reference"), ("S128", REFERENCE_SINGLE, "reference"), ("S256", REFERENCE_SINGLE, "reference")]
    return points + random_points()[:None if limit is None else 4 * limit]


def random_points() -> list:
    """広域の範囲から対数一様に抜いた点（critic 11）。抽出の seed は RANDOM_SEED に固定。
    T128（αS・αV を別々に）30 点、T128 の αS = αV（tied）30 点、S128 30 点、S256 30 点。"""
    rng = np.random.default_rng(RANDOM_SEED)
    log_uniform = lambda lo, hi: float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
    points = []
    for _ in range(RANDOM_COUNT):
        points.append(("T128", dict(alpha_s=log_uniform(*WIDE["alpha"]), alpha_v=log_uniform(*WIDE["alpha"]),
                                    input_scale=log_uniform(*WIDE["input_scale"]), inter_scale=log_uniform(*WIDE["inter_scale"])), "random"))
    for _ in range(RANDOM_COUNT):
        alpha = log_uniform(*WIDE["alpha"])
        points.append(("T128", dict(alpha_s=alpha, alpha_v=alpha, input_scale=log_uniform(*WIDE["input_scale"]),
                                    inter_scale=log_uniform(*WIDE["inter_scale"])), "random"))
    for family in ("S128", "S256"):
        for _ in range(RANDOM_COUNT):
            points.append((family, dict(alpha=log_uniform(*WIDE["alpha"]), input_scale=log_uniform(*WIDE["input_scale"])), "random"))
    return points


def beta_grid(gram: pd.DataFrame) -> dict:
    """3 節の規則。q = 0 の行は未定義として除き、数を返す。"""
    rule = gram[gram.set_kind != "train"]
    undefined = rule[~(rule.q > 0)]
    rule = rule[rule.q > 0]
    per_structure = {}
    for structure, table in rule.groupby("structure"):
        reference = table[table.is_reference]
        if reference.empty:
            raise ValueError(f"{structure}: 基準点が無い")
        lam_lo, lam_hi = B_MIN / reference.q.max(), B_MAX / reference.q.min()
        per_structure[structure] = dict(q_ref_min=float(reference.q.min()), q_ref_max=float(reference.q.max()),
                                        lambda_lo=lam_lo, lambda_hi=lam_hi, beta_lo=float(lam_lo * table.q.min()),
                                        beta_hi=float(lam_hi * table.q.max()), q_min=float(table.q.min()),
                                        q_max=float(table.q.max()), n_rows=int(len(table)))
    beta_lo = min([B_MIN] + [v["beta_lo"] for v in per_structure.values()])
    beta_hi = max([B_MAX] + [v["beta_hi"] for v in per_structure.values()])
    j_lo, j_hi = math.floor(2 * math.log10(beta_lo)), math.ceil(2 * math.log10(beta_hi))
    grid = [10 ** (j / 2) for j in range(j_lo, j_hi + 1)]
    grid_hash = hashlib.sha256(json.dumps(grid).encode()).hexdigest()       # 格子の凍結の記録（critic 4）
    return dict(rule="docs/structure_search_128_revision_plan.md 3 節", grid_sha256=grid_hash, b_min=B_MIN, b_max=B_MAX, per_structure=per_structure,
                beta_lo=beta_lo, beta_hi=beta_hi, j_lo=j_lo, j_hi=j_hi, n_points=len(grid), grid=grid,
                exceeds_report_points=len(grid) > REPORT_POINTS, undefined_q_rows=int(len(undefined)))


def train_counts() -> dict:
    """data/recordings.csv の train の濃度ごとの記録の数（観測の値は読まない）。"""
    recordings = data.load_recordings("data/recordings.csv")
    counts = recordings[recordings.role == "train"].groupby("log10_concentration").size()
    if sorted(counts.index) != CONCENTRATIONS:
        raise ValueError(f"train の濃度が {CONCENTRATIONS} でない：{sorted(counts.index)}")
    return {float(c): int(n) for c, n in counts.items()}


def flags(summary: pd.DataFrame, difference: pd.DataFrame) -> pd.DataFrame:
    """記述の印（4 節）。刺激中の窓で 4 濃度を合わせた割合（窓・ユニットの数は濃度で同じなので、濃度の平均）。"""
    keys = ["family", "seed", "point_kind", "is_reference", "alpha_s", "alpha_v", "input_scale", "inter_scale", "stage"]
    stim = summary[summary.window == "stim"].groupby(keys, dropna=False)
    table = stim.agg(saturated=("saturated", "mean"), linear=("linear", "mean"), unit_sd_min=("unit_sd", "min")).reset_index()
    r45 = difference[(difference.window == "stim") & (difference.pair == "-6/-5")][keys + ["ratio"]]
    table = table.merge(r45.rename(columns={"ratio": "ratio_45"}), on=keys, how="left")
    table["flag_saturated"] = table.saturated > FLAG_FRACTION
    table["flag_linear"] = table.linear > FLAG_FRACTION
    table["flag_small_difference"] = table.ratio_45 < FLAG_DIFFERENCE        # NaN（未定義）は False になる。未定義の数は別に数える
    table["ratio_45_undefined"] = table.ratio_45.isna()
    table["flag_small_state"] = table.unit_sd_min < FLAG_SMALL
    return table


def write_report(folder: str, grid: dict, gram: pd.DataFrame, flag_table: pd.DataFrame, seconds: list, limit, workers: int, wall: float) -> None:
    lines = [f"# 状態診断と β の格子の候補（{'小規模の確認' if limit else '本実行'}）", "",
             "規則と定義：`docs/structure_search_128_revision_plan.md` 3・4 節。観測（V・Ca）、MSE、外側 held は使っていない。"
             "`data/recordings.csv` からは train の濃度ごとの記録の数だけを読んだ。", "",
             f"- 点 × seed の数：{len(seconds)}（limit = {limit}）、並列 {workers}、実時間 {wall:.1f} s、"
             f"1 件あたり平均 {np.mean(seconds):.2f} s（最大 {np.max(seconds):.2f} s）", "",
             "## β の格子の候補", "",
             f"- β_lo = {grid['beta_lo']:.3g}、β_hi = {grid['beta_hi']:.3g} → 0.5 桁刻みで 10^({grid['j_lo']}/2)〜10^({grid['j_hi']}/2)、"
             f"**{grid['n_points']} 点**（{REPORT_POINTS} を超えるか：{grid['exceeds_report_points']}）",
             f"- q = 0 で未定義として除いた行：{grid['undefined_q_rows']}", "",
             "| 構造 | q_ref の最小・最大 | Λ_lo・Λ_hi | 診断点の q の最小・最大 | β_lo(k)・β_hi(k) |", "|---|---|---|---|---|"]
    for k, v in grid["per_structure"].items():
        lines.append(f"| {k} | {v['q_ref_min']:.3g}・{v['q_ref_max']:.3g} | {v['lambda_lo']:.3g}・{v['lambda_hi']:.3g} | "
                     f"{v['q_min']:.3g}・{v['q_max']:.3g} | {v['beta_lo']:.3g}・{v['beta_hi']:.3g} |")
    lines += ["", "- この規則は、tr(G)/d の尺度で正則化の強さをそろえるだけで、実効の正則化の一致は保証しない。",
              f"- 格子の sha256：{grid['grid_sha256']}", "",
              "## q = tr(G)/d と、G の固有値の中央値の比（critic 2。規則には使わない）", "",
              "| 構造 | 点の種類 | 行数 | q / 中央値 の 5・50・95 % 点 | 中央値が 0 以下の行 | G の固有値による数値的な実効のランク（μ > 1e−12·μ_max）の最小・中央値・最大 |", "|---|---|---|---|---|---|"]
    for (k, kind), t in gram[gram.set_kind != "train"].groupby(["structure", "point_kind"]):
        positive = t[t.eig_median > 0]
        ratio = positive.q / positive.eig_median
        quantiles = "・".join(f"{v:.3g}" for v in np.percentile(ratio, [5, 50, 95])) if len(ratio) else "—"
        lines.append(f"| {k} | {kind} | {len(t)} | {quantiles} | {int((t.eig_median <= 0).sum())} | "
                     f"{int(t.rank_1e12.min())}・{int(t.rank_1e12.median())}・{int(t.rank_1e12.max())} |")
    lines += ["",
              "", "## 記述の印の数（点 × seed × 段。除外・性能の判断に使わない）", "",
              "| 系 | 段 | 件数 | 飽和 | ほぼ線形 | 状態差比 r(4,5) < 0.01 | r(4,5) 未定義 | 状態が小さい |", "|---|---|---|---|---|---|---|---|"]
    for (family, stage), t in flag_table.groupby(["family", "stage"]):
        lines.append(f"| {family} | {stage} | {len(t)} | {int(t.flag_saturated.sum())} | {int(t.flag_linear.sum())} | "
                     f"{int(t.flag_small_difference.sum())} | {int(t.ratio_45_undefined.sum())} | {int(t.flag_small_state.sum())} |")
    lines += ["", "表：`state_summary.csv`（点 × seed × 段 × 濃度 × 窓）、`state_difference.csv`、`gram_scale.csv`、`flags.csv`、`beta_grid.json`。",
              "位相の窓は全時間を覆わない（240〜299、440〜499 は全体の窓 stim・post にだけ入る）。"]
    open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main(workers: int, limit) -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"{name}=1 で実行する（並列はプロセスで分ける）")
    counts = train_counts()
    tasks = [(f, p, s, kind, counts) for f, p, kind in fixed_points(limit) for s in SEEDS]
    name = "state_diagnostics_smoke" if limit else "state_diagnostics"
    with run_folder(name, f"128 ノードの状態診断と β の格子の候補（観測を使わない。点 × seed {len(tasks)}、limit {limit}）") as folder:
        start = time.perf_counter()
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(diagnose, tasks, chunksize=4))
        wall = time.perf_counter() - start
        summary = pd.DataFrame([r for res in results for r in res["summary"]])
        difference = pd.DataFrame([r for res in results for r in res["difference"]])
        gram = pd.DataFrame([r for res in results for r in res["gram"]])
        flag_table = flags(summary, difference)
        grid = beta_grid(gram)
        summary.to_csv(os.path.join(folder, "state_summary.csv"), index=False)
        difference.to_csv(os.path.join(folder, "state_difference.csv"), index=False)
        gram.to_csv(os.path.join(folder, "gram_scale.csv"), index=False)
        flag_table.to_csv(os.path.join(folder, "flags.csv"), index=False)
        json.dump(dict(grid, train_counts={str(k): v for k, v in counts.items()}, seeds=SEEDS, scales=SCALES, leaks=LEAKS,
                       reference_single=REFERENCE_SINGLE, reference_two=REFERENCE_TWO, limit=limit, workers=workers,
                       wall_seconds=wall), open(os.path.join(folder, "beta_grid.json"), "w"), indent=1)
        write_report(folder, grid, gram, flag_table, [r["seconds"] for r in results], limit, workers, wall)
        print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="各系の最初の limit 点だけ（小規模の確認）")
    args = parser.parse_args()
    main(args.workers, args.limit)
