"""数値解法の精度の比較（docs/structure_search_128_revision_plan.md 5 節）：solve（従来）・eig（Gram の固有分解）・svd（設計行列、基準）。

読み出し：(G + βI) w = b、G = Σ_{c∈P} n_c X_cᵀX_c、b = Σ_{c∈P} X_cᵀ Σ_i v_i（train.gram_terms・solve_readout と同じ）。
  solve：scipy.linalg.solve(G + βI, b, assume_a="pos")（train.solve_readout をそのまま使う）
  eig  ：G = Q diag(μ) Qᵀ、w = Q diag(1/(μ + β)) Qᵀ b
  svd  ：Z = [√n_c X_c]（縦に積む）、y = [Σ_i v_i / √n_c]、Z = U S Vᵀ、w = V diag(s/(s² + β)) Uᵀ y
高精度の基準（critic 8、2026-11-11 の指示で拡張）：代表ケース（HIGH_PRECISION_CASES）で、float の入力を厳密に変換した同じ問題
（定義 XV と ZY）を decimal 50 桁と 100 桁で解き、収束・高精度の残差・3 つの解き方の誤差を測る。

データ：train 4 濃度の V だけ（外側 held の V は MSE に使わない）。
  内側 fold：各外側 fold の train3 の中で、2 濃度で学習し、外した 1 濃度の個体平均の V との MSE
  再適合：train3 で学習し、外側 held の濃度の状態から作る予測の波形と係数だけを比べる（観測は使わない）
この MSE は解き方の比較だけに使い、候補・構造の判断には使わない。

許容（結果を見る前に固定。計画 5 節と critic 9・10）
  予測の波形：max_t |ŷ_m − ŷ_svd| ÷ max(RMS_t(ŷ_svd), RMS(V̄_train3)) ≤ 1e−6（フレーム 200〜599）
  MSE：|MSE_m − MSE_svd| ÷ MSE_svd ≤ 1e−6（MSE_svd = 0 なら未定義）
  β の選択：外側 fold ごとの J(β) = 内側 3 fold × 2 seed の MSE の平均。argmin（同値は大きい β）が svd と同じか、
           J_svd(β_m) ÷ J_svd(β_svd) − 1 ≤ 1e−6
  係数・残差・条件数・実時間は記録だけ。条件数 > 1e12 は警告の印だけで、除外や「破綻」の判断に使わない。

使い方（複製環境、スレッド 1）:
  python solver_accuracy_check.py <状態診断の結果フォルダ> --workers 8
  python solver_accuracy_check.py <状態診断の結果フォルダ> --workers 4 --limit 2    # 小規模の確認（ランダム点を各 limit 点だけ）
"""
import argparse
import decimal
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import linalg

import state_diagnostics as sd
from awa_vca import nested_selection as ns
from awa_vca import train
from awa_vca.output import run_folder
from structure_search_128 import load_train

WINDOW = slice(200, 600)
WAVE_TOLERANCE, MSE_TOLERANCE, J_TOLERANCE, CONDITION_WARNING = 1e-6, 1e-6, 1e-6, 1e12
PRECISIONS = (50, 100)                                                       # decimal の桁数（収束の確認に 2 段階）
SVD_TRUNCATION = 0.0                                                         # 小さい特異値の切り捨ての閾値（相対）。0 は切り捨てなし
BANDS = [(0.0, 1e-12), (1e-12, 1e-6), (1e-6, 1e-3), (1e-3, 1e3 * (1 + 1e-9)), (1e3 * (1 + 1e-9), float("inf"))]   # β の帯 [下, 上)（事前に固定）
CASES = {"通常": None,                                                     # None は構造の基準点
         "小さい状態": dict(alpha=0.1, input_scale=0.001, inter_scale=0.001),
         "強い飽和": dict(alpha=0.1, input_scale=10.0, inter_scale=10.0),
         "ほぼ低ランク": dict(alpha=0.001, input_scale=0.01, inter_scale=0.03)}
CASE_STRUCTURES = ["T128", "T128-both", "S256"]
SMALL_BETA_POINTS = 4                                                      # 「小さい β」：格子の下から 4 点


def case_params(structure: str, case: dict) -> dict:
    """ケースの点を、構造の変数名に直す。None は基準点。"""
    kind = ns.STRUCTURES[structure][0]
    if case is None:
        return dict(sd.REFERENCE_SINGLE) if kind == "single" else (
            dict(alpha=0.1, input_scale=0.1, inter_scale=sd.REFERENCE_TWO["inter_scale"]) if kind == "tied" else dict(sd.REFERENCE_TWO))
    if kind == "single":
        return dict(alpha=case["alpha"], input_scale=case["input_scale"])
    if kind == "tied":
        return dict(case)
    return dict(alpha_s=case["alpha"], alpha_v=case["alpha"], input_scale=case["input_scale"], inter_scale=case["inter_scale"])


def random_cases() -> list:
    """状態診断のランダム点を、構造ごとのケースにする（T128 の点は T128 と T128-both、αS = αV の点は T128-tied）。"""
    cases = []
    for i, (family, params, _) in enumerate(sd.random_points()):
        if family != "T128":
            cases.append((family, f"random{i}", params))
        elif params["alpha_s"] == params["alpha_v"]:
            cases.append(("T128-tied", f"random{i}", dict(alpha=params["alpha_s"], input_scale=params["input_scale"],
                                                          inter_scale=params["inter_scale"])))
        else:
            cases += [(s, f"random{i}", dict(params)) for s in ("T128", "T128-both")]
    return cases


# ---------------------------------------------------------------- 3 つの解き方
def design(states: dict, voltage: np.ndarray, log10_c: np.ndarray, members: list) -> tuple:
    """Z (Σ_c 600, d)、y (Σ_c 600,)。ZᵀZ = G、Zᵀy = b。"""
    z, y = [], []
    for c in members:
        n = int((log10_c == c).sum())
        z.append(np.sqrt(n) * states[c])
        y.append(voltage[log10_c == c].sum(0) / np.sqrt(n))
    return np.vstack(z), np.concatenate(y)


def solve_or_fail(terms: dict, members: list, beta: float):
    """train.solve_readout。LinAlgError（G + βI が数値的に正定値でない）は、この比較で測りたい結果そのものなので、
    None（解けなかった）として記録する。値の置き換えはしない。他の例外は止める。"""
    try:
        return train.solve_readout(terms, members, beta)
    except linalg.LinAlgError:
        return None


def solve_all(terms: dict, members: list, betas: list) -> tuple:
    start = time.perf_counter()
    weights = [solve_or_fail(terms, members, beta) for beta in betas]
    return weights, time.perf_counter() - start


def eig_all(terms: dict, members: list, betas: list) -> tuple:
    start = time.perf_counter()
    g = sum(terms[c][2] * terms[c][0] for c in members)
    b = sum(terms[c][1] for c in members)
    mu, q = np.linalg.eigh(g)
    qb = q.T @ b
    weights = [q @ (qb / (mu + beta)) for beta in betas]
    return weights, time.perf_counter() - start, mu


def svd_all(z: np.ndarray, y: np.ndarray, betas: list) -> tuple:
    """Z の SVD を 1 回だけ計算し、分解と Uᵀy を全 β で再利用する。小さい特異値は切り捨てない（SVD_TRUNCATION = 0：
    s > 0·s_max の全部を使う。s = 0 でも s/(s² + β) = 0 で定義される）。閾値は結果を見て変えない。"""
    start = time.perf_counter()
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    keep = s > SVD_TRUNCATION * s[0] if SVD_TRUNCATION > 0 else np.ones(len(s), bool)
    u, s, vt = u[:, keep], s[keep], vt[keep]
    uy = u.T @ y
    weights = [vt.T @ (s / (s ** 2 + beta) * uy) for beta in betas]
    return weights, time.perf_counter() - start, s


def predict_seconds(states_target: np.ndarray, weights: list, observed) -> float:
    """全 β の予測（と内側なら MSE）を計算する時間。J の計算まで含めた時間を測るため（解けなかった β は飛ばす）。"""
    start = time.perf_counter()
    for w in weights:
        if w is None:
            continue
        pred = states_target @ w
        if observed is not None:
            np.mean((pred - observed) ** 2)
    return time.perf_counter() - start


# ---------------------------------------------------------------- 1 つのケース
def check_case(task: tuple) -> dict:
    """1 つの (構造, ケース, seed) の行。内側 fold と再適合の組ごと × β ごと × 解き方ごと。"""
    structure, case_name, params, seed, betas, voltage, log10_c = task
    kind, n_nodes = ns.STRUCTURES[structure]
    concentrations = sorted(set(log10_c))
    states = ns.readout_states(kind, n_nodes, params, seed, concentrations)
    terms = train.gram_terms(states, voltage, log10_c)
    rows, mse_rows, timing, rank = [], [], [], []
    for outer in concentrations:
        train3 = [c for c in concentrations if c != outer]
        v_scale = float(np.sqrt(np.mean(np.stack([voltage[log10_c == c].mean(0)[WINDOW] for c in train3]) ** 2)))
        problems = [("inner", [c for c in train3 if c != held], held) for held in train3] + [("refit", train3, outer)]
        for problem, members, target in problems:
            z, y = design(states, voltage, log10_c, members)
            w_solve, t_solve = solve_all(terms, members, betas)
            w_eig, t_eig, mu = eig_all(terms, members, betas)
            w_svd, t_svd, s = svd_all(z, y, betas)
            g = sum(terms[c][2] * terms[c][0] for c in members)
            b = sum(terms[c][1] for c in members)
            base = dict(structure=structure, case=case_name, seed=seed, outer=outer, problem=problem,
                        members="/".join(f"{c:g}" for c in members), target=target)
            observed = voltage[log10_c == target].mean(0) if problem == "inner" else None
            timing.append(dict(base, solve=t_solve, eig=t_eig, svd=t_svd, n_betas=len(betas),
                               solve_total=t_solve + predict_seconds(states[target], w_solve, observed),
                               eig_total=t_eig + predict_seconds(states[target], w_eig, observed),
                               svd_total=t_svd + predict_seconds(states[target], w_svd, observed)))
            rank.append(dict(base, s_ratio=float(s[-1] / s[0]) if s[0] > 0 else float("nan"),
                             z_rank_1e6=int((s > 1e-6 * s[0]).sum()), z_rank_1e8=int((s > 1e-8 * s[0]).sum()),
                             g_rank_1e12=int((mu > 1e-12 * mu[-1]).sum()), mu_min=float(mu[0]), mu_max=float(mu[-1])))
            for i, beta in enumerate(betas):
                ref = states[target] @ w_svd[i]
                denominator = max(float(np.sqrt(np.mean(ref[WINDOW] ** 2))), v_scale)
                condition = (mu[-1] + beta) / (mu[0] + beta) if mu[0] + beta > 0 else float("nan")
                mse_svd = float(np.mean((ref - observed) ** 2)) if problem == "inner" else float("nan")
                if problem == "inner":
                    mse_rows.append(dict(base, beta_index=i, beta=beta, method="svd", mse=mse_svd))
                for method, w in (("solve", w_solve[i]), ("eig", w_eig[i])):
                    if w is None:                                       # solve が解けなかった（記録だけ）
                        rows.append(dict(base, beta_index=i, beta=beta, method=method, failed=True, condition=condition,
                                         condition_warning=bool(condition > CONDITION_WARNING), condition_undefined=bool(np.isnan(condition))))
                        continue
                    pred = states[target] @ w
                    row = dict(base, beta_index=i, beta=beta, method=method, failed=False,
                               wave_rel=float(np.max(np.abs(pred[WINDOW] - ref[WINDOW])) / denominator),
                               coef_rel=float(np.linalg.norm(w - w_svd[i]) / np.linalg.norm(w_svd[i])) if np.linalg.norm(w_svd[i]) > 0 else float("nan"),
                               residual=float(np.linalg.norm(g @ w + beta * w - b) / np.linalg.norm(b)),
                               condition=condition, condition_warning=bool(condition > CONDITION_WARNING),
                               condition_undefined=bool(np.isnan(condition)))                # μ_min + β ≤ 0（G の丸めで負の固有値）
                    if problem == "inner":
                        mse = float(np.mean((pred - observed) ** 2))
                        row["mse_rel"] = abs(mse - mse_svd) / mse_svd if mse_svd > 0 else float("nan")
                        mse_rows.append(dict(base, beta_index=i, beta=beta, method=method, mse=mse))
                    rows.append(row)
    return dict(rows=rows, mse=mse_rows, timing=timing, rank=rank)


# ---------------------------------------------------------------- β の選択
def chosen_index(j: np.ndarray) -> int:
    """argmin。同値なら大きい β（番号の大きい方）。"""
    return int(np.flatnonzero(j == j.min())[-1])


def selection_table(mse: pd.DataFrame) -> pd.DataFrame:
    """(構造, ケース, 外側 fold) ごとに、J(β) = 内側 3 fold × seed の MSE の平均で選んだ β を、解き方の間で比べる。"""
    rows = []
    for (structure, case, outer), t in mse.groupby(["structure", "case", "outer"]):
        complete = lambda m: t[t.method == m].groupby("beta_index").mse.agg(["mean", "size"])
        expected = complete("svd")["size"].max()
        j = {}
        for m in ("svd", "solve", "eig"):
            table = complete(m)
            j[m] = table[table["size"] == expected]["mean"].sort_index().to_numpy()     # 全 seed・全内側 fold がそろった β だけ
        best_svd = chosen_index(j["svd"])
        for method in ("solve", "eig"):
            if len(j[method]) != len(j["svd"]):                         # 解けなかった β がある（その β の行が無い）
                rows.append(dict(structure=structure, case=case, outer=outer, method=method, index_svd=best_svd, index_method=-1,
                                 same=False, j_gap=float("nan"), within=False, edge_svd=best_svd in (0, len(j["svd"]) - 1),
                                 failed_betas=len(j["svd"]) - len(j[method])))
                continue
            best = chosen_index(j[method])
            gap = j["svd"][best] / j["svd"][best_svd] - 1
            rows.append(dict(structure=structure, case=case, outer=outer, method=method, index_svd=best_svd, index_method=best,
                             same=best == best_svd, j_gap=float(gap), within=bool(best == best_svd or gap <= J_TOLERANCE),
                             edge_svd=best_svd in (0, len(j["svd"]) - 1), failed_betas=0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 高精度の基準（critic 8、利用者の指示 2026-11-11）
# 浮動小数点の入力（X・Σv、または Z・y）を Decimal(float) で厳密に変換し、その「同じ問題」を decimal で解く。
#   定義 XV：G = Σ_c n_c X_cᵀX_c、b = Σ_c X_cᵀ Σv_c（solve・eig が解く問題。n_c は整数で厳密）
#   定義 ZY：G = ZᵀZ、b = Zᵀy（float の Z = √n_c X_c、y = Σv_c/√n_c をそのまま入力とする。svd が解く問題）
# 2 つの定義の差は、Z・y を作るときの丸めの差だけである。予測 ŷ = X_target w も decimal で計算する（float の予測の丸めを混ぜない）。
HIGH_PRECISION_CASES = [("T128", "通常", [None, 1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 1.0]),     # None は格子の最小
                        ("T128", "小さい状態", [None, 1e-15, 1e-12, 1e-6]),
                        ("T128", "強い飽和", [None, 1e-12, 1e-6]),
                        ("T128-both", "通常", [None, 1e-6, 1e-4])]
HIGH_PRECISION_TRAIN, HIGH_PRECISION_TARGET = [-8.0, -6.0], -5.0                        # 外側 10⁻⁹ の最初の内側 fold


def to_decimal(values: np.ndarray) -> list:
    """float64 の配列を、Decimal(float) で厳密に変換した入れ子の list。"""
    return [[decimal.Decimal(float(v)) for v in row] for row in np.atleast_2d(values)]


def decimal_normal(blocks: list, precision: int) -> tuple:
    """blocks：[(重み n, A (N, d) float, r (N,) float)]。G = Σ n AᵀA、b = Σ Aᵀ r を precision 桁で作る（入力は厳密に変換）。"""
    with decimal.localcontext() as context:
        context.prec = precision
        D = decimal.Decimal
        d = blocks[0][1].shape[1]
        g = [[D(0)] * d for _ in range(d)]
        b = [D(0)] * d
        for weight, a, r in blocks:
            n = D(int(weight))
            columns = to_decimal(a.T)
            rhs = to_decimal(r)[0]
            for i in range(d):
                b[i] += sum(xi * ri for xi, ri in zip(columns[i], rhs))
                for j in range(i + 1):
                    g[i][j] += n * sum(xi * xj for xi, xj in zip(columns[i], columns[j]))
        for i in range(d):
            for j in range(i):
                g[j][i] = g[i][j]
    return g, b


def decimal_solve(g: list, b: list, beta: float, precision: int) -> list:
    """(G + βI) w = b を precision 桁の Cholesky で解く。β は Decimal(float) で厳密に変換。返り値は Decimal の list。"""
    with decimal.localcontext() as context:
        context.prec = precision
        D = decimal.Decimal
        d = len(b)
        a = [[g[i][j] + (D(beta) if i == j else D(0)) for j in range(d)] for i in range(d)]
        lower = [[D(0)] * d for _ in range(d)]
        for i in range(d):
            for j in range(i + 1):
                s = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
                lower[i][j] = s.sqrt() if i == j else s / lower[j][j]
        y = [D(0)] * d
        for i in range(d):
            y[i] = (b[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
        w = [D(0)] * d
        for i in reversed(range(d)):
            w[i] = (y[i] - sum(lower[k][i] * w[k] for k in range(i + 1, d))) / lower[i][i]
    return w


def decimal_residual(g: list, b: list, beta: float, w: list, precision: int) -> float:
    """‖(G + βI) w − b‖ ÷ ‖b‖ を precision 桁で（w は Decimal の list）。"""
    with decimal.localcontext() as context:
        context.prec = precision
        D = decimal.Decimal
        r = [sum(gij * wj for gij, wj in zip(row, w)) + D(beta) * wi - bi for row, wi, bi in zip(g, w, b)]
        return float((sum(v * v for v in r).sqrt()) / (sum(v * v for v in b).sqrt()))


def decimal_predict(x_target: list, w: list, precision: int) -> np.ndarray:
    """ŷ = X_target w を precision 桁で計算し、float に直す（フレーム 200〜599 だけ）。"""
    with decimal.localcontext() as context:
        context.prec = precision
        return np.array([float(sum(xi * wi for xi, wi in zip(row, w))) for row in x_target])


def high_precision_case(task: tuple) -> list:
    """1 つの代表ケースで、float の 3 つの解き方と、2 つの定義 × 2 つの桁数の decimal の解を比べる。"""
    structure, case, chosen, betas, voltage, log10_c = task
    chosen = sorted({betas[0] if b is None else b for b in chosen})
    kind, n_nodes = ns.STRUCTURES[structure]
    seed, members, target = sd.SEEDS[0], HIGH_PRECISION_TRAIN, HIGH_PRECISION_TARGET
    states = ns.readout_states(kind, n_nodes, case_params(structure, CASES[case]), seed, sorted(set(log10_c)))
    terms = train.gram_terms(states, voltage, log10_c)
    z, y = design(states, voltage, log10_c, members)
    floats = {"solve": solve_all(terms, members, chosen)[0], "eig": eig_all(terms, members, chosen)[0], "svd": svd_all(z, y, chosen)[0]}
    blocks = {"XV": [(int((log10_c == c).sum()), states[c], voltage[log10_c == c].sum(0)) for c in members],
              "ZY": [(1, z, y)]}
    top = max(PRECISIONS)
    x_target = to_decimal(states[target][WINDOW])
    rows, refs = [], {}
    for definition, block in blocks.items():
        start = time.perf_counter()
        systems = {p: decimal_normal(block, p) for p in PRECISIONS}
        build = time.perf_counter() - start
        for beta in chosen:
            start = time.perf_counter()
            exact = {p: decimal_solve(*systems[p], beta, p) for p in PRECISIONS}
            solve_seconds = time.perf_counter() - start
            ref = decimal_predict(x_target, exact[top], top)
            refs[(definition, beta)] = ref
            scale = float(np.sqrt(np.mean(ref ** 2)))
            base = dict(structure=structure, case=case, seed=seed, members="-8/-6", target=target, beta=beta, definition=definition,
                        reference=f"decimal{top}", build_seconds=build, solve_seconds=solve_seconds)
            candidates = [(f"decimal{p}", exact[p]) for p in PRECISIONS] + [
                (m, None if floats[m][chosen.index(beta)] is None else [decimal.Decimal(float(v)) for v in floats[m][chosen.index(beta)]])
                for m in ("solve", "eig", "svd")]
            for method, w in candidates:
                if w is None:
                    rows.append(dict(base, method=method, failed=True))
                    continue
                pred = decimal_predict(x_target, w, top)
                rows.append(dict(base, method=method, failed=False,
                                 wave_rel=float(np.max(np.abs(pred - ref)) / scale) if scale > 0 else float("nan"),
                                 residual_high_precision=decimal_residual(*systems[top], beta, w, top)))
    for beta in chosen:                                                       # 2 つの定義の最高精度の解の予測の差（Z・y の丸めの影響）
        xv, zy = refs[("XV", beta)], refs[("ZY", beta)]
        scale = float(np.sqrt(np.mean(xv ** 2)))
        rows.append(dict(structure=structure, case=case, seed=seed, members="-8/-6", target=target, beta=beta, definition="XV↔ZY",
                         reference=f"decimal{top}（XV）", method=f"decimal{top}（ZY）", failed=False,
                         wave_rel=float(np.max(np.abs(zy - xv)) / scale) if scale > 0 else float("nan")))
    return rows


# ---------------------------------------------------------------- 実行
def write_report(folder: str, betas: list, rows: pd.DataFrame, selection: pd.DataFrame, timing: pd.DataFrame,
                 rank: pd.DataFrame, exact: pd.DataFrame, limit, wall: float) -> None:
    small = rows.beta_index < SMALL_BETA_POINTS
    lines = [f"# 数値解法の精度の比較（{'小規模の確認' if limit else '本実行'}）", "",
             "定義と許容：`docs/structure_search_128_revision_plan.md` 5 節（critic 8〜11 の対応を含む）。基準は svd。"
             "読んだのは train 4 濃度の V だけで、MSE は内側 fold だけ。外側 held の V は使っていない。", "",
             f"- β の格子：{len(betas)} 点（{betas[0]:.3g}〜{betas[-1]:.3g}）。実時間 {wall:.1f} s。limit = {limit}", "",
             "## 許容に入らなかった行の数", "",
             "| 解き方 | 範囲 | 行数 | 解けなかった | 波形 > 1e−6 | MSE > 1e−6（内側） | MSE 未定義 | 条件数 > 1e12（警告） | 波形の最大 | MSE の最大 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for method in ("solve", "eig"):
        for label, mask in (("全 β", rows.method == method), (f"小さい β（下 {SMALL_BETA_POINTS} 点）", (rows.method == method) & small)):
            t = rows[mask]
            inner = t[t.problem == "inner"]
            lines.append(f"| {method} | {label} | {len(t)} | {int(t.failed.sum())} | {int((t.wave_rel > WAVE_TOLERANCE).sum())} | "
                         f"{int((inner.mse_rel > MSE_TOLERANCE).sum())} | {int(inner.mse_rel.isna().sum())} | "
                         f"{int(t.condition_warning.sum())} | {t.wave_rel.max():.3g} | {inner.mse_rel.max():.3g} |")
    lines += ["", "## β ごと（全ケース。波形の相対差の最大と、許容を超えた行の数）", "",
              "| 番号 | β | solve 解けなかった | solve 波形の最大 | solve > 1e−6 | eig 波形の最大 | eig > 1e−6 | 条件数 > 1e12 | 条件数 未定義 |", "|---|---|---|---|---|---|---|---|---|"]
    for i, beta in enumerate(betas):
        t_solve, t_eig = rows[(rows.beta_index == i) & (rows.method == "solve")], rows[(rows.beta_index == i) & (rows.method == "eig")]
        lines.append(f"| {i} | {beta:.3g} | {int(t_solve.failed.sum())} | {t_solve.wave_rel.max():.3g} | {int((t_solve.wave_rel > WAVE_TOLERANCE).sum())} | "
                     f"{t_eig.wave_rel.max():.3g} | {int((t_eig.wave_rel > WAVE_TOLERANCE).sum())} | {int(t_eig.condition_warning.sum())} | {int(t_eig.condition_undefined.sum())} |")
    lines += ["", "## ケースごとの最大（波形の相対差）", "", "| 構造 | ケース | solve | eig |", "|---|---|---|---|"]
    fixed = rows[~rows.case.str.startswith("random")]
    for (structure, case), t in fixed.groupby(["structure", "case"]):
        lines.append(f"| {structure} | {case} | {t[t.method == 'solve'].wave_rel.max():.3g} | {t[t.method == 'eig'].wave_rel.max():.3g} |")
    randoms = rows[rows.case.str.startswith("random")]
    for structure, t in randoms.groupby("structure"):
        lines.append(f"| {structure} | ランダム点（{t.case.nunique()} 点） | {t[t.method == 'solve'].wave_rel.max():.3g} | "
                     f"{t[t.method == 'eig'].wave_rel.max():.3g} |")
    lines += ["", "## β の選択（外側 fold ごと）", "", "| 解き方 | 件数 | svd と同じ番号 | 許容内（同じか J の差 ≤ 1e−6） | 解けなかった β がある | svd の選択が格子の端 |", "|---|---|---|---|---|---|"]
    for method, t in selection.groupby("method"):
        lines.append(f"| {method} | {len(t)} | {int(t.same.sum())} | {int(t.within.sum())} | {int((t.failed_betas > 0).sum())} | {int(t.edge_svd.sum())} |")
    lines += ["", "## β の帯ごと（全ケース、事前に固定した帯）", "",
              "| 解き方 | 帯 [下, 上) | 行数 | 解けなかった | 波形 > 1e−6 | 波形の最大 | MSE > 1e−6（内側） | MSE の最大 |", "|---|---|---|---|---|---|---|---|"]
    for method in ("solve", "eig"):
        for lo, hi in BANDS:
            t = rows[(rows.method == method) & (rows.beta >= lo) & (rows.beta < hi)]
            if t.empty:
                continue
            inner = t[t.problem == "inner"]
            lines.append(f"| {method} | [{lo:.3g}, {hi:.3g}) | {len(t)} | {int(t.failed.sum())} | {int((t.wave_rel > WAVE_TOLERANCE).sum())} | "
                         f"{t.wave_rel.max():.3g} | {int((inner.mse_rel > MSE_TOLERANCE).sum())} | {inner.mse_rel.max():.3g} |")
    lines += ["", "## 数値的な実効のランク（固定ケース、中央値。閾値ごとに区別する）", "",
              "- Z の特異値：s > 1e−6·s_max と s > 1e−8·s_max の数。G の固有値：μ > 1e−12·μ_max の数（float の eigh）。", "",
              "| 構造 | ケース | s_min/s_max | Z（1e−6） | Z（1e−8） | G（1e−12） | 読み出し幅 |", "|---|---|---|---|---|---|---|"]
    for (structure, case), t in rank[~rank.case.str.startswith("random")].groupby(["structure", "case"]):
        lines.append(f"| {structure} | {case} | {t.s_ratio.median():.3g} | {t.z_rank_1e6.median():.0f} | {t.z_rank_1e8.median():.0f} | "
                     f"{t.g_rank_1e12.median():.0f} | {ns.readout_width(ns.STRUCTURES[structure][0], ns.STRUCTURES[structure][1])} |")
    lines += ["", f"## 高精度の基準（decimal {PRECISIONS[0]}・{PRECISIONS[-1]} 桁）", "",
              "- 入力の float（定義 XV：X・Σv と整数の n_c、定義 ZY：Z・y）を Decimal(float) で厳密に変換し、同じ問題を解いた。予測も decimal で計算した。",
              f"- 基準は {PRECISIONS[-1]} 桁の解。波形の相対差 = max|ŷ − ŷ_ref| ÷ RMS(ŷ_ref)（フレーム 200〜599）。残差は {PRECISIONS[-1]} 桁で計算した ‖(G + βI)w − b‖/‖b‖。",
              "- 「XV↔ZY」の行は、2 つの定義の最高精度の解の予測の差（Z・y を作るときの丸めの影響）。", "",
              "| 構造 | ケース | β | 定義 | 解き方 | 波形の相対差 | 高精度の残差 | 解けなかった |", "|---|---|---|---|---|---|---|---|"]
    for _, r in exact.iterrows():
        residual = r.get("residual_high_precision", float("nan"))
        lines.append(f"| {r.structure} | {r.case} | {r.beta:.3g} | {r.definition} | {r.method} | {r.get('wave_rel', float('nan')):.3g} | "
                     f"{residual:.3g} | {bool(r.failed)} |")
    lines += ["", f"## 実時間（1 つの組 × 全 {len(betas)} β、秒、中央値。「計」は予測と MSE（J の材料）の計算を含む）", "",
              f"- svd：Z の SVD は組ごとに 1 回だけ計算し、分解と Uᵀy を全 β で再利用した。小さい特異値の切り捨ての閾値 = {SVD_TRUNCATION}（切り捨てなし）。", "",
              "| 構造 | solve | eig | svd | solve 計 | eig 計 | svd 計 |", "|---|---|---|---|---|---|---|"]
    for structure, t in timing.groupby("structure"):
        lines.append(f"| {structure} | {t.solve.median():.4f} | {t.eig.median():.4f} | {t.svd.median():.4f} | "
                     f"{t.solve_total.median():.4f} | {t.eig_total.median():.4f} | {t.svd_total.median():.4f} |")
    lines += ["", "表：`solver_rows.csv`、`solver_mse.csv`、`beta_selection.csv`、`timing.csv`、`rank.csv`、`high_precision.csv`。"]
    open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main(diagnostics_folder: str, workers: int, limit) -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError(f"{name}=1 で実行する（並列はプロセスで分ける）")
    grid = json.load(open(os.path.join(diagnostics_folder, "beta_grid.json")))
    betas = grid["grid"]
    voltage, log10_c = load_train()
    cases = [(s, name, case_params(s, case)) for s in CASE_STRUCTURES for name, case in CASES.items()]
    randoms = random_cases()
    cases += randoms if limit is None else randoms[:limit]
    tasks = [(s, name, p, seed, betas, voltage, log10_c) for s, name, p in cases for seed in sd.SEEDS]
    name = "solver_accuracy_smoke" if limit else "solver_accuracy"
    with run_folder(name, f"読み出しの解き方（solve・eig・svd）の精度の比較（β {len(betas)} 点、ケース {len(cases)}、"
                          f"格子 {os.path.basename(diagnostics_folder.rstrip('/'))}）") as folder:
        start = time.perf_counter()
        high_tasks = [(structure, case, chosen, betas, voltage, log10_c) for structure, case, chosen in HIGH_PRECISION_CASES]
        with ProcessPoolExecutor(workers) as pool:
            high = pool.map(high_precision_case, high_tasks)                     # 時間のかかる高精度を先に投げる
            results = list(pool.map(check_case, tasks))
            exact = pd.DataFrame([r for rows in high for r in rows])
        wall = time.perf_counter() - start
        rows = pd.DataFrame([r for res in results for r in res["rows"]])
        mse = pd.DataFrame([r for res in results for r in res["mse"]])
        timing = pd.DataFrame([r for res in results for r in res["timing"]])
        rank = pd.DataFrame([r for res in results for r in res["rank"]])
        selection = selection_table(mse)
        for table, file in ((rows, "solver_rows.csv"), (mse, "solver_mse.csv"), (selection, "beta_selection.csv"),
                            (timing, "timing.csv"), (rank, "rank.csv"), (exact, "high_precision.csv")):
            table.to_csv(os.path.join(folder, file), index=False)
        json.dump(dict(grid_from=diagnostics_folder, grid_sha256=grid["grid_sha256"], betas=betas, limit=limit, workers=workers,
                       tolerances=dict(wave=WAVE_TOLERANCE, mse=MSE_TOLERANCE, j=J_TOLERANCE, condition_warning=CONDITION_WARNING),
                       svd_truncation=SVD_TRUNCATION, decimal_precisions=list(PRECISIONS), bands=[list(b) for b in BANDS],
                       high_precision_cases=[[s_, c, ch] for s_, c, ch in HIGH_PRECISION_CASES],
                       wall_seconds=wall), open(os.path.join(folder, "settings.json"), "w"), indent=1)
        write_report(folder, betas, rows, selection, timing, rank, exact, limit, wall)
        print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("diagnostics_folder")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="ランダム点のケースを最初の limit 個だけ（小規模の確認）")
    args = parser.parse_args()
    main(args.diagnostics_folder, args.workers, args.limit)
