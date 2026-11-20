"""入れ子の濃度 LOCO での構造・探索の選択に使う純粋な関数（docs/structure_search_128_revision_plan.md）。

外側 fold：train 4 濃度から 1 濃度を held として除く。内側：残る 3 濃度（train3）から 1 濃度ずつ外す（3 fold）。
各内側 fold は 2 濃度で V の読み出しを設計行列の SVD で解き（train.design_matrix・ridge_svd）、外した濃度の個体平均の V 波形との MSE を測る。
    J(h, β) = 内側 3 fold × 選択用 seed 5 つの MSE の平均、J(h) = min_β J(h, β)。
外側 held の観測は、ここのどの関数にも渡さない（train3 の観測だけを受け取る）。
配列：状態は (time, features)、観測 V は (recordings, time)（%ΔF/F0）。時間は 20 Hz のフレーム。
"""
import hashlib
import json

import numpy as np
from scipy.stats import qmc

from awa_vca import data, reservoir, single_reservoir, train

LEGACY_BETAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]   # 旧 100 ノードの比較の再現と旧プロトコルの比較だけに使う。探索の格子は外部の設定ファイル（load_beta_grid）
SELECTION_SEEDS = [20261109, 20261110, 20261111, 20261112, 20261113]
EVALUATION_SEEDS = [20261114, 20261115, 20261116, 20261117, 20261118]
DENSITY, SPECTRAL_RADIUS = 0.2, 0.9
WINDOW = slice(data.STIM_FIRST, data.N_FRAMES)                                   # 診断の窓：フレーム 200〜599
TOP_POINTS, EDGE = 10, 0.95                                                      # 境界の指標：上位 10 点のうち z > 0.95
LAST_EVALUATIONS = 64                                                            # 延長の目安：最後の 64 評価
NEAR_TIED_LOG10 = 0.05                                                           # ほぼ tied：|log10 αS − log10 αV| < 0.05

# 構造 → (読み出しの種類, 1 段のノード数)。簡潔さの順に並べる。
#   single：単一、tied：二段で αS = αV、two：二段で xV だけ読む、both：二段で [xS, xV] を読む
STRUCTURES = {"S128": ("single", 128), "S256": ("single", 256), "T128-tied": ("tied", 128),
              "T128": ("two", 128), "T128-both": ("both", 128)}
# 範囲（系列ごと。対数で一様）：current は前の計画の基本範囲、wide は広域（改訂計画 0 節）
RANGES = {"current": dict(leak=(0.01, 1.0), input_scale=(0.01, 1.0), inter_scale=(0.03, 1.0)),
          "wide": dict(leak=(0.001, 1.0), input_scale=(0.001, 10.0), inter_scale=(0.001, 10.0))}


# ---------------------------------------------------------------- β の格子（外部の設定ファイル）
def grid_sha256(betas: list) -> str:
    """格子の凍結の記録：sha256(json.dumps(list of float))。state_diagnostics.py の grid_sha256 と同じ計算。"""
    return hashlib.sha256(json.dumps([float(b) for b in betas]).encode()).hexdigest()


def load_beta_grid(path: str) -> tuple:
    """β の格子の JSON（"grid"：正・有限・狭義の昇順の list、"grid_sha256"：その hash）を読む。違えば ValueError。返り値：(betas, sha256)。"""
    with open(path) as f:
        config = json.load(f)
    if "grid" not in config or "grid_sha256" not in config:
        raise ValueError(f"{path}: grid と grid_sha256 が必要")
    grid = config["grid"]
    if not isinstance(grid, list) or len(grid) == 0:
        raise ValueError(f"{path}: grid は空でない list")
    betas = [float(b) for b in grid]
    if not (np.isfinite(betas).all() and (np.array(betas) > 0).all() and (np.diff(betas) > 0).all()):
        raise ValueError(f"{path}: grid は正で有限、狭義の昇順")
    sha = grid_sha256(betas)
    if sha != config["grid_sha256"]:
        raise ValueError(f"{path}: grid_sha256 が grid と合わない（再計算 {sha}、記載 {config['grid_sha256']}）")
    return betas, sha


def verified_plan_betas(plan: dict) -> tuple:
    """plan.json の betas から hash を再計算し、beta_grid_sha256 と違えば ValueError。返り値：(betas, sha256)。"""
    sha = grid_sha256(plan["betas"])
    if sha != plan["beta_grid_sha256"]:
        raise ValueError(f"plan.json の betas の hash {sha} が beta_grid_sha256 {plan['beta_grid_sha256']} と違う")
    return [float(b) for b in plan["betas"]], sha


# ---------------------------------------------------------------- 探索範囲と Sobol の点
def search_space(kind: str, range_name: str) -> dict:
    """変数 → (下限, 上限)（対数で一様）。順序は Sobol の次元の順（漏れ率 → input_scale → inter_scale）。range_name：RANGES のキー。"""
    r = RANGES[range_name]
    leak = {"single": {"alpha": r["leak"]}, "tied": {"alpha": r["leak"]},
            "two": {"alpha_s": r["leak"], "alpha_v": r["leak"]}, "both": {"alpha_s": r["leak"], "alpha_v": r["leak"]}}[kind]
    space = dict(leak, input_scale=r["input_scale"])
    if kind != "single":
        space["inter_scale"] = r["inter_scale"]
    return space


def sobol_unit(dimension: int, scramble_seed: int, n: int) -> np.ndarray:
    """Sobol(dimension, scramble, seed) の先頭 n 点 (n, dimension)、各成分は [0, 1)。"""
    return qmc.Sobol(dimension, scramble=True, seed=scramble_seed).random(n)


def unit_to_params(z: np.ndarray, space: dict) -> dict:
    """z ∈ [0, 1) → x = lo (hi/lo)^z（対数で一様）。"""
    return {key: float(lo * (hi / lo) ** v) for v, (key, (lo, hi)) in zip(z, space.items())}


def params_to_unit(params: dict, space: dict) -> np.ndarray:
    """x → z = log(x/lo) / log(hi/lo)。"""
    return np.array([np.log(params[key] / lo) / np.log(hi / lo) for key, (lo, hi) in space.items()])


# ---------------------------------------------------------------- 状態
def leak_rates(kind: str, params: dict) -> tuple:
    """二段の (αS, αV)。tied は共通の α。"""
    return (params["alpha"], params["alpha"]) if kind == "tied" else (params["alpha_s"], params["alpha_v"])


def raw_states(kind: str, n_nodes: int, params: dict, seed: int, concentrations: list,
               density: float = DENSITY, spectral_radius: float = SPECTRAL_RADIUS) -> dict:
    """濃度ごとの状態 {c: (x,)（単一）か (xS, xV)（二段）}。各 (600, n_nodes)。行列は seed だけで決まり、観測を含まない。"""
    if kind == "single":
        m = single_reservoir.make_matrices(seed, n_nodes, density, spectral_radius, params["input_scale"])
        return {c: (single_reservoir.run(m, data.stimulus(c), params["alpha"]),) for c in concentrations}
    m = reservoir.make_matrices(seed, n_nodes, n_nodes, density, spectral_radius, params["input_scale"], params["inter_scale"])
    alpha_s, alpha_v = leak_rates(kind, params)
    return {c: reservoir.run(m, data.stimulus(c), alpha_s, alpha_v) for c in concentrations}


def readout_features(kind: str, raw: tuple) -> np.ndarray:
    """読み出しの特徴 (600, d)。単一は x、T128・tied は xV、both は [xS, xV]。"""
    if kind == "single":
        return raw[0]
    return np.hstack(raw) if kind == "both" else raw[1]


def readout_states(kind: str, n_nodes: int, params: dict, seed: int, concentrations: list) -> dict:
    """{c: (600, d)}：読み出しに入る状態。"""
    return {c: readout_features(kind, r) for c, r in raw_states(kind, n_nodes, params, seed, concentrations).items()}


def readout_width(kind: str, n_nodes: int) -> int:
    return 2 * n_nodes if kind == "both" else n_nodes


def state_magnitude(raw: tuple) -> list:
    """診断 (c)：各状態（x か xS・xV）の、フレーム 200〜599 でのユニットごとの SD の平均。"""
    return [float(np.mean(np.std(x[WINDOW], axis=0))) for x in raw]


# ---------------------------------------------------------------- 内側の得点
def window_sd(wave: np.ndarray) -> float:
    """波形 (T,) のフレーム 200〜599 での時間方向の SD（ddof = 0）。"""
    return float(np.std(wave[WINDOW]))


def loco_scores(states: dict, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> dict:
    """渡された観測の濃度を 1 つずつ外し、残りで読み出しを解いて、外した濃度の個体平均の V との MSE を測る。

    states：{c: (600, d)}（voltage にある濃度を含む）、voltage (recordings, 600)、log10_c (recordings,)。
    train3 を渡せば内側の 3 fold（2 濃度で学習）、train 4 濃度を渡せば旧プロトコルの 4 fold（3 濃度で学習）。
    読み出しは、学習の濃度の組ごとに設計行列 Z（train.design_matrix）の SVD を 1 回だけ計算し、全 β で再利用して解く（train.ridge_svd）。
    返り値：mse (F, B)、vhat_sd (F, B)（予測 V̂ のフレーム 200〜599 の SD）、gram_trace (F,)（tr G = Σ n_c ‖X_c‖_F² = ‖Z‖_F²）、
    obs_sd (F,)（外した濃度の観測平均の SD）。fold は濃度の昇順。
    """
    concentrations = sorted(set(log10_c))
    shape = (len(concentrations), len(betas))
    mse, vhat_sd = np.empty(shape), np.empty(shape)
    gram_trace, obs_sd = np.empty(shape[0]), np.empty(shape[0])
    for f, held in enumerate(concentrations):
        rest = [c for c in concentrations if c != held]
        mean = voltage[log10_c == held].mean(0)
        z, y = train.design_matrix(states, voltage, log10_c, rest)
        gram_trace[f], obs_sd[f] = np.sum(z ** 2), window_sd(mean)
        for b, w in enumerate(train.ridge_svd(z, y, betas)):
            vhat = states[held] @ w
            mse[f, b], vhat_sd[f, b] = np.mean((vhat - mean) ** 2), window_sd(vhat)
    return dict(mse=mse, vhat_sd=vhat_sd, gram_trace=gram_trace, obs_sd=obs_sd)


def fold_scores(states_by_seed: list, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> dict:
    """seed ごとの loco_scores を束ねる。mse・vhat_sd (S, F, B)、gram_trace (S, F)、obs_sd (F,)（seed に依らない）。"""
    results = [loco_scores(states, voltage, log10_c, betas) for states in states_by_seed]
    stacked = {key: np.stack([r[key] for r in results]) for key in ("mse", "vhat_sd", "gram_trace")}
    return dict(stacked, obs_sd=results[0]["obs_sd"])


def s1_scores(kind: str, n_nodes: int, params: dict, seeds: list, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> np.ndarray:
    """旧プロトコル（非入れ子）の S1 の材料：held を含む 4 fold の MSE (S, 4, B)。voltage・log10_c は train 4 濃度。"""
    concentrations = sorted(set(log10_c))
    states_by_seed = [readout_states(kind, n_nodes, params, seed, concentrations) for seed in seeds]
    return fold_scores(states_by_seed, voltage, log10_c, betas)["mse"]


# ---------------------------------------------------------------- 目的関数と同点の規則
def objective(mse: np.ndarray, betas: list) -> tuple:
    """mse (S, F, B) → J(h, β) (B,)（fold → seed の順に平均）、J(h) = min_β、β の番号（同値なら大きい β）。"""
    if not np.isfinite(mse).all():
        raise ValueError("MSE に有限でない値がある")
    j_beta = mse.mean(axis=1).mean(axis=0)
    index = int(np.flatnonzero(j_beta == j_beta.min()).max())
    return j_beta, float(j_beta[index]), index


def best_index(j: np.ndarray) -> int:
    """J(h) が最小の試行の位置。同値なら番号の小さい方（先に評価した方）。"""
    j = np.asarray(j)
    return int(np.flatnonzero(j == j.min())[0])


# ---------------------------------------------------------------- 診断（保存だけ。予算・範囲・選択を変えない）
def trace_ratio(beta: float, width: int, gram_trace: np.ndarray) -> np.ndarray:
    """(a) β·d / tr(G)。分母が 0 のところは NaN（未定義）。"""
    gram_trace = np.asarray(gram_trace, dtype=float)
    ratio = np.full(gram_trace.shape, np.nan)
    np.divide(beta * width, gram_trace, out=ratio, where=gram_trace > 0)
    return ratio


def sd_ratio(vhat_sd: np.ndarray, obs_sd: np.ndarray) -> np.ndarray:
    """(b) 低分散の比：予測 V̂ の SD ÷ 外した濃度の観測平均の SD（同じ窓）。観測の SD が 0 のところは NaN（未定義）。
    vhat_sd (..., F)、obs_sd (F,)。記録だけで、候補の除外には使わない。"""
    denominator = np.broadcast_to(obs_sd, np.shape(vhat_sd))
    ratio = np.full(np.shape(vhat_sd), np.nan)
    np.divide(vhat_sd, denominator, out=ratio, where=denominator > 0)
    return ratio


def undefined_reason(trace: np.ndarray, obs_sd: np.ndarray) -> str:
    """未定義の診断の理由（無ければ空文字）。"""
    parts = []
    if (np.asarray(trace) <= 0).any():
        parts.append(f"trace_ratio：tr(G) = 0 が {int((np.asarray(trace) <= 0).sum())} 件")
    if (np.asarray(obs_sd) <= 0).any():
        parts.append(f"sd_ratio：観測の SD = 0 の fold が {int((np.asarray(obs_sd) <= 0).sum())} 件")
    return "；".join(parts)


def boundary_count(z: np.ndarray, j: np.ndarray) -> dict:
    """(d) 境界の指標：J(h) の小さい上位 10 点（同値は先の点）のうち、両端（z > 0.95、z < 0.05）の点の数。z (n, d) は対数で正規化した位置。
    返り値：変数ごとの数 (d,)（上端 per_variable、下端 per_variable_lower）、どれかの変数で z > 0.95 の点の数、同じく z < 0.05、上位の点の数。"""
    top = np.argsort(np.asarray(j), kind="stable")[:TOP_POINTS]
    z_top = np.asarray(z)[top]
    return dict(per_variable=(z_top > EDGE).sum(axis=0), per_variable_lower=(z_top < 1 - EDGE).sum(axis=0),
                any_variable=int((z_top > EDGE).any(axis=1).sum()),
                any_variable_lower=int((z_top < 1 - EDGE).any(axis=1).sum()), n_top=len(top))


def extension_gain(j: np.ndarray) -> float:
    """(e) 延長の目安：最後の 64 評価での J の最良の相対改善 = (b[n−64] − b[n]) / b[n−64]（b は最良値の推移）。n > 64 が前提。"""
    best = np.minimum.accumulate(np.asarray(j, dtype=float))
    if len(best) <= LAST_EVALUATIONS:
        raise ValueError(f"延長の目安は 評価数 > {LAST_EVALUATIONS} が前提: {len(best)}")
    before = best[-LAST_EVALUATIONS - 1]
    return float((before - best[-1]) / before)


def near_tied(alpha_s: float, alpha_v: float) -> bool:
    """(f) T128 のほぼ tied の点：|log10 αS − log10 αV| < 0.05。"""
    return bool(abs(np.log10(alpha_s) - np.log10(alpha_v)) < NEAR_TIED_LOG10)


# ---------------------------------------------------------------- 1 点の要約
def summarize(scores: dict, betas: list, width: int) -> dict:
    """fold_scores の結果 → J(h, β)、J(h)、β*、診断（β* での (a)(b)）。診断は選択に使わない。"""
    j_beta, j, index = objective(scores["mse"], betas)
    vhat_sd = scores["vhat_sd"][:, :, index]
    return dict(j_beta=j_beta, j=j, beta_index=index, beta=betas[index],
                trace_ratio=trace_ratio(betas[index], width, scores["gram_trace"]),
                sd_ratio=sd_ratio(vhat_sd, scores["obs_sd"]),
                undefined_reason=undefined_reason(scores["gram_trace"], scores["obs_sd"]))
