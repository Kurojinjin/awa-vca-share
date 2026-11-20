"""Ca の学習での濃度の重み（個体等重み → 濃度等重み）の比較（docs/ca_weight_plan.md 1〜11 節。10・11 節が前の節を置き換える）。

使い方（リポジトリの根から）:
    python ca_weight_compare.py --name ca_weight_compare                                                  # 本実行（T100 × 3 探索 × 5 seed × 4 fold と B1 補助）
    python ca_weight_compare.py --searches 1 --seeds 0 1 --b1 --refit-check --name ca_weight_smoke        # 短い確認

変えるのは Ca の段の個体の重みだけ。V の読み出し（β* 固定のリッジ、個体の重みのまま）・候補の式・範囲・開始点・採用規則は前段（ca_pathway_compare.py）と同じ。
  濃度等重み：q_c = N_train / (m · n_c)（浮動小数、n_c は recordings.csv の train の行から数える）。残差は個体の行のまま √q_c · (予測 − 観測)。
  個体等重みの腕は 030740 の保存値を使い、推定し直さない。
流れ:
  1. 旧解（030740 の採用解）を、保存した係数（direct は保存した β で q = 1 のリッジ）から最適化なしで再計算し、保存値と 1e−9 で照合する
     （check_saved.csv に全件の差を書いてから、超えた件があれば止める）。旧解の開始点ごとの between・予測も保存する。
  2. 濃度等重みで、状態ごと・fold ごとに 4 候補を推定する。旧解と新解を L_1（q = 1）と L_q の両方で評価する（eval_objectives.csv）。
  3. --refit-check のときだけ、q = 1 で重み付きの経路を使って推定し直し、030740 と比べる（check_refit.csv。合否には使わない）。
  4. 集計（differences・sign_tags・weight_differences・near_ties）と図。
train の 48 記録だけを読む（test の行は読み込み前に除く）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import json
import time
from functools import partial

import numpy as np
import pandas as pd
import scipy
from scipy import linalg
from scipy.optimize import least_squares

from awa_vca import data, direct_ca, output, plot, train
from awa_vca.data import file_sha256
from ca_pathway_compare import (B1_KEY, BETA_GRID, CANDIDATES, CHECK_TOLERANCE, CODE_FILES as PATHWAY_CODE_FILES, COEF_NAMES, CONFIG,
                                EXP_BOUNDS, EXP_LOWER, EXP_UPPER, FITS_COLUMNS, KEY, LINEAR_BOUNDS, LINEAR_LOWER, LINEAR_UPPER, N_FRESH,
                                N_PARAMS, PAIRS, PREDICT, SEARCH_SET, SIGN_MIN_COUNT, STARTS_COLUMNS, START_COLUMNS, STRUCTURE, append_wide,
                                b1_states, best_coefficients, check_v_mse, differences, exp_coefficients, exp_diagnostics, fold_kind,
                                gated_diagnostics, linear_coefficients, loss_split_rows, multistart_fit, readout_fold, relative_difference,
                                saved_v_mse, sign_tags, starts_summary)
from ca_structure_compare import N_STARTS, START_SEED, TAU_K, V_CHECK_TOLERANCE, held_metrics, references
from run import check_source_hashes
from search_compare import append_csv
from structure_compare import FRESH_SEEDS, SELECTION_SEEDS, readout_features

PLAN = "docs/ca_weight_plan.md"
PREVIOUS = "results/2026-11-10/030740_ca_pathway_compare"
INDIVIDUAL, CONCENTRATION = "individual", "concentration"        # weighting 列の値。個体等重み（q = 1）と濃度等重み
TOLERANCE = 1e-9                                                 # 旧解の再計算の照合と、direct の目的の不等式
NEAR_FACTOR = 1.01                                               # 「最小値の 1.01 倍以内」
FIT_NAMES = ("gated", "exp", "linear")                           # 開始点つきの推定をする候補

WEIGHT_COLUMNS = ["held_out", "kind", "inner_held", "concentration", "n", "n_total", "m", "q", "weight_sum", "share_current", "share_new",
                  "distance_from_held", "distance_from_inner_held"]
FITS_COLUMNS_W = FITS_COLUMNS + ["weighting", "train_mse_weighted"]
STARTS_COLUMNS_W = STARTS_COLUMNS + ["weighting", "between", "within", "excess_over_within"]
CHECK_SAVED_COLUMNS = ["candidate", *KEY, "saved_train_mse", "recomputed_train_mse", "rel_diff_train_mse", "saved_held_ca_mse",
                       "recomputed_held_ca_mse", "rel_diff_held_ca_mse", "passed"]
OBJECTIVE_PARTS = ["", "_between", "_within"]
EVAL_COLUMNS = ["candidate", *KEY,
                *[f"loss_{obj}_{arm}{part}" for obj in (INDIVIDUAL, CONCENTRATION) for arm in ("old", "new") for part in OBJECTIVE_PARTS],
                "margin_individual", "rel_margin_individual", "holds_individual", "margin_concentration", "rel_margin_concentration",
                "holds_concentration", "beta_old", "beta_new", "reg_loss_old", "reg_loss_new", "reg_rel_margin", "reg_holds"]
REFIT_COLUMNS = ["candidate", *KEY, "max_rel_diff_start_loss", "start_refit", "start_saved", "max_rel_diff_coef", "beta_refit", "beta_saved",
                 "max_rel_diff_beta_score", "rel_diff_train_mse", "rel_diff_held_ca_mse"]
CODE_FILES = ["ca_weight_compare.py", "tests/test_ca_weights.py", PLAN, *PATHWAY_CODE_FILES,
              *[os.path.join(PREVIOUS, f) for f in ("fits.csv", "fit_starts.csv", "fold_metrics.csv", "direct_beta_scores.csv")]]


# ---------------------------------------------------------------- 重み
def train_counts(log10_c: np.ndarray) -> dict:
    """濃度ごとの個体数 {c: n_c}（昇順）。log10_c (recordings,) は recordings.csv の train の行から作ったもの。"""
    return {c: int((log10_c == c).sum()) for c in sorted(set(log10_c))}


def concentration_weights(counts: dict) -> dict:
    """q_c = N / (m · n_c)（丸めない）。Σ_c n_c q_c = N、各濃度の n_c q_c = N / m。counts {c: n_c}。"""
    total, m = sum(counts.values()), len(counts)
    return {c: total / (m * n) for c, n in counts.items()}


def unit_weights(counts: dict) -> dict:
    """個体等重み（現行）：q_c = 1。"""
    return {c: 1.0 for c in counts}


def weight_rows(held: float, kind: str, counts: dict, inner_held=None) -> list:
    """weights.csv の行。counts は学習に使う濃度の個体数（outer は train3、inner は残る 2 濃度）。距離は log10 濃度の差。"""
    q, total = concentration_weights(counts), sum(counts.values())
    return [dict(held_out=held, kind=kind, inner_held=inner_held, concentration=c, n=n, n_total=total, m=len(counts), q=q[c],
                 weight_sum=q[c] * n, share_current=n / total, share_new=q[c] * n / total, distance_from_held=abs(c - held),
                 distance_from_inner_held=None if inner_held is None else abs(c - inner_held)) for c, n in counts.items()]


def weights_table(log10_c: np.ndarray) -> pd.DataFrame:
    """fold × 濃度の n_c・q_c など。外側の学習（train3）と、direct の内側 3 fold（残る 2 濃度で q' を計算し直す）。"""
    counts = train_counts(log10_c)
    rows = []
    for held in counts:
        train3 = {c: n for c, n in counts.items() if c != held}
        rows += weight_rows(held, "outer", train3)
        for inner in train3:
            rows += weight_rows(held, "inner", {c: n for c, n in train3.items() if c != inner}, inner)
    return pd.DataFrame(rows, columns=WEIGHT_COLUMNS)


# ---------------------------------------------------------------- 重み付きの残差と目的
def weighted_residual(predict, voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, q: dict) -> np.ndarray:
    """√q_c · (予測 − 観測) を、個体の行のまま濃度の昇順に連結する (Σ n_c T,)。predict：V̂_c (T,) → (T,)。q = 1 で前段の残差と一致する。"""
    return np.concatenate([np.sqrt(q[c]) * (predict(voltage_hat[c])[None] - calcium_obs[log10_c == c]).ravel() for c in sorted(voltage_hat)])


def within_term(calcium_obs: np.ndarray, log10_c: np.ndarray, q: dict) -> float:
    """Σ_c q_c W_c / (N T)。W_c = Σ_{i∈c} ‖ca_i − ca̅_c‖²。係数によらない（観測だけで決まる）。calcium_obs (N, T)。"""
    w = sum(q[c] * ((calcium_obs[log10_c == c] - calcium_obs[log10_c == c].mean(0)) ** 2).sum() for c in q)
    return float(w / calcium_obs.size)


def objective(prediction: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, q: dict) -> dict:
    """重み q の目的 loss = Σ_c q_c Σ_i ‖ca_i − F̂_c‖² / (N T) = between + within（(%ΔF/F0)² / フレーム）。prediction {c: (T,)}。"""
    loss = float(np.mean(weighted_residual(lambda v: v, prediction, calcium_obs, log10_c, q) ** 2))
    within = within_term(calcium_obs, log10_c, q)
    return dict(loss=loss, between=loss - within, within=within)


def add_loss_split(table: pd.DataFrame, within: float) -> pd.DataFrame:
    """開始点ごとの表に、between = loss − within と、(loss − loss_min) / within を足す。"""
    return table.assign(within=within, between=table.loss - within, excess_over_within=(table.loss - table.loss.min()) / within)


# ---------------------------------------------------------------- 重み付きの推定（gated・exp・linear）
def gated_coefficients(p: np.ndarray) -> dict:
    """変数 (θ, log σ, log G0, log τC) → 係数。"""
    return {k: float(v) for k, v in vars(train._to_params(p)).items()}


def search_space(name: str, bounds: dict) -> tuple:
    """候補の (下限, 上限, 変数 → 係数)。gated は config の bounds、exp・linear は前段の定数。"""
    if name == "gated":
        return (*train._search_bounds(bounds), gated_coefficients)
    if name == "exp":
        return EXP_LOWER, EXP_UPPER, exp_coefficients
    return LINEAR_LOWER, LINEAR_UPPER, linear_coefficients


def fit_weighted(name: str, voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, q: dict, bounds: dict) -> tuple:
    """重み q の Sobol 16 開始点 × least_squares（前段と同じ）。返り値：採用した係数（loss 最小の開始点）、開始点ごとの表。"""
    lower, upper, to_coefficients = search_space(name, bounds)
    predict = PREDICT[name]

    def residual(p):
        coef = to_coefficients(p)
        return weighted_residual(lambda v: predict(v, coef), voltage_hat, calcium_obs, log10_c, q)

    table = multistart_fit(residual, lower, upper, to_coefficients)
    return best_coefficients(table, COEF_NAMES[name]), table


# ---------------------------------------------------------------- 重み付きの推定（direct）
def solve_weighted_ridge(terms: dict, concentrations: list, q: dict, beta: float) -> np.ndarray:
    """(Σ q_c n_c Z_cᵀZ_c + βI) w = Σ q_c Z_cᵀ Σ_i ca_i を、指定した濃度だけで解く。→ w (P,)。q = 1 で direct_ca.solve と一致する。"""
    a = sum(q[c] * terms[c][2] * terms[c][0] for c in concentrations)
    b = sum(q[c] * terms[c][1] for c in concentrations)
    return linalg.solve(a + beta * np.eye(a.shape[0]), b, assume_a="pos")


def select_beta_weighted(z_states: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, beta_grid: list, weight_fn) -> tuple:
    """内側 3 fold で β を選ぶ。各内側 fold は残る 2 濃度で q' = weight_fn(残る濃度の個体数) を計算し直して解く。

    スコアは外した濃度の平均波形との MSE を 3 fold で等しく平均（重みによらない）。最小の β（同値なら大きい β）。
    返り値：β、表（beta、inner_held、mse。全 β × 全内側 fold）。
    """
    terms = direct_ca.gram_terms(z_states, calcium_obs, log10_c)
    inner = {held: [c for c in sorted(z_states) if c != held] for held in sorted(z_states)}
    q_inner = {held: weight_fn({c: terms[c][2] for c in rest}) for held, rest in inner.items()}
    rows = []
    for beta in beta_grid:
        for held, rest in inner.items():
            w = solve_weighted_ridge(terms, rest, q_inner[held], beta)
            error = z_states[held] @ w - calcium_obs[log10_c == held].mean(0)
            rows.append(dict(beta=float(beta), inner_held=held, mse=float(np.mean(error ** 2))))
    table = pd.DataFrame(rows)
    score = table.groupby("beta").mse.mean()
    return float(score[score == score.min()].index.max()), table


def regularized_loss(loss: float, w: np.ndarray, beta: float, size: int) -> float:
    """loss + β‖w‖² / (N T)。size = N T。"""
    return float(loss + beta * np.sum(w ** 2) / size)


# ---------------------------------------------------------------- 1 fold
def make_fold(states: dict, z_states: dict, readout: dict, calcium: np.ndarray, log10_c: np.ndarray, held: float) -> dict:
    """1 fold の入力をまとめる。obs・c3 は train3 の個体 (N, T)・(N,)、z3 は train3 の K[xV]、held_obs は held の個体。"""
    mask = readout["mask"]
    return dict(held=held, states=states, readout=readout, z3={c: z_states[c] for c in readout["train3"]},
                obs=calcium[mask], c3=log10_c[mask], held_obs=calcium[log10_c == held])


def run_fit_weighted(name: str, fold: dict, q: dict, bounds: dict) -> dict:
    """gated・exp・linear の 1 候補（濃度等重みなど、重み q の推定）。"""
    readout = fold["readout"]
    perf = time.perf_counter()
    coef, table = fit_weighted(name, readout["voltage_hat"], fold["obs"], fold["c3"], q, bounds)
    seconds = time.perf_counter() - perf
    predict = PREDICT[name]
    return dict(coef=coef, table=add_loss_split(table, within_term(fold["obs"], fold["c3"], q)), beta_table=None, w=None, seconds=seconds,
                train_pred={c: predict(v, coef) for c, v in readout["voltage_hat"].items()}, held_pred=predict(readout["v_held"], coef))


def fit_direct_weighted(fold: dict, weight_fn) -> dict:
    """直接 Ca：β を内側 3 fold（q' を計算し直す）で選び、train3 全体を q で解き直す。"""
    train3, held = fold["readout"]["train3"], fold["held"]
    perf = time.perf_counter()
    q = weight_fn(train_counts(fold["c3"]))
    beta, beta_table = select_beta_weighted(fold["z3"], fold["obs"], fold["c3"], BETA_GRID, weight_fn)
    w = solve_weighted_ridge(direct_ca.gram_terms(fold["z3"], fold["obs"], fold["c3"]), train3, q, beta)
    seconds = time.perf_counter() - perf
    return dict(coef=dict(beta=beta), table=None, beta_table=beta_table, w=w, seconds=seconds,
                train_pred={c: direct_ca.predict_calcium(fold["states"][c], w, TAU_K) for c in train3},
                held_pred=direct_ca.predict_calcium(fold["states"][held], w, TAU_K))


def fit_fold_weighted(fold: dict, bounds: dict, weight_fn) -> tuple:
    """4 候補を train3 の Ca で推定する。返り値：{candidate: dict}、q（train3 の濃度ごと）。"""
    q = weight_fn(train_counts(fold["c3"]))
    fits = {name: run_fit_weighted(name, fold, q, bounds) for name in FIT_NAMES}
    fits["direct"] = fit_direct_weighted(fold, weight_fn)
    return fits, q


# ---------------------------------------------------------------- 旧解（030740）の再計算（最適化なし）
def saved_candidate_row(table: pd.DataFrame, key: dict, name: str) -> pd.Series:
    """保存した表の、候補 × key の 1 行。ちょうど 1 行でなければ止める。"""
    rows = table[(table.candidate == name) & (table.model == key["model"]) & (table.search == key["search"])
                 & (table.fresh_seed == key["fresh_seed"]) & (table.held_out == key["held_out"])]
    if len(rows) != 1:
        raise ValueError(f"保存した表で key が 1 行に決まらない：{name} {key}、{len(rows)} 行")
    return rows.iloc[0]


def saved_starts_table(starts: pd.DataFrame, key: dict, name: str) -> pd.DataFrame:
    """保存した fit_starts.csv の、候補 × key の 16 開始点（START_COLUMNS だけ）。"""
    rows = starts[(starts.candidate == name) & (starts.model == key["model"]) & (starts.search == key["search"])
                  & (starts.fresh_seed == key["fresh_seed"]) & (starts.held_out == key["held_out"])]
    if len(rows) != N_STARTS:
        raise ValueError(f"保存した fit_starts.csv の開始点が {N_STARTS} 個でない：{name} {key}、{len(rows)} 行")
    return rows[START_COLUMNS].reset_index(drop=True)


def old_solution(name: str, fold: dict, saved_fit: pd.Series) -> dict:
    """030740 の採用解から、最適化なしで予測を作り直す。gated・exp・linear：保存した係数。direct：保存した β で q = 1 のリッジを解く。"""
    readout, train3, held = fold["readout"], fold["readout"]["train3"], fold["held"]
    if name == "direct":
        beta = float(saved_fit.beta)
        terms = direct_ca.gram_terms(fold["z3"], fold["obs"], fold["c3"])
        w = solve_weighted_ridge(terms, train3, unit_weights(train_counts(fold["c3"])), beta)
        return dict(coef=dict(beta=beta), w=w, train_pred={c: direct_ca.predict_calcium(fold["states"][c], w, TAU_K) for c in train3},
                    held_pred=direct_ca.predict_calcium(fold["states"][held], w, TAU_K))
    coef = {k: float(saved_fit[k]) for k in COEF_NAMES[name]}
    predict = PREDICT[name]
    return dict(coef=coef, w=None, train_pred={c: predict(v, coef) for c, v in readout["voltage_hat"].items()},
                held_pred=predict(readout["v_held"], coef))


def check_saved_row(name: str, key: dict, fold: dict, old: dict, saved_fit: pd.Series, saved_metric: pd.Series) -> dict:
    """旧解の再計算の train の MSE・held の Ca の MSE と、保存値（fits.train_mse、fold_metrics.ca_mse）との相対差。"""
    train_mse = objective(old["train_pred"], fold["obs"], fold["c3"], unit_weights(train_counts(fold["c3"])))["loss"]
    held_mse = float(np.mean((old["held_pred"] - fold["held_obs"].mean(0)) ** 2))
    row = dict(candidate=name, **key, saved_train_mse=float(saved_fit.train_mse), recomputed_train_mse=train_mse,
               rel_diff_train_mse=relative_difference(train_mse, saved_fit.train_mse), saved_held_ca_mse=float(saved_metric.ca_mse),
               recomputed_held_ca_mse=held_mse, rel_diff_held_ca_mse=relative_difference(held_mse, saved_metric.ca_mse))
    row["passed"] = bool(max(row["rel_diff_train_mse"], row["rel_diff_held_ca_mse"]) <= TOLERANCE)
    return row


# ---------------------------------------------------------------- 保存（1 推定ごとに追記）
def start_predictions(name: str, table: pd.DataFrame, v_held: np.ndarray) -> np.ndarray:
    """開始点ごとの解での held の Ca の予測 (n_starts, T)。"""
    return np.array([PREDICT[name](v_held, {k: float(r[k]) for k in COEF_NAMES[name]}) for _, r in table.iterrows()])


def record_starts(folder: str, name: str, key: dict, weighting: str, table: pd.DataFrame, v_held: np.ndarray, held_mean: np.ndarray) -> np.ndarray:
    """fit_starts.csv に開始点ごとの行を追記し、held の予測 (n_starts, T) を返す。table は START_COLUMNS と between・within・excess を持つ。"""
    waves = start_predictions(name, table, v_held)
    for (_, r), held_mse in zip(table.iterrows(), np.mean((waves - held_mean) ** 2, axis=1)):
        append_wide(os.path.join(folder, "fit_starts.csv"), STARTS_COLUMNS_W,
                    dict(candidate=name, **key, weighting=weighting, **r.to_dict(), held_ca_mse=float(held_mse)))
    return waves


def record_prediction(folder: str, name: str, key: dict, weighting: str, wave: np.ndarray) -> None:
    append_csv(os.path.join(folder, "held_predictions.csv"),
               dict(candidate=name, kind="Ca", weighting=weighting, **key, **{f"t{k}": float(x) for k, x in enumerate(wave)}))


def save_start_predictions(folder: str, weighting: str, base: dict, arrays: dict) -> None:
    """1 状態（探索 × seed）の、候補 × held ごとの全開始点の held の予測 (16, T) を npz に保存する。"""
    name = f"{weighting}_{base['model']}_search{base['search']}_seed{base['fresh_seed']}.npz"
    np.savez_compressed(os.path.join(folder, "start_predictions", name), **arrays)


def record_old_fold(folder: str, key: dict, fold: dict, saved: dict, arrays: dict) -> list:
    """旧解の 4 候補：再計算 → check_saved.csv、旧解の開始点ごとの行（between は保存した loss − within）、held の予測。返り値：照合の行。"""
    held_mean = fold["held_obs"].mean(0)
    within = within_term(fold["obs"], fold["c3"], unit_weights(train_counts(fold["c3"])))
    rows = []
    for name in CANDIDATES:
        saved_fit = saved_candidate_row(saved["fits"], key, name)
        old = old_solution(name, fold, saved_fit)
        row = check_saved_row(name, key, fold, old, saved_fit, saved_candidate_row(saved["metrics"], key, name))
        append_wide(os.path.join(folder, "check_saved.csv"), CHECK_SAVED_COLUMNS, row)
        record_prediction(folder, name, key, INDIVIDUAL, old["held_pred"])
        if name in FIT_NAMES:
            table = add_loss_split(saved_starts_table(saved["starts"], key, name), within)
            arrays[f"{name}_held{key['held_out']:g}"] = record_starts(folder, name, key, INDIVIDUAL, table, fold["readout"]["v_held"], held_mean)
        rows.append(row)
    return rows


def record_v_mse_by_concentration(folder: str, key: dict, fold: dict, voltage: np.ndarray, log10_c: np.ndarray) -> None:
    """V̂ の MSE：train3 の各濃度（個体平均の V 波形との差）と held。V の段は両方の腕で同じ。"""
    readout = fold["readout"]
    parts = [(c, "train", readout["voltage_hat"][c]) for c in readout["train3"]] + [(fold["held"], "held", readout["v_held"])]
    for c, role, vhat in parts:
        mean = voltage[log10_c == c].mean(0)
        append_csv(os.path.join(folder, "v_mse_by_concentration.csv"),
                   dict(**key, concentration=c, role=role, n=int((log10_c == c).sum()), v_mse=float(np.mean((vhat - mean) ** 2))))


def record_new_fold(folder: str, key: dict, fold: dict, fits: dict, q: dict, concentrations: list, v_mse_saved, arrays: dict) -> None:
    """濃度等重みの 4 候補を、fits・fit_starts・direct_beta_scores・train_loss_split・fold_metrics・held_predictions に追記する。

    fits.train_mse は重みなしの個体 MSE（030740 と同じ定義）、train_mse_weighted は最小化した重み付きの loss。
    fits の loss_min・loss_median・loss_max・n_starts_within_1pct・状態は、重み付きの loss（within を含む）での値。
    """
    readout, held = fold["readout"], fold["held"]
    kind, held_mean = fold_kind(held, concentrations), fold["held_obs"].mean(0)
    vhat_train = np.concatenate([readout["voltage_hat"][c] for c in readout["train3"]])
    v_held = readout["v_held"]
    ones = unit_weights(q)
    extra = dict(gated=gated_diagnostics(fits["gated"]["coef"], vhat_train, v_held), exp=exp_diagnostics(fits["exp"]["coef"], vhat_train, v_held),
                 linear={}, direct=dict(beta_at_grid_edge=bool(fits["direct"]["coef"]["beta"] in (BETA_GRID[0], BETA_GRID[-1]))))
    for name in CANDIDATES:
        fit = fits[name]
        unweighted = objective(fit["train_pred"], fold["obs"], fold["c3"], ones)["loss"]
        weighted = objective(fit["train_pred"], fold["obs"], fold["c3"], q)["loss"]
        row = dict(candidate=name, **key, weighting=CONCENTRATION, fold_kind=kind, n_params=N_PARAMS[name], **fit["coef"], train_mse=unweighted,
                   train_mse_weighted=weighted, seconds=fit["seconds"], vhat_train_min=float(vhat_train.min()), vhat_train_max=float(vhat_train.max()),
                   vhat_held_min=float(v_held.min()), vhat_held_max=float(v_held.max()), **extra[name])
        if fit["table"] is not None:
            row.update(starts_summary(fit["table"]))
            arrays[f"{name}_held{held:g}"] = record_starts(folder, name, key, CONCENTRATION, fit["table"], v_held, held_mean)
        append_wide(os.path.join(folder, "fits.csv"), FITS_COLUMNS_W, row)
        for r in loss_split_rows(fit["train_pred"], fold["obs"], fold["c3"]):
            append_csv(os.path.join(folder, "train_loss_split.csv"), dict(candidate=name, **key, weighting=CONCENTRATION, q=q[r["train_concentration"]], **r))
        append_csv(os.path.join(folder, "fold_metrics.csv"),
                   dict(candidate=name, **key, weighting=CONCENTRATION, fold_kind=kind, v_mse=readout["v_mse"], v_mse_saved=v_mse_saved,
                        train_mse_unweighted=unweighted, train_mse_weighted=weighted, **held_metrics_of(fit["held_pred"], fold["held_obs"])))
        record_prediction(folder, name, key, CONCENTRATION, fit["held_pred"])
    chosen = fits["direct"]["coef"]["beta"]
    for _, r in fits["direct"]["beta_table"].iterrows():
        append_csv(os.path.join(folder, "direct_beta_scores.csv"), dict(**key, weighting=CONCENTRATION, **r.to_dict(), selected=bool(r.beta == chosen)))


def held_metrics_of(prediction: np.ndarray, observed: np.ndarray) -> dict:
    """前段と同じ held の Ca の指標（ca_ 接頭辞）。"""
    return held_metrics(prediction, observed, "ca_")


# ---------------------------------------------------------------- 旧解と新解の両方の目的での評価
def relative_margin(margin: float, reference: float) -> float:
    return float(margin / abs(reference))


def eval_row(name: str, key: dict, fold: dict, old: dict, new: dict, q: dict) -> dict:
    """旧解・新解の L_1（q = 1）と L_q を between・within に分けて計算し、不等式 L_1(旧) ≤ L_1(新)、L_q(新) ≤ L_q(旧) の余裕を返す。

    direct は新しい腕の β で正則化した L_q + β_new‖w‖²/(N T) の、新 ≤ 旧も返す（凸なので、破れたら実装の誤り）。
    """
    weights = {INDIVIDUAL: unit_weights(q), CONCENTRATION: q}
    values = {(obj, arm): objective(sol["train_pred"], fold["obs"], fold["c3"], weights[obj])
              for obj in weights for arm, sol in (("old", old), ("new", new))}
    row = dict(candidate=name, **key)
    for (obj, arm), v in values.items():
        row.update({f"loss_{obj}_{arm}{part}": v[kind] for part, kind in zip(OBJECTIVE_PARTS, ("loss", "between", "within"))})
    old_1, new_1 = values[(INDIVIDUAL, "old")]["loss"], values[(INDIVIDUAL, "new")]["loss"]
    old_q, new_q = values[(CONCENTRATION, "old")]["loss"], values[(CONCENTRATION, "new")]["loss"]
    row.update(margin_individual=new_1 - old_1, rel_margin_individual=relative_margin(new_1 - old_1, old_1),
               margin_concentration=old_q - new_q, rel_margin_concentration=relative_margin(old_q - new_q, old_q))
    row["holds_individual"] = bool(row["rel_margin_individual"] >= -TOLERANCE)
    row["holds_concentration"] = bool(row["rel_margin_concentration"] >= -TOLERANCE)
    if name == "direct":
        beta_new = new["coef"]["beta"]
        reg_old, reg_new = (regularized_loss(v, sol["w"], beta_new, fold["obs"].size) for v, sol in ((old_q, old), (new_q, new)))
        row.update(beta_old=old["coef"]["beta"], beta_new=beta_new, reg_loss_old=reg_old, reg_loss_new=reg_new,
                   reg_rel_margin=relative_margin(reg_old - reg_new, reg_old))
        row["reg_holds"] = bool(row["reg_rel_margin"] >= -TOLERANCE)
    return row


def record_eval(folder: str, key: dict, fold: dict, saved: dict, fits: dict, q: dict) -> None:
    """eval_objectives.csv に 4 候補を追記する。direct の正則化つきの不等式が破れたら（追記の後で）止める。"""
    for name in CANDIDATES:
        old = old_solution(name, fold, saved_candidate_row(saved["fits"], key, name))
        row = eval_row(name, key, fold, old, fits[name], q)
        append_wide(os.path.join(folder, "eval_objectives.csv"), EVAL_COLUMNS, row)
        if name == "direct" and not row["reg_holds"]:
            raise ValueError(f"direct の正則化つきの目的が新 ≤ 旧でない（実装の誤り）：{key}、相対余裕 {row['reg_rel_margin']:.3g}")


# ---------------------------------------------------------------- q = 1 での推定し直し（照合。合否には使わない）
def refit_row(name: str, key: dict, fold: dict, fit: dict, saved: dict) -> dict:
    """q = 1 の重み付きの経路での推定と、030740 の保存値との相対差。gated・exp・linear：開始点ごとの loss、採用開始点、採用係数。direct：β、β のスコア。"""
    saved_fit = saved_candidate_row(saved["fits"], key, name)
    saved_metric = saved_candidate_row(saved["metrics"], key, name)
    unit = unit_weights(train_counts(fold["c3"]))
    train_mse = objective(fit["train_pred"], fold["obs"], fold["c3"], unit)["loss"]
    held_mse = float(np.mean((fit["held_pred"] - fold["held_obs"].mean(0)) ** 2))
    row = dict(candidate=name, **key, rel_diff_train_mse=relative_difference(train_mse, saved_fit.train_mse),
               rel_diff_held_ca_mse=relative_difference(held_mse, saved_metric.ca_mse))
    if name == "direct":
        scores = fit["beta_table"].merge(saved_beta_scores(saved["beta_scores"], key), on=["beta", "inner_held"], suffixes=("", "_saved"), validate="one_to_one")
        if len(scores) != len(fit["beta_table"]):
            raise ValueError(f"β のスコアの表が保存値と対応しない：{key}")
        row.update(beta_refit=fit["coef"]["beta"], beta_saved=float(saved_fit.beta),
                   max_rel_diff_beta_score=float(np.max(np.abs(scores.mse / scores.mse_saved - 1))))
        return row
    saved_table = saved_starts_table(saved["starts"], key, name)
    row.update(max_rel_diff_start_loss=float(np.max(np.abs(fit["table"].loss / saved_table.loss - 1))),
               start_refit=int(fit["table"].loss.idxmin()), start_saved=int(saved_table.loss.idxmin()),
               max_rel_diff_coef=max(relative_difference(fit["coef"][k], saved_fit[k]) for k in COEF_NAMES[name]))
    return row


def saved_beta_scores(table: pd.DataFrame, key: dict) -> pd.DataFrame:
    """保存した direct_beta_scores.csv の、key の全 β × 全内側 fold（beta、inner_held、mse）。"""
    rows = table[(table.model == key["model"]) & (table.search == key["search"]) & (table.fresh_seed == key["fresh_seed"])
                 & (table.held_out == key["held_out"])]
    return rows[["beta", "inner_held", "mse"]]


def record_refit(folder: str, key: dict, fold: dict, bounds: dict, saved: dict) -> None:
    fits, _ = fit_fold_weighted(fold, bounds, unit_weights)
    for name in CANDIDATES:
        append_wide(os.path.join(folder, "check_refit.csv"), REFIT_COLUMNS, refit_row(name, key, fold, fits[name], saved))


# ---------------------------------------------------------------- 集計
def pooled_individual_references(calcium: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    """参照 pooled_train3_individual：train3 の全個体の平均波形（個体数で重み付けした平均）の指標。"""
    concentrations = sorted(set(log10_c))
    rows = []
    for held in concentrations:
        kind = "外挿の fold（端の濃度）" if held in (min(concentrations), max(concentrations)) else "内側の fold"
        rows.append(dict(held_out=held, reference="pooled_train3_individual", fold_kind=kind,
                         **held_metrics_of(calcium[log10_c != held].mean(0), calcium[log10_c == held])))
    return pd.DataFrame(rows)


def weight_differences(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Δ = MSE(濃度等重み) − MSE(個体等重み、030740)。候補 × 状態 × held の行と、候補 × 状態の 4 fold 平均の行。"""
    merged = new.merge(old[["candidate", *KEY, "ca_mse"]], on=["candidate", *KEY], suffixes=("_new", "_old"), validate="one_to_one")
    if len(merged) != len(new):
        raise ValueError("030740 の fold_metrics に対応しない行がある")
    merged["delta"] = merged.ca_mse_new - merged.ca_mse_old
    rows = merged[["candidate", *KEY, "fold_kind", "ca_mse_old", "ca_mse_new", "delta"]]
    mean = (merged.groupby(["candidate", "model", "search", "fresh_seed"])[["ca_mse_old", "ca_mse_new", "delta"]].mean().reset_index()
            .assign(held_out="4 fold 平均", fold_kind="全 fold"))
    return pd.concat([rows, mean], ignore_index=True)


def weight_sign_tags(differences_table: pd.DataFrame) -> pd.DataFrame:
    """weight_differences に前段と同じ符号タグを付ける（候補ごと・held ごと）。符号の記述だけに使う。"""
    return sign_tags(differences_table.rename(columns={"candidate": "pair"}).assign(role="主"))


def near_summary(near: pd.DataFrame, prefix: str) -> dict:
    """1.01 倍以内の開始点の数、σ の下限（at_bound に sigma を含む）と内部の数・混在、between と held の MSE の範囲。"""
    floor = near.at_bound.fillna("").str.contains("sigma")
    return {f"{prefix}_n": len(near), f"{prefix}_n_sigma_floor": int(floor.sum()), f"{prefix}_n_interior": int((~floor).sum()),
            f"{prefix}_mixed": bool(floor.any() and (~floor).any()), f"{prefix}_between_min": float(near.between.min()),
            f"{prefix}_between_max": float(near.between.max()), f"{prefix}_held_mse_min": float(near.held_ca_mse.min()),
            f"{prefix}_held_mse_max": float(near.held_ca_mse.max())}


def near_ties(starts: pd.DataFrame) -> pd.DataFrame:
    """腕 × 候補 × 推定ごとに、loss の 1.01 倍以内と between の 1.01 倍以内の開始点を数える。

    loss は within を含み、その大きさは腕で違う。loss の 1.01 倍以内の数は腕の間でそのまま比べられない。
    """
    rows = []
    for (arm, name, *state), g in starts.groupby(["weighting", "candidate", *KEY]):
        if g.between.min() <= 0:
            raise ValueError(f"between の最小が 0 以下：{arm} {name} {state}")
        rows.append(dict(weighting=arm, candidate=name, **dict(zip(KEY, state)),
                         **near_summary(g[g.loss <= NEAR_FACTOR * g.loss.min()], "loss"),
                         **near_summary(g[g.between <= NEAR_FACTOR * g.between.min()], "between")))
    return pd.DataFrame(rows)


def plot_overlay(path: str, predictions: pd.DataFrame, calcium: np.ndarray, log10_c: np.ndarray, title: str) -> None:
    """行 = 外した濃度、列 = 候補。青 = 個体等重み（030740 の解の再計算）、赤 = 濃度等重み（細線 = seed ごと、太線 = 平均）。"""
    plt = plot._pyplot()
    t = data.time_axis()
    concentrations = sorted(set(log10_c))
    wave_cols = [f"t{k}" for k in range(data.N_FRAMES)]
    fig, axes = plt.subplots(len(concentrations), len(CANDIDATES), figsize=(3.3 * len(CANDIDATES), 2.5 * len(concentrations)),
                             sharex=True, sharey="row", squeeze=False)
    for i, held in enumerate(concentrations):
        obs = calcium[log10_c == held]
        for j, name in enumerate(CANDIDATES):
            ax = axes[i, j]
            ax.plot(t, obs.T, color="0.85", lw=0.4)
            ax.plot(t, obs.mean(0), color="k", lw=1.4)
            for weighting, color in ((INDIVIDUAL, "#1f77b4"), (CONCENTRATION, "#d62728")):
                p = predictions[(predictions.weighting == weighting) & (predictions.candidate == name) & (predictions.held_out == held)][wave_cols].to_numpy()
                ax.plot(t, p.T, color=color, lw=0.4, alpha=0.4)
                ax.plot(t, p.mean(0), color=color, lw=1.6)
            ax.axvspan(10, 20, color="y", alpha=0.12, lw=0)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"外した 10^{held:g}\nCa %ΔF/F0")
    for ax in axes[-1]:
        ax.set_xlabel("時刻 [s]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def iter_states(searches: list, seeds: list, with_b1: bool, selected: pd.DataFrame, config: dict, concentrations: list):
    """状態ごとに (base key、xV {c: (T, 100)}、V の読み出しの β) を返す。T100（探索 × fresh seed）→ B1（補助）。"""
    for search in searches:
        rows = selected[(selected.model == "T100") & (selected.search == search)]
        if len(rows) != 1:
            raise ValueError(f"selected.csv に T100 探索 {search} が 1 行に決まらない")
        for seed in seeds:
            print(f"T100 探索 {search} seed {seed} 開始 {time.strftime('%H:%M:%S')}", flush=True)
            yield (dict(model="T100", search=search, fresh_seed=seed), readout_features("T100", json.loads(rows.iloc[0].params), seed, concentrations),
                   float(rows.iloc[0].beta))
    if with_b1:
        print(f"B1 開始 {time.strftime('%H:%M:%S')}", flush=True)
        yield dict(B1_KEY), b1_states(config, concentrations), float(config["readout"]["beta_grid"][0])


def iter_folds(base: dict, states: dict, beta: float, observed: dict, fresh: pd.DataFrame):
    """fold ごとに (key、fold、保存した held の V の MSE) を返す。T100 は held の V の MSE を fresh_scores.csv と照合する（B1 は保存値が無い）。"""
    z_states = {c: direct_ca.filter_states(x, TAU_K) for c, x in states.items()}
    for f, held in enumerate(observed["concentrations"]):
        key = dict(**base, held_out=held)
        readout = readout_fold(states, beta, held, observed["voltage"], observed["log10_c"])
        v_saved = None
        if base["model"] == "T100":
            v_saved = saved_v_mse(fresh, key, f)
            check_v_mse(key, readout["v_mse"], v_saved)
        yield key, make_fold(states, z_states, readout, observed["calcium"], observed["log10_c"], held), v_saved


def record_old_arm(folder: str, states_of, observed: dict, saved: dict) -> None:
    """旧解の再計算を全状態で行い、check_saved.csv に全件の差を書いてから、基準を超えた件があれば止める。"""
    rows = []
    for base, states, beta in states_of():
        arrays = {}
        for key, fold, _ in iter_folds(base, states, beta, observed, saved["fresh"]):
            rows += record_old_fold(folder, key, fold, saved, arrays)
        save_start_predictions(folder, INDIVIDUAL, base, arrays)
    failed = [r for r in rows if not r["passed"]]
    print(f"旧解の再計算：{len(rows)} 件、基準超え {len(failed)} 件、最大の相対差 "
          f"{max(max(r['rel_diff_train_mse'], r['rel_diff_held_ca_mse']) for r in rows):.3g}", flush=True)
    if failed:
        raise ValueError(f"旧解の再計算が 030740 の保存値と {TOLERANCE} で一致しない：{len(failed)} 件（check_saved.csv）")


def run_state(folder: str, base: dict, states: dict, beta: float, observed: dict, saved: dict, bounds: dict, refit_check: bool) -> None:
    """1 状態の 4 fold：濃度等重みの推定、保存、両方の目的での評価、（--refit-check）q = 1 の推定し直し。"""
    arrays = {}
    for key, fold, v_saved in iter_folds(base, states, beta, observed, saved["fresh"]):
        fits, q = fit_fold_weighted(fold, bounds, concentration_weights)
        record_new_fold(folder, key, fold, fits, q, observed["concentrations"], v_saved, arrays)
        record_v_mse_by_concentration(folder, key, fold, observed["voltage"], observed["log10_c"])
        record_eval(folder, key, fold, saved, fits, q)
        if refit_check:
            record_refit(folder, key, fold, bounds, saved)
    save_start_predictions(folder, CONCENTRATION, base, arrays)


def read_saved(name: str) -> pd.DataFrame:
    """030740 の保存した表。浮動小数は round_trip の読み込みで、保存した 17 桁を 1 ulp もずらさずに戻す（β の格子との一致にも必要）。"""
    return pd.read_csv(os.path.join(PREVIOUS, name), float_precision="round_trip")


def write_plan(folder: str, searches: list, seeds: list, with_b1: bool, refit_check: bool, write_tags: bool, bounds: dict) -> None:
    json.dump(dict(plan=f"{PLAN}（1〜11 節。10・11 節が前の節を置き換える）", candidates=list(CANDIDATES), n_params=N_PARAMS, searches=searches,
                   fresh_seeds=seeds, with_b1=with_b1, refit_check=refit_check, tau_k=TAU_K,
                   weights="q_c = N_train / (m n_c)（浮動小数）。direct の内側 fold は残る 2 濃度で q' = N_inner / (2 n_c) を計算し直す",
                   bounds=dict(gated=bounds, exp=EXP_BOUNDS, linear=LINEAR_BOUNDS), beta_grid=BETA_GRID, n_starts=N_STARTS, start_seed=START_SEED,
                   pairs=[list(p) for p in PAIRS], previous=PREVIOUS, tolerance=TOLERANCE, near_factor=NEAR_FACTOR,
                   v_check_tolerance=V_CHECK_TOLERANCE, pathway_check_tolerance=CHECK_TOLERANCE,
                   sign_tags=dict(written=write_tags, rule="3 探索の seed 平均が同符号かつ 15 個中 %d 個以上が同符号" % SIGN_MIN_COUNT,
                                  note="符号の記述だけに使う。主の単位は fold（15 設定は独立でない）"),
                   run_order="旧解の再計算と照合（全状態）→ T100：探索 × seed × fold（held の昇順）→ B1 → 集計・図",
                   solver=dict(method="trf", ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev="既定（100 × 変数の数）", jac="2-point",
                               scipy=scipy.__version__, numpy=np.__version__),
                   adoption_rule="重み付きの train loss が最小の開始点（同値は番号の小さい点）。direct は内側 3 fold（q' で解く）の平均波形の MSE が最小の β（同値は大きい β）",
                   v_readout="各 fold の train3 で β* 固定・個体の重みのまま（両方の腕で同じ）",
                   selection_seeds_not_used_in_main=SELECTION_SEEDS, test_read=False),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--searches", type=int, nargs="+", default=list(SEARCH_SET))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(N_FRESH)), help="FRESH_SEEDS の添字")
    parser.add_argument("--b1", action=argparse.BooleanOptionalAction, default=True, help="B1 補助を含めるか")
    parser.add_argument("--refit-check", action="store_true", help="q = 1 で推定し直して 030740 と比べる（check_refit.csv）")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    purpose = (f"Ca の濃度の重みの比較（T100 探索 {args.searches}、seed 添字 {args.seeds}、B1 補助 {args.b1}、q = 1 の推定し直し {args.refit_check}）")
    with output.run_folder(args.name, purpose) as folder:
        build(folder, args.searches, [FRESH_SEEDS[i] for i in args.seeds], args.b1, args.refit_check)


def build(folder: str, searches: list, seeds: list, with_b1: bool, refit_check: bool) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings).to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    voltage, calcium, log10_c = data.load_traces(recordings)
    pd.DataFrame([dict(file=f, sha256=file_sha256(f)) for f in CODE_FILES]).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    config = json.load(open(CONFIG))
    if len(config["readout"]["beta_grid"]) != 1:
        raise ValueError("B1 の β は beta_grid の唯一の値（選び直さない）")
    bounds = config["calcium"]["bounds"]
    write_tags = sorted(searches) == list(SEARCH_SET) and len(seeds) == N_FRESH
    write_plan(folder, searches, seeds, with_b1, refit_check, write_tags, bounds)
    pd.concat([references(calcium, log10_c), pooled_individual_references(calcium, log10_c)], ignore_index=True).to_csv(
        os.path.join(folder, "references.csv"), index=False)
    weights_table(log10_c).to_csv(os.path.join(folder, "weights.csv"), index=False)
    os.makedirs(os.path.join(folder, "start_predictions"))

    concentrations = sorted(set(log10_c))
    observed = dict(voltage=voltage, calcium=calcium, log10_c=log10_c, concentrations=concentrations)
    saved = dict(fits=read_saved("fits.csv"), metrics=read_saved("fold_metrics.csv"), starts=read_saved("fit_starts.csv"),
                 beta_scores=read_saved("direct_beta_scores.csv"), fresh=pd.read_csv(os.path.join(STRUCTURE, "fresh_scores.csv")))
    selected = pd.read_csv(os.path.join(STRUCTURE, "selected.csv"))
    states_of = partial(iter_states, searches, seeds, with_b1, selected, config, concentrations)

    record_old_arm(folder, states_of, observed, saved)
    for base, states, beta in states_of():
        run_state(folder, base, states, beta, observed, saved, bounds, refit_check)

    metrics = pd.read_csv(os.path.join(folder, "fold_metrics.csv"))
    diff = differences(metrics)
    diff.to_csv(os.path.join(folder, "differences.csv"), index=False)
    weight_diff = weight_differences(metrics, saved["metrics"])
    weight_diff.to_csv(os.path.join(folder, "weight_differences.csv"), index=False)
    if write_tags:
        sign_tags(diff).to_csv(os.path.join(folder, "sign_tags.csv"), index=False)
        weight_sign_tags(weight_diff).to_csv(os.path.join(folder, "weight_sign_tags.csv"), index=False)
    near_ties(pd.read_csv(os.path.join(folder, "fit_starts.csv"))).to_csv(os.path.join(folder, "near_ties.csv"), index=False)
    os.makedirs(os.path.join(folder, "figures"))
    predictions = pd.read_csv(os.path.join(folder, "held_predictions.csv"))
    for search in searches:
        plot_overlay(os.path.join(folder, "figures", f"held_ca_weights_search{search}.png"),
                     predictions[(predictions.model == "T100") & (predictions.search == search)], calcium, log10_c,
                     f"T100 探索 {search}：外した濃度の Ca の予測（青 = 個体等重み、赤 = 濃度等重み、細線 = seed ごと、太線 = 平均）、黒 = 実測の平均、灰 = 個体")
    if with_b1:
        plot_overlay(os.path.join(folder, "figures", "held_ca_weights_b1.png"), predictions[predictions.model == "B1"], calcium, log10_c,
                     "B1（補助）：外した濃度の Ca の予測（青 = 個体等重み、赤 = 濃度等重み）、黒 = 実測の平均、灰 = 個体")
    print(folder)


if __name__ == "__main__":
    main()
