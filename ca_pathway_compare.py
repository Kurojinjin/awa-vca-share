"""固定状態での Ca 経路の比較（docs/ca_pathway_plan.md 第 2 版）。V の側は固定し、V → Ca の経路だけを入れ替える。

使い方（リポジトリの根から）:
    python ca_pathway_compare.py --name ca_pathway_compare                                          # 本実行（T100 × 3 探索 × 5 seed × 4 fold と B1 補助）
    python ca_pathway_compare.py --searches 1 --seeds 0 1 --no-b1 --name ca_pathway_smoke           # 短い確認

各 fold（held = 外した濃度、昇順）で:
  1. train3（残り 3 濃度）の個体の V で、β* 固定のリッジ → wV → V̂（4 候補で共通）。T100 は held の V の MSE を fresh_scores.csv と照合する
  2. 4 候補を train3 の Ca で推定する
       gated  ：train.fit_calcium と同じ式（ca_structure_compare.fit_calcium_logged）
       exp    ：J = A exp(V̂/σ)、変数 (log A, log σ, log τC)
       linear ：J = a V̂、変数 (log a, log τC)
       direct ：K[xV wCa]、ridge の β は train3 の内側 3 fold で選ぶ
     gated・exp・linear は Sobol 16 開始点 × least_squares（trf、既定停止）、train の MSE が最小の開始点を採用
  3. held の V̂（direct は xV）から Ca を予測し、held の個体平均の Ca 波形と比べる。held の V・Ca で選び直さない
  4. T100 は gated を、保存した係数で再計算（最適化なし）して 225309_ca_structure_compare と照合する（相対差 1e−9、外れたら止める）
     推定し直した gated と保存値との相対差は記録する（止めない）
状態：T100 の structure_compare 選択値 × 探索 × fresh seed（主）。B1（search_selected、seed 20261109）は補助。選択 seed は主に使わない。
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
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa_vca import data, direct_ca, exp_drive, linear_drive, model, output, plot, reservoir, train
from awa_vca.data import file_sha256
from ca_structure_compare import N_STARTS, START_SEED, TAU_K, V_CHECK_TOLERANCE, fit_calcium_logged, held_metrics, references
from run import check_source_hashes
from search_compare import append_csv
from structure_compare import FRESH_SEEDS, SELECTION_SEEDS, readout_features

STRUCTURE = "results/2026-11-09/213015_structure_compare"
CA_STRUCTURE = "results/2026-11-09/225309_ca_structure_compare"
CONFIG = "configs/search_selected.json"
PLAN = "docs/ca_pathway_plan.md"
B1_KEY = dict(model="B1", search=0, fresh_seed=20261109)
CHECK_TOLERANCE = 1e-9                               # gated の保存値の再計算（最適化なし）
BETA_GRID = [float(b) for b in np.logspace(-6, 4, 11)]
CANDIDATES = ("gated", "exp", "linear", "direct")
N_PARAMS = dict(gated=4, exp=3, linear=2, direct=100)
GATED_NAMES = tuple(train.CA_NAMES)
EXP_NAMES = ("log_a", "sigma", "tau_c")
LINEAR_NAMES = ("a", "tau_c")
EXP_BOUNDS = dict(log_a=[-40.0, float(np.log(1000))], sigma=[0.05, 5], tau_c=[0.1, 30])
LINEAR_BOUNDS = dict(a=[0.001, 1000], tau_c=[0.1, 30])
EXP_LOWER = np.array([-40.0, np.log(0.05), np.log(0.1)])           # 変数 (log A, log σ, log τC)
EXP_UPPER = np.array([np.log(1000), np.log(5), np.log(30)])
LINEAR_LOWER = np.log([0.001, 0.1])                                # 変数 (log a, log τC)
LINEAR_UPPER = np.log([1000, 30])
PAIRS = [("exp", "gated", "主"), ("linear", "gated", "主"), ("direct", "gated", "主"), ("direct", "linear", "補助")]
SEARCH_SET = (1, 2, 3)
N_FRESH = len(FRESH_SEEDS)
SIGN_MIN_COUNT = 12                                  # 15 個（3 探索 × 5 seed）のうち同符号がこの数以上

KEY = ["model", "search", "fresh_seed", "held_out"]
COEF_COLUMNS = ["theta", "sigma", "g0", "tau_c", "log_a", "a"]
START_COLUMNS = ["start", *[f"start_{k}" for k in COEF_COLUMNS], "cost", "loss", "n_residuals", "status", "message", "nfev", "njev",
                 "optimality", "active_mask", "at_bound", "seconds", *COEF_COLUMNS]
STARTS_COLUMNS = ["candidate", *KEY, *START_COLUMNS, "held_ca_mse"]
FITS_COLUMNS = ["candidate", *KEY, "fold_kind", "n_params", *COEF_COLUMNS, "beta", "beta_at_grid_edge", "train_mse", "status", "at_bound",
                "n_starts_nonconverged", "status_counts", "loss_min", "loss_median", "loss_max", "n_starts_within_1pct",
                "n_starts_at_bound", "seconds", "vhat_train_min", "vhat_train_max", "vhat_held_min", "vhat_held_max",
                "gate_z_train_min", "gate_z_train_max", "gate_z_held_min", "gate_z_held_max", "gate_phi_train_max", "gate_phi_held_max",
                "log_a_equivalent", "exp_vhat_over_sigma_train_max", "exp_vhat_over_sigma_held_max"]
CODE_FILES = ["ca_pathway_compare.py", "awa_vca/exp_drive.py", "awa_vca/linear_drive.py", "awa_vca/direct_ca.py", "tests/test_ca_pathways.py",
              "ca_structure_compare.py", "structure_compare.py", "search_compare.py", "run.py", "awa_vca/model.py", "awa_vca/calcium.py",
              "awa_vca/train.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/data.py", "awa_vca/output.py",
              PLAN, "docs/ca_structure_plan.md", CONFIG, "data/recordings.csv",
              os.path.join(STRUCTURE, "selected.csv"), os.path.join(STRUCTURE, "fresh_scores.csv"),
              os.path.join(CA_STRUCTURE, "fits.csv"), os.path.join(CA_STRUCTURE, "fold_metrics.csv")]


# ---------------------------------------------------------------- 候補ごとの予測（係数と V̂ だけから。観測の Ca は受け取らない）
def predict_gated(voltage: np.ndarray, coef: dict) -> np.ndarray:
    """V̂ (T,) → F̂Ca (T,)。coef：theta, sigma, g0, tau_c。"""
    return model.predict_calcium(voltage, model.CalciumParams(**coef), TAU_K)["calcium"]


def predict_exp(voltage: np.ndarray, coef: dict) -> np.ndarray:
    """V̂ (T,) → F̂Ca (T,)。coef：log_a, sigma, tau_c。"""
    return exp_drive.predict_calcium(voltage, coef["log_a"], coef["sigma"], coef["tau_c"], TAU_K)["calcium"]


def predict_linear(voltage: np.ndarray, coef: dict) -> np.ndarray:
    """V̂ (T,) → F̂Ca (T,)。coef：a, tau_c。"""
    return linear_drive.predict_calcium(voltage, coef["a"], coef["tau_c"], TAU_K)["calcium"]


PREDICT = dict(gated=predict_gated, exp=predict_exp, linear=predict_linear)
COEF_NAMES = dict(gated=GATED_NAMES, exp=EXP_NAMES, linear=LINEAR_NAMES)


# ---------------------------------------------------------------- exp・linear の推定（gated と同じ手順）
def exp_coefficients(p: np.ndarray) -> dict:
    """変数 (log A, log σ, log τC) → 係数。"""
    return dict(log_a=float(p[0]), sigma=float(np.exp(p[1])), tau_c=float(np.exp(p[2])))


def linear_coefficients(p: np.ndarray) -> dict:
    """変数 (log a, log τC) → 係数。"""
    return dict(a=float(np.exp(p[0])), tau_c=float(np.exp(p[1])))


def stacked_residual(predict, voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """train3 の個体ごとの (予測 − 観測) を濃度の昇順に連結する (Σ n_c T,)。predict：V̂_c (T,) → (T,)。"""
    return np.concatenate([(predict(voltage_hat[c])[None] - calcium_obs[log10_c == c]).ravel() for c in sorted(voltage_hat)])


def multistart_fit(residual, lower: np.ndarray, upper: np.ndarray, to_coefficients) -> pd.DataFrame:
    """Sobol 16 開始点（scramble、seed 0）× least_squares（trf、既定停止）。開始点ごとの行（fit_calcium_logged と同じ列）。"""
    starts = lower + qmc.Sobol(len(lower), scramble=True, seed=START_SEED).random(N_STARTS) * (upper - lower)
    rows = []
    for i, start in enumerate(starts):
        perf = time.perf_counter()
        result = least_squares(residual, start, bounds=(lower, upper), method="trf")
        seconds = time.perf_counter() - perf
        position = (result.x - lower) / (upper - lower)
        coef = to_coefficients(result.x)
        rows.append(dict(start=i, **{f"start_{k}": v for k, v in to_coefficients(start).items()},
                         cost=float(result.cost), loss=float(np.mean(result.fun ** 2)), n_residuals=int(result.fun.size),
                         status=int(result.status), message=result.message, nfev=int(result.nfev),
                         njev=int(result.njev) if result.njev is not None else -1, optimality=float(result.optimality),
                         active_mask=" ".join(str(int(a)) for a in result.active_mask),
                         at_bound=";".join(n for n, z in zip(coef, position) if z < 0.01 or z > 0.99),
                         seconds=seconds, **coef))
    return pd.DataFrame(rows)


def best_coefficients(table: pd.DataFrame, names: tuple) -> dict:
    """train の MSE が最小の開始点（同値は番号の小さい点）の係数。"""
    best = table.loc[table.loss.idxmin()]
    return {k: float(best[k]) for k in names}


def fit_exp_logged(voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> tuple:
    """指数駆動の推定。voltage_hat {c: (T,)}、calcium_obs (recordings, T)。返り値：採用した係数、開始点ごとの表。"""
    def residual(p):
        coef = exp_coefficients(p)
        return stacked_residual(lambda v: predict_exp(v, coef), voltage_hat, calcium_obs, log10_c)

    table = multistart_fit(residual, EXP_LOWER, EXP_UPPER, exp_coefficients)
    return best_coefficients(table, EXP_NAMES), table


def fit_linear_logged(voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> tuple:
    """線形駆動の推定。voltage_hat {c: (T,)}、calcium_obs (recordings, T)。返り値：採用した係数、開始点ごとの表。"""
    def residual(p):
        coef = linear_coefficients(p)
        return stacked_residual(lambda v: predict_linear(v, coef), voltage_hat, calcium_obs, log10_c)

    table = multistart_fit(residual, LINEAR_LOWER, LINEAR_UPPER, linear_coefficients)
    return best_coefficients(table, LINEAR_NAMES), table


def fit_gated(voltage_hat: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, bounds: dict) -> tuple:
    """gated の推定（ca_structure_compare.fit_calcium_logged そのまま）。返り値：採用した係数 dict、開始点ごとの表。"""
    ca, table = fit_calcium_logged(voltage_hat, calcium_obs, log10_c, bounds)
    return dict(vars(ca)), table


# ---------------------------------------------------------------- 1 fold
def readout_fold(states: dict, beta: float, held: float, voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """train3 で V の読み出し wV（β 固定）を解き、V̂ を作る。states {c: xV (T, 100)}、voltage (recordings, T)。"""
    train3 = [c for c in sorted(set(log10_c)) if c != held]
    mask = np.isin(log10_c, train3)
    terms = train.gram_terms({c: states[c] for c in train3}, voltage[mask], log10_c[mask])
    w = train.solve_readout(terms, train3, beta)
    v_held = states[held] @ w
    v_mse = float(np.mean((v_held - voltage[log10_c == held].mean(0)) ** 2))
    return dict(train3=train3, mask=mask, voltage_hat={c: states[c] @ w for c in train3}, v_held=v_held, v_mse=v_mse)


def run_fit(fitter, name: str, readout: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> dict:
    """gated・exp・linear の 1 候補。calcium_obs・log10_c は train3 の分。"""
    perf = time.perf_counter()
    coef, table = fitter(readout["voltage_hat"], calcium_obs, log10_c)
    seconds = time.perf_counter() - perf
    predict = PREDICT[name]
    return dict(coef=coef, table=table, beta_table=None, seconds=seconds, train_mse=float(table.loss.min()),
                train_pred={c: predict(v, coef) for c, v in readout["voltage_hat"].items()}, held_pred=predict(readout["v_held"], coef))


def mean_squared_error(prediction: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> float:
    """train3 の全個体・全フレームの平均二乗誤差。prediction {c: (T,)}。"""
    return float(np.mean(stacked_residual(lambda v: v, prediction, calcium_obs, log10_c) ** 2))


def fit_direct(states: dict, z_states: dict, readout: dict, calcium_obs: np.ndarray, log10_c: np.ndarray, held: float) -> dict:
    """直接 Ca：β を内側 3 fold で選び、train3 全体で解き直す。states {c: xV}、z_states {c: K[xV]}（全濃度）。"""
    train3 = readout["train3"]
    z3 = {c: z_states[c] for c in train3}
    perf = time.perf_counter()
    beta, beta_table = direct_ca.select_beta(z3, calcium_obs, log10_c, BETA_GRID)
    w = direct_ca.solve(direct_ca.gram_terms(z3, calcium_obs, log10_c), train3, beta)
    seconds = time.perf_counter() - perf
    train_pred = {c: direct_ca.predict_calcium(states[c], w, TAU_K) for c in train3}
    return dict(coef=dict(beta=beta), table=None, beta_table=beta_table, seconds=seconds,
                train_mse=mean_squared_error(train_pred, calcium_obs, log10_c), train_pred=train_pred,
                held_pred=direct_ca.predict_calcium(states[held], w, TAU_K))


def fit_fold(states: dict, z_states: dict, readout: dict, calcium: np.ndarray, log10_c: np.ndarray, held: float, bounds: dict) -> dict:
    """4 候補を train3 の Ca で推定する。返り値 {candidate: dict(coef, table, beta_table, seconds, train_mse, train_pred, held_pred)}。"""
    obs, c3 = calcium[readout["mask"]], log10_c[readout["mask"]]
    return dict(gated=run_fit(partial(fit_gated, bounds=bounds), "gated", readout, obs, c3),
                exp=run_fit(fit_exp_logged, "exp", readout, obs, c3),
                linear=run_fit(fit_linear_logged, "linear", readout, obs, c3),
                direct=fit_direct(states, z_states, readout, obs, c3, held))


# ---------------------------------------------------------------- 照合
def saved_row(table: pd.DataFrame, key: dict) -> pd.Series:
    """保存した表から、key（model, search, fresh_seed, held_out）に当たる 1 行。ちょうど 1 行でなければ止める。"""
    rows = table[(table.model == key["model"]) & (table.search == key["search"]) & (table.fresh_seed == key["fresh_seed"])
                 & (table.held_out == key["held_out"])]
    if len(rows) != 1:
        raise ValueError(f"保存した表で key が 1 行に決まらない：{key}、{len(rows)} 行")
    return rows.iloc[0]


def saved_v_mse(fresh: pd.DataFrame, key: dict, fold: int) -> float:
    """fresh_scores.csv の、その fold の held の V の MSE。"""
    rows = fresh[(fresh.model == key["model"]) & (fresh.search == key["search"]) & (fresh.fresh_seed == key["fresh_seed"]) & (fresh.fold == fold)]
    if len(rows) != 1:
        raise ValueError(f"fresh_scores.csv で key が 1 行に決まらない：{key} fold {fold}")
    return float(rows.mse.iloc[0])


def check_v_mse(key: dict, v_mse: float, saved: float) -> None:
    if abs(v_mse / saved - 1) > V_CHECK_TOLERANCE:
        raise ValueError(f"held の V の MSE が fresh_scores.csv と一致しない：{key}、{v_mse} と {saved}")


def relative_difference(value: float, saved: float) -> float:
    return abs(value / saved - 1)


def check_gated(folder: str, key: dict, readout: dict, fits: dict, saved_fits: pd.DataFrame, saved_metrics: pd.DataFrame,
                calcium: np.ndarray, log10_c: np.ndarray) -> None:
    """(a) 保存した gated の係数で、最適化なしに train の MSE と held の Ca の MSE を計算し直す（1e−9 で一致しなければ止める）。
    (b) 推定し直した gated の train の MSE・held の Ca の MSE・係数の、保存値との相対差を記録する（止めない）。"""
    saved_fit, saved_metric = saved_row(saved_fits, key), saved_row(saved_metrics, key)
    saved_coef = {k: float(saved_fit[k]) for k in GATED_NAMES}
    held_obs = calcium[log10_c == key["held_out"]]
    train_pred = {c: predict_gated(v, saved_coef) for c, v in readout["voltage_hat"].items()}
    recomputed_train = mean_squared_error(train_pred, calcium[readout["mask"]], log10_c[readout["mask"]])
    recomputed_held = held_metrics(predict_gated(readout["v_held"], saved_coef), held_obs, "ca_")["ca_mse"]
    refit = fits["gated"]
    refit_held = held_metrics(refit["held_pred"], held_obs, "ca_")["ca_mse"]
    row = dict(**key, saved_train_mse=float(saved_fit.train_mse), recomputed_train_mse=recomputed_train,
               rel_diff_recomputed_train_mse=relative_difference(recomputed_train, saved_fit.train_mse),
               saved_held_ca_mse=float(saved_metric.ca_mse), recomputed_held_ca_mse=recomputed_held,
               rel_diff_recomputed_held_ca_mse=relative_difference(recomputed_held, saved_metric.ca_mse),
               refit_train_mse=refit["train_mse"], rel_diff_refit_train_mse=relative_difference(refit["train_mse"], saved_fit.train_mse),
               refit_held_ca_mse=refit_held, rel_diff_refit_held_ca_mse=relative_difference(refit_held, saved_metric.ca_mse),
               **{f"rel_diff_refit_{k}": relative_difference(refit["coef"][k], saved_coef[k]) for k in GATED_NAMES})
    row["passed"] = bool(row["rel_diff_recomputed_train_mse"] <= CHECK_TOLERANCE and row["rel_diff_recomputed_held_ca_mse"] <= CHECK_TOLERANCE)
    append_csv(os.path.join(folder, "gated_check.csv"), row)
    if not row["passed"]:
        raise ValueError(f"gated の保存値の再計算が基準を満たさない：{key}、train {row['rel_diff_recomputed_train_mse']:.3g}、"
                         f"held {row['rel_diff_recomputed_held_ca_mse']:.3g}")


# ---------------------------------------------------------------- 保存
def append_wide(path: str, columns: list, row: dict) -> None:
    """列を固定して追記する。候補に当てはまらない列は空欄。columns に無い値があれば止める。"""
    extra = set(row) - set(columns)
    if extra:
        raise ValueError(f"{path}: 列に無い値 {sorted(extra)}")
    append_csv(path, {c: row.get(c) for c in columns})


def fold_kind(held: float, concentrations: list) -> str:
    """端の濃度（外挿）か、内側か。"""
    return "外挿の fold" if held in (min(concentrations), max(concentrations)) else "内側の fold"


def starts_summary(table: pd.DataFrame) -> dict:
    """開始点ごとの表から、採用解の状態と開始点の loss の幅。"""
    best = table.loc[table.loss.idxmin()]
    return dict(status=int(best.status), at_bound=best.at_bound, n_starts_nonconverged=int((table.status == 0).sum()),
                status_counts=json.dumps(table.status.value_counts().sort_index().to_dict()),
                loss_min=float(table.loss.min()), loss_median=float(table.loss.median()), loss_max=float(table.loss.max()),
                n_starts_within_1pct=int((table.loss <= 1.01 * best.loss).sum()), n_starts_at_bound=int((table.at_bound != "").sum()))


def gated_diagnostics(coef: dict, vhat_train: np.ndarray, v_held: np.ndarray) -> dict:
    """z = (V̂ − θ)/σ の範囲、ゲート φ の最大、log A = log G0 − θ/σ（係数なので 1 つ）。"""
    z_train, z_held = (vhat_train - coef["theta"]) / coef["sigma"], (v_held - coef["theta"]) / coef["sigma"]
    return dict(gate_z_train_min=float(z_train.min()), gate_z_train_max=float(z_train.max()),
                gate_z_held_min=float(z_held.min()), gate_z_held_max=float(z_held.max()),
                gate_phi_train_max=float(1 / (1 + np.exp(-z_train.max()))), gate_phi_held_max=float(1 / (1 + np.exp(-z_held.max()))),
                log_a_equivalent=float(np.log(coef["g0"]) - coef["theta"] / coef["sigma"]))


def exp_diagnostics(coef: dict, vhat_train: np.ndarray, v_held: np.ndarray) -> dict:
    """V̂/σ の最大（exp の引数は log A + V̂/σ）。"""
    return dict(exp_vhat_over_sigma_train_max=float(vhat_train.max() / coef["sigma"]),
                exp_vhat_over_sigma_held_max=float(v_held.max() / coef["sigma"]))


def loss_split_rows(prediction: dict, calcium_obs: np.ndarray, log10_c: np.ndarray) -> list:
    """採用解の、train の濃度ごとの SSE・between・within。prediction {c: (T,)}。"""
    rows = []
    for c in sorted(prediction):
        obs = calcium_obs[log10_c == c]
        mean = obs.mean(0)
        rows.append(dict(train_concentration=c, n=len(obs), sse=float(((obs - prediction[c]) ** 2).sum()),
                         between=float(len(obs) * ((mean - prediction[c]) ** 2).sum()), within=float(((obs - mean) ** 2).sum())))
    return rows


def record_fold(folder: str, key: dict, readout: dict, fits: dict, calcium: np.ndarray, log10_c: np.ndarray,
                concentrations: list, v_mse_saved) -> None:
    """1 fold の全候補を、fits・fit_starts・direct_beta_scores・train_loss_split・fold_metrics・held_predictions に追記する。"""
    held = key["held_out"]
    kind = fold_kind(held, concentrations)
    held_obs = calcium[log10_c == held]
    held_mean = held_obs.mean(0)
    v_held = readout["v_held"]
    vhat_train = np.concatenate([readout["voltage_hat"][c] for c in readout["train3"]])
    extra = dict(gated=gated_diagnostics(fits["gated"]["coef"], vhat_train, v_held),
                 exp=exp_diagnostics(fits["exp"]["coef"], vhat_train, v_held), linear={},
                 direct=dict(beta_at_grid_edge=bool(fits["direct"]["coef"]["beta"] in (BETA_GRID[0], BETA_GRID[-1]))))
    for name in CANDIDATES:
        fit = fits[name]
        row = dict(candidate=name, **key, fold_kind=kind, n_params=N_PARAMS[name], **fit["coef"], train_mse=fit["train_mse"],
                   seconds=fit["seconds"], vhat_train_min=float(vhat_train.min()), vhat_train_max=float(vhat_train.max()),
                   vhat_held_min=float(v_held.min()), vhat_held_max=float(v_held.max()), **extra[name])
        if fit["table"] is not None:
            row.update(starts_summary(fit["table"]))
            for _, r in fit["table"].iterrows():
                start_coef = {k: float(r[k]) for k in COEF_NAMES[name]}
                start_mse = float(np.mean((PREDICT[name](v_held, start_coef) - held_mean) ** 2))     # 開始点ごとの解での held（記述用）
                append_wide(os.path.join(folder, "fit_starts.csv"), STARTS_COLUMNS, dict(candidate=name, **key, **r.to_dict(), held_ca_mse=start_mse))
        append_wide(os.path.join(folder, "fits.csv"), FITS_COLUMNS, row)
        for r in loss_split_rows(fit["train_pred"], calcium[readout["mask"]], log10_c[readout["mask"]]):
            append_csv(os.path.join(folder, "train_loss_split.csv"), dict(candidate=name, **key, **r))
        append_csv(os.path.join(folder, "fold_metrics.csv"),
                   dict(candidate=name, **key, fold_kind=kind, v_mse=readout["v_mse"], v_mse_saved=v_mse_saved,
                        **held_metrics(fit["held_pred"], held_obs, "ca_")))
        append_csv(os.path.join(folder, "held_predictions.csv"),
                   dict(candidate=name, kind="Ca", **key, **{f"t{k}": float(x) for k, x in enumerate(fit["held_pred"])}))
    append_csv(os.path.join(folder, "held_predictions.csv"),
               dict(candidate=None, kind="V", **key, **{f"t{k}": float(x) for k, x in enumerate(v_held)}))
    chosen = fits["direct"]["coef"]["beta"]
    for _, r in fits["direct"]["beta_table"].iterrows():
        append_csv(os.path.join(folder, "direct_beta_scores.csv"), dict(**key, **r.to_dict(), selected=bool(r.beta == chosen)))


# ---------------------------------------------------------------- 集計
def differences(metrics: pd.DataFrame) -> pd.DataFrame:
    """対の差 Δ = a − b（held の Ca の MSE）。状態ごとの行と、状態ごとの 4 fold 平均の行。"""
    table = metrics.pivot_table(index=KEY, columns="candidate", values="ca_mse")
    kinds = metrics.drop_duplicates("held_out").set_index("held_out").fold_kind
    rows = []
    for a, b, role in PAIRS:
        delta = table[a] - table[b]
        for (m, search, seed, held), value in delta.items():
            rows.append(dict(pair=f"{a} − {b}", role=role, model=m, search=search, fresh_seed=seed, held_out=held,
                             fold_kind=kinds[held], delta=value))
        for (m, search, seed), value in delta.groupby(level=[0, 1, 2]).mean().items():
            rows.append(dict(pair=f"{a} − {b}", role=role, model=m, search=search, fresh_seed=seed, held_out="4 fold 平均",
                             fold_kind="全 fold", delta=value))
    return pd.DataFrame(rows)


def sign_tag(search_means: list, deltas: np.ndarray) -> str:
    """符号の記述タグ。3 探索の seed 平均が同符号で、全 deltas（15 個）のうち同じ符号が SIGN_MIN_COUNT 以上なら「3 探索・seed で同じ符号」。

    符号の記述だけに使う。等価・効果の大きさ・差の有無の判定には使わない。seed は独立標本ではない。
    """
    signs = np.sign(search_means)
    if signs[0] == 0 or not (signs == signs[0]).all():
        return "探索によって変わる"
    same = int((np.sign(deltas) == signs[0]).sum())
    return "3 探索・seed で同じ符号" if same >= SIGN_MIN_COUNT else "3 探索で同じ符号"


def sign_tags(diff: pd.DataFrame) -> pd.DataFrame:
    """T100 の differences から、対 × held_out ごとに、探索ごとの seed 平均差、seed ごとの負/正の数、符号タグ。

    符号の記述だけに使う。等価・効果の大きさ・差の有無の判定には使わない。seed は独立標本ではない。
    """
    rows = []
    for (pair, held), g in diff[diff.model == "T100"].groupby(["pair", "held_out"], sort=False):
        deltas = g.delta.to_numpy()
        means = [float(g[g.search == s].delta.mean()) for s in SEARCH_SET]
        rows.append(dict(pair=pair, role=g.role.iloc[0], held_out=held, **{f"mean_delta_search{s}": m for s, m in zip(SEARCH_SET, means)},
                         n_negative=int((deltas < 0).sum()), n_positive=int((deltas > 0).sum()), n_total=len(deltas),
                         tag=sign_tag(means, deltas), fold_kind=g.fold_kind.iloc[0]))
    return pd.DataFrame(rows)


def plot_held(path: str, predictions: pd.DataFrame, calcium: np.ndarray, log10_c: np.ndarray, title: str) -> None:
    """行 = 外した濃度、列 = 候補。predictions：1 つの探索（または B1）の kind == "Ca" の行。"""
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
            p = predictions[(predictions.candidate == name) & (predictions.held_out == held)][wave_cols].to_numpy()
            ax.plot(t, p.T, color="#d62728", lw=0.5, alpha=0.5)
            ax.plot(t, p.mean(0), color="#d62728", lw=1.6)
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
def b1_states(config: dict, concentrations: list) -> dict:
    """configs/search_selected.json の reservoir 設定（seed 20261109）で xV {c: (T, 100)}。"""
    r = config["reservoir"]
    m = reservoir.make_matrices(r["seed"], r["n_upstream"], r["n_voltage"], r["density"], r["spectral_radius"], r["input_scale"], r["inter_scale"])
    return {c: reservoir.run(m, data.stimulus(c), r["alpha_s"], r["alpha_v"])[1] for c in concentrations}


def run_t100(folder, sel, seed, voltage, calcium, log10_c, bounds, fresh, saved_fits, saved_metrics) -> None:
    """T100 の 1 状態（探索 × fresh seed）の 4 fold。V の MSE と gated の保存値を照合する。"""
    concentrations = sorted(set(log10_c))
    states = readout_features("T100", json.loads(sel.params), seed, concentrations)
    z_states = {c: direct_ca.filter_states(x, TAU_K) for c, x in states.items()}
    for f, held in enumerate(concentrations):
        key = dict(model="T100", search=int(sel.search), fresh_seed=seed, held_out=held)
        readout = readout_fold(states, sel.beta, held, voltage, log10_c)
        saved_v = saved_v_mse(fresh, key, f)
        check_v_mse(key, readout["v_mse"], saved_v)
        fits = fit_fold(states, z_states, readout, calcium, log10_c, held, bounds)
        record_fold(folder, key, readout, fits, calcium, log10_c, concentrations, saved_v)
        check_gated(folder, key, readout, fits, saved_fits, saved_metrics, calcium, log10_c)


def run_b1(folder, config, voltage, calcium, log10_c, bounds) -> None:
    """B1（補助）の 4 fold。β は config の beta_grid の唯一の値。"""
    concentrations = sorted(set(log10_c))
    states = b1_states(config, concentrations)
    z_states = {c: direct_ca.filter_states(x, TAU_K) for c, x in states.items()}
    for held in concentrations:
        readout = readout_fold(states, config["readout"]["beta_grid"][0], held, voltage, log10_c)
        fits = fit_fold(states, z_states, readout, calcium, log10_c, held, bounds)
        record_fold(folder, dict(**B1_KEY, held_out=held), readout, fits, calcium, log10_c, concentrations, None)


def write_plan(folder: str, searches: list, seeds: list, with_b1: bool, write_tags: bool, bounds: dict) -> None:
    json.dump(dict(plan=f"{PLAN} 第 2 版", candidates=list(CANDIDATES), n_params=N_PARAMS, searches=searches, fresh_seeds=seeds,
                   with_b1=with_b1, b1_seed_is_selection_seed=True, tau_k=TAU_K,
                   bounds=dict(gated=bounds, exp=EXP_BOUNDS, linear=LINEAR_BOUNDS), beta_grid=BETA_GRID,
                   n_starts=N_STARTS, start_seed=START_SEED, pairs=[list(p) for p in PAIRS],
                   sign_tags=dict(written=write_tags, rule="3 探索の seed 平均が同符号かつ 15 個中 %d 個以上が同符号" % SIGN_MIN_COUNT,
                                  note="探索 1 2 3 × fresh seed 5 つがそろわない実行では出さない。符号の記述だけに使う"),
                   check_tolerance=CHECK_TOLERANCE, v_check_tolerance=V_CHECK_TOLERANCE,
                   run_order="T100：探索 × seed × fold（held の昇順）→ B1 → 集計・図",
                   solver=dict(method="trf", ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev="既定（100 × 変数の数）", jac="2-point",
                               scipy=scipy.__version__, numpy=np.__version__),
                   adoption_rule="train の MSE が最小の開始点（同値は番号の小さい点）。direct は内側 3 fold の平均波形の MSE が最小の β（同値は大きい β）",
                   selection_seeds_not_used_in_main=SELECTION_SEEDS, test_read=False),
              open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--searches", type=int, nargs="+", default=list(SEARCH_SET))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(N_FRESH)), help="FRESH_SEEDS の添字")
    parser.add_argument("--b1", action=argparse.BooleanOptionalAction, default=True, help="B1 補助を含めるか")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    purpose = f"Ca 経路の比較（T100 探索 {args.searches}、seed 添字 {args.seeds}、B1 補助 {args.b1}）"
    with output.run_folder(args.name, purpose) as folder:
        build(folder, args.searches, [FRESH_SEEDS[i] for i in args.seeds], args.b1)


def build(folder: str, searches: list, seeds: list, with_b1: bool) -> None:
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
    write_plan(folder, searches, seeds, with_b1, write_tags, bounds)
    references(calcium, log10_c).to_csv(os.path.join(folder, "references.csv"), index=False)

    selected = pd.read_csv(os.path.join(STRUCTURE, "selected.csv"))
    fresh = pd.read_csv(os.path.join(STRUCTURE, "fresh_scores.csv"))
    saved_fits = pd.read_csv(os.path.join(CA_STRUCTURE, "fits.csv"))
    saved_metrics = pd.read_csv(os.path.join(CA_STRUCTURE, "fold_metrics.csv"))
    for search in searches:
        rows = selected[(selected.model == "T100") & (selected.search == search)]
        if len(rows) != 1:
            raise ValueError(f"selected.csv に T100 探索 {search} が 1 行に決まらない")
        for seed in seeds:
            print(f"T100 探索 {search} seed {seed} 開始 {time.strftime('%H:%M:%S')}", flush=True)
            run_t100(folder, rows.iloc[0], seed, voltage, calcium, log10_c, bounds, fresh, saved_fits, saved_metrics)
    if with_b1:
        print(f"B1 開始 {time.strftime('%H:%M:%S')}", flush=True)
        run_b1(folder, config, voltage, calcium, log10_c, bounds)

    diff = differences(pd.read_csv(os.path.join(folder, "fold_metrics.csv")))
    diff.to_csv(os.path.join(folder, "differences.csv"), index=False)
    if write_tags:
        sign_tags(diff).to_csv(os.path.join(folder, "sign_tags.csv"), index=False)
    os.makedirs(os.path.join(folder, "figures"))
    predictions = pd.read_csv(os.path.join(folder, "held_predictions.csv"))
    predictions = predictions[predictions.kind == "Ca"]
    for search in searches:
        plot_held(os.path.join(folder, "figures", f"held_ca_search{search}.png"),
                  predictions[(predictions.model == "T100") & (predictions.search == search)], calcium, log10_c,
                  f"T100 探索 {search}：外した濃度の Ca の予測（赤 = seedごとと平均）、黒 = 実測の平均、灰 = 個体")
    if with_b1:
        plot_held(os.path.join(folder, "figures", "held_ca_b1.png"), predictions[predictions.model == "B1"], calcium, log10_c,
                  "B1（補助）：外した濃度の Ca の予測（赤）、黒 = 実測の平均、灰 = 個体")
    print(folder)


if __name__ == "__main__":
    main()
