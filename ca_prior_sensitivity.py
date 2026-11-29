"""段階 0.5（事前感度解析）の実行（docs/ca_record_cv_plan.md 第 3.3 版の 6 節・6.2.1 節・10.1 節）。

入力：各 fold の凍結 V̂_A（sha256 を freeze_manifest と照合）、その fold の外側学習 48 記録の Ca（%ΔF/F0 = (y − 1)·100）。外側評価側の Ca は読まない。
fold ごとの処理（候補 = 線形・ゲートつき・exp）：
    識別（ヤコビ行列の特異値、領域 2 倍、線形近似の確かめ）→ 合成の回復（真の点 32 × 雑音 5 通り × Sobol 16 開始点）→
    識別されない係数を中央に固定した再推定 →（検出力・偽陽性の fold ごとの J）
full：20 fold の後に、検出力・偽陽性の分類、境界 20 組（configs/ca_bounds/<セット>-<fold>.json と manifest.json）、10.1 節の条件 1・2・4 の判定。
timing：1 fold だけを走らせ、経過時間が上限を超えたらその時点の進み具合を保存して止まる（境界は作らない）。
configs/ca_bounds/ が実行の始めに存在すれば止まる。手で作らない。
使い方：
    python ca_prior_sensitivity.py configs/ca_prior_sensitivity.json timing 1-1 300
    python ca_prior_sensitivity.py configs/ca_prior_sensitivity.json full
    python ca_prior_sensitivity.py configs/ca_prior_sensitivity.json resume results/YYYY-MM-DD/ca_prior_sensitivity/HHMMSS
full は、全 20 fold の正規化の事前検査 → fold ごとに結果フォルダの work/ へ保存（時間の目安：最初の 4 fold の見込みが上限を超えたら止める）→
集計と境界。止まったら resume で未完の fold だけを処理する（seed は (seed, セット, fold, 用途) で固定なので、再開しても結果は変わらない）。
"""
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from awa_vca import ca_data as cd
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_scoring as rs
from awa_vca.check_folder import run_folder

FOLDS = [(s, f) for s in range(1, 6) for f in range(1, 5)]
PURPOSE_FULL = "Ca 計画の段階 0.5：事前感度解析（20 fold、合成の回復・識別・偽陽性・検出力、境界 20 組）"
PURPOSE_TIMING = "Ca 計画の段階 0.5：時間測定（1 fold、境界は作らない）"
CODE_FILES = ["ca_prior_sensitivity.py", "awa_vca/ca_prior_sensitivity.py", "awa_vca/ca_data.py", "awa_vca/calcium.py", "awa_vca/linear_drive.py",
              "awa_vca/exp_drive.py", "awa_vca/record_cv_data.py", "awa_vca/record_cv_objective.py", "awa_vca/record_cv_scoring.py", "awa_vca/data.py",
              "awa_vca/check_folder.py", "v_metrics.py"]
RNG_RECOVERY, RNG_POWER = 1, 2
PLAN_PATH = "docs/ca_record_cv_plan.md"
WORK = "work"                       # 結果フォルダの中の作業領域（fold ごとの結果）
TEMPORARY_SUFFIX = ".tmp"           # 境界を書き切るまでの一時フォルダ（<境界のフォルダ>.tmp）
TABLES = ["voltage_range", "baseline", "recovery", "endpoints", "identification", "identification_summary", "linearity", "fixing", "power", "false_positive"]


# ================================================================ 設定・入力の境界
def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def check_bounds_absent(folder: str) -> None:
    """境界の保存先と、その一時フォルダが存在すれば止める（手で作った・試しに作った・書きかけの境界は使わない、6.5 節）。消さない。"""
    if os.path.exists(folder):
        raise ValueError(f"{folder} が実行の前に存在する。段階 0.5 の実行のコードだけが作る（手で作らない）")
    if os.path.exists(folder + TEMPORARY_SUFFIX):
        raise ValueError(f"{folder + TEMPORARY_SUFFIX}（書きかけの境界）が残っている。中身を確かめてから利用者が判断する（自動では消さない）")


def check_record_cv(config: dict) -> None:
    """分割表の manifest の sha256 を設定と照合する。"""
    path = os.path.join(config["record_cv"]["folder"], "manifest.json")
    if data.file_sha256(path) != config["record_cv"]["manifest_sha256"]:
        raise ValueError(f"{path} の sha256 が設定と違う")


def load_fold(config: dict, pairs: pd.DataFrame, splits: pd.DataFrame, score_folder: str, split_set: int, outer_fold: int) -> dict:
    """1 fold の入力：外側学習 48 の Ca、凍結 V̂_A、n_c^E。"""
    concentrations = config["log10_concentrations"]
    split = rd.select_split(splits, split_set, outer_fold)
    train = cd.read_outer_train_calcium(pairs, split)
    frozen = cd.frozen_voltage(score_folder, split_set, outer_fold, config["frozen"]["arm"], concentrations)
    arms = {arm: cd.frozen_voltage(score_folder, split_set, outer_fold, arm, concentrations)["v_hat"] for arm in config["frozen"]["model_arms"]}
    return dict(split_set=split_set, outer_fold=outer_fold, records=train["records"], log10_c=train["log10_c"], ids=train["ids"],
                baseline=train["baseline"], v_arms=arms,
                columns=train["columns"], v_hat=frozen["v_hat"], frozen_path=frozen["path"], frozen_sha256=frozen["sha256"],
                refit_folder=frozen["refit_folder"], n_eval=cd.evaluation_counts(pairs, split, concentrations))


# ================================================================ fold の文脈
def true_points(config: dict) -> dict:
    """候補ごとの真の点（Sobol、scramble、seed は設定）：{候補: dict(region, u (points, p)、z、x)}。全 fold 共通。"""
    synthetic = config["synthetic"]
    points = {}
    for candidate in cps.CANDIDATES:
        region = cps.make_region(candidate, config["regions"][candidate])
        u = cps.sobol_unit(len(region.names), synthetic["true_point_seed"], synthetic["n_true_points"])
        z = np.array([cps.unit_to_z(region, row) for row in u])
        points[candidate] = dict(region=region, u=u, z=z, x=np.array([cps.z_to_x(region, row) for row in z]))
    return points


def fold_context(fold: dict, config: dict) -> dict:
    """d_c^T、σ_c^T、n_c^T・n_c^E、残差の波形、雑音の実現（回復用・検出力と偽陽性用）、真の点。乱数は (seed, split_set, outer_fold, 用途) のローカルの Generator。"""
    concentrations, synthetic = config["log10_concentrations"], config["synthetic"]
    scales = ro.denominators(fold["records"], fold["log10_c"], concentrations, config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"])
    sigma = np.sqrt(rs.within_variance(fold["records"], fold["log10_c"], concentrations, scales["mean"]))
    n_train, n_eval = scales["n"], fold["n_eval"]
    residuals = cps.residual_waveforms(fold["records"], fold["log10_c"], concentrations)
    seed = [synthetic["noise_seed"], fold["split_set"], fold["outer_fold"]]
    rng = np.random.default_rng(seed + [RNG_RECOVERY])
    recovery_noise = [cps.bootstrap_noise(rng, residuals, n_train) for _ in range(synthetic["n_realizations"])]
    rng = np.random.default_rng(seed + [RNG_POWER])
    power_noise = [dict(first=cps.bootstrap_noise(rng, residuals, n_train), second=cps.bootstrap_noise(rng, residuals, n_train),
                        evaluation=cps.bootstrap_noise(rng, residuals, n_eval)) for _ in range(synthetic["n_realizations"])]
    return dict(config=config, key=dict(split_set=fold["split_set"], outer_fold=fold["outer_fold"]), v_hat=fold["v_hat"], d=scales["d"],
                a_floor=scales["a_floor"], ids=fold["ids"], baseline=fold["baseline"], v_arms=fold["v_arms"],
                sigma=sigma, n_train=n_train, n_eval=n_eval, true=true_points(config), recovery_noise=recovery_noise, power_noise=power_noise,
                weights=dict(train_se=cps.noise_standard_error(sigma, n_train), eval_se=cps.noise_standard_error(sigma, n_eval), inverse_d=scales["d"]))


def starts_for(config: dict, dim: int) -> np.ndarray:
    """Sobol の開始点 (n_starts, dim)、[0, 1)。"""
    return cps.sobol_unit(dim, config["starts"]["seed"], config["starts"]["n_starts"])


# ================================================================ 識別
def identification_tables(ctx: dict, candidate: str) -> dict:
    """識別の表と、領域 2 倍・3 通りの雑音の尺度での判定、線形近似の確かめ。

    返り値：tables（identification・identification_summary・linearity）、derivatives（初期の領域の ∂F̂/∂u、点ごと）、unidentified（主の判定の識別されない係数 (p,) bool）。
    主の判定 = 初期の領域・学習側の n の雑音の尺度（train_se）。
    """
    config, entry = ctx["config"], ctx["true"][candidate]
    cfg, tau_k = config["identification"], config["tau_k"]
    regions = dict(initial=entry["region"], double=cps.expand_region(entry["region"], cfg["expand_factor"]))
    derivatives = {name: [cps.window_derivative(candidate, region, z, ctx["v_hat"], tau_k, cfg["step"]) for z in entry["z"]]
                   for name, region in regions.items()}
    names, rows, summary, linearity, main = entry["region"].names, [], [], [], None
    for region_name, derivative_list in derivatives.items():
        for weight_name, weights in ctx["weights"].items():
            counted = []
            for point, derivative in enumerate(derivative_list):
                jacobian = cps.weighted_jacobian(derivative, weights)
                s, vt = cps.singular_system(jacobian)
                labels = cps.direction_labels(s, len(jacobian), cfg["k"], cfg["weak_ratio"])
                counted.append(cps.counted_coefficients(labels, vt, len(names)))
                dominant = cps.dominant_coefficients(vt)
                rows += [dict(ctx["key"], candidate=candidate, region=region_name, weighting=weight_name, point=point, direction=i, s=s[i],
                              s_over_sqrt_rows=s[i] / np.sqrt(len(jacobian)), s_over_smax=s[i] / s[0], label=labels[i], dominant=names[dominant[i]])
                         for i in range(len(s))]
                if (region_name, weight_name) == ("initial", "train_se") and point < cfg["linearity_points"]:
                    actual, linear = cps.linearity_ratios(candidate, regions["initial"], entry["z"][point], ctx["v_hat"], tau_k, weights, s, vt)
                    linearity += [dict(ctx["key"], candidate=candidate, point=point, direction=i, label=labels[i], s_over_sqrt_rows=linear[i],
                                       actual_rms=actual[i], ratio=actual[i] / linear[i]) for i in range(len(s))]
            counted = np.array(counted)
            unidentified = cps.unidentified_coefficients(counted, cfg["min_points"])
            summary += [dict(ctx["key"], candidate=candidate, region=region_name, weighting=weight_name, coefficient=name,
                             n_points_counted=int(counted[:, j].sum()), unidentified=bool(unidentified[j])) for j, name in enumerate(names)]
            if (region_name, weight_name) == ("initial", "train_se"):
                main = unidentified
    return dict(tables=dict(identification=rows, identification_summary=summary, linearity=linearity), derivatives=derivatives["initial"], unidentified=main)


def unidentified_direction_counts(ctx: dict, derivatives: list, free: np.ndarray) -> float:
    """自由な係数の列だけで測ったヤコビ行列（初期の領域・train_se）の、識別されない方向の数の点平均。"""
    cfg, counts = ctx["config"]["identification"], []
    if len(free) == 0:
        return 0.0                                          # 自由な係数が無ければ方向も無い
    for derivative in derivatives:
        jacobian = cps.weighted_jacobian(derivative[:, :, free], ctx["weights"]["train_se"])
        s, _ = cps.singular_system(jacobian)
        counts.append(int(np.sum(cps.direction_labels(s, len(jacobian), cfg["k"], cfg["weak_ratio"]) == cps.UNIDENTIFIED)))
    return float(np.mean(counts))


# ================================================================ 合成の回復
def endpoint_row(key: dict, end: dict, region: cps.Region, is_representative: bool) -> dict:
    """終点 1 つの記録：status・nfev・q_opt・損失・係数（物理の値）。"""
    x = cps.unit_to_x(region, end["u"])
    return dict(key, start=end["start"], fit_stage=end["stage"], status=end["status"], nfev=end["nfev"], seconds=end["seconds"],
                optimality=end["optimality"], cost=end["cost"], loss=end["loss"], q_opt=end["q_opt"], valid=end["valid"], met=end["met"],
                solver_warnings=end["solver_warnings"], representative=is_representative, **{f"x_{name}": value for name, value in zip(region.names, x)})


def recovery_point(ctx: dict, candidate: str, stage: str, free: np.ndarray, point: int) -> dict:
    """1 つの真の点：雑音の実現ごとに、合成の Ca に当てはめて、代表解の予測の回復 r と、終点の記録を作る。"""
    config, entry = ctx["config"], ctx["true"][candidate]
    region, v_hat, d, tau_k = entry["region"], ctx["v_hat"], ctx["d"], config["tau_k"]
    truth = cps.predict(candidate, entry["x"][point], v_hat, tau_k)
    starts = starts_for(config, len(free))
    recovery, endpoint_rows = [], []
    for realization, noise in enumerate(ctx["recovery_noise"]):
        endpoints = cps.fit_candidate(candidate, region, v_hat, truth + noise, d, free, starts, config["fit"], tau_k)
        best = cps.representative(endpoints)
        fitted = cps.predict(candidate, cps.unit_to_x(region, endpoints[best]["u"]), v_hat, tau_k)
        r_c = cps.relative_rms_error(fitted, truth, d)
        key = dict(ctx["key"], candidate=candidate, stage=stage, point=point, realization=realization)
        recovery.append(dict(key, r=cps.overall_recovery(r_c), **{f"r_c{int(c)}": r for c, r in zip(config["log10_concentrations"], r_c)},
                             representative_met=endpoints[best]["met"], n_endpoints=len(endpoints), n_met=sum(e["met"] for e in endpoints),
                             nfev=sum(e["nfev"] for e in endpoints), seconds=sum(e["seconds"] for e in endpoints),
                             **{f"true_{n}": v for n, v in zip(region.names, entry["x"][point])},
                             **{f"du_{n}": v for n, v in zip(region.names, endpoints[best]["u"] - entry["u"][point])}))
        endpoint_rows += [endpoint_row(key, end, region, i == best) for i, end in enumerate(endpoints)]
    return dict(recovery=recovery, endpoints=endpoint_rows)


def fixing_row(ctx: dict, candidate: str, identification: dict, free: np.ndarray, refit: bool) -> dict:
    """固定の記録：固定した係数、識別されない方向の数（点平均）の前後。"""
    names, derivatives = ctx["true"][candidate]["region"].names, identification["derivatives"]
    return dict(ctx["key"], candidate=candidate, fixed=",".join(n for n, u in zip(names, identification["unidentified"]) if u), refit=refit,
                unidentified_directions_before=unidentified_direction_counts(ctx, derivatives, np.arange(len(names))),
                unidentified_directions_after=unidentified_direction_counts(ctx, derivatives, free))


def candidate_steps(ctx: dict, candidate: str):
    """候補 1 つの処理を、1 まとまりずつ yield する（dict(unit, tables)）。識別 → 回復（固定なし）→ 固定して再推定。"""
    n_points, names = ctx["config"]["synthetic"]["n_true_points"], ctx["true"][candidate]["region"].names
    identification = identification_tables(ctx, candidate)
    yield dict(unit=f"identification:{candidate}", tables=identification["tables"])
    everything = np.arange(len(names))
    for point in range(n_points):
        yield dict(unit=f"recovery:{candidate}:{point}", tables=recovery_point(ctx, candidate, "free", everything, point))
    free = np.flatnonzero(~identification["unidentified"])
    refit = 0 < len(free) < len(names)
    yield dict(unit=f"fixing:{candidate}", tables=dict(fixing=[fixing_row(ctx, candidate, identification, free, refit)]))
    if refit:
        for point in range(n_points):
            yield dict(unit=f"recovery_fixed:{candidate}:{point}", tables=recovery_point(ctx, candidate, "fixed", free, point))


# ================================================================ 検出力・偽陽性の fold ごとの J
def power_realization(ctx: dict, realization: int) -> dict:
    """真の点 = 各候補の座標の中心。X で作った合成の Ca（学習用の雑音 first、評価用の雑音 evaluation）に、全候補 Y を当てて J を出す。
    偽陽性：X を独立な学習の雑音 second でも当て、同じ評価目標で採点する。"""
    config, noise = ctx["config"], ctx["power_noise"][realization]
    v_hat, d, tau_k, key = ctx["v_hat"], ctx["d"], config["tau_k"], dict(ctx["key"], realization=realization)

    def fitted_prediction(candidate: str, target: np.ndarray) -> np.ndarray:
        region = ctx["true"][candidate]["region"]
        free = np.arange(len(region.names))
        endpoints = cps.fit_candidate(candidate, region, v_hat, target, d, free, starts_for(config, len(free)), config["fit"], tau_k)
        best = endpoints[cps.representative(endpoints)]
        return cps.predict(candidate, cps.unit_to_x(region, best["u"]), v_hat, tau_k), bool(best["met"])

    power, false_positive = [], []
    for truth_candidate in cps.CANDIDATES:
        region = ctx["true"][truth_candidate]["region"]
        center = cps.unit_to_x(region, np.full(len(region.names), config["synthetic"]["power_center_unit"]))
        truth = cps.predict(truth_candidate, center, v_hat, tau_k)
        fits = {c: fitted_prediction(c, truth + noise["first"]) for c in cps.CANDIDATES}
        j = {c: cps.window_loss(fits[c][0], truth + noise["evaluation"], d) for c in cps.CANDIDATES}
        second, second_met = fitted_prediction(truth_candidate, truth + noise["second"])
        j_second = cps.window_loss(second, truth + noise["evaluation"], d)
        power += [dict(key, truth=truth_candidate, fitted=c, j_truth=j[truth_candidate], j_fitted=j[c],
                       met_truth=fits[truth_candidate][1], met_fitted=fits[c][1]) for c in cps.CANDIDATES if c != truth_candidate]
        false_positive.append(dict(key, candidate=truth_candidate, j_first=j[truth_candidate], j_second=j_second,
                                   met_first=fits[truth_candidate][1], met_second=second_met))
    return dict(power=power, false_positive=false_positive)


def voltage_range_row(ctx: dict) -> dict:
    """その fold の V̂ の窓 W での最小・最大。v_window_* は V̂_A、v_arms_* はモデルの腕（A・B・D1・D2）を合わせた範囲（θ_g の境界に含める、6.4 節）。"""
    window = ctx["v_hat"][:, cps.WINDOW]
    arms = np.concatenate([v[:, cps.WINDOW].ravel() for v in ctx["v_arms"].values()])
    return dict(ctx["key"], v_window_min=float(window.min()), v_window_max=float(window.max()), v_arms_min=float(arms.min()), v_arms_max=float(arms.max()),
                arms=",".join(ctx["v_arms"]))


def baseline_rows(ctx: dict) -> list:
    """記録ごとの基線のずれ（F/F0 の単位と %ΔF/F0 の単位）と、その fold の a_floor^T（%ΔF/F0）。"""
    rows = []
    for i, rid in enumerate(ctx["ids"]):
        row = dict(ctx["key"], recording_id=rid, a_floor_percent=float(ctx["a_floor"]))
        for name, values in ctx["baseline"].items():
            row[f"deviation_{name}"] = float(values[i])
        row["deviation_180_199_percent"] = 100.0 * row["deviation_180_199"]
        rows.append(row)
    return rows


def fold_steps(ctx: dict):
    """fold の全処理を 1 まとまりずつ yield する。"""
    yield dict(unit="voltage_range", tables=dict(voltage_range=[voltage_range_row(ctx)], baseline=baseline_rows(ctx)))
    for candidate in cps.CANDIDATES:
        yield from candidate_steps(ctx, candidate)
    for realization in range(ctx["config"]["synthetic"]["n_realizations"]):
        yield dict(unit=f"power:{realization}", tables=power_realization(ctx, realization))


def collect(steps, deadline) -> dict:
    """steps を最後まで（deadline を超えたらその時点まで）進めて、表を集める。deadline は time.monotonic() の値か None。

    返り値：tables {名前: [行]}、units（終わった処理の名前）、limit_reached。"""
    tables, units = {name: [] for name in TABLES}, []
    for step in steps:
        for name, rows in step["tables"].items():
            tables[name] += rows
        units.append(step["unit"])
        if deadline is not None and time.monotonic() > deadline:
            return dict(tables=tables, units=units, limit_reached=True)
    return dict(tables=tables, units=units, limit_reached=False)


def run_fold(task: tuple) -> dict:
    """1 fold を最後まで処理する（作業プロセスの入口）。task = (config, split_set, outer_fold, score_folder)。"""
    config, split_set, outer_fold, score_folder = task
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    fold = load_fold(config, pairs, splits, score_folder, split_set, outer_fold)
    result = collect(fold_steps(fold_context(fold, config)), None)
    info = dict(split_set=split_set, outer_fold=outer_fold, frozen_path=fold["frozen_path"], frozen_sha256=fold["frozen_sha256"],
                refit_folder=fold["refit_folder"], ca_columns=fold["columns"], n_ca_records=len(fold["ids"]))
    return dict(result, info=info)


# ================================================================ 集計（20 fold）
def to_frames(results: list) -> dict:
    """fold ごとの表を連結する（fold の順）。"""
    return {name: pd.DataFrame([row for result in results for row in result["tables"][name]]) for name in TABLES}


def recovered_points(recovery: pd.DataFrame, threshold: float, n_realizations: int) -> pd.DataFrame:
    """点ごとに、実現の数を確かめて、r の最大と「回復した点」の印を出す。"""
    keys = ["split_set", "outer_fold", "candidate", "stage", "point"]
    grouped = recovery.groupby(keys).r
    if not (grouped.count() == n_realizations).all():
        raise ValueError("点ごとの雑音の実現の数が設定と違う")
    table = grouped.max().rename("r_max").reset_index()
    met = recovery.groupby(keys).representative_met.all().rename("all_met").reset_index()
    table = table.merge(met, on=keys)
    table["recovered"] = (table.r_max <= threshold) & table.all_met     # 代表解が「未達のみ」の実現がある点は回復に数えない
    return table


def recovery_summary(points: pd.DataFrame) -> pd.DataFrame:
    """(fold, 候補, stage) ごとの回復した点の数と割合。"""
    keys = ["split_set", "outer_fold", "candidate", "stage"]
    table = points.groupby(keys).agg(n_points=("recovered", "size"), n_recovered=("recovered", "sum")).reset_index()
    table["rate"] = table.n_recovered / table.n_points
    return table


def include_voltage_range(row: dict, v_min: float, v_max: float) -> dict:
    """θ_g の境界（主・広げた版）を、モデルの腕の V̂ の窓 W での範囲 [v_min, v_max] を含むように広げる（計画 第 3.3 版 6.4 節）。
    広げたかどうかを extended_by_v_range に記録する。他の係数は変えない。"""
    if row["name"] != "theta_g":
        return dict(row, extended_by_v_range=False)
    low, high = min(row["low"], v_min), max(row["high"], v_max)
    return dict(row, low=low, high=high, widened_low=min(row["widened_low"], v_min), widened_high=max(row["widened_high"], v_max),
                extended_by_v_range=bool(low < row["low"] or high > row["high"]),
                beyond_initial=bool(low < row["initial_low"] or high > row["initial_high"]))


def bounds_table(points: pd.DataFrame, config: dict, voltage_range: pd.DataFrame) -> pd.DataFrame:
    """fold・候補・係数ごとの境界（6.4 節）。回復の判定は stage = free の点。θ_g はモデルの腕の V̂ の範囲を含める。"""
    truth, rows = true_points(config), []
    for (s, f) in FOLDS:
        v = voltage_range[(voltage_range.split_set == s) & (voltage_range.outer_fold == f)].iloc[0]
        for candidate in cps.CANDIDATES:
            chosen = points[(points.split_set == s) & (points.outer_fold == f) & (points.candidate == candidate) & (points.stage == "free")]
            recovered = chosen.sort_values("point").recovered.to_numpy()
            for row in cps.decide_bounds(truth[candidate]["region"], truth[candidate]["x"], recovered):
                row = include_voltage_range(row, float(v.v_arms_min), float(v.v_arms_max))
                rows.append(dict(split_set=s, outer_fold=f, candidate=candidate, n_recovered_points=int(recovered.sum()), **row))
    return pd.DataFrame(rows)


def classify_by_realization(table: pd.DataFrame, group: list, first: str, second: str) -> pd.DataFrame:
    """group（候補の組）× 雑音の実現ごとに、fold の順の ΔJ = first − second を 8.1 節で分類する。"""
    rows = []
    for keys, chosen in table.groupby(group + ["realization"]):
        chosen = chosen.set_index(["split_set", "outer_fold"]).loc[FOLDS]
        result = cps.classify_direction((chosen[first] - chosen[second]).to_numpy(), np.array([s for s, _ in FOLDS]))
        met_columns = [c for c in chosen.columns if c.startswith("met_")]
        unmet = int((~chosen[met_columns].all(axis=1)).sum())          # 代表解が「未達のみ」を含む fold の数（分類は変えずに記録）
        rows.append(dict(zip(group + ["realization"], keys), **result, folds_with_unmet_representative=unmet))
    return pd.DataFrame(rows)


# ================================================================ 境界の保存（20 組）
def bounds_json(config: dict, table: pd.DataFrame, split_set: int, outer_fold: int, unidentified: dict, voltage_range: pd.DataFrame, run: str) -> dict:
    """1 fold の境界の設定。識別の規則・合成の seed・max_nfev も同じ設定に書く。θ_g には、その fold の V̂ の窓 W での最小〜最大を併記する（境界は変えない）。"""
    chosen = table[(table.split_set == split_set) & (table.outer_fold == outer_fold)]
    v = voltage_range[(voltage_range.split_set == split_set) & (voltage_range.outer_fold == outer_fold)].iloc[0]
    candidates = {}
    for candidate in cps.CANDIDATES:
        rows = chosen[chosen.candidate == candidate]
        candidates[candidate] = dict(
            n_recovered_points=int(rows.n_recovered_points.iloc[0]),
            status=cps.NOT_RECOVERED if rows.n_recovered_points.iloc[0] == 0 else "回復した点あり",
            unidentified_coefficients=unidentified[(split_set, outer_fold, candidate)],
            coefficients={r.name: dict(low=r.low, high=r.high, widened_low=r.widened_low, widened_high=r.widened_high, status=r.status,
                                       initial=[r.initial_low, r.initial_high], beyond_initial=bool(r.beyond_initial),
                                       **(dict(v_window_range=[float(v.v_window_min), float(v.v_window_max)], v_arms_range=[float(v.v_arms_min), float(v.v_arms_max)],
                                               extended_by_v_range=bool(r.extended_by_v_range)) if r.name == "theta_g" else {}))
                          for r in rows.itertuples()})
    return dict(design="段階 0.5 の実行のコードが作った境界（docs/ca_record_cv_plan.md 6.4・6.5 節）。以後変えない。", split_set=split_set, outer_fold=outer_fold,
                arm=config["frozen"]["arm"], tau_k=config["tau_k"], source_run=run, rules=dict(
                    identification=config["identification"], synthetic=config["synthetic"], starts=config["starts"], fit=config["fit"], regions=config["regions"]),
                candidates=candidates)


def write_bounds(config: dict, table: pd.DataFrame, unidentified: dict, voltage_range: pd.DataFrame, run: str) -> dict:
    """20 組の JSON と manifest.json（各 sha256）を一時フォルダ（<境界のフォルダ>.tmp）に書き切ってから、configs/ca_bounds/ へ名前を変えて移す。
    途中で止まっても configs/ca_bounds/ は残らない（一時フォルダが残り、次の実行の始めに止まる）。返り値：{ファイル名: sha256}。既にあれば止まる。"""
    final = config["bounds"]["folder"]
    check_bounds_absent(final)
    folder = final + TEMPORARY_SUFFIX
    os.makedirs(folder)
    shas = {}
    for (s, f) in FOLDS:
        path = os.path.join(folder, f"{s}-{f}.json")
        with open(path, "w") as out:
            json.dump(bounds_json(config, table, s, f, unidentified, voltage_range, run), out, indent=1, ensure_ascii=False)
        shas[os.path.basename(path)] = data.file_sha256(path)
    with open(os.path.join(folder, "manifest.json"), "w") as out:
        json.dump(dict(files=shas, note="20 組の境界の sha256 の一覧（段階 0.5 の実行のコードが作成）"), out, indent=1)
    os.rename(folder, final)                       # 同じファイルシステムの中の名前の変更（書き切った後だけ configs/ca_bounds/ ができる）
    return shas


def bounds_intact(folder: str) -> tuple:
    """条件 1：20 組がそろい、各 sha256 が一覧と一致するか。返り値：(そろって一致 bool、問題の一覧)。"""
    with open(os.path.join(folder, "manifest.json")) as f:
        listed = json.load(f)["files"]
    problems = []
    for name in [f"{s}-{f}.json" for s, f in FOLDS]:
        path = os.path.join(folder, name)
        if name not in listed:
            problems.append(f"{name}: 一覧に無い")
        elif not os.path.exists(path):
            problems.append(f"{name}: 無い")
        elif data.file_sha256(path) != listed[name]:
            problems.append(f"{name}: sha256 が一覧と違う")
    return not problems, problems


# ================================================================ 報告
def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """DataFrame → Markdown の表（数値は有効桁 digits）。"""
    def cell(value):
        return f"{value:.{digits}g}" if isinstance(value, (float, np.floating)) else str(value)
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def full_report(config: dict, frames: dict, summaries: dict, conditions: dict) -> str:
    """REPORT.md の本文。"""
    recovery, bounds, ident = summaries["recovery_summary"], summaries["bounds"], summaries["identification_summary"]
    free = recovery[recovery.stage == "free"]
    no_recovery = free.assign(none=free.n_recovered == 0).groupby("candidate").agg(
        folds_without_recovery=("none", "sum"), rate_min=("rate", "min"), rate_median=("rate", "median"), rate_max=("rate", "max")).reset_index()
    unresolved = bounds[bounds.status == cps.NOT_NARROWABLE].groupby(["candidate", "name"]).size().rename("folds_not_narrowable").reset_index()
    main_ident = ident[(ident.region == "initial") & (ident.weighting == "train_se")].groupby(["candidate", "coefficient"]).unidentified.sum().rename("folds_unidentified").reset_index()
    by_weighting = ident[ident.region == "initial"].groupby(["candidate", "weighting"]).unidentified.sum().unstack().reset_index()
    changed = summaries["region_changes"]
    fixing = summaries["fixing_rates"]
    linearity = frames["linearity"].groupby("candidate").ratio.describe()[["min", "50%", "max"]].reset_index()
    met = frames["recovery"].groupby(["candidate", "stage"]).representative_met.mean().rename("representative_met_rate").reset_index()
    c = conditions
    lines = [
        "# 段階 0.5：事前感度解析（20 fold）", "",
        f"- 計画：docs/ca_record_cv_plan.md 第 3.2 版 6 節。設定：configs/ca_prior_sensitivity.json。V̂ は主の腕 {config['frozen']['arm']} だけ（凍結、sha256 照合済み）。",
        f"- 真の点 {config['synthetic']['n_true_points']}（Sobol、seed {config['synthetic']['true_point_seed']}）× 雑音 {config['synthetic']['n_realizations']} 通り × Sobol {config['starts']['n_starts']} 開始点。"
        f"回復の閾値 r ≤ {config['synthetic']['recovery_threshold']}、識別 k = {config['identification']['k']}、弱識別 {config['identification']['weak_ratio']}、max_nfev = {config['fit']['max_nfev']}。",
        "- 外側評価側の Ca は読んでいない。合成だけの結果で、実データの Ca の当てはめの得点は無い。", "",
        "## 基線のずれ（Ca、外側学習側、fold ごと）", baseline_summary(frames), "",
        "## 回復した点が無い fold の件数（20 中）と、回復率（点の割合）の分布", markdown_table(no_recovery), "",
        "## 「合成では絞れない」係数の fold の件数（20 中）", markdown_table(unresolved) if len(unresolved) else "（該当なし）", "",
        "## 境界が初期の想定領域の外に出た係数（記録のみ、切り詰めていない）の件数",
        markdown_table(bounds.groupby(["candidate", "name"]).beyond_initial.sum().rename("folds_beyond_initial").reset_index()), "",
        "## 識別されない係数の fold の件数（20 中、初期の領域、学習側の n の雑音の尺度）", markdown_table(main_ident), "",
        "雑音の尺度ごと（train_se = 主、eval_se = n_c^E 版、inverse_d = 1/d_c^T 版）の、識別されない係数の延べ件数", markdown_table(by_weighting), "",
        "領域を 2 倍にしたときに、判定が変わる係数の数（(fold, 候補) ごとの合計、尺度ごと）", markdown_table(changed), "",
        "## 識別されない係数を中央に固定した再推定：回復率（前後）と、識別されない方向の数", markdown_table(fixing), "",
        "ゲートつきの θ_g と G_g、τ_C と τ_K のような既知の補い合いは、固定した係数の一覧（fixing.csv）と照らして読む。再パラメータ化は行っていない。", "",
        "## 線形近似の確かめ（最初の 5 点、実際の変化 / 線形近似の比）", markdown_table(linearity), "",
        "## 代表解が一次最適性の基準を満たした割合", markdown_table(met), "",
        "## 検出力（X で作った合成に Y を当てる。5 組中、X が低いと分類された組の数）", markdown_table(summaries["power_counts"]), "",
        "## 偽陽性（同じ候補を独立な雑音で学習した対。5 組中、向きありと分類された組の数）", markdown_table(summaries["false_positive_counts"]), "",
        "## 第 2 回で主実験を開かない条件（10.1 節）",
        f"- 条件 1（境界の設定ファイルが 20 組そろわない、または sha256 が一覧と違う）：{'当たる' if c['condition1'] else '当たらない'}。{'; '.join(c['bounds_problems']) or '20 組そろい、全て一致'}",
        f"- 条件 2（対象の全候補で、回復した点が無い fold が 11 以上）：{'当たる' if c['condition2'] else '当たらない'}。件数 {c['no_recovery_folds']}。"
        f"（読み方を変えて、いずれかの候補が 11 以上かどうか：{'はい' if c['condition2_any'] else 'いいえ'}）",
        f"- 条件 3（段階 A の計算量の見積もり）：主が別に見積もる。ここでは判定しない。",
        f"- 条件 4（主の候補の偽陽性が 5 組中 2 組以上）：{'当たる' if c['condition4'] else '当たらない'}。向きありの組の数 {c['false_positive_sets']}。", "",
        "## 計画の細部を、実装で決めた点（主の確認が要る）",
        "- 代表解：有効（有限）な終点のうち学習損失最小。q_opt ≤ 1e-6 を満たすかは終点・代表解ごとに記録（met）。満たさない代表解も回復の判定に使う。",
        "- 回復の判定は r ≤ 閾値だけ（回復率は代表解の met とは独立）。",
        "- 領域 2 倍：同じ 32 点で、座標の全幅を 2 倍にしてヤコビ行列を測り直した（点は引き直さない）。",
        "- 識別されない係数の数え方：1 つの点で、識別されない方向のどれかで |v_i| 最大の係数は 1 回だけ数える。16 点以上で識別されない係数とした。",
        "- 境界の余白で初期の領域の外に出た場合も切り詰めていない（beyond_initial に記録）。境界を広げた感度は、主の境界（初期値で決めた係数を含む）にもう 1 回余白を足した値。",
        "- 検出力・偽陽性は 5 組の雑音の実現ごとに、20 fold の ΔJ を 8.1 節で分類した。",
        "- 最小二乗の jac = 3-point、x_scale = jac（設定に出した値）。ヤコビ行列は [0, 1] 座標の中心差分で、箱の外に出る刻みは最大 ±0.5（線形近似の確かめ）。", "",
        "## 限界",
        "- 合成データは比べる候補と同じモデルから作るので、予測の回復は楽観的になる（モデルの誤指定が無い）。平坦な方向では、係数が違っても予測は回復する。",
        "- 10⁻⁹・10⁻⁶ の外側学習側の記録は各 6 本で、復元抽出の種類が限られ、雑音のばらつきを狭く見積もりうる。",
        "- V̂ は A だけで確かめた。境界は他の腕・観測 V・摂動の腕でも共通に使う（その腕の V̂ では確かめていない）。直接 Ca は含まない。",
        "- 初期の想定領域は過去の結果を知った上で書いている。境界を初期値で決めた候補・fold では、この情報が境界に入る。", ""]
    return "\n".join(lines)


def region_change_table(ident: pd.DataFrame) -> pd.DataFrame:
    """(fold, 候補, 尺度) ごとに、初期の領域と 2 倍の領域で判定が違う係数の数を、候補・尺度ごとに合計する。"""
    pivot = ident.pivot_table(index=["split_set", "outer_fold", "candidate", "weighting", "coefficient"], columns="region", values="unidentified", aggfunc="first")
    pivot["changed"] = pivot["initial"] != pivot["double"]
    return pivot.groupby(["candidate", "weighting"]).changed.sum().unstack().reset_index()


def fixing_rates(fixing: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """固定の前後の回復率（候補ごとに fold の平均）と、識別されない方向の数、再推定した fold の数。"""
    keys = ["split_set", "outer_fold", "candidate"]
    free = summary[summary.stage == "free"].set_index(keys).rate.rename("rate_before")
    fixed = summary[summary.stage == "fixed"].set_index(keys).rate.rename("rate_after")
    merged = fixing.set_index(keys).join(free).join(fixed)
    merged["rate_after"] = np.where(merged.refit, merged.rate_after, merged.rate_before)       # 再推定しない fold は固定が無いので前と同じ
    return merged.groupby("candidate").agg(folds_refit=("refit", "sum"), rate_before=("rate_before", "mean"), rate_after=("rate_after", "mean"),
                                           unidentified_directions_before=("unidentified_directions_before", "mean"),
                                           unidentified_directions_after=("unidentified_directions_after", "mean")).reset_index()


def full_summaries(frames: dict, config: dict) -> dict:
    """20 fold の表から、回復・境界・検出力・偽陽性の集計を作る。"""
    points = recovered_points(frames["recovery"], config["synthetic"]["recovery_threshold"], config["synthetic"]["n_realizations"])
    summary = recovery_summary(points)
    bounds = bounds_table(points, config, frames["voltage_range"])
    power = classify_by_realization(frames["power"], ["truth", "fitted"], "j_truth", "j_fitted")
    false_positive = classify_by_realization(frames["false_positive"], ["candidate"], "j_first", "j_second")
    ident = frames["identification_summary"]
    return dict(recovered_points=points, recovery_summary=summary, bounds=bounds, power=power, false_positive=false_positive,
                identification_summary=ident, region_changes=region_change_table(ident), fixing_rates=fixing_rates(frames["fixing"], summary),
                power_counts=power.assign(truth_lower=power.label == cps.FRONT_LOWER).groupby(["truth", "fitted"]).truth_lower.sum().reset_index(),
                false_positive_counts=false_positive.assign(directional=false_positive.label != cps.NO_DIRECTION).groupby("candidate").directional.sum().reset_index())


def unidentified_by_fold(ident: pd.DataFrame) -> dict:
    """{(split_set, outer_fold, 候補): 識別されない係数の名前の一覧}（初期の領域・train_se）。"""
    main = ident[(ident.region == "initial") & (ident.weighting == "train_se") & ident.unidentified]
    out = {(s, f, c): [] for s, f in FOLDS for c in cps.CANDIDATES}
    for row in main.itertuples():
        out[(row.split_set, row.outer_fold, row.candidate)].append(row.coefficient)
    return out


def inputs_record(config: dict, config_path: str, infos: list, pairs_path: str) -> dict:
    """入力の sha256、読んだ Ca の列。"""
    files = [config_path, pairs_path, os.path.join(config["record_cv"]["folder"], "splits.csv"), os.path.join(config["record_cv"]["folder"], "manifest.json"),
             config["frozen"]["score_index"]] + CODE_FILES
    return dict(sha256={path: data.file_sha256(path) for path in files}, folds=infos)


# ================================================================ 実行
def git_state(paths: list) -> dict:
    """コードの状態：git の HEAD と、paths の git status（変更・未追跡の印）。git は読むだけ。"""
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--"] + paths, capture_output=True, text=True, check=True).stdout.splitlines()
    return dict(head=head, status=status)


def run_info(config_path: str) -> dict:
    """結果フォルダに残す実行の条件：計画書の sha256 と状態の行、設定・コードの sha256、git の HEAD と変更の印。再開のときに照合する。"""
    with open(PLAN_PATH) as f:
        status_line = next(line.strip() for line in f if line.startswith("**状態**"))
    files = [config_path] + CODE_FILES
    return dict(plan=dict(path=PLAN_PATH, sha256=data.file_sha256(PLAN_PATH), status=status_line),
                sha256={path: data.file_sha256(path) for path in files}, git=git_state(files + [PLAN_PATH]))


def precheck_baselines(config: dict) -> pd.DataFrame:
    """全 20 fold の外側学習 48 記録の Ca の正規化の検査（許容と窓の比較）を、重い計算の前にまとめて行う（止めない。表を返す）。"""
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    return pd.DataFrame([dict(split_set=s, outer_fold=f, **cd.outer_train_baseline_status(pairs, rd.select_split(splits, s, f))) for s, f in FOLDS])


def write_atomic_pickle(path: str, value) -> None:
    """一時ファイルに書いてから置き換える（途中で止まっても中途半端なファイルを残さない）。"""
    temporary = path + ".tmp"
    with open(temporary, "wb") as f:
        pickle.dump(value, f)
    os.replace(temporary, path)


def work_path(work: str, split_set: int, outer_fold: int) -> str:
    return os.path.join(work, f"{split_set}-{outer_fold}.pkl")


def done_folds(work: str) -> list:
    """作業領域に結果がある fold（(split_set, outer_fold) の並び、FOLDS の順）。"""
    return [(s, f) for s, f in FOLDS if os.path.exists(work_path(work, s, f))]


def run_folds(tasks: list, work: str, worker, processes: int, guard: dict) -> None:
    """未完の fold だけを worker で処理し、終わるごとに作業領域へ保存して 1 行出す。
    guard = dict(after_folds, max_hours)：この実行で after_folds 個が終わった時点の見込み（経過 × 残りの全 fold 数 / 終わった数）が
    max_hours を超えたら、作業プロセスを止めて ValueError（終わった fold は作業領域に残り、再開できる）。"""
    pending = [task for task in tasks if not os.path.exists(work_path(work, task[1], task[2]))]
    print(f"未完の fold {len(pending)}/{len(tasks)}（作業領域 {work}）", flush=True)
    started, finished = time.monotonic(), 0
    pool = multiprocessing.Pool(processes)
    try:
        for result in pool.imap_unordered(worker, pending):
            info = result["info"]
            write_atomic_pickle(work_path(work, info["split_set"], info["outer_fold"]), result)
            finished += 1
            elapsed = time.monotonic() - started
            print(f"fold {info['split_set']}-{info['outer_fold']} 完了（この実行で {finished}/{len(pending)}、経過 {elapsed:.0f} s）", flush=True)
            if finished == guard["after_folds"]:
                estimate = elapsed * len(pending) / finished
                print(f"見込み：この実行の全体 {estimate / 3600:.2f} 時間（上限 {guard['max_hours']} 時間）", flush=True)
                if estimate > guard["max_hours"] * 3600:
                    raise ValueError(f"最初の {finished} fold の時点で、見込み {estimate / 3600:.2f} 時間が上限 {guard['max_hours']} 時間を超えた。"
                                     f"止める（終わった fold は {work} に残り、resume で再開できる）")
        pool.close()
    finally:
        pool.terminate()
        pool.join()


def load_results(work: str) -> list:
    """作業領域の 20 fold の結果（FOLDS の順）。そろっていなければ止める。"""
    missing = [f"{s}-{f}" for s, f in FOLDS if not os.path.exists(work_path(work, s, f))]
    if missing:
        raise ValueError(f"作業領域に未完の fold がある: {missing}")
    results = []
    for s, f in FOLDS:
        with open(work_path(work, s, f), "rb") as handle:
            results.append(pickle.load(handle))
    return results


def finish(config: dict, config_path: str, out: str) -> None:
    """20 fold の結果 → 集計 → 境界 20 組と manifest（一時フォルダに書き切ってから configs/ca_bounds/ へ移す）→ 条件の判定 → 保存。"""
    results = load_results(os.path.join(out, WORK))
    frames = to_frames(results)
    summaries = full_summaries(frames, config)
    shas = write_bounds(config, summaries["bounds"], unidentified_by_fold(frames["identification_summary"]), frames["voltage_range"], out)
    intact, problems = bounds_intact(config["bounds"]["folder"])
    free = summaries["recovery_summary"][summaries["recovery_summary"].stage == "free"]
    no_recovery = {c: int((free[free.candidate == c].n_recovered == 0).sum()) for c in cps.CANDIDATES}
    all_without = int(free.groupby(["split_set", "outer_fold"]).n_recovered.max().eq(0).sum())
    main_labels = {c: summaries["false_positive"][summaries["false_positive"].candidate == c].label.tolist() for c in config["opening"]["main_candidates"]}
    conditions = dict(condition1=not intact, bounds_problems=problems, no_recovery_folds=no_recovery,
                      folds_all_without_recovery=all_without,
                      condition2=cps.no_recovery_condition(all_without, config["opening"]["no_recovery_folds_min"]),
                      condition2_any=any(n >= config["opening"]["no_recovery_folds_min"] for n in no_recovery.values()),
                      false_positive_sets={c: sum(label != cps.NO_DIRECTION for label in labels) for c, labels in main_labels.items()},
                      condition4=cps.false_positive_condition(main_labels, config["opening"]["false_positive_sets_min"]))
    save_full(out, config, config_path, frames, summaries, conditions, shas, [r["info"] for r in results])
    print(out)
    print(json.dumps(conditions, ensure_ascii=False, default=int))


def tasks_for(config: dict) -> list:
    check_record_cv(config)
    folders = cd.score_folders(config["frozen"]["fold_1_1_score_folder"], config["frozen"]["score_index"], FOLDS)
    return [(config, s, f, folders[(s, f)]) for s, f in FOLDS]


def run_full(config: dict, config_path: str) -> None:
    """新しい結果フォルダで：実行の条件の記録 → 全 20 fold の正規化の事前検査（1 つでも失敗したら重い計算を始めずに止める）→
    fold ごとの処理（作業領域に保存、時間の目安）→ finish。"""
    tasks = tasks_for(config)
    with run_folder("ca_prior_sensitivity", PURPOSE_FULL) as out:
        print(out, flush=True)
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(run_info(config_path), f, indent=1, ensure_ascii=False)
        precheck = precheck_baselines(config)
        precheck.to_csv(os.path.join(out, "baseline_precheck.csv"), index=False)
        failed = precheck[~precheck.within_tolerance]                # 止める条件は許容 1e-3 だけ（ずらした窓の比較は記録だけ、計画 第 3.4 版）
        if len(failed):
            raise ValueError("正規化の事前検査に失敗した fold がある（重い計算は始めていない）:\n" + failed.to_string(index=False))
        print("正規化の事前検査：20 fold すべて通過", flush=True)
        os.makedirs(os.path.join(out, WORK))
        run_folds(tasks, os.path.join(out, WORK), run_fold, config["processes"], config["time_guard"])
        finish(config, config_path, out)


def run_resume(config: dict, config_path: str, out: str) -> None:
    """止まった full の結果フォルダ out で、未完の fold だけを処理して finish する。実行の条件（計画書・設定・コードの sha256）が
    run_info.json の記録と違えば止める。日付フォルダの README の状態は、最初の実行の記録（失敗など）のまま残る。"""
    with open(os.path.join(out, "run_info.json")) as f:
        recorded = json.load(f)
    current = run_info(config_path)
    if recorded["plan"]["sha256"] != current["plan"]["sha256"] or recorded["sha256"] != current["sha256"]:
        raise ValueError("計画書・設定・コードの sha256 が、最初の実行の記録と違う。再開しない")
    precheck = pd.read_csv(os.path.join(out, "baseline_precheck.csv"))
    if not precheck.within_tolerance.all():
        raise ValueError("最初の実行で正規化の事前検査に失敗している。再開しない")
    with open(os.path.join(out, "resume.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 再開（終わっていた fold {len(done_folds(os.path.join(out, WORK)))}/20）\n")
    run_folds(tasks_for(config), os.path.join(out, WORK), run_fold, config["processes"], config["time_guard"])
    finish(config, config_path, out)


def save_full(out: str, config: dict, config_path: str, frames: dict, summaries: dict, conditions: dict, shas: dict, infos: list) -> None:
    """CSV・inputs.json・設定の写し・境界の一覧とその sha256・REPORT.md を結果フォルダに書く。"""
    for name, frame in frames.items():
        frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    for name in ["recovered_points", "recovery_summary", "bounds", "power", "false_positive", "fixing_rates", "region_changes", "power_counts", "false_positive_counts"]:
        summaries[name].to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(inputs_record(config, config_path, infos, config["recordings"]), f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "conditions.json"), "w") as f:
        json.dump(conditions, f, indent=1, ensure_ascii=False, default=int)
    manifest_path = os.path.join(config["bounds"]["folder"], "manifest.json")
    with open(manifest_path) as src, open(os.path.join(out, "bounds_manifest.json"), "w") as dst:
        dst.write(src.read())
    with open(os.path.join(out, "bounds_manifest.sha256"), "w") as f:
        f.write(data.file_sha256(manifest_path) + "  configs/ca_bounds/manifest.json\n")
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(full_report(config, frames, summaries, conditions))


def run_timing(config: dict, config_path: str, fold_key: str, limit_seconds: float) -> None:
    """1 fold・V̂_A だけで fold の処理を走らせ、経過時間が上限を超えたら、その時点の進み具合を保存して止まる。境界は作らない。"""
    check_record_cv(config)
    split_set, outer_fold = (int(x) for x in fold_key.split("-"))
    folders = cd.score_folders(config["frozen"]["fold_1_1_score_folder"], config["frozen"]["score_index"], FOLDS)
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    started = time.monotonic()
    fold = load_fold(config, pairs, splits, folders[(split_set, outer_fold)], split_set, outer_fold)
    context = fold_context(fold, config)
    loaded = time.monotonic()
    result = collect(fold_steps(context), loaded + limit_seconds)
    elapsed = time.monotonic() - loaded
    frames = {name: pd.DataFrame(rows) for name, rows in result["tables"].items()}
    with run_folder("ca_prior_sensitivity", PURPOSE_TIMING) as out:
        save_timing(out, config, config_path, frames, result, dict(fold=fold_key, limit_seconds=limit_seconds, seconds_load=loaded - started, seconds_run=elapsed))
        print(out)


def baseline_summary(frames: dict) -> str:
    """記録ごとの基線のずれ（180〜199）の最大・中央値を、1 フレームずらした窓と、a_floor^T（%ΔF/F0）と並べる。"""
    b = frames["baseline"]
    if not len(b):
        return "（記録なし）"
    rows = []
    for (s, f), g in b.groupby(["split_set", "outer_fold"]):
        rows.append(dict(fold=f"{s}-{f}", records=len(g), max_180_199=g.deviation_180_199.max(), median_180_199=g.deviation_180_199.median(),
                         max_178_197=g.deviation_178_197.max(), max_179_198=g.deviation_179_198.max(), max_181_200=g.deviation_181_200.max(),
                         max_182_201=g.deviation_182_201.max(),
                         max_percent=g.deviation_180_199_percent.max(), a_floor_percent=g.a_floor_percent.iloc[0],
                         max_over_a_floor=g.deviation_180_199_percent.max() / g.a_floor_percent.iloc[0]))
    return markdown_table(pd.DataFrame(rows)) + "\n\nずれは F/F0 の単位（max_percent だけ %ΔF/F0）。a_floor^T は学習側の Ca の濃度別平均の刺激前 RMS の 5 濃度の中央値（%ΔF/F0）。"


def save_timing(out: str, config: dict, config_path: str, frames: dict, result: dict, header: dict) -> None:
    """時間測定の保存：表、timing.json（進み具合・nfev・時間）、inputs.json、REPORT.md。"""
    for name, frame in frames.items():
        frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    endpoints = frames["endpoints"]
    per_candidate = {}
    if len(endpoints):
        per_candidate = {c: dict(endpoints=len(g), nfev_total=int(g.nfev.sum()), seconds_total=float(g.seconds.sum()), nfev_median_per_endpoint=float(g.nfev.median()),
                                 fraction_met=float(g.met.mean())) for c, g in endpoints.groupby("candidate")}
    timing = dict(header, units_done=result["units"], n_units_done=len(result["units"]), limit_reached=result["limit_reached"],
                  max_nfev=config["fit"]["max_nfev"], by_candidate=per_candidate)
    with open(os.path.join(out, "timing.json"), "w") as f:
        json.dump(timing, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(inputs_record(config, config_path, [], config["recordings"]), f, indent=1, ensure_ascii=False)
    lines = ["# 段階 0.5：時間測定", "",
             f"- fold {header['fold']}、V̂_A だけ。上限 {header['limit_seconds']} s、読み込み {header['seconds_load']:.1f} s、実行 {header['seconds_run']:.1f} s。"
             f"上限に{'達して止めた' if result['limit_reached'] else '達せず、fold の処理を最後まで終えた'}。終わった処理の数 {len(result['units'])}。",
             f"- max_nfev = {config['fit']['max_nfev']}（null は scipy の既定）。境界は作っていない。", "", "## 候補ごとの終点の数・nfev・時間",
             markdown_table(pd.DataFrame.from_dict(per_candidate, orient="index").reset_index().rename(columns={"index": "candidate"})) if per_candidate else "（終点なし）", "",
             "終わった処理の名前は timing.json の units_done。", "", "## 基線のずれ（Ca、外側学習側）", baseline_summary(frames)]
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv: list) -> int:
    if len(argv) < 3:
        raise ValueError("使い方: python ca_prior_sensitivity.py <設定> full | resume <結果フォルダ> | timing <セット>-<fold> [秒の上限]")
    config = load_config(argv[1])
    check_bounds_absent(config["bounds"]["folder"])
    if argv[2] == "full":
        run_full(config, argv[1])
    elif argv[2] == "resume":
        run_resume(config, argv[1], argv[3])
    elif argv[2] == "timing":
        limit = float(argv[4]) if len(argv) > 4 else float(config["timing_limit_seconds"])
        run_timing(config, argv[1], argv[3], limit)
    else:
        raise ValueError(f"モードは full・resume・timing: {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
