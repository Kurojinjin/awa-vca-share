"""段階 0.5（第 4.0 版）の実行（docs/ca_record_cv_plan_v4.md 2〜5 節・9 節、付録 A1・A2。書いていない節は docs/ca_record_cv_plan.md 第 3.5 版）。

入力：各 fold の凍結 V̂（A・B・D1・D2、sha256 を freeze_manifest と照合）、その fold の外側学習 48 記録の Ca（%ΔF/F0 = (y − 1)·100）、
    直接 Ca の上流の状態（腕 A、refit の phi から再生成して state_sha256 を照合）。外側評価側の Ca は読まない。
fold ごとの処理（候補：診断・識別は線形・ゲートつき・exp、検出力・偽陽性は直接 Ca・線形・ゲートつき）：
    境界（主・感度）→ 実際の外側学習 48 への当てはめ（検出力の真の予測）→ 診断・識別（真の点 32 × 雑音 10 通り）→ 予測が同等の集合
    → 識別されない係数の固定と測り直し → 検出力・偽陽性（ガウスの雑音の模型）と、その感度の行
full：20 fold の後に、境界 20 組（configs/ca_bounds_v4/）、検出力・偽陽性の分類、開かない条件 1・2′・3・4′、REPORT.md。
timing：1 fold だけで、単位ごとの時間を測り、full の見積もりの式を出す（境界は作らない）。
使い方：
    python ca_prior_sensitivity_v4.py configs/ca_prior_sensitivity_v4.json timing 1-1 300
    python ca_prior_sensitivity_v4.py configs/ca_prior_sensitivity_v4.json full
    python ca_prior_sensitivity_v4.py configs/ca_prior_sensitivity_v4.json resume results/YYYY-MM-DD/ca_prior_sensitivity_v4/HHMMSS
状態の sha256 は 1 スレッドで作った値と照合するので、numpy を読む前にスレッド数を 1 にする（record_cv_inner.py と同じ。付録 B3：直接 Ca の上流の状態は
BLAS が 1 スレッドのときにだけ、凍結の記録の state_sha256 と一致する。並列は 4 プロセスで行い、threadpool_limits(1) も使う）。
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time

import numpy as np
import pandas as pd
import threadpoolctl

import ca_prior_sensitivity as run05
import ca_stage05_decision as decision05
from awa_vca import ca_data as cd
from awa_vca import ca_power_synthesis as ps
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import data
from awa_vca import direct_ca
from awa_vca import direct_ca_inner as dci
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_tasks as rct
from awa_vca.check_folder import run_folder

FOLDS = run05.FOLDS
MODELS = ("direct", "linear", "gated")
DIAGNOSED = cps.CANDIDATES
MIN_POWER_SETS, MIN_FALSE_POSITIVE_SETS = 10, 20            # 第 4.0 版 4.4 節の下限（付録 A2-4）
PURPOSE_FULL = "Ca 計画 第 4.0 版の段階 0.5：最適化の診断・識別・検出力・偽陽性（20 fold、境界 20 組 configs/ca_bounds_v4）"
PURPOSE_TIMING = "Ca 計画 第 4.0 版の段階 0.5：時間測定（1 fold、境界は作らない）"
RUN_NAME = "ca_prior_sensitivity_v4"
CODE_FILES = ["ca_prior_sensitivity_v4.py", "awa_vca/ca_power_synthesis.py", "awa_vca/direct_ca_inner.py", "awa_vca/direct_ca.py", "awa_vca/ca_data.py",
              "awa_vca/ca_prior_sensitivity.py", "ca_prior_sensitivity.py", "ca_stage05_decision.py", "awa_vca/calcium.py", "awa_vca/linear_drive.py",
              "awa_vca/exp_drive.py", "awa_vca/train.py", "awa_vca/record_cv_data.py", "awa_vca/record_cv_objective.py", "awa_vca/record_cv_scoring.py",
              "awa_vca/record_cv_tasks.py", "awa_vca/data.py", "awa_vca/check_folder.py", "v_metrics.py"]
TABLES = ["bounds", "baseline", "noise_model", "real_fits", "direct_alternate", "diagnosis", "identification_points", "identification",
          "equivalent_summary", "equivalent_bins", "alternate_points", "fixing", "power", "false_positive", "amplitude_delay"]
SENTENCE_OLD_RULE = "第 3.4 版の規則のままなら、段階 A は開かない（計画書 15 節）。"
SENTENCE_CLOSED = "段階 A の設計では、候補の違いを検出できなかった"
SENTENCE_DEGENERATE = ("β′ が格子の端の fold では、予測がほぼ 0 になるなど退化した解でありうる。"
                       "その数が多いほど、この行の検出力は『予測がほぼ同じ別の真の点』での確かめとしての意味が弱い。")


# ================================================================ 設定・計画書の境界
def check_config(config: dict) -> None:
    """設定の読み込みの境界：組の数が下限未満なら止める。"""
    power = config["power"]
    if power["n_power_sets"] < MIN_POWER_SETS or power["n_false_positive_sets"] < MIN_FALSE_POSITIVE_SETS:
        raise ValueError(f"組の数が下限未満: 検出力 {power['n_power_sets']}（下限 {MIN_POWER_SETS}）、偽陽性 {power['n_false_positive_sets']}（下限 {MIN_FALSE_POSITIVE_SETS}）")


def load_config(path: str) -> dict:
    with open(path) as f:
        config = json.load(f)
    check_config(config)
    return config


def plan_record(config: dict) -> dict:
    """計画書 5 つの sha256。第 4.0 版・付録・付録 B・付録 C が固定の値と違えば止める（第 3.5 版は記録するだけ）。"""
    plans = config["plans"]
    record = {name: dict(path=plans[name], sha256=data.file_sha256(plans[name])) for name in ("v35", "v4", "appendix", "appendix_b", "appendix_c")}
    for name in ("v4", "appendix", "appendix_b", "appendix_c"):
        if record[name]["sha256"] != plans[f"{name}_sha256"]:
            raise ValueError(f"{plans[name]} の sha256 が固定の値と違う: {record[name]['sha256']}")
    return record


def git_state_of(paths: list) -> dict:
    return run05.git_state(paths)


def run_info(config: dict, config_path: str) -> dict:
    """結果フォルダに残す実行の条件：計画書 4 つの sha256、設定・コードの sha256、git の HEAD と変更の印、seed（新旧並べる）、組の数、振幅・遅れの行の有無。"""
    plans = plan_record(config)
    files = [config_path] + CODE_FILES
    power = config["power"]
    seeds = dict(new={k: v for k, v in config["seeds"].items() if k != "note"}, starts=config["starts"]["seed"], v34=config["seeds_v34"])
    return dict(plans=plans, sha256={path: data.file_sha256(path) for path in files}, git=git_state_of(files + [p["path"] for p in plans.values()]),
                seeds=seeds, n_power_sets=power["n_power_sets"], n_false_positive_sets=power["n_false_positive_sets"],
                amplitude_delay_row=dict(run=power["amplitude_delay"]["enabled"], false_positive_run=bool(power["amplitude_delay"]["enabled"] and power["amplitude_delay"]["false_positive"])),
                max_nfev=config["fit"]["max_nfev"], bounds_folder=config["bounds"]["folder"])


# ================================================================ 入力（fold ごと）
def inner_positions(split: pd.DataFrame, ids: list) -> list:
    """内側 3 分割：[dict(train=行の添字、val=行の添字)]（行 = ids の順の外側学習 48 記録）。"""
    position = {pair_id: row for row, pair_id in enumerate(ids)}
    assignment = rd.inner_assignment(split)
    return [dict(train=np.array([position[i] for i in assignment[k]["train"]]), val=np.array([position[i] for i in assignment[k]["val"]]))
            for k in sorted(assignment)]


def data_separation(pairs: pd.DataFrame, split: pd.DataFrame, ids: list, columns: dict) -> dict:
    """データ分離の記録：Ca を読んだ記録が外側学習 48 と一致し、外側評価の Ca の列を 1 つも読んでいないこと。違えば止める。"""
    train_ids = set(split[split.role == rd.OUTER_TRAIN].pair_id)
    eval_ids = set(split[split.role == rd.OUTER_EVAL].pair_id)
    rows = pairs.set_index("recording_id")
    eval_columns = {(rows.loc[i].ca_file, int(rows.loc[i].ca_column)) for i in eval_ids}
    read = {(path, int(c)) for path, cols in columns.items() for c in cols}
    if set(ids) != train_ids or train_ids & eval_ids:
        raise ValueError("Ca を読んだ記録が外側学習 48 と一致しない")
    if read & eval_columns:
        raise ValueError("外側評価の記録の Ca の列を読んだ")
    return dict(n_ids_read=len(ids), n_outer_train=len(train_ids), n_outer_eval_not_read=len(eval_ids), n_columns_read=len(read), eval_columns_read=0)


def upstream_states(refit_folder: str, concentrations: list) -> dict:
    """直接 Ca の上流の状態 x (5, 600, P)（腕 A）。refit の models.json（sha256 照合済み）の phi と config から再生成し、
    tasks/ac:A/result.json の state_sha256 と違えば止める。betas = refit の β の格子（35 点）。"""
    with open(cd.checked_frozen(refit_folder, "models.json")) as f:
        models = json.load(f)
    with open(os.path.join(refit_folder, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(refit_folder, "tasks", "ac:A", "result.json")) as f:
        recorded = json.load(f)["state_sha256"]
    phi, u = models["A"]["phi"], cfg["upstream"]
    if cfg["log10_concentrations"] != concentrations or len(cfg["candidates"]["beta_main"]) != 35:
        raise ValueError(f"{refit_folder}: 濃度か β の格子が期待と違う")
    with threadpoolctl.threadpool_limits(1):
        x = rct.single_states(u["matrix_seed"], u["n"], u["density"], u["spectral_radius"], phi["alpha"], phi["input_scale"], concentrations)
    if rct.state_sha256(x) != recorded:
        raise ValueError(f"{refit_folder}: 再生成した状態の sha256 が記録と違う")
    return dict(x=x, state_sha256=recorded, phi=phi, betas=cfg["candidates"]["beta_main"])


def load_inputs(config: dict, pairs: pd.DataFrame, splits: pd.DataFrame, score_folder: str, split_set: int, outer_fold: int) -> dict:
    """1 fold の入力：v3.4 の load_fold（外側学習 48 の Ca・凍結 V̂）に、内側 3 分割・データ分離の記録・上流の状態を足す。"""
    base = run05.load_fold(config, pairs, splits, score_folder, split_set, outer_fold)
    split = rd.select_split(splits, split_set, outer_fold)
    states = upstream_states(base["refit_folder"], config["log10_concentrations"])
    return dict(base, inner=inner_positions(split, base["ids"]), separation=data_separation(pairs, split, base["ids"], base["columns"]), **states)


def precheck_frozen(config: dict, tasks: list) -> pd.DataFrame:
    """全 20 fold：凍結 V̂（A・B・D1・D2）の sha256 を freeze_manifest と照合し、直接 Ca の状態の sha256 を記録と照合する。違えば止める。"""
    rows = []
    for _, s, f, folder in tasks:
        arms = {arm: cd.frozen_voltage(folder, s, f, arm, config["log10_concentrations"]) for arm in config["frozen"]["model_arms"]}
        states = upstream_states(arms["A"]["refit_folder"], config["log10_concentrations"])
        rows.append(dict(split_set=s, outer_fold=f, refit_folder=arms["A"]["refit_folder"], predictions_sha256=arms["A"]["sha256"],
                         state_sha256=states["state_sha256"], h=states["phi"]["h"]))
    return pd.DataFrame(rows)


# ================================================================ fold の文脈
def fold_context(fold: dict, config: dict) -> dict:
    """d_c^T、境界（主・感度）、雑音の模型、診断の雑音 10 通り、真の点、直接 Ca の状態（K 通過後）、開始点。乱数は (seed, セット, fold, 用途, 組)。"""
    concentrations, tau_k = config["log10_concentrations"], config["tau_k"]
    s, f = fold["split_set"], fold["outer_fold"]
    scales = ro.denominators(fold["records"], fold["log10_c"], concentrations, config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"])
    arms = np.concatenate([v[:, cps.WINDOW].ravel() for v in fold["v_arms"].values()])
    bounds = ps.bound_rows({c: config["regions"][c] for c in cps.CANDIDATES}, float(arms.min()), float(arms.max()))
    regions = {c: cps.make_region(c, r) for c, r in ps.main_ranges(bounds).items()}
    residuals = cps.residual_waveforms(fold["records"], fold["log10_c"], concentrations)
    diagnosis = config["diagnosis"]
    noise = [cps.bootstrap_noise(ps.set_rng(config["seeds"]["diagnosis_noise"], s, f, ps.PURPOSE["diagnosis"], k), residuals, scales["n"])
             for k in range(diagnosis["n_realizations"])]
    r_noise = np.array([cps.overall_recovery(cps.relative_rms_error(e, np.zeros_like(e), scales["d"])) for e in noise])
    true = {}
    for candidate, region in regions.items():
        u = cps.sobol_unit(len(region.names), config["seeds"]["true_points"], diagnosis["n_true_points"])
        z = np.array([cps.unit_to_z(region, row) for row in u])
        true[candidate] = dict(u=u, x=np.array([cps.z_to_x(region, row) for row in z]))
    z_states = {c: direct_ca.filter_states(fold["x"][i], tau_k) for i, c in enumerate(concentrations)}
    return dict(config=config, key=dict(split_set=s, outer_fold=f), fold=fold, v_hat=fold["v_hat"], log10_c=fold["log10_c"], records=fold["records"],
                inner=fold["inner"], n_eval=fold["n_eval"], d=scales["d"], scales=scales, bounds=bounds, regions=regions, residuals=residuals,
                models=[ps.noise_model(r, config["noise_model"]["psd_tolerance"]) for r in residuals], noise=noise, r_noise=r_noise,
                true=true, z_states=z_states, betas=fold["betas"], objective=config["denominators"],
                starts={c: cps.sobol_unit(len(r.names), config["starts"]["seed"], config["starts"]["n_starts"]) for c, r in regions.items()},
                delay=delay_context(fold, config), real={}, alternate={})


def delay_context(fold: dict, config: dict):
    """付録 B1：外側学習 48 の記録ごとの (a, δ)（推定の窓 t = 220〜579、整数の δ）、センタリング後の組、振幅・遅れを合わせた後の残差から作った雑音の模型。
    行が無効（設定）なら None。a ≤ 0 の記録があれば止める。"""
    setting = config["power"]["amplitude_delay"]
    if not setting["enabled"]:
        return None
    concentrations = config["log10_concentrations"]
    estimate = ps.estimate_amplitude_delay(fold["records"], fold["log10_c"], concentrations, slice(*setting["window"]), setting["max_frames"])
    ps.check_positive_amplitude(estimate["a"], f"fold {fold['split_set']}-{fold['outer_fold']}:")
    centered = ps.center_amplitude_delay(estimate["log_a"], estimate["delta"].astype(float))
    # 雑音の模型は、推定した (a, δ) をそのまま使った残差から作る（センタリング・丸めなし）。センタリング・丸めした pairs は合成にだけ使う（付録 B1）
    models = [ps.noise_model(estimate["residuals"][fold["log10_c"] == c], config["noise_model"]["psd_tolerance"]) for c in concentrations]
    return dict(estimate=estimate, centered=centered, pairs=dict(log_a=centered["log_a"], delta=centered["delta"]), models=models)


# ================================================================ 当てはめ（段階 A と同じ手順）
def fit_model(ctx: dict, name: str, records: np.ndarray) -> dict:
    """records (48, 600)（実際の外側学習、または合成）に name を当てる。d は records から ro.denominators。
    線形・ゲートつき：濃度別平均に Sobol 16 開始点・継続 1 回・代表解の規則（主の境界）。直接 Ca：内側 3 分割で β を選び、48 で学び直す（dci.fit_direct）。
    返り値：prediction (5, 600)、d、met（直接 Ca は閉じた形なので True）、seconds、beta・beta_index（直接）、x・u・loss・nfev（当てはめ）。"""
    config = ctx["config"]
    scales = ro.denominators(records, ctx["log10_c"], config["log10_concentrations"], ctx["objective"]["w2_coefficient"], ctx["objective"]["w3_ratio"])
    started = time.perf_counter()
    if name == "direct":
        fit = dci.fit_direct(ctx["z_states"], records, ctx["log10_c"], ctx["inner"], config["log10_concentrations"], ctx["betas"], ctx["objective"])
        return dict(prediction=fit["prediction"], d=scales["d"], met=True, seconds=time.perf_counter() - started, beta=fit["beta"], beta_index=fit["index"])
    region = ctx["regions"][name]
    endpoints = cps.fit_candidate(name, region, ctx["v_hat"], scales["mean"], scales["d"], np.arange(len(region.names)), ctx["starts"][name],
                                  config["fit"], config["tau_k"])
    best = endpoints[cps.representative(endpoints)]
    x = cps.unit_to_x(region, best["u"])
    return dict(prediction=cps.predict(name, x, ctx["v_hat"], config["tau_k"]), d=scales["d"], met=bool(best["met"]), x=x, u=best["u"], loss=best["loss"],
                nfev=sum(e["nfev"] for e in endpoints), seconds=time.perf_counter() - started)


def real_fits(ctx: dict) -> dict:
    """検出力の主の真の点：3 候補を、実際の外側学習 48 の Ca に当てた解（外側評価側の Ca は使わない）。表の行と、ctx["real"] への格納。"""
    rows = []
    for name in MODELS:
        fit = fit_model(ctx, name, ctx["records"])
        ctx["real"][name] = fit
        rows.append(dict(ctx["key"], model=name, met=fit["met"], seconds=fit["seconds"], beta=fit.get("beta"), beta_index=fit.get("beta_index"),
                         loss=fit.get("loss"), nfev=fit.get("nfev"), x=None if "x" not in fit else json.dumps(fit["x"].tolist())))
    return dict(real_fits=rows)


def direct_alternate(ctx: dict) -> dict:
    """4.2 節の併記 2（直接 Ca）と付録 A1：β* から 8.5 桁以上離れた格子の β′ のうち、実際の外側学習 48 で解き直した予測の D が最小のもの。"""
    config, star = ctx["config"], ctx["real"]["direct"]
    concentrations, betas, d = config["log10_concentrations"], ctx["betas"], star["d"]
    decades = config["equivalent"]["alternate_min_linf"] * float(np.log10(betas[-1] / betas[0]))      # 座標の距離 0.5 = 格子の幅（17 桁）の半分
    candidates = ps.alternate_beta_indices(betas, star["beta"], decades)
    weights = dci.readout_weights(ctx["z_states"], ctx["records"], ctx["log10_c"], concentrations, betas)
    predictions = np.array([dci.predict(ctx["z_states"], w, concentrations) for w in weights])
    distances = ps.prediction_distances(predictions, star["prediction"], d)
    chosen = ps.alternate_beta_index(distances, candidates, betas)
    ctx["alternate"]["direct"] = dict(prediction=predictions[chosen])
    report = ps.alternate_beta_report(betas, star["beta_index"], chosen, distances[chosen], float(np.median(ctx["r_noise"])), predictions[chosen], d)
    return dict(direct_alternate=[dict(ctx["key"], **report)])


# ================================================================ 診断・識別
def diagnosis_unit(ctx: dict, candidate: str, free: np.ndarray, stage: str, points: list, realizations: list) -> dict:
    """真の点 × 雑音の実現ごとに当てはめ、r・r_noise・ρ・失敗の印と代表解の座標を記録する。
    返り値：points、rows、u (points, K, p)、failed (points, K)、endpoint_u（点ごとの、一次最適性を満たした終点の座標 (m, p)）、truths (points, 5, 600)。"""
    config = ctx["config"]
    entry, region, d, tau_k = ctx["true"][candidate], ctx["regions"][candidate], ctx["d"], config["tau_k"]
    rows, u_all, failed_all, endpoint_u, truths = [], [], [], [], []
    starts = run05.starts_for(config, len(free))          # 開始点は自由な係数の次元で作る（固定の測り直しでは全係数より少ない。v3.4 と同じ）
    for point in points:
        truth = cps.predict(candidate, entry["x"][point], ctx["v_hat"], tau_k)
        truths.append(truth)
        u_point, failed_point, met_ends = [], [], []
        for k in realizations:
            target = truth + ctx["noise"][k]
            endpoints = cps.fit_candidate(candidate, region, ctx["v_hat"], target, d, free, starts, config["fit"], tau_k)
            best = endpoints[cps.representative(endpoints)]
            fitted = cps.predict(candidate, cps.unit_to_x(region, best["u"]), ctx["v_hat"], tau_k)
            r = cps.overall_recovery(cps.relative_rms_error(fitted, truth, d))
            loss_fit, loss_true = cps.window_loss(fitted, target, d), cps.window_loss(truth, target, d)
            r_noise = float(np.sqrt(loss_true))
            flags = ps.failure_flags(r / r_noise, bool(best["met"]), loss_fit, loss_true, config["diagnosis"]["rho_max"])
            failed = any(flags.values())
            rows.append(dict(ctx["key"], candidate=candidate, stage=stage, point=point, realization=k, r=r, r_noise=r_noise, rho=r / r_noise,
                             loss_fit=loss_fit, loss_true=loss_true, **flags, failed=failed, r_le_threshold=bool(r <= config["diagnosis"]["r_threshold"]),
                             n_endpoints=len(endpoints), n_met=sum(e["met"] for e in endpoints), nfev=sum(e["nfev"] for e in endpoints),
                             seconds=sum(e["seconds"] for e in endpoints), **{f"u_{n}": v for n, v in zip(region.names, best["u"])}))
            u_point.append(best["u"])
            failed_point.append(failed)
            met_ends += [e["u"] for e in endpoints if e["met"]]
        u_all.append(np.array(u_point))
        failed_all.append(np.array(failed_point))
        endpoint_u.append(np.array(met_ends).reshape(-1, len(region.names)))
    return dict(points=list(points), rows=rows, u=np.array(u_all), failed=np.array(failed_all), endpoint_u=endpoint_u, truths=np.array(truths))


def identification_tables(ctx: dict, candidate: str, stage: str, free: np.ndarray, diag: dict) -> dict:
    """3.1 節：点ごとの範囲・sd・境界の割合（identification_points）と、係数ごとの w_I = 0.3・0.5・0.7 の判定（identification）。
    識別されない係数 (p,)（主の w_I）も返す。固定した係数（free に無い）は stage = fixed で fixed = True。"""
    config = ctx["config"]["identification"]
    names = ctx["regions"][candidate].names
    points = [ps.point_identification(u, failed, config["min_usable"]) for u, failed in zip(diag["u"], diag["failed"])]
    point_rows = []
    for index, (ident, u) in enumerate(zip(points, diag["u"])):
        bound = ps.at_bound_fraction(u, config["bound_tolerance"])
        point_rows.append(dict(ctx["key"], candidate=candidate, stage=stage, point=index, n_usable=ident["n_usable"], determinable=ident["determinable"],
                               **{f"range_{n}": None if ident["ranges"] is None else float(ident["ranges"][j]) for j, n in enumerate(names)},
                               **{f"sd_{n}": None if ident["sd"] is None else float(ident["sd"][j]) for j, n in enumerate(names)},
                               **{f"at_bound_{n}": float(bound[j]) for j, n in enumerate(names)}))
    n_undeterminable = sum(not i["determinable"] for i in points)
    if n_undeterminable == len(points):
        flags_by_width = {w: np.zeros((len(points), len(names)), bool) for w in config["widths"]}
    else:
        flags_by_width = {w: ps.unidentified_by_point(points, w) for w in config["widths"]}
    main = ps.unidentified_coefficients(flags_by_width[config["main_width"]], config["min_points"])
    bound_all = ps.at_bound_fraction(diag["u"].reshape(-1, len(names)), config["bound_tolerance"])
    widened = {r["name"]: r["widened_by_v_range"] for r in ctx["bounds"] if r["candidate"] == candidate}
    rows = []
    for j, name in enumerate(names):
        rows.append(dict(ctx["key"], candidate=candidate, stage=stage, coefficient=name, fixed=bool(j not in free), n_undeterminable_points=n_undeterminable,
                         at_bound_fraction=float(bound_all[j]), widened_by_v_range=widened[name],
                         **{f"unidentified_points_w{w:g}": int(flags_by_width[w][:, j].sum()) for w in config["widths"]},
                         **{f"unidentified_w{w:g}": bool(ps.unidentified_coefficients(flags_by_width[w], config["min_points"])[j]) for w in config["widths"]}))
    return dict(identification_points=point_rows, identification=rows, unidentified=main)


def equivalent_unit(ctx: dict, candidate: str, diag: dict) -> dict:
    """3.2 節：主の境界の Sobol 4096 点（予測だけ）と、診断の当てはめの終点（一次最適性を満たしたもの）の、各真の点への D と座標の差を、座標の距離の階級ごとの
    最小 D で残す（閾値なし）。線形・ゲートつきでは、4.2 節の併記 2 の別の真の点（実際の 48 の解から座標の距離 ≥ 0.5 で D 最小）も選ぶ。"""
    config, region, d, tau_k = ctx["config"], ctx["regions"][candidate], ctx["d"], ctx["config"]["tau_k"]
    edges, entry = config["equivalent"]["edges"], ctx["true"][candidate]
    u_all = cps.sobol_unit(len(region.names), config["seeds"]["equivalent"], config["equivalent"]["n_points"])
    predictions = np.array([cps.predict(candidate, cps.unit_to_x(region, u), ctx["v_hat"], tau_k) for u in u_all])
    r_noise = float(np.median(ctx["r_noise"]))
    summary, bins = [], []
    for index, (point, truth) in enumerate(zip(diag["points"], diag["truths"])):
        u_true = entry["u"][point]
        pairs = dict(sobol=(u_all, ps.prediction_distances(predictions, truth, d)))
        ends = diag["endpoint_u"][index]
        if len(ends):
            pairs["endpoint"] = (ends, np.array([ps.prediction_distance(cps.predict(candidate, cps.unit_to_x(region, u), ctx["v_hat"], tau_k), truth, d) for u in ends]))
        for kind, (u, distance) in pairs.items():
            q = np.quantile(distance, [0.0, 0.01, 0.05, 0.5])
            summary.append(dict(ctx["key"], candidate=candidate, kind=kind, point=point, n=len(u), d_min=q[0], d_q01=q[1], d_q05=q[2], d_median=q[3], r_noise_median=r_noise))
            for row in ps.distance_bin_rows(distance, ps.linf_distance(u, u_true), u - u_true, edges):
                bins.append(dict(ctx["key"], candidate=candidate, kind=kind, point=point, **row))
    tables = dict(equivalent_summary=summary, equivalent_bins=bins, alternate_points=[])
    if candidate in ("linear", "gated"):
        star = ctx["real"][candidate]
        distance = ps.prediction_distances(predictions, star["prediction"], d)
        linf = ps.linf_distance(u_all, star["u"])
        chosen = ps.alternate_index(distance, linf, config["equivalent"]["alternate_min_linf"])
        ctx["alternate"][candidate] = dict(prediction=predictions[chosen])
        tables["alternate_points"] = [dict(ctx["key"], candidate=candidate, distance=float(distance[chosen]), linf=float(linf[chosen]), r_noise=r_noise,
                                           **{f"du_{n}": float(v) for n, v in zip(region.names, u_all[chosen] - star["u"])})]
    return tables


def fixing_unit(ctx: dict, candidate: str, identification: dict, diag: dict) -> dict:
    """3.3 節：識別されない係数を座標の中央に固定して測り直す（扱い 2・3）。全係数が識別されない・識別されない係数が無いときは固定しない。
    扱い 1（既知の補い合いの再パラメータ化）は自動では行わない。測り直しは同じ診断・識別の基準で行う。"""
    names = ctx["regions"][candidate].names
    unidentified = identification["unidentified"]
    free = ps.fixed_free_indices(unidentified)
    refit = len(free) < len(names)
    tables = dict(fixing=[dict(ctx["key"], candidate=candidate, fixed=",".join(n for n, u in zip(names, unidentified) if u) if refit else "",
                               all_unidentified=bool(unidentified.all()), refit=refit)],
                  diagnosis=[], identification_points=[], identification=[])
    if refit:
        realizations = sorted({r["realization"] for r in diag["rows"]})
        again = diagnosis_unit(ctx, candidate, free, "fixed", diag["points"], realizations)
        ident = identification_tables(ctx, candidate, "fixed", free, again)
        tables.update(diagnosis=again["rows"], identification_points=ident["identification_points"], identification=ident["identification"])
    return tables


def candidate_steps(ctx: dict, candidate: str):
    """診断候補 1 つ：診断・識別 → 予測が同等の集合（と別の真の点）→ 固定と測り直し。"""
    points = list(range(ctx["config"]["diagnosis"]["n_true_points"]))
    realizations = list(range(ctx["config"]["diagnosis"]["n_realizations"]))
    diag = diagnosis_unit(ctx, candidate, np.arange(len(ctx["regions"][candidate].names)), "free", points, realizations)
    ident = identification_tables(ctx, candidate, "free", np.arange(len(ctx["regions"][candidate].names)), diag)
    yield dict(unit=f"diagnosis:{candidate}", tables=dict(diagnosis=diag["rows"], identification_points=ident["identification_points"], identification=ident["identification"]))
    yield dict(unit=f"equivalent:{candidate}", tables=equivalent_unit(ctx, candidate, diag))
    yield dict(unit=f"fixing:{candidate}", tables=fixing_unit(ctx, candidate, ident, diag))


# ================================================================ 検出力・偽陽性
def power_rows(config: dict) -> list:
    """検出力の行：主、雑音 × 0.5・× 1.5、別の真の点、振幅・遅れ（設定で有効なとき）。truth = どの真の予測を使うか（main か alternate）。delay = 振幅・遅れの合成か。"""
    low, high = config["power"]["noise_scales"]
    rows = [dict(name="main", purpose=ps.PURPOSE["power_main"], scale=1.0, truth="main", delay=False),
            dict(name=f"noise_x{low:g}", purpose=ps.PURPOSE["power_noise_low"], scale=low, truth="main", delay=False),
            dict(name=f"noise_x{high:g}", purpose=ps.PURPOSE["power_noise_high"], scale=high, truth="main", delay=False),
            dict(name="alternate_truth", purpose=ps.PURPOSE["power_alternate"], scale=1.0, truth="alternate", delay=False)]
    if config["power"]["amplitude_delay"]["enabled"]:
        rows.append(dict(name="amplitude_delay", purpose=ps.PURPOSE["power_delay"], scale=1.0, truth="main", delay=True))
    return rows


def false_positive_rows(config: dict) -> list:
    """偽陽性の行：主（判定に使う）と、振幅・遅れ（設定で有効なとき。報告だけ）。"""
    rows = [dict(name="main", purpose=ps.PURPOSE["false_positive_main"], scale=1.0, delay=False)]
    if config["power"]["amplitude_delay"]["enabled"] and config["power"]["amplitude_delay"]["false_positive"]:
        rows.append(dict(name="amplitude_delay", purpose=ps.PURPOSE["false_positive_delay"], scale=1.0, delay=True))
    return rows


def true_predictions(ctx: dict, which: str) -> dict:
    """{候補: 真の予測 (5, 600)}。main = 実際の 48 への当てはめ、alternate = 別の真の点（4.2 節の併記 2）。"""
    source = ctx["real"] if which == "main" else ctx["alternate"]
    return {name: source[name]["prediction"] for name in MODELS}


def synthesize(ctx: dict, seed: int, row: dict, index: int, truths: dict, with_second: bool) -> dict:
    """1 組の合成：{候補: dict(first=学習 48 の記録、evaluation=評価の濃度別平均 (5, 600)、second=独立な 2 組目の学習 48（with_second のとき）)}。
    乱数は (seed, セット, fold, 用途, 組)。ガウスの行は雑音の模型 4.3 節（row["scale"] 倍）、振幅・遅れの行は付録 B1（雑音は振幅・遅れを合わせた後の残差から）。
    雑音と (log a, δ) の抽出は真の予測に依らず、3 つの真の候補で共有する。"""
    concentrations, key = ctx["config"]["log10_concentrations"], ctx["key"]
    rng = ps.set_rng(seed, key["split_set"], key["outer_fold"], row["purpose"], index)
    if not row["delay"]:
        noise = ps.draw_noise_set(rng, ctx["models"], ctx["log10_c"], ctx["n_eval"], concentrations, row["scale"], with_second)
        return {name: dict(first=ps.synthetic_records(truth, noise["first"], ctx["log10_c"], concentrations), evaluation=truth + noise["evaluation"],
                           **(dict(second=ps.synthetic_records(truth, noise["second"], ctx["log10_c"], concentrations)) if with_second else {}))
                for name, truth in truths.items()}
    delay = ctx["delay"]
    draws = ps.draw_delay_set(rng, delay["models"], delay["pairs"], ctx["log10_c"], ctx["n_eval"], concentrations, with_second)
    out = {}
    for name, truth in truths.items():
        evaluation = ps.delayed_set_records(truth, draws["evaluation"], delay["pairs"], concentrations)
        out[name] = dict(first=ps.delayed_set_records(truth, draws["first"], delay["pairs"], concentrations),
                         evaluation=ps.evaluation_mean(evaluation, draws["evaluation"]["labels"], concentrations))
        if with_second:
            out[name]["second"] = ps.delayed_set_records(truth, draws["second"], delay["pairs"], concentrations)
    return out


def power_set(ctx: dict, row: dict, index: int) -> dict:
    """1 組：真の候補 X ごとに、合成の学習 48・評価（16 枠の濃度別平均）を作り、全候補を当てて J_Ca（d は合成の学習 48 から）を出す。"""
    sets = synthesize(ctx, ctx["config"]["seeds"]["power"], row, index, true_predictions(ctx, row["truth"]), False)
    out = []
    for truth_name, data_set in sets.items():
        fits = {name: fit_model(ctx, name, data_set["first"]) for name in MODELS}
        j = {name: cps.window_loss(fit["prediction"], data_set["evaluation"], fit["d"]) for name, fit in fits.items()}
        out += [dict(ctx["key"], row=row["name"], set=index, truth=truth_name, fitted=name, j_truth=j[truth_name], j_fitted=j[name], met_truth=fits[truth_name]["met"],
                     met_fitted=fits[name]["met"], beta_fitted=fits[name].get("beta")) for name in MODELS if name != truth_name]
    return dict(power=out)


def false_positive_set(ctx: dict, row: dict, index: int) -> dict:
    """1 組：各候補 X を、独立な合成の学習 48 の 2 組で学習し、同じ合成の評価で採点する（d は 1 組目の学習から。同じ物差しで比べるため）。"""
    sets = synthesize(ctx, ctx["config"]["seeds"]["false_positive"], row, index, true_predictions(ctx, "main"), True)
    out = []
    for name, data_set in sets.items():
        first, second = fit_model(ctx, name, data_set["first"]), fit_model(ctx, name, data_set["second"])
        out.append(dict(ctx["key"], row=row["name"], set=index, candidate=name, j_first=cps.window_loss(first["prediction"], data_set["evaluation"], first["d"]),
                        j_second=cps.window_loss(second["prediction"], data_set["evaluation"], first["d"]), met_first=first["met"], met_second=second["met"]))
    return dict(false_positive=out)


# ================================================================ fold の処理
def setup_tables(ctx: dict) -> dict:
    """境界・基線・雑音の模型の記録。"""
    bounds = [dict(ctx["key"], **r) for r in ctx["bounds"]]
    noise = [dict(ctx["key"], concentration=c, n=m["n"], min_eigenvalue_ratio=m["min_eigenvalue_ratio"], s_mean=float(m["s"].mean()),
                  rho_lag1=float(m["rho"][1]), rho_lag10=float(m["rho"][10]), rho_lag50=float(m["rho"][50]))
             for c, m in zip(ctx["config"]["log10_concentrations"], ctx["models"])]
    baseline = [dict(ctx["key"], recording_id=i, a_floor_percent=float(ctx["scales"]["a_floor"]), **{f"deviation_{n}": float(v[row]) for n, v in ctx["fold"]["baseline"].items()})
                for row, i in enumerate(ctx["fold"]["ids"])]
    return dict(bounds=bounds, noise_model=noise, baseline=baseline, amplitude_delay=amplitude_delay_rows(ctx))


def amplitude_delay_rows(ctx: dict) -> list:
    """付録 B1 の報告：記録ごとの a・δ（センタリング前）と、センタリング後の δ・丸めた量（行が無効なら空）。"""
    delay = ctx["delay"]
    if delay is None:
        return []
    estimate, centered = delay["estimate"], delay["centered"]
    edge = ctx["config"]["power"]["amplitude_delay"]["max_frames"]
    return [dict(ctx["key"], recording_id=i, log10_c=float(c), a=float(a), log_a=float(la), delta=int(d), at_edge=bool(abs(d) == edge),
                 delta_centered=int(dc), log_a_centered=float(lc), rounding=float(r))
            for i, c, a, la, d, dc, lc, r in zip(ctx["fold"]["ids"], ctx["log10_c"], estimate["a"], estimate["log_a"], estimate["delta"],
                                                 centered["delta"], centered["log_a"], centered["rounding"])]


def fold_steps(ctx: dict):
    """fold の全処理を 1 まとまりずつ yield する（dict(unit, tables)）。"""
    yield dict(unit="setup", tables=setup_tables(ctx))
    yield dict(unit="real_fits", tables=real_fits(ctx))
    yield dict(unit="direct_alternate", tables=direct_alternate(ctx))
    for candidate in DIAGNOSED:
        yield from candidate_steps(ctx, candidate)
    for row in power_rows(ctx["config"]):
        for index in range(ctx["config"]["power"]["n_power_sets"]):
            yield dict(unit=f"power:{row['name']}:{index}", tables=power_set(ctx, row, index))
    for row in false_positive_rows(ctx["config"]):
        for index in range(ctx["config"]["power"]["n_false_positive_sets"]):
            yield dict(unit=f"false_positive:{row['name']}:{index}", tables=false_positive_set(ctx, row, index))


def collect(steps) -> dict:
    """steps を最後まで進めて表を集める。返り値：tables {名前: [行]}、units（終わった処理の名前）。"""
    tables, units = {name: [] for name in TABLES}, []
    for step in steps:
        for name, rows in step["tables"].items():
            tables[name] += rows
        units.append(step["unit"])
    return dict(tables=tables, units=units)


def run_fold(task: tuple) -> dict:
    """1 fold を最後まで処理する（作業プロセスの入口）。task = (config, split_set, outer_fold, score_folder)。"""
    config, split_set, outer_fold, score_folder = task
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    fold = load_inputs(config, pairs, splits, score_folder, split_set, outer_fold)
    result = collect(fold_steps(fold_context(fold, config)))
    info = dict(split_set=split_set, outer_fold=outer_fold, frozen_path=fold["frozen_path"], frozen_sha256=fold["frozen_sha256"], refit_folder=fold["refit_folder"],
                state_sha256=fold["state_sha256"], phi=fold["phi"], ca_columns=fold["columns"], n_ca_records=len(fold["ids"]), separation=fold["separation"])
    return dict(result, info=info)


# ================================================================ 集計（20 fold）
def to_frames(results: list) -> dict:
    """fold ごとの表を連結する（fold の順）。"""
    return {name: pd.DataFrame([row for result in results for row in result["tables"][name]]) for name in TABLES}


def diagnosis_points(diagnosis: pd.DataFrame, n_realizations: int) -> pd.DataFrame:
    """(fold, 候補, stage, 点) ごとに、実現の数を確かめて、失敗の無い実現の数と「診断を通った点」の印を出す。"""
    keys = ["split_set", "outer_fold", "candidate", "stage", "point"]
    grouped = diagnosis.groupby(keys)
    if not (grouped.size() == n_realizations).all():
        raise ValueError("点ごとの雑音の実現の数が設定と違う")
    table = grouped.agg(n_failed=("failed", "sum"), n_rho=("fail_rho", "sum"), n_unmet=("fail_unmet", "sum"), n_loss=("fail_loss", "sum")).reset_index()
    table["passed"] = table.n_failed == 0
    return table


def diagnosis_summary(points: pd.DataFrame, diagnosis: pd.DataFrame) -> pd.DataFrame:
    """(fold, 候補, stage) ごとの診断を通った点の数と、失敗の内訳（行の数に対する割合）、r ≤ 閾値の割合。"""
    keys = ["split_set", "outer_fold", "candidate", "stage"]
    table = points.groupby(keys).agg(n_points=("passed", "size"), n_passed=("passed", "sum")).reset_index()
    rows = diagnosis.groupby(keys).agg(fail_rho=("fail_rho", "mean"), fail_unmet=("fail_unmet", "mean"), fail_loss=("fail_loss", "mean"),
                                      failed=("failed", "mean"), r_le_threshold=("r_le_threshold", "mean"), rho_median=("rho", "median"),
                                      r_noise_median=("r_noise", "median")).reset_index()
    return table.merge(rows, on=keys)


def folds_without_passed_point(summary: pd.DataFrame, candidates: tuple) -> int:
    """条件 2′ の数：free の診断で、candidates のどれにも診断を通った点が無い fold の数。"""
    free = summary[(summary.stage == "free") & summary.candidate.isin(candidates)]
    best = free.groupby(["split_set", "outer_fold"]).n_passed.max()
    if len(best) != len(FOLDS):
        raise ValueError(f"fold の数が {len(FOLDS)} でない: {len(best)}")
    return int((best == 0).sum())


def classify_by_set(table: pd.DataFrame, group: list, first: str, second: str) -> pd.DataFrame:
    """group × 組ごとに、fold の順（20）の ΔJ = first − second を 8.1 節で分類する。fold がそろわなければ止める。"""
    rows = []
    for keys, chosen in table.groupby(group + ["set"]):
        chosen = chosen.set_index(["split_set", "outer_fold"])
        if len(chosen) != len(FOLDS) or chosen.index.duplicated().any():
            raise ValueError(f"{keys}: fold の数が 20 でない")
        chosen = chosen.loc[FOLDS]
        result = cps.classify_direction((chosen[first] - chosen[second]).to_numpy(), np.array([s for s, _ in FOLDS]))
        met = [c for c in chosen.columns if c.startswith("met_")]
        rows.append(dict(zip(group + ["set"], keys), **result, folds_with_unmet_representative=int((~chosen[met].all(axis=1)).sum())))
    return pd.DataFrame(rows)


def power_table(power: pd.DataFrame, threshold: float) -> tuple:
    """検出力：(行, 真, 当てる) ごとの「真が低い」の割合（向き X→Y）と、対ごとの「検出力あり」。返り値：(向きの表, 対の表)。"""
    classified = classify_by_set(power, ["row", "truth", "fitted"], "j_truth", "j_fitted")
    directions = classified.assign(truth_lower=classified.label == cps.FRONT_LOWER).groupby(["row", "truth", "fitted"]).agg(
        n_sets=("truth_lower", "size"), n_truth_lower=("truth_lower", "sum")).reset_index()
    directions["power"] = directions.n_truth_lower / directions.n_sets
    pairs = []
    for row in directions.row.unique():
        for a, b in ps.ALL_PAIRS:
            chosen = directions[directions.row == row].set_index(["truth", "fitted"]).power
            pairs.append(dict(row=row, pair=f"{a}-{b}", forward=chosen[(a, b)], backward=chosen[(b, a)], has_power=ps.pair_has_power(chosen[(a, b)], chosen[(b, a)], threshold)))
    return directions, classified, pd.DataFrame(pairs)


def false_positive_table(false_positive: pd.DataFrame, confidence: float) -> tuple:
    """偽陽性：(行, 候補) ごとの向きありに当たった組の数 k/n、割合、片側 95 % の上限（Clopper–Pearson）。"""
    classified = classify_by_set(false_positive, ["row", "candidate"], "j_first", "j_second")
    table = classified.assign(directional=classified.label != cps.NO_DIRECTION).groupby(["row", "candidate"]).agg(
        n_sets=("directional", "size"), k=("directional", "sum")).reset_index()
    table["rate"] = table.k / table.n_sets
    table["upper_95"] = [ps.clopper_pearson_upper(int(k), int(n), confidence) for k, n in zip(table.k, table.n_sets)]
    return table, classified


def identification_counts(identification: pd.DataFrame, widths: list) -> pd.DataFrame:
    """free の判定：(候補, 係数) ごとに、識別されない fold の数（w_I ごと）と、識別されない点の数の中央値・境界の割合。"""
    free = identification[identification.stage == "free"]
    aggregations = {f"folds_unidentified_w{w:g}": (f"unidentified_w{w:g}", "sum") for w in widths}
    aggregations.update({f"median_points_w{w:g}": (f"unidentified_points_w{w:g}", "median") for w in widths})
    return free.groupby(["candidate", "coefficient"]).agg(**aggregations, at_bound_fraction=("at_bound_fraction", "mean"),
                                                          undeterminable_points=("n_undeterminable_points", "sum")).reset_index()


def stage_a_cost(diagnosis: pd.DataFrame) -> dict:
    """条件 3：ca_stage05_decision.stage_a_estimate（計画書 4・5 節の腕・変種の数 × 1 回の当てはめの平均時間）に、この実行の診断の当てはめ（16 開始点・継続を含む、
    候補ごとの平均時間）を渡す。D1・D2 の内側の読み出しの学び直しと、直接 Ca のリッジ・状態の再生成は含まない。"""
    per_fit = diagnosis[diagnosis.stage == "free"].groupby("candidate").seconds.mean().to_dict()
    return dict(per_fit_seconds=per_fit, **decision05.stage_a_estimate(per_fit))


def amplitude_delay_summary(table: pd.DataFrame) -> dict:
    """付録 B1 の報告：濃度ごとの δ・a の分布、|δ| = 探索範囲の端の記録の割合、センタリングで丸めた量の分布。"""
    by_concentration = table.groupby("log10_c").agg(n=("a", "size"), delta_min=("delta", "min"), delta_median=("delta", "median"), delta_max=("delta", "max"),
                                                     a_min=("a", "min"), a_median=("a", "median"), a_max=("a", "max"), fraction_at_edge=("at_edge", "mean")).reset_index()
    rounding = table.rounding.round(3).value_counts().sort_index().rename_axis("rounding").reset_index(name="n_records")
    by_fold = table.groupby(["split_set", "outer_fold"]).agg(delta_min=("delta", "min"), delta_max=("delta", "max"), a_min=("a", "min"), a_max=("a", "max"),
                                                             fraction_at_edge=("at_edge", "mean")).reset_index()
    return dict(by_concentration=by_concentration, rounding=rounding, by_fold=by_fold, fraction_at_edge=float(table.at_edge.mean()), n_records=len(table))


def direct_alternate_note(table: pd.DataFrame) -> dict:
    """付録 A1：格子の端の印が付いた fold の数。"""
    return dict(flagged_folds=int(table.at_grid_end.sum()), n_folds=len(table))


# ================================================================ 境界の保存（20 組）
def bounds_json(config: dict, rows: pd.DataFrame, split_set: int, outer_fold: int, run: str, plans: dict) -> dict:
    """1 fold の境界の設定：主・感度・初期の領域・θ_g を広げたか。規則・seed・max_nfev も書く。"""
    chosen = rows[(rows.split_set == split_set) & (rows.outer_fold == outer_fold)]
    candidates = {}
    for candidate in cps.CANDIDATES:
        candidates[candidate] = {r.name: dict(main=[r.low, r.high], sensitivity=[r.sensitivity_low, r.sensitivity_high], initial=[r.initial_low, r.initial_high],
                                              widened_by_v_range=bool(r.widened_by_v_range)) for r in chosen[chosen.candidate == candidate].itertuples()}
    return dict(design="段階 0.5（第 4.0 版）の実行のコードが作った境界（docs/ca_record_cv_plan_v4.md 2.3・5 節）。以後変えない。主 = 旧来の初期値（θ_g だけ V̂ の範囲を含める）、感度 = 1 桁広げた版。",
                split_set=split_set, outer_fold=outer_fold, arm=config["frozen"]["arm"], tau_k=config["tau_k"], source_run=run,
                plans={k: v["sha256"] for k, v in plans.items()}, rules=dict(diagnosis=config["diagnosis"], identification=config["identification"], seeds=config["seeds"],
                                                                           starts=config["starts"], fit=config["fit"], regions=config["regions"]), candidates=candidates)


def write_bounds(config: dict, rows: pd.DataFrame, run: str, plans: dict) -> dict:
    """20 組の JSON と manifest.json（各 sha256）を一時フォルダ（<境界のフォルダ>.tmp）に書き切ってから、境界のフォルダへ名前を変える。
    始めにどちらかがあれば止まる。返り値：{ファイル名: sha256}。"""
    final = config["bounds"]["folder"]
    run05.check_bounds_absent(final)
    folder = final + run05.TEMPORARY_SUFFIX
    os.makedirs(folder)
    shas = {}
    for s, f in FOLDS:
        path = os.path.join(folder, f"{s}-{f}.json")
        with open(path, "w") as out:
            json.dump(bounds_json(config, rows, s, f, run, plans), out, indent=1, ensure_ascii=False)
        shas[os.path.basename(path)] = data.file_sha256(path)
    with open(os.path.join(folder, "manifest.json"), "w") as out:
        json.dump(dict(files=shas, note="20 組の境界の sha256 の一覧（段階 0.5（第 4.0 版）の実行のコードが作成）"), out, indent=1)
    os.rename(folder, final)
    return shas


# ================================================================ 報告
def report_text(config: dict, run: dict) -> str:
    """REPORT.md の本文。run = 集計の辞書（finish が作る）。"""
    m, c = run, run["conditions"]
    power, fp = config["power"], m["false_positive"]
    flagged = m["alternate_note"]
    lines = [
        "# 段階 0.5（第 4.0 版）：最適化の診断・識別・検出力・偽陽性", "",
        f"- {SENTENCE_OLD_RULE}",
        f"- 計画：docs/ca_record_cv_plan_v4.md（sha256 {m['plans']['v4']['sha256'][:12]}…）、付録（{m['plans']['appendix']['sha256'][:12]}…）、付録 B（{m['plans']['appendix_b']['sha256'][:12]}…）、付録 C（{m['plans']['appendix_c']['sha256'][:12]}…）、第 3.5 版（{m['plans']['v35']['sha256'][:12]}…）。設定：configs/ca_prior_sensitivity_v4.json。",
        f"- 真の点 {config['diagnosis']['n_true_points']} × 雑音 {config['diagnosis']['n_realizations']} 通り × Sobol {config['starts']['n_starts']} 開始点（seed {config['starts']['seed']}、max_nfev {config['fit']['max_nfev']}）。"
        f"検出力 {power['n_power_sets']} 組、偽陽性 {power['n_false_positive_sets']} 組。新しい seed と第 3.4 版の seed は run_info.json に並べた。",
        f"- 外側評価側の Ca は読んでいない（20 fold とも、読んだ記録 = 外側学習 48、外側評価の列を読んだ数 0：{'確認済み' if m['separation_ok'] else '確認できない'}。fold ごとの記録は inputs.json）。"
        "合成だけの結果で、実データの Ca の外側得点は無い。", "",
        "## 開かない条件（4.4 節）と扱い",
        f"- 条件 1（境界 20 組と sha256）：{'当たる' if c['condition1'] else '当たらない'}。{'; '.join(c['bounds_problems']) or '20 組そろい、全て一致'}",
        f"- 条件 2′（線形・ゲートつきのどちらにも診断を通った点が無い fold が {config['opening']['no_diagnosis_folds_min']} 以上）：{'当たる' if c['condition2'] else '当たらない'}。件数 {c['folds_without_passed_point']}/20。",
        f"- 条件 3（段階 A の計算量が 4 並列で {config['opening']['cost_limit_hours']} 時間超）：{'当たる' if c['condition3'] else '当たらない'}。見積もり {m['cost']['wall_hours_4_workers']:.2f} 時間（4 並列）。"
        f"方法：ca_stage05_decision.stage_a_estimate（計画書 4・5 節の腕・変種から数えた推定の回数 × この実行の診断の 1 回の当てはめの平均時間 {m['cost']['per_fit_seconds']}）。"
        f"{m['cost']['not_included']}は含まない。",
        f"- 条件 4′（主の候補のどれかで偽陽性が {config['power']['false_positive_threshold']:.0%} 以上）：{'当たる' if c['condition4'] else '当たらない'}。",
        f"- **扱い：{m['decision']['decision']}**（{m['decision']['reason']}）", ""]
    if m["decision"]["decision"] == ps.CLOSED:
        lines += [f"- {SENTENCE_CLOSED}。段階 A は開かずに止める。問いの立て方の見直しは別の計画にする。", ""]
    lines += ["## 多重性（数えるだけ。補正しない）",
              f"- 調べた対と方向：3 対 × 2 方向 = 6（腕 A）。「検出力あり」の対：{int(m['pairs'][m['pairs'].row == 'main'].has_power.sum())}/3。段階 A で分類する対の数は段階 A で並べる。", "",
              "## 検出力（真の候補 X が「低い」に分類された組の割合。両方向 ≥ 80 % で対が「検出力あり」）", markdown_table(m["pairs"]), "",
              markdown_table(m["directions"]), "",
              f"- 付録 A1：直接 Ca の別の真の点で β′ が格子の端の fold の数 {flagged['flagged_folds']}/{flagged['n_folds']}（行 alternate_truth の検出力の横に書く）。",
              ]
    if flagged["flagged_folds"] > 0:
        lines += [f"- {SENTENCE_DEGENERATE}"]
    lines += ["", "## 偽陽性（同じ候補を独立な合成の学習 2 組で学習した対。向きありに当たった組の数 k/n と片側 95 % の上限）", markdown_table(fp), "",
              "- 上限は合成の組の数についての値で、実データの偽陽性の率ではない。fold の間の相関を再現しないので、少なく見積もりうる。", "",
              "## 検出力の読み方（必ず書く）",
              "- 4.3 節の限界により、この検出力は楽観的な見積もりである。必要条件のゲートであり、実データで違いを検出できること・段階 A の分類が正しく向きを示すことは保証しない。", "",
              "## 診断（候補ごと：診断を通った点の数 /32 の fold ごとの分布、失敗の内訳、r ≤ 0.1 の割合）", markdown_table(m["diagnosis_by_candidate"]), "",
              "## 識別（w_I = 0.3・0.5（主）・0.7、識別されない fold の数 /20。固定の前）", markdown_table(m["identification_counts"]), "",
              f"- θ_g を V̂ の範囲で広げた fold の数：{m['theta_widened_folds']}/20。判定できない点（使える実現 < 5）の延べ数は表の undeterminable_points。", "",
              "## 識別されない係数の固定と測り直し（3.3 節）", markdown_table(m["fixing"]), "",
              "- 測り直しの失敗の基準は真の点（全係数が自由）に対するもので、固定した係数が真の値と違えば L(x_fit) > L(x_true) が構造的に起こりうる。診断・識別の表（stage = fixed）を、その限界つきで読む。", "",
              "## 予測が同等の集合（3.2 節。閾値なし）", "- equivalent_summary.csv（真の点ごとの D の分位）、equivalent_bins.csv（座標の距離の階級ごとの最小 D と座標の差）、alternate_points.csv（4.2 節の併記 2 の別の真の点）。D は fold の r_noise と並べて読む。", "",
              *amplitude_delay_lines(m["delay_summary"], config),
              "## 付録 A1：直接 Ca の別の真の点（fold ごと。direct_alternate.csv）", markdown_table(m["direct_alternate"]), "",
              "## 計画の細部を、実装で決めた点",
              "- 直接 Ca の読み出しは direct_ca.solve（コレスキー）ではなく train.ridge_svd（V の A と同じ SVD）で解いた。実際の状態で β = 1e-12・3.2e-12 のとき direct_ca.solve が LinAlgError になるため（Ca を読まずに確認）。",
              "- 偽陽性の J は、2 組の学習の差を d の違いと混ぜないよう、1 組目の学習から作った d で両方を採点した。",
              "- 振幅・遅れの行は付録 B1 の規則（shift の埋め方、推定の窓 220〜579、センタリングと丸め、雑音は合わせた後の残差から）。残差の標準偏差・自己相関は、平均を引かずに主と同じ式で作った。",
              "- 診断の雑音は全候補・全点で共通の 10 通り。検出力・偽陽性の雑音は組ごとに 1 回作り、3 つの真の候補で共有する。", "",
              "## 限界（計画書 3.1・4.3 節）",
              "- 範囲には、雑音による広がりと、平坦な方向による広がりの両方が入る。10⁻⁹・10⁻⁶ は学習側 6 本の残差からの推定。log の係数と線形の係数とで、座標の全幅は等価でない。",
              "- ガウスの模型は裾の重さ・時間の相関の時刻による変化を持たない。fold の間の相関を再現しない。合成は比べる候補と同じモデルから作る（腕は A だけ）。",
              "- 旧来の初期値は全記録を見た過去の比較から決めた範囲で、境界を通して全 fold に入る（論点 a の分離は成り立たない）。", ""]
    return "\n".join(lines)


def amplitude_delay_lines(summary, config: dict) -> list:
    """REPORT.md の振幅・遅れの行の要約（付録 B1）。行が無効なら、付録 C の理由と限界を書く。"""
    if summary is None:
        return ["## 振幅・遅れの行（行わなかった。付録 C）",
                "- 付録 B1 の事前検査（全 20 fold の外側学習 48 記録の Ca だけ。results/2026-11-29/ca_amplitude_precheck/201714/）で、a ≤ 0 の記録が 960 件中 65 件（6.8 %、10⁻⁸ は 50/240）、19/20 fold に出たため、この行（検出力・偽陽性）はやめた。検出力の結果を見て決めたのではない。",
                "- 限界：記録ごとの形の違いは、振幅・遅れでは表せなかった。主の雑音の模型は、この違いを時間ごとの分散と共通の自己相関としてだけ含む。このため、合成の検出力はいっそう楽観的な見積もりである。",
                "- critic の指摘 3 の (i) には対応しなかった。(ii)（別の真の点）と雑音 × 0.5・× 1.5 の行は残した。", ""]
    edge = config["power"]["amplitude_delay"]["max_frames"]
    return ["## 振幅・遅れの行（付録 B1。検出力と偽陽性は上の表の row = amplitude_delay。報告だけで、開く判定には使わない）",
            f"- 推定の窓 t = 220〜579、δ は整数 −{edge}〜{edge}、shift は前を 0・後ろを f(599) で埋める。外側学習 48 記録 × 20 fold = {summary['n_records']} 記録。a ≤ 0 は無かった（あれば事前検査で止まる）。",
            f"- |δ| = {edge}（探索範囲の端）の記録の割合：{summary['fraction_at_edge']:.3f}。端に集まっていれば、範囲が足りない可能性がある（集まっているかの閾値は置かない）。",
            "- 濃度ごとの δ（センタリング前）と a の分布", markdown_table(summary["by_concentration"]), "",
            "- fold ごとの分布は amplitude_delay.csv（記録ごと）。センタリングで丸めた量（丸めた δ − 丸める前の δ）の分布", markdown_table(summary["rounding"]), "",
            "- 限界：(log a, δ) を濃度をまとめて抽出するのは簡略化である。濃度によって振幅・遅れのばらつきが違えば、それを再現しない。", ""]


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    return run05.markdown_table(frame, digits)


# ================================================================ 実行
def finish(config: dict, config_path: str, out: str) -> None:
    """20 fold の結果 → 集計 → 境界 20 組と manifest → 条件・扱い → 保存。"""
    results = run05.load_results(os.path.join(out, "work"))
    frames = to_frames(results)
    plans = plan_record(config)
    diagnosis, diag_config = frames["diagnosis"], config["diagnosis"]
    points = diagnosis_points(diagnosis, diag_config["n_realizations"])
    summary = diagnosis_summary(points, diagnosis)
    shas = write_bounds(config, frames["bounds"], out, plans)
    intact, problems = run05.bounds_intact(config["bounds"]["folder"])
    directions, power_sets, pairs = power_table(frames["power"], config["power"]["power_threshold"])
    fp_table, fp_sets = false_positive_table(frames["false_positive"], config["power"]["confidence"])
    main_fp = fp_table[fp_table.row == "main"].set_index("candidate")
    cost = stage_a_cost(diagnosis)
    folds_none = folds_without_passed_point(summary, ("linear", "gated"))
    hits = dict(condition1=not intact, condition2=ps.no_diagnosis_condition(folds_none, config["opening"]["no_diagnosis_folds_min"]),
                condition3=ps.cost_condition(cost["wall_hours_4_workers"], config["opening"]["cost_limit_hours"]),
                condition4=ps.false_positive_condition({k: float(v) for k, v in main_fp.rate.items()}, config["power"]["false_positive_threshold"]))
    pairs["beta_alt_at_grid_end_folds"] = [direct_alternate_note(frames["direct_alternate"])["flagged_folds"] if row == "alternate_truth" else "-" for row in pairs.row]
    main_pairs = pairs[pairs.row == "main"].set_index("pair")
    decision = ps.opening_decision({"1": hits["condition1"], "2′": hits["condition2"], "3": hits["condition3"], "4′": hits["condition4"]},
                                   {tuple(name.split("-")): bool(row.has_power) for name, row in main_pairs.iterrows()})
    ident = frames["identification"]
    free = ident[ident.stage == "free"]
    by_candidate = summary[summary.stage == "free"].groupby("candidate").agg(
        folds_with_no_passed_point=("n_passed", lambda x: int((x == 0).sum())), passed_points_median=("n_passed", "median"), passed_points_max=("n_passed", "max"),
        fail_rho=("fail_rho", "mean"), fail_unmet=("fail_unmet", "mean"), fail_loss=("fail_loss", "mean"), r_le_threshold=("r_le_threshold", "mean"),
        rho_median=("rho_median", "median")).reset_index()
    conditions = dict(hits, bounds_problems=problems, folds_without_passed_point=folds_none, false_positive_rates={k: float(v) for k, v in main_fp.rate.items()})
    run = dict(conditions=conditions, decision=decision, cost=cost, plans=plans, pairs=pairs, directions=directions, false_positive=fp_table,
               diagnosis_by_candidate=by_candidate, identification_counts=identification_counts(ident, config["identification"]["widths"]),
               theta_widened_folds=int(free[(free.candidate == "gated") & (free.coefficient == "theta_g")].widened_by_v_range.sum()),
               fixing=frames["fixing"].groupby("candidate").agg(folds=("refit", "size"), folds_refit=("refit", "sum"), folds_all_unidentified=("all_unidentified", "sum")).reset_index(),
               delay_summary=amplitude_delay_summary(frames["amplitude_delay"]) if len(frames["amplitude_delay"]) else None, direct_alternate=frames["direct_alternate"], alternate_note=direct_alternate_note(frames["direct_alternate"]),
               separation_ok=all(r["info"]["separation"]["eval_columns_read"] == 0 and r["info"]["n_ca_records"] == 48 for r in results))
    save_full(out, config, config_path, frames, dict(diagnosis_points=points, diagnosis_summary=summary, power_directions=directions, power_sets=power_sets, power_pairs=pairs,
                                                    false_positive_table=fp_table, false_positive_sets=fp_sets), run, shas, [r["info"] for r in results])
    print(out)
    print(json.dumps(dict(conditions=conditions, decision=decision), ensure_ascii=False, default=int))


def save_full(out: str, config: dict, config_path: str, frames: dict, summaries: dict, run: dict, shas: dict, infos: list) -> None:
    """CSV・inputs.json・conditions.json・設定の写し・境界の manifest の写し・REPORT.md を結果フォルダに書く。"""
    for name, frame in {**frames, **summaries}.items():
        frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(dict(folds=infos, bounds_sha256=shas), f, indent=1, ensure_ascii=False, default=str)
    with open(os.path.join(out, "conditions.json"), "w") as f:
        json.dump(dict(run["conditions"], decision=run["decision"], cost=run["cost"]), f, indent=1, ensure_ascii=False, default=float)
    manifest = os.path.join(config["bounds"]["folder"], "manifest.json")
    with open(manifest) as src, open(os.path.join(out, "bounds_manifest.json"), "w") as dst:
        dst.write(src.read())
    with open(os.path.join(out, "bounds_manifest.sha256"), "w") as f:
        f.write(data.file_sha256(manifest) + f"  {manifest}\n")
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(config, run))


def tasks_for(config: dict) -> list:
    return run05.tasks_for(config)


def precheck_amplitude_delay(config: dict, tasks: list, out: str) -> pd.DataFrame:
    """付録 B1：全 20 fold の外側学習 48 の Ca から (a, δ) を推定する（重い計算の前。外側学習の Ca だけを読む）。
    表（全 fold をまとめた濃度別、fold ごとの濃度別：a の最小と a < small_amplitude の記録数）を out に書き、a ≤ 0 の記録があれば、
    その記録（fold・濃度・a）を並べ、影響する fold の数を出してから止める。表は止める前に書く。返り値：記録ごとの表。"""
    setting = config["power"]["amplitude_delay"]
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    rows = []
    for _, s, f, _ in tasks:
        train = cd.read_outer_train_calcium(pairs, rd.select_split(splits, s, f))
        estimate = ps.estimate_amplitude_delay(train["records"], train["log10_c"], config["log10_concentrations"], slice(*setting["window"]), setting["max_frames"])
        centered = ps.center_amplitude_delay(estimate["log_a"], estimate["delta"].astype(float))
        rows += [dict(split_set=s, outer_fold=f, recording_id=i, log10_c=float(c), a=float(a), delta=int(d), at_edge=bool(abs(d) == setting["max_frames"]),
                      delta_centered=int(dc), rounding=float(r))
                 for i, c, a, d, dc, r in zip(train["ids"], train["log10_c"], estimate["a"], estimate["delta"], centered["delta"], centered["rounding"])]
    table = pd.DataFrame(rows)
    small = setting["small_amplitude"]
    summary = dict(a_min=("a", "min"), n_records=("a", "size"), n_below_small=("a", lambda x: int((x < small).sum())), n_nonpositive=("a", lambda x: int((x <= 0).sum())))
    tables = dict(amplitude_precheck_by_concentration=table.groupby("log10_c").agg(**summary).reset_index(),
                  amplitude_precheck_by_fold=table.groupby(["split_set", "outer_fold", "log10_c"]).agg(**summary).reset_index(), amplitude_delay_precheck=table)
    for name, frame in tables.items():
        frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    bad = table[table.a <= 0]
    if len(bad):
        print(bad[["split_set", "outer_fold", "log10_c", "recording_id", "a"]].to_string(index=False), flush=True)
        folds = bad.groupby(["split_set", "outer_fold"]).ngroups
        raise ValueError(f"a ≤ 0 の記録が {len(bad)} 件（影響する fold {folds}/{len(tasks)}）。表は {out}")
    return table


def start_checks(config: dict, config_path: str, tasks: list, out: str) -> None:
    """重い計算の前の検査：計画書の sha256（run_info.json）→ 全 20 fold の基線の事前検査 → 凍結 V̂・直接 Ca の状態の sha256 の照合 → 全 20 fold の a > 0（付録 B1）。違えば止める。"""
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info(config, config_path), f, indent=1, ensure_ascii=False)
    precheck = run05.precheck_baselines(config)
    precheck.to_csv(os.path.join(out, "baseline_precheck.csv"), index=False)
    failed = precheck[~precheck.within_tolerance]
    if len(failed):
        raise ValueError("正規化の事前検査に失敗した fold がある（重い計算は始めていない）:\n" + failed.to_string(index=False))
    precheck_frozen(config, tasks).to_csv(os.path.join(out, "frozen_precheck.csv"), index=False)
    if config["power"]["amplitude_delay"]["enabled"]:
        precheck_amplitude_delay(config, tasks, out)
    print("事前検査（正規化・凍結 V̂・直接 Ca の状態の sha256・振幅の符号 a > 0）：20 fold すべて通過", flush=True)


def run_full(config: dict, config_path: str) -> None:
    """新しい結果フォルダで：組の数の下限 → 境界のフォルダの不在 → 事前検査 → fold ごとの処理（作業領域に保存、時間の目安）→ finish。"""
    check_config(config)
    run05.check_bounds_absent(config["bounds"]["folder"])
    tasks = tasks_for(config)
    with run_folder(RUN_NAME, PURPOSE_FULL) as out:
        print(out, flush=True)
        start_checks(config, config_path, tasks, out)
        os.makedirs(os.path.join(out, "work"))
        run05.run_folds(tasks, os.path.join(out, "work"), run_fold, config["processes"], config["time_guard"])
        finish(config, config_path, out)


def run_resume(config: dict, config_path: str, out: str) -> None:
    """止まった full の結果フォルダ out で、未完の fold だけを処理して finish する。計画書・設定・コードの sha256 が記録と違えば止める。"""
    check_config(config)
    with open(os.path.join(out, "run_info.json")) as f:
        recorded = json.load(f)
    current = run_info(config, config_path)
    if recorded["plans"] != current["plans"] or recorded["sha256"] != current["sha256"]:
        raise ValueError("計画書・設定・コードの sha256 が、最初の実行の記録と違う。再開しない")
    precheck = pd.read_csv(os.path.join(out, "baseline_precheck.csv"))
    if not precheck.within_tolerance.all():
        raise ValueError("最初の実行で正規化の事前検査に失敗している。再開しない")
    with open(os.path.join(out, "resume.log"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 再開（終わっていた fold {len(run05.done_folds(os.path.join(out, 'work')))}/20）\n")
    run05.run_folds(tasks_for(config), os.path.join(out, "work"), run_fold, config["processes"], config["time_guard"])
    finish(config, config_path, out)


# ================================================================ 時間測定
FORMULA = ("T_fold = T_setup + Σ_候補 [N_fit · t_diag(候補) · (1 + fix) + t_equiv(候補)] + n_power · (4 · t_power + a · t_power_delay) + n_fp · (t_fp + a · t_fp_delay)；"
           "壁時計 = 20 · T_fold / processes。N_fit = 点 × 実現（32 × 10）、fix = 固定の測り直しの割合（0〜1、最悪 1）、"
           "検出力の行は主・雑音 × 0.5・× 1.5・別の真の点の 4 行に、振幅・遅れの行（付録 B1）を足す。a = 振幅・遅れの行（検出力と偽陽性）の有無 0/1。")


def projection(units: pd.DataFrame, config: dict) -> dict:
    """full の見積もり：1 fold の CPU 秒の式（FORMULA）に、測った時間を入れる。組の数・振幅・遅れの有無の例も出す。"""
    seconds = units.set_index("unit").seconds
    diagnosis = config["diagnosis"]
    n_fit = diagnosis["n_true_points"] * diagnosis["n_realizations"]
    setup = float(seconds["setup"] + seconds["real_fits"] + seconds["direct_alternate"])
    per_candidate = {c: dict(t_diag=float(seconds[f"diagnosis_fit:{c}"]), t_equiv=float(seconds[f"equivalent:{c}"])) for c in DIAGNOSED}
    constants = dict(t_setup=setup, per_candidate=per_candidate, t_power=float(seconds["power_set"]), t_false_positive=float(seconds["false_positive_set"]),
                     n_fit=n_fit, processes=config["processes"])
    delay_measured = config["power"]["amplitude_delay"]["enabled"]          # 付録 C1 で行を外したときは、振幅・遅れの単位を測らない
    if delay_measured:
        constants.update(t_power_delay=float(seconds["power_set_delay"]), t_false_positive_delay=float(seconds["false_positive_set_delay"]))

    def wall_hours(n_power: int, n_fp: int, amplitude_delay: int, fixing: float) -> float:
        fold = setup + sum(n_fit * v["t_diag"] * (1 + fixing) + v["t_equiv"] for v in per_candidate.values())
        fold += n_power * 4 * constants["t_power"] + n_fp * constants["t_false_positive"]
        if amplitude_delay:
            fold += n_power * constants["t_power_delay"] + n_fp * constants["t_false_positive_delay"]
        return len(FOLDS) * fold / constants["processes"] / 3600

    power = config["power"]
    return dict(constants=constants, formula=FORMULA, wall_hours_now=wall_hours(power["n_power_sets"], power["n_false_positive_sets"], int(power["amplitude_delay"]["enabled"]), 1.0),
                examples={f"n_power={a}, n_fp={b}, amp_delay={c}": wall_hours(a, b, c, 1.0) for a, b, c in ((10, 20, 0), (10, 20, 1), (20, 40, 0), (20, 40, 1))
                          if c == 0 or delay_measured},
                wall_hours_no_fixing=wall_hours(power["n_power_sets"], power["n_false_positive_sets"], int(power["amplitude_delay"]["enabled"]), 0.0))


def timing_steps(ctx_box: dict, config: dict, fold: dict) -> list:
    """時間を測る単位の一覧 [(名前, 関数)]。順に実行する（後の単位は前の単位の結果を使う）。ctx_box = {} に文脈などを入れていく。"""
    n_fits = config["timing"]["fits_per_candidate"]
    rows = power_rows(config)

    def diagnosis(candidate):
        free = np.arange(len(ctx_box["ctx"]["regions"][candidate].names))
        ctx_box[candidate] = diagnosis_unit(ctx_box["ctx"], candidate, free, "free", list(range(n_fits)), [0])

    steps = [("context", lambda: ctx_box.update(ctx=fold_context(fold, config))),
             ("setup", lambda: setup_tables(ctx_box["ctx"])), ("real_fits", lambda: real_fits(ctx_box["ctx"])),
             ("direct_alternate", lambda: direct_alternate(ctx_box["ctx"]))]
    for candidate in DIAGNOSED:
        steps += [(f"diagnosis_fit:{candidate}", lambda c=candidate: diagnosis(c)), (f"equivalent:{candidate}", lambda c=candidate: equivalent_unit(ctx_box["ctx"], c, ctx_box[c]))]
    steps += [("power_set", lambda: power_set(ctx_box["ctx"], rows[0], 0)), ("power_set_noise", lambda: power_set(ctx_box["ctx"], rows[1], 0)),
              ("false_positive_set", lambda: false_positive_set(ctx_box["ctx"], false_positive_rows(config)[0], 0))]
    if config["power"]["amplitude_delay"]["enabled"]:
        steps += [("power_set_delay", lambda: power_set(ctx_box["ctx"], rows[-1], 0)),
                  ("false_positive_set_delay", lambda: false_positive_set(ctx_box["ctx"], false_positive_rows(config)[-1], 0))]
    return steps


def run_timing(config: dict, config_path: str, fold_key: str, limit_seconds: float) -> None:
    """1 fold で、単位ごとの時間を測る（診断の当てはめ 1 回 × 候補、予測が同等の集合、検出力の 1 組、偽陽性の 1 組、感度の行の 1 組）。
    経過時間が上限を超えたら、次の単位に進まずに、測れた分を保存して止まる（見積もりは全単位が測れたときだけ）。境界は作らない。"""
    check_config(config)
    plan_record(config)
    run05.check_bounds_absent(config["bounds"]["folder"])
    run05.check_record_cv(config)
    split_set, outer_fold = (int(x) for x in fold_key.split("-"))
    folders = cd.score_folders(config["frozen"]["fold_1_1_score_folder"], config["frozen"]["score_index"], FOLDS)
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    started = time.monotonic()
    fold = load_inputs(config, pairs, splits, folders[(split_set, outer_fold)], split_set, outer_fold)
    units = [dict(unit="load", seconds=time.monotonic() - started)]
    ctx_box, limit_reached = {}, False
    for name, function in timing_steps(ctx_box, config, fold):
        if time.monotonic() - started > limit_seconds:
            limit_reached = True
            break
        unit_started = time.perf_counter()
        function()
        units.append(dict(unit=name, seconds=(time.perf_counter() - unit_started) / (config["timing"]["fits_per_candidate"] if name.startswith("diagnosis_fit") else 1)))
    elapsed = time.monotonic() - started
    table = pd.DataFrame(units)
    with run_folder(RUN_NAME, PURPOSE_TIMING) as out:
        table.to_csv(os.path.join(out, "units.csv"), index=False)
        result = projection(table, config) if not limit_reached else None
        with open(os.path.join(out, "timing.json"), "w") as f:
            json.dump(dict(fold=fold_key, limit_seconds=limit_seconds, elapsed_seconds=elapsed, limit_reached=limit_reached, projection=result), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(config, f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(run_info(config, config_path), f, indent=1, ensure_ascii=False)
        print(out)
        print(table.to_string(index=False))
        print(f"経過 {elapsed:.0f} s（上限 {limit_seconds:.0f} s、{'上限に達して止めた' if limit_reached else '全単位を測れた'}）")
        if result is not None:
            print(FORMULA)
            print(json.dumps(result["constants"], ensure_ascii=False, indent=1))
            print(json.dumps(result["examples"], ensure_ascii=False, indent=1))


def main(argv: list) -> int:
    if len(argv) < 3:
        raise ValueError("使い方: python ca_prior_sensitivity_v4.py <設定> full | resume <結果フォルダ> | timing <セット>-<fold> [秒の上限]")
    config = load_config(argv[1])
    if argv[2] == "full":
        run_full(config, argv[1])
    elif argv[2] == "resume":
        run_resume(config, argv[1], argv[3])
    elif argv[2] == "timing":
        run_timing(config, argv[1], argv[3], float(argv[4]) if len(argv) > 4 else float(config["timing_limit_seconds"]))
    else:
        raise ValueError(f"モードは full・resume・timing: {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
