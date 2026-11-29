"""段階 A の凍結の段：fold ごとの当てはめと予測（docs/ca_stage_a_scope.md 2.2〜2.5 節、計画書 第 3.5 版 5・6.2.1 節、第 4.0 版 4.3 節、付録 B2・D5）。

記号：W = フレーム 200〜599、C = 濃度の数（5）、T = 600、d (C,) = d_c^T、V̂ (C, 600) %ΔF/F0、F̂ (C, 600)、u ∈ [0, 1]^p は座標。
    学習損失：L = (1/C) Σ_c mean_W (F̂_c − ȳ_c^T)² / d_c²    （線形・ゲートつき・exp・整流版。ȳ_c^T = 外側学習 48 の濃度別平均）
    観測 V（各記録）：F̂_c = mean_{i∈c} F̂(V′_i)             （予測を濃度ごとに記録で平均してから L に入れる。目標は濃度別平均の Ca）
    整流版：η = a · max(V̂, 0)                                 （線形に、整流した入力 max(V̂, 0) を渡すのと同じ）
    直接 Ca：F̂ = K[x w]，w はリッジ（SVD）、β は内側 3 分割で選ぶ（direct_ca_inner）。V̂ を引数に持たない。
外側評価の Ca は読まない。評価の予測は、各腕の「予測の入力」（外側評価の V′ の濃度別平均、または V̂）から作る。
乱数は使わない（開始点は Sobol、seed は設定）。再開しても結果は変わらない。
"""
import json
import time

import numpy as np

from awa_vca import ca_prior_sensitivity as cps
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import direct_ca
from awa_vca import direct_ca_inner as dci
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_scoring as rs
from awa_vca import train

MODEL_ARMS = ("A", "B", "C", "D1", "D2")
BASE_MODEL = dict(linear="linear", linear_relu="linear", gated="gated", exp="exp")
SIGMA = dict(gated="s_g", exp="s_e")
ZERO, TRAIN_MEAN = "reference:zero", "reference:train_mean"
MET, UNMET = "基準を満たした", "未達のみ"


def key_of(row: str, arm: str, candidate: str) -> str:
    """予測の名前。直接 Ca は上流の腕（A・B・C・D1・D2）だけに持つ（観測 V・摂動の腕は A と共有）。"""
    return f"{row}:{arm}:{candidate}"


# ---------------------------------------------------------------- 腕の入力
def arm_inputs(fold: dict, perturbations: list, arm_names: list, concentrations: list) -> dict:
    """{腕: dict(train=(rows, 600)、groups=None か (rows,) の濃度、evaluation=(5, 600) か (16, 600)、evaluation_groups=None か (16,) の濃度、upstream=直接 Ca の上流の腕)}。
    モデル V：学習も予測も凍結 V̂。観測 V（主）：学習は外側学習の V′ の濃度別平均、予測は外側評価の V′ の濃度別平均。
    観測 V（各記録）：学習も予測も各記録の V′ で、予測を濃度ごとに記録で平均する（利用者の決定 2026-11-30）。摂動：V̂_A に摂動を掛けたもの（学習も予測も）。"""
    observed = fold["observed"]
    arms = {arm: dict(train=v, groups=None, evaluation=v, evaluation_groups=None, upstream=arm) for arm, v in fold["v_hat"].items()}
    arms["obs_mean"] = dict(train=rs.concentration_means(observed["train"], observed["train_log10_c"], concentrations), groups=None,
                            evaluation=observed["evaluation_mean"], evaluation_groups=None, upstream="A")
    arms["obs_records"] = dict(train=observed["train"], groups=observed["train_log10_c"],
                               evaluation=observed["evaluation"], evaluation_groups=observed["evaluation_log10_c"], upstream="A")
    for spec in perturbations:
        v = inp.perturb(fold["v_hat"]["A"], spec)
        arms[spec["name"]] = dict(train=v, groups=None, evaluation=v, evaluation_groups=None, upstream="A")
    return {name: arms[name] for name in arm_names}


def group_means(prediction: np.ndarray, groups: np.ndarray, concentrations: list) -> np.ndarray:
    """記録ごとの予測 (rows, 600) → 濃度ごとの平均 (C, 600)。"""
    return np.array([prediction[groups == c].mean(axis=0) for c in concentrations])


def evaluation_prediction(model: str, x: np.ndarray, inputs: dict, candidate: str, tau_k: float, concentrations: list) -> np.ndarray:
    """外側評価の予測 (C, 600)。evaluation_groups があれば（観測 V（各記録））、各記録の予測を濃度ごとに平均する。"""
    prediction = cps.predict(model, x, rectified(inputs["evaluation"], candidate), tau_k)
    groups = inputs["evaluation_groups"]
    return prediction if groups is None else group_means(prediction, groups, concentrations)


def rectified(v: np.ndarray, candidate: str) -> np.ndarray:
    """整流版（linear_relu）には max(V̂, 0) を、他にはそのまま渡す。"""
    return np.maximum(v, 0.0) if candidate == "linear_relu" else v


# ---------------------------------------------------------------- 線形・ゲートつき・exp・整流版の当てはめ
def make_predictor(model: str, v_train: np.ndarray, groups, concentrations: list, tau_k: float):
    """係数 x → 学習側の予測 (C, 600)。groups があれば、記録ごとの予測を濃度ごとに平均する。"""
    def predictor(x):
        prediction = cps.predict(model, x, v_train, tau_k)
        return prediction if groups is None else group_means(prediction, groups, concentrations)
    return predictor


def fit_endpoints(predictor, region: cps.Region, target: np.ndarray, d: np.ndarray, free: np.ndarray, starts: np.ndarray, settings: dict) -> list:
    """starts (n_starts, len(free)) の各開始点から当てはめる（cps.fit_candidate と同じ手順）。終点の記録（start、u（全座標）を足す）。固定した係数は座標 0.5。"""
    def residual(u_free):
        return cps.residual_vector(predictor(cps.unit_to_x(region, cps.full_unit(region, free, u_free))), target, d)

    endpoints = []
    for k, start in enumerate(starts):
        for end in cps.fit_series(residual, start, settings):
            endpoints.append(dict(end, start=k, u=cps.full_unit(region, free, end["u_free"])))
    return endpoints


def bound_flags(region: cps.Region, u: np.ndarray, tolerance: float) -> str:
    """範囲の幅の相対 tolerance 以内にある係数（境界解）。例 "a:low,tau_c:high"。"""
    low = [f"{n}:low" for n, v in zip(region.names, u) if v <= tolerance]
    high = [f"{n}:high" for n, v in zip(region.names, u) if v >= 1.0 - tolerance]
    return ",".join(low + high)


def sigma_lower(region: cps.Region, candidate: str, u: np.ndarray, tolerance: float) -> bool:
    """σ（s_g・s_e）の下限に張り付いた解か。"""
    return bool(u[region.names.index(SIGMA[candidate])] <= tolerance)


def alternate_endpoint(region: cps.Region, candidate: str, endpoints: list, best_index: int, tolerance: float):
    """主で採らなかった方（σ の下限解か内部解）の最良の終点の添字。無ければ None。最良は代表解と同じ規則（一次最適性を満たす終点の最小損失、無ければ有効な最小）。"""
    main_lower = sigma_lower(region, candidate, endpoints[best_index]["u"], tolerance)
    others = [i for i, e in enumerate(endpoints) if e["valid"] and sigma_lower(region, candidate, e["u"], tolerance) != main_lower]
    if not others:
        return None
    return others[cps.representative([endpoints[i] for i in others])]


def prediction_rows(ctx: dict, row: str, arm: str, candidate: str, prediction: np.ndarray) -> list:
    """予測の記述（Ca の外側得点を見る前に出す）：濃度ごとに、窓 W で F̂ < 0 のフレームの割合・窓 W の最小値・刺激前（0〜199）の max |F̂|。"""
    window, pre = prediction[:, cps.WINDOW], prediction[:, :200]
    return [dict(ctx["key"], row=row, arm=arm, candidate=candidate, concentration=c, frac_negative_window=float((window[i] < 0).mean()),
                 min_window=float(window[i].min()), max_abs_pre_stimulus=float(np.abs(pre[i]).max())) for i, c in enumerate(ctx["config"]["log10_concentrations"])]


def starts_for(config: dict, dim: int) -> np.ndarray:
    """Sobol の開始点 (n_starts, dim)（自由な係数の次元で作る。段階 0.5 と同じ）。"""
    return cps.sobol_unit(dim, config["starts"]["seed"], config["starts"]["n_starts"])


def free_for(ctx: dict, row: str, candidate: str, region: cps.Region) -> np.ndarray:
    """固定しない係数の添字。固定の行は、段階 0.5 の fold ごとの固定の表（識別されない係数を座標 0.5 に固定）。"""
    if ctx["config"]["rows"][row]["free_coefficients"] == "all":
        return np.arange(len(region.names))
    return inp.free_indices(region.names, ctx["fixing"][candidate])


def nonlinear_record(ctx: dict, row: str, arm: str, candidate: str, region: cps.Region, free: np.ndarray, endpoints: list, best_index: int, seconds: float) -> dict:
    """学習の記録：代表解の種類・損失・nfev・継続の有無・境界解・σ の下限解・係数（座標 u と物理の値 x）。"""
    best, spec = endpoints[best_index], ctx["config"]["rows"][row]
    tolerance = ctx["config"]["tolerances"]["boundary"]
    model = BASE_MODEL[candidate]
    return dict(ctx["key"], row=row, arm=arm, candidate=candidate, tau_k=spec["tau_k"], bounds=spec["bounds"], n_free=len(free),
                representative=MET if best["met"] else UNMET, met=bool(best["met"]), stage=best["stage"], loss=best["loss"],
                nfev=sum(e["nfev"] for e in endpoints), n_endpoints=len(endpoints), n_met=sum(e["met"] for e in endpoints), seconds=seconds,
                at_bound=bound_flags(region, best["u"], tolerance), sigma_at_lower=sigma_lower(region, model, best["u"], tolerance) if model in SIGMA else None,
                u=json.dumps(best["u"].tolist()), x=json.dumps(cps.unit_to_x(region, best["u"]).tolist()), refit=True)


def nonlinear_step(ctx: dict, row: str, arm: str, candidate: str, done: dict) -> dict:
    """線形・ゲートつき・exp・整流版の 1 つの (行, 腕)。固定の行で固定する係数が無い候補・fold は、主の結果をそのまま使う（refit = False と記録）。"""
    spec, inputs = ctx["config"]["rows"][row], ctx["arms"][arm]
    model = BASE_MODEL[candidate]
    region = ctx["regions"][spec["bounds"]][model]
    free = free_for(ctx, row, candidate, region)
    if spec["free_coefficients"] != "all" and len(free) == len(region.names):
        return unchanged_step(row, arm, candidate, done[("main", arm, candidate)])
    started = time.perf_counter()
    predictor = make_predictor(model, rectified(inputs["train"], candidate), inputs["groups"], ctx["config"]["log10_concentrations"], spec["tau_k"])
    endpoints = fit_endpoints(predictor, region, ctx["scales"]["mean"], ctx["scales"]["d"], free, starts_for(ctx["config"], len(free)), ctx["config"]["fit"])
    best_index = cps.representative(endpoints)
    x = cps.unit_to_x(region, endpoints[best_index]["u"])
    prediction = evaluation_prediction(model, x, inputs, candidate, spec["tau_k"], ctx["config"]["log10_concentrations"])
    record = nonlinear_record(ctx, row, arm, candidate, region, free, endpoints, best_index, time.perf_counter() - started)
    return dict(unit=f"fit:{row}:{arm}:{candidate}", predictions={key_of(row, arm, candidate): prediction},
                tables=dict(fits=[record], prediction_summary=prediction_rows(ctx, row, arm, candidate, prediction)),
                endpoints=endpoints, best_index=best_index)


def unchanged_step(row: str, arm: str, candidate: str, main: dict) -> dict:
    """固定する係数が無いので、主と同じ予測・記録（refit = False、行の名前だけ変える）。"""
    prediction = main["predictions"][key_of("main", arm, candidate)]
    fit = dict(main["tables"]["fits"][0], row=row, refit=False)
    summary = [dict(r, row=row) for r in main["tables"]["prediction_summary"]]
    return dict(unit=f"fit:{row}:{arm}:{candidate}", predictions={key_of(row, arm, candidate): prediction.copy()}, tables=dict(fits=[fit], prediction_summary=summary))


def swap_step(ctx: dict, arm: str, candidate: str, done: dict) -> dict:
    """σ の入れ替え（付録 D の感度）：主で採らなかった方（σ の下限解か内部解）の最良の終点。新しい当てはめは無い。無ければ予測を作らず、記録だけ残す。"""
    source = ctx["config"]["sigma_swap"]["source_row"]
    main = done[(source, arm, candidate)]
    spec, tolerance = ctx["config"]["rows"][source], ctx["config"]["tolerances"]
    region, endpoints = ctx["regions"][spec["bounds"]][candidate], main["endpoints"]
    best = endpoints[main["best_index"]]
    alternate = alternate_endpoint(region, candidate, endpoints, main["best_index"], tolerance["boundary"])
    record = dict(ctx["key"], arm=arm, candidate=candidate, main_sigma_at_lower=sigma_lower(region, candidate, best["u"], tolerance["boundary"]),
                  has_alternate=alternate is not None, loss_main=best["loss"], main_met=bool(best["met"]))
    predictions = {}
    if alternate is not None:
        other = endpoints[alternate]
        x = cps.unit_to_x(region, other["u"])
        predictions[key_of("sigma_swap", arm, candidate)] = evaluation_prediction(candidate, x, ctx["arms"][arm], candidate, spec["tau_k"], ctx["config"]["log10_concentrations"])
        record.update(loss_alternate=other["loss"], alternate_met=bool(other["met"]), tie=bool(abs(other["loss"] - best["loss"]) <= tolerance["tie_relative"] * best["loss"]),
                      u=json.dumps(other["u"].tolist()), x=json.dumps(x.tolist()))
    return dict(unit=f"sigma_swap:{arm}:{candidate}", predictions=predictions, tables=dict(swaps=[record]))


# ---------------------------------------------------------------- 直接 Ca
def effective_dof(z_states: dict, records: np.ndarray, log10_c: np.ndarray, concentrations: list, beta: float) -> float:
    """有効自由度 trace(H) = Σ_i s_i² / (s_i² + β)。s_i は設計行列（train.design_matrix、5 濃度 × 600 行）の特異値。"""
    z, _ = train.design_matrix(z_states, records, log10_c, concentrations)
    s = np.linalg.svd(z, compute_uv=False)
    return float(np.sum(s ** 2 / (s ** 2 + beta)))


def direct_unit(z_states: dict, records: np.ndarray, log10_c: np.ndarray, inner: list, concentrations: list, betas: list, objective: dict) -> dict:
    """直接 Ca：β を内側 3 分割で選び（direct_ca_inner.fit_direct。分母は record_cv_objective.denominators）、外側学習 48 で学び直す。V̂ は引数に持たない。
    返り値：prediction (C, 600)、beta、beta_index、at_grid_end（10⁻¹² か 10⁵）、trace（有効自由度）、inner_j（選ばれた β の内側 J_Ca の 3 fold 平均）。"""
    fit = dci.fit_direct(z_states, records, log10_c, inner, concentrations, betas, objective)
    index = fit["index"]
    return dict(prediction=fit["prediction"], beta=fit["beta"], beta_index=index, at_grid_end=index in (0, len(betas) - 1),
                trace=effective_dof(z_states, records, log10_c, concentrations, fit["beta"]), inner_j=float(fit["scores"][index]))


def direct_step(ctx: dict, row: str, arm: str) -> dict:
    """上流の腕 arm（A・B・C・D1・D2。C は C 自身の上流の状態 x、付録 E）の直接 Ca。観測 V・摂動の腕は、この腕 A の予測を共有する。"""
    fold, config = ctx["fold"], ctx["config"]
    tau_k = config["rows"][row]["tau_k"]
    started = time.perf_counter()
    result = direct_unit(ctx["z_states"][tau_k][arm], fold["records"], fold["log10_c"], fold["inner"], config["log10_concentrations"], ctx["betas"], config["denominators"])
    record = dict(ctx["key"], row=row, arm=arm, candidate="direct", tau_k=tau_k, beta=result["beta"], beta_index=result["beta_index"], at_grid_end=result["at_grid_end"],
                  trace=result["trace"], inner_j=result["inner_j"], seconds=time.perf_counter() - started)
    return dict(unit=f"fit:{row}:{arm}:direct", predictions={key_of(row, arm, "direct"): result["prediction"]},
                tables=dict(fits=[record], prediction_summary=prediction_rows(ctx, row, arm, "direct", result["prediction"])))


# ---------------------------------------------------------------- 事前の記述（Ca の外側得点を見る前）
def denominator_rows(ctx: dict) -> list:
    """d_c^T と a_floor^T の 5 濃度の表（外側 48・内側 32）。"""
    fold, config = ctx["fold"], ctx["config"]
    scopes = [("outer", ctx["scales"])] + [(f"inner{k + 1}", ro.denominators(fold["records"][i["train"]], fold["log10_c"][i["train"]], config["log10_concentrations"],
                                                                         config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"]))
                                          for k, i in enumerate(fold["inner"])]
    return [dict(ctx["key"], scope=scope, concentration=c, n=int(s["n"][i]), a=float(s["a"][i]), a_floor=float(s["a_floor"]), d=float(s["d"][i]), floor_active=bool(s["floor_active"][i]))
            for scope, s in scopes for i, c in enumerate(config["log10_concentrations"])]


def negative_fraction(v: np.ndarray, groups, concentrations: list) -> np.ndarray:
    """窓 W で V̂ < 0 のフレームの割合 (C,)。groups があれば、濃度ごとに記録をまとめた割合。"""
    window = v[:, cps.WINDOW]
    if groups is None:
        return (window < 0).mean(axis=1)
    return np.array([(window[groups == c] < 0).mean() for c in concentrations])


def voltage_rows(ctx: dict) -> dict:
    """V̂ < 0 のフレームの割合（腕・入力・濃度ごと）、腕の間の V̂ の差 RMS(V̂_X − V̂_A)/d、摂動の大きさ RMS(摂動 − V̂_A)/d、V̂ の観測に対する誤差 RMS(V̂ − V′_E の濃度別平均)/d。"""
    concentrations, d, fold = ctx["config"]["log10_concentrations"], ctx["scales"]["d"], ctx["fold"]
    key, a = ctx["key"], fold["v_hat"]["A"]
    negative = [dict(key, arm=arm, input=name, concentration=c, fraction=float(f)) for arm, inputs in ctx["arms"].items()
                for name, v, groups in (("train", inputs["train"], inputs["groups"]), ("evaluation", inputs["evaluation"], inputs["evaluation_groups"]))
                for c, f in zip(concentrations, negative_fraction(v, groups, concentrations))]

    def rows(table: dict) -> list:
        return [dict(key, arm=arm, concentration=c, rms_over_d=float(r)) for arm, values in table.items() for c, r in zip(concentrations, values)]

    arm_difference = {arm: cps.relative_rms_error(v, a, d) for arm, v in fold["v_hat"].items() if arm != "A"}
    perturbation = {arm: cps.relative_rms_error(ctx["arms"][arm]["evaluation"], a, d) for arm in ctx["perturbation_arms"] if arm in ctx["arms"]}
    error = {arm: cps.relative_rms_error(v, fold["observed"]["evaluation_mean"], d) for arm, v in fold["v_hat"].items()}
    return dict(voltage_negative=negative, arm_differences=rows(arm_difference), perturbation_size=rows(perturbation), voltage_error=rows(error))


def reference_step(ctx: dict) -> dict:
    """参照：予測 0（基線の一定値）と学習平均（外側学習 48 の Ca の濃度別平均）。"""
    return dict(unit="references", predictions={ZERO: np.zeros_like(ctx["scales"]["mean"]), TRAIN_MEAN: ctx["scales"]["mean"].copy()}, tables={})


def description_step(ctx: dict) -> dict:
    return dict(unit="description", predictions={}, tables=dict(denominators=denominator_rows(ctx), **voltage_rows(ctx)))


# ---------------------------------------------------------------- fold の処理
def fold_context(fold: dict, config: dict, perturbations: list, fixing: dict) -> dict:
    """d_c^T（外側学習 48 の Ca から ro.denominators）、腕の入力、境界（主・広げた）、τ_K ごとの直接 Ca の状態 K[x]、この fold の固定。"""
    concentrations, key = config["log10_concentrations"], dict(split_set=fold["split_set"], outer_fold=fold["outer_fold"])
    scales = ro.denominators(fold["records"], fold["log10_c"], concentrations, config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"])
    z_states = {tau: {arm: {c: direct_ca.filter_states(state["x"][i], tau) for i, c in enumerate(concentrations)} for arm, state in fold["states"].items()}
                for tau in sorted({spec["tau_k"] for spec in config["rows"].values()})}
    return dict(config=config, key=key, fold=fold, scales=scales, arms=arm_inputs(fold, perturbations, config["arms"], concentrations),
                perturbation_arms=[spec["name"] for spec in perturbations],
                regions=dict(main=inp.regions_of(fold["bounds"], "main"), sensitivity=inp.regions_of(fold["bounds"], "sensitivity")),
                z_states=z_states, betas=fold["states"]["A"]["betas"],
                fixing={c: fixing[(key["split_set"], key["outer_fold"], c)] for c in ("linear", "gated", "exp")})


def units(config: dict) -> list:
    """処理する (行, 腕, 候補) の順。直接 Ca は上流の腕（A・B・C・D1・D2）だけ。設定の exclusions に載った組は除く（計画からの逸脱として記録）。"""
    excluded = {(e["row"], e["arm"], e["candidate"]) for e in config["exclusions"]}
    return [(row, arm, candidate) for row, spec in config["rows"].items() for arm in config["arms"] for candidate in spec["candidates"]
            if (candidate != "direct" or arm in MODEL_ARMS) and (row, arm, candidate) not in excluded]


def run_unit(ctx: dict, row: str, arm: str, candidate: str, done: dict) -> dict:
    if candidate == "direct":
        return direct_step(ctx, row, arm)
    return nonlinear_step(ctx, row, arm, candidate, done)


def fold_steps(ctx: dict):
    """fold の全処理を 1 まとまりずつ yield する（dict(unit, predictions, tables)）。σ の入れ替えは、主の行の終点から作る。"""
    yield reference_step(ctx)
    yield description_step(ctx)
    done = {}
    for row, arm, candidate in units(ctx["config"]):
        done[(row, arm, candidate)] = step = run_unit(ctx, row, arm, candidate, done)
        yield step
    swap = ctx["config"]["sigma_swap"]
    for arm in ctx["config"]["arms"]:
        for candidate in swap["candidates"]:
            yield swap_step(ctx, arm, candidate, done)


def collect(steps) -> dict:
    """steps を最後まで進めて集める。返り値：predictions {名前: (5, 600)}（名前が重なれば止める）、tables {名前: [行]}、units（終わった処理の名前）。"""
    predictions, tables, units_done = {}, {}, []
    for step in steps:
        duplicated = set(predictions) & set(step["predictions"])
        if duplicated:
            raise ValueError(f"予測の名前が重なった: {sorted(duplicated)}")
        predictions.update(step["predictions"])
        for name, rows in step["tables"].items():
            tables.setdefault(name, []).extend(rows)
        units_done.append(step["unit"])
    return dict(predictions=predictions, tables=tables, units=units_done)


def fold_info(fold: dict) -> dict:
    """結果フォルダの inputs.json に残す、fold の入力の記録（凍結 V̂・状態の sha256、読んだ Ca の列、データ分離）。"""
    return dict(split_set=fold["split_set"], outer_fold=fold["outer_fold"], refit_folder=fold["refit_folder"], frozen=fold["frozen"],
                state_sha256={arm: s["state_sha256"] for arm, s in fold["states"].items()}, phi={arm: s["phi"] for arm, s in fold["states"].items()},
                ca_columns=fold["columns"], n_ca_records=len(fold["ids"]), separation=fold["separation"],
                voltage_columns_evaluation=fold["observed"]["evaluation_columns"])
