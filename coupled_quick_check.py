"""結合モデル（V と Ca が同じ m・q を通る）の簡略な確認（docs/coupled_quick_check_plan.md 確定版、2026-12-01）。探索的で、修論の主張や判定には使わない。

駆動 I は各 fold の凍結 V̂_A に固定（w は学び直さない）。対象は分割セット 1 の 4 fold（FOLDS に固定、引数で変えられない）、主の行（τ_K = 0.4 s）。
外側学習 48 の V′（基準補正済み）と Ca の濃度別平均に L = J_V + λ J_Ca で合わせる（trf、Sobol 4 開始点）。外側評価の V・Ca は採点だけに使う。
外側評価の Ca は、凍結の台帳（ca_stage_a_score.check_freeze）を照合してから読む。段階 A のゲートつきと学習平均は、凍結の予測を読む。
記号：C = 5 濃度、T = 600、W = フレーム 200〜599。配列 (C, T) は %ΔF/F0。J = (1/C) Σ_c mean_W (ŷ_c − ȳ_c)²/d_c²（d_c は外側学習側から）。
使い方（BLAS は 1 スレッド）：
    python coupled_quick_check.py configs/coupled_quick_check.json --stage 1 --timing      時間測定（1 fold・1 開始点。評価データは読まない）
    python coupled_quick_check.py configs/coupled_quick_check.json --stage 1               第 1 段（帰還なし、8 係数）
    python coupled_quick_check.py configs/coupled_quick_check.json --stage 2               第 2 段（帰還あり、10 係数。第 1 段の結果を見てから）
    感度：--drive-scale 0.8|1.2（I の倍率）、--lam 0.5|2（λ）
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

import ca_prior_sensitivity as run05
import ca_stage_a_score as score_script
from awa_vca import ca_data as cd
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import ca_stage_a_scoring as scoring
from awa_vca import coupled_model as cm
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca.check_folder import run_folder

RUN_NAME = "coupled_quick_check"
FOLDS = [(1, 1), (1, 2), (1, 3), (1, 4)]                       # 分割セット 1（結果を見る前に「最初の分割セット」として決めた）
CODE_FILES = ["coupled_quick_check.py", "awa_vca/coupled_model.py"]
MODELS = ("coupled", "stage_a", "train_mean", "shuffled_ca")
MODEL_TEXT = dict(coupled="結合", stage_a="段階 A（凍結 V̂_A・ゲートつき）", train_mean="学習平均", shuffled_ca="濃度入れ替え（Ca だけ）")
COEFFICIENT_COUNT = "ゲートつき 4（θ・s・g・τ_C）、結合・帰還なし 8（τ_v・τ_m・s・m_rest・E・k_q・τ_z・b_C）、結合・帰還あり 10。"
POSITION = ("探索的な簡略確認。修論の主張や判定には使わない。Ca 段階 A の外側評価の Ca はすでに読んでいる（結果は独立な確認ではない）。"
            "構想案そのものが、段階 A の結果を見たあとに作られた。")
CRITERION_NOTE = ("基準の効き目：帰無（どちらが低いかがコインの偶然）でも、1 つの指標で 3/4 以上になる確率は 5/16（約 31 %）、2 つの指標が独立なら両方で約 10 %。"
                  "検定ではなく記述として扱う。帰無（学習平均、濃度を入れ替えた Ca）にも同じ基準を当てて並べる。")
PHENOTYPE_NOTE = "濃度は V と Ca の共通の原因なので、表現型が合っても帰還の証拠にはならない。"
RECORDED_FIRST = ("帰還の有無は、このデータ（各 fold で 5 本の波形、評価は濃度ごとに 2〜4 記録）と簡略な条件では、区別できない見込みが高い。"
                  "合成データでの検出力の見積もりは今回は行わない。")
CAN_SAY = "言えること：「I を固定した 4 fold で、結合構造の J が段階 A の対照と比べてどうだったか」まで。"
CANNOT_SAY = "言えないこと：独立な検証、帰還の存在、途中の量から流入を作ることの必要性、機構の同定、汎化。"
FIGURE_FOOTER = "Exploratory quick check. Not independent of the Ca stage A evaluation. Not used for judgment."


# ================================================================ 入力の境界
def load_inputs(config: dict) -> dict:
    """計画書の sha256・分割表の manifest を照合し、段階 A の設定・fold ごとの採点フォルダを読む。違えば止める。"""
    if data.file_sha256(config["plan"]["path"]) != config["plan"]["sha256"]:
        raise ValueError(f"{config['plan']['path']} の sha256 が設定の値と違う")
    with open(config["stage_a"]["config"]) as f:
        config_a = json.load(f)
    run05.check_record_cv(config_a)
    folders = cd.score_folders(config_a["frozen"]["fold_1_1_score_folder"], config_a["frozen"]["score_index"], inp.FOLDS)
    return dict(config_a=config_a, folders=folders, pairs=rd.pair_table(config_a["recordings"]),
                splits=rd.load_splits(os.path.join(config_a["record_cv"]["folder"], "splits.csv")))


def load_stage_a_scores(config: dict) -> pd.DataFrame:
    """段階 A の採点の scores.csv（sha256 を照合。J を再計算した値との照合だけに使う）。"""
    spec = config["stage_a"]["scores"]
    if data.file_sha256(spec["path"]) != spec["sha256"]:
        raise ValueError(f"{spec['path']} の sha256 が設定の値と違う")
    return pd.read_csv(spec["path"])


def stage_a_j(scores: pd.DataFrame, split_set: int, outer_fold: int, row: str, arm: str, candidate: str) -> float:
    """段階 A の scores.csv の J_Ca（1 行だけ。無いか重なれば止める）。"""
    chosen = scores[(scores.split_set == split_set) & (scores.outer_fold == outer_fold) & (scores.row == row) & (scores.arm == arm) & (scores.candidate == candidate)]
    if len(chosen) != 1:
        raise ValueError(f"段階 A の scores.csv に {split_set}-{outer_fold}:{row}:{arm}:{candidate} の行が {len(chosen)} 行ある")
    return float(chosen.j.iloc[0])


def check_consistency(name: str, value: float, reference: float, tolerance: float) -> None:
    """再計算した J が、段階 A の記録と許容以内で一致しなければ止める。"""
    if abs(value - reference) > tolerance * max(1.0, abs(reference)):
        raise ValueError(f"{name}: 再計算した J {value!r} が段階 A の記録 {reference!r} と違う")


# ================================================================ fold の学習（外側評価は読まない）
def prepare_fold(task: dict) -> dict:
    """外側学習 48 の V′・Ca（読むのはその列だけ）、凍結 V̂_A（sha256 照合済み）、分母・範囲・損失の入力を作る。"""
    config, config_a, fold = task["config"], task["config_a"], task["fold"]
    concentrations = config_a["log10_concentrations"]
    pairs = rd.pair_table(config_a["recordings"])
    split = rd.select_split(rd.load_splits(os.path.join(config_a["record_cv"]["folder"], "splits.csv")), *fold)
    train_v, train_ca = rd.read_outer_train(pairs, split), cd.read_outer_train_calcium(pairs, split)
    if train_v["ids"] != train_ca["ids"] or not np.array_equal(train_v["log10_c"], train_ca["log10_c"]):
        raise ValueError("V′ と Ca の記録の並びが違う")
    frozen = cd.frozen_voltage(task["folder"], *fold, "A", concentrations)
    w2, w3 = config_a["denominators"]["w2_coefficient"], config_a["denominators"]["w3_ratio"]
    scales_v = ro.denominators(train_v["records"], train_v["log10_c"], concentrations, w2, w3)
    scales_ca = ro.denominators(train_ca["records"], train_ca["log10_c"], concentrations, w2, w3)
    region = cm.make_region(ro.amplitude_scale(scales_v), float(scales_v["mean"][:, cps.WINDOW].max()))
    problem = dict(drive=task["drive_scale"] * frozen["v_hat"], tau_k=config["tau_k"], lam=task["lam"], mean_v=scales_v["mean"], d_v=scales_v["d"],
                   mean_ca=scales_ca["mean"], d_ca=scales_ca["d"])
    return dict(fold=fold, region=region, problem=problem, v_hat=frozen["v_hat"], frozen=dict(path=frozen["path"], sha256=frozen["sha256"]),
                a_t=ro.amplitude_scale(scales_v), n_records=len(train_v["ids"]))


def fit_fold(task: dict) -> dict:
    """prepare_fold → Sobol 開始点から当てはめる（stage 1 は帰還なし、2 は帰還あり）。終点の記録・残差の評価回数・非有限の回数・秒を返す。"""
    config = task["config"]
    started = time.perf_counter()
    prepared = prepare_fold(task)
    free = cm.free_indices(task["stage"] == 2)
    starts = cps.sobol_unit(len(free), config["starts"]["seed"], config["starts"]["n_starts"])[task["start_ids"]]
    tally = dict(evaluations=0, nonfinite=0)
    residual = cm.make_residual(prepared["problem"], prepared["region"], free, tally)
    fit_started = time.perf_counter()
    endpoints = cm.fit_starts(residual, starts, free, config["fit"])
    return dict(prepared, free=free, endpoints=endpoints, tally=tally,
                seconds=dict(prepare=fit_started - started, fit=time.perf_counter() - fit_started))


def analyze_fold(fitted: dict, config: dict) -> dict:
    """代表解の予測（非有限なら止める）、z のクリップの割合、識別の診断（1 次元の断面・JᵀJ の固有値と固有ベクトル）。"""
    region, free, problem = fitted["region"], fitted["free"], fitted["problem"]
    best = cps.representative(fitted["endpoints"])
    u = fitted["endpoints"][best]["u"]
    x = cps.unit_to_x(region, u)
    trace = cm.simulate(problem["drive"], x, problem["tau_k"])
    if not all(np.isfinite(v).all() for v in trace.values()):
        raise ValueError(f"fold {fitted['fold']}: 代表解の予測が有限でない")
    tolerance = config["tolerances"]["z_negative"]
    clipped = dict(all=cm.clipped_fraction(trace["z"], tolerance, slice(0, 600)), window=cm.clipped_fraction(trace["z"], tolerance, cps.WINDOW))
    residual = cm.make_residual(problem, region, free, dict(evaluations=0, nonfinite=0))
    started = time.perf_counter()
    names = [cm.COEFFICIENTS[j] for j in free]
    sections = cm.cross_sections(residual, u[free], names, config["identification"]["section_step"])
    values, vectors = cm.curvature_eigen(cm.jacobian(residual, u[free], config["identification"]["jacobian_step"]))
    return dict(fitted, best=best, x=x, trace=trace, clipped=clipped, sections=sections, eigenvalues=values, eigenvectors=vectors,
                seconds=dict(fitted["seconds"], analyze=time.perf_counter() - started))


def run_fold(task: dict) -> dict:
    """作業プロセスの入口：学習 → 診断。"""
    return analyze_fold(fit_fold(task), task["config"])


def make_tasks(config: dict, inputs: dict, args: argparse.Namespace, start_ids: list, folds: list) -> list:
    return [dict(config=config, config_a=inputs["config_a"], fold=fold, folder=inputs["folders"][fold], stage=args.stage, lam=args.lam,
                 drive_scale=args.drive_scale, start_ids=start_ids) for fold in folds]


# ================================================================ 採点（外側評価の V・Ca。凍結の台帳の照合の後）
def loss_of(prediction: np.ndarray, target: np.ndarray, d: np.ndarray) -> float:
    """J（窓 W）。予測が非有限なら止める。"""
    if not np.isfinite(prediction).all():
        raise ValueError("予測が有限でない")
    return cps.window_loss(prediction, target, d)


def score_fold(config: dict, inputs: dict, stage_a_scores: pd.DataFrame, result: dict) -> dict:
    """1 fold の採点：外側評価の V（observed_voltage の evaluation_mean）と Ca（read_evaluation）を読み、結合・段階 A・学習平均・濃度入れ替えの J を出す。
    段階 A の予測（ゲートつき・学習平均）は凍結のものを読み、学習平均は再計算した値と一致することを確かめる。"""
    config_a, (split_set, outer_fold) = inputs["config_a"], result["fold"]
    concentrations, problem = config_a["log10_concentrations"], result["problem"]
    split = rd.select_split(inputs["splits"], split_set, outer_fold)
    observed_v = inp.observed_voltage(inputs["pairs"], split, concentrations)["evaluation_mean"]
    evaluation = scoring.read_evaluation(inputs["pairs"], split, concentrations)
    path = os.path.join(config["stage_a"]["freeze_folder"], "frozen", "predictions", f"{split_set}-{outer_fold}.npz")
    with np.load(path) as z:
        gated, frozen_mean = z["main:A:gated"], z["reference:train_mean"]
    tolerance = config["tolerances"]["consistency"]
    if not np.allclose(frozen_mean, problem["mean_ca"], rtol=0.0, atol=tolerance):
        raise ValueError(f"fold {split_set}-{outer_fold}: 凍結の学習平均と、再計算した Ca の学習平均が違う")
    predictions = dict(coupled=dict(v=result["trace"]["v"], ca=result["trace"]["ca"]), stage_a=dict(v=result["v_hat"], ca=gated),
                       train_mean=dict(v=problem["mean_v"], ca=problem["mean_ca"]), shuffled_ca=dict(ca=cm.shifted_mean(problem["mean_ca"])))
    rows = [dict(split_set=split_set, outer_fold=outer_fold, model=name,
                 j_v=loss_of(p["v"], observed_v, problem["d_v"]) if "v" in p else None, j_ca=loss_of(p["ca"], evaluation["mean"], problem["d_ca"]))
            for name, p in predictions.items()]
    by_model = {row["model"]: row for row in rows}
    check_consistency(f"{split_set}-{outer_fold} gated", by_model["stage_a"]["j_ca"], stage_a_j(stage_a_scores, split_set, outer_fold, "main", "A", "gated"), tolerance)
    check_consistency(f"{split_set}-{outer_fold} train_mean", by_model["train_mean"]["j_ca"], stage_a_j(stage_a_scores, split_set, outer_fold, "reference", "-", "train_mean"), tolerance)
    return dict(scores=rows, observed_v=observed_v, observed_ca=evaluation["mean"], gated=gated, n_eval=evaluation["n"].tolist(),
                eval_columns=evaluation["columns"])


# ================================================================ 表
def phenotype_tables(config_a: dict, results: list, scored: list) -> tuple:
    """表現型 1（フレーム 400〜599 の V の最小値、濃度ごと）と 2（10⁻⁵ の山 ÷ 10⁻⁷ の山）。観測 = 外側評価の V′ の濃度別平均、予測 = 結合、凍結 V̂_A。"""
    concentrations = config_a["log10_concentrations"]
    minima, ratios = [], []
    for result, score in zip(results, scored):
        key = dict(split_set=result["fold"][0], outer_fold=result["fold"][1])
        for source, v in (("observed", score["observed_v"]), ("coupled", result["trace"]["v"]), ("frozen_vhat_A", result["v_hat"])):
            minima += [dict(key, source=source, concentration=c, after_minimum=float(m)) for c, m in zip(concentrations, cm.after_minimum(v))]
            ratios.append(dict(key, source=source, peak_ratio_1e5_over_1e7=cm.peak_ratio(v, concentrations)))
    return pd.DataFrame(minima), pd.DataFrame(ratios)


def criteria_table(scores: pd.DataFrame) -> pd.DataFrame:
    """記述の基準：J_V ≤ 凍結 V̂_A の fold の数と、J_Ca ≤ 段階 A のゲートつきの fold の数（3/4 以上なら満たす）。V を持たないモデルの J_V は対象外（None）。"""
    index = ["split_set", "outer_fold"]
    reference = scores[scores.model == "stage_a"].set_index(index)
    rows = []
    for model in ("coupled", "train_mean", "shuffled_ca"):
        chosen = scores[scores.model == model].set_index(index).loc[reference.index]
        n_v = cm.count_not_above(chosen.j_v, reference.j_v) if chosen.j_v.notna().all() else None
        n_ca = cm.count_not_above(chosen.j_ca, reference.j_ca)
        pass_v, pass_ca = (None if n_v is None else n_v >= cm.PASS_FOLDS), n_ca >= cm.PASS_FOLDS
        rows.append(dict(model=model, n_folds=len(chosen), n_v_not_above=n_v, n_ca_not_above=n_ca, pass_v=pass_v, pass_ca=pass_ca,
                         consistent=None if pass_v is None else bool(pass_v and pass_ca)))
    table = pd.DataFrame(rows)
    table["n_v_not_above"] = table.n_v_not_above.astype("Int64")
    return table


def endpoint_table(results: list, tolerance: float) -> pd.DataFrame:
    """全終点：fold・開始点・段（first/continued）・状態・nfev・損失・q_opt・met・有効・警告数・秒・境界の係数の数と、10 座標 u_<名前>。"""
    rows = []
    for r in results:
        for e in r["endpoints"]:
            flags = cm.at_bound(e["u"], r["free"], tolerance)
            rows.append(dict(split_set=r["fold"][0], outer_fold=r["fold"][1], start=e["start"], stage=e["stage"], status=e["status"], nfev=e["nfev"], loss=e["loss"],
                             q_opt=e["q_opt"], met=e["met"], valid=e["valid"], solver_warnings=e["solver_warnings"], seconds=e["seconds"], n_at_bound=len(flags),
                             **{f"u_{name}": float(u) for name, u in zip(cm.COEFFICIENTS, e["u"])}))
    return pd.DataFrame(rows)


def final_endpoints(endpoints: list) -> list:
    """開始点ごとの最後の終点（継続があれば継続）。有効なものだけ。"""
    last = {e["start"]: e for e in endpoints}
    return [last[k] for k in sorted(last) if last[k]["valid"]]


def spread_table(results: list) -> pd.DataFrame:
    """開始点ごとの係数のばらつき：各開始点の最後の有効な終点の座標 u の、自由な係数ごとの最小・最大・標準偏差と、代表解の u。"""
    rows = []
    for r in results:
        finals = np.array([e["u"] for e in final_endpoints(r["endpoints"])])
        best = r["endpoints"][r["best"]]["u"]
        rows += [dict(split_set=r["fold"][0], outer_fold=r["fold"][1], coefficient=cm.COEFFICIENTS[j], n_starts_valid=len(finals), u_min=float(finals[:, j].min()),
                      u_max=float(finals[:, j].max()), u_range=float(np.ptp(finals[:, j])), u_std=float(finals[:, j].std()),
                      u_best=float(best[j])) for j in r["free"]]
    return pd.DataFrame(rows)


def coefficient_table(results: list, tolerance: float) -> pd.DataFrame:
    """代表解の係数：物理の値（κ_q・γ_z・χ_zm は E・τ_z との積の無次元量）と [0, 1] 座標、境界解か。導出値（k_q・g_z・c_zm）は kind = derived。"""
    rows = []
    for r in results:
        key = dict(split_set=r["fold"][0], outer_fold=r["fold"][1])
        u = r["endpoints"][r["best"]]["u"]
        flags = cm.at_bound(u, r["free"], tolerance)
        rows += [dict(key, kind="coefficient", name=name, value=float(r["x"][j]), unit_coordinate=float(u[j]), free=bool(j in r["free"]),
                      at_bound=next((f.split(":")[1] for f in flags if f.startswith(name + ":")), ""),
                      range_low=float(r["region"].low[j]), range_high=float(r["region"].high[j])) for j, name in enumerate(cm.COEFFICIENTS)]
        rows += [dict(key, kind="derived", name=name, value=float(value)) for name, value in cm.model_values(r["x"]).items() if name in ("k_q", "g_z", "c_zm")]
    return pd.DataFrame(rows)


def fit_table(results: list, tolerance: float) -> pd.DataFrame:
    """fold ごとの学習の記録：代表解（基準を満たしたか・段）・損失・学習側の J_V と J_Ca・nfev・終点の数・非有限の評価・境界解・秒。"""
    rows = []
    for r in results:
        best, p = r["endpoints"][r["best"]], r["problem"]
        flags = cm.at_bound(best["u"], r["free"], tolerance)
        rows.append(dict(split_set=r["fold"][0], outer_fold=r["fold"][1], representative=met_text(best["met"]), stage=best["stage"], loss=best["loss"],
                         j_v_train=cps.window_loss(r["trace"]["v"], p["mean_v"], p["d_v"]), j_ca_train=cps.window_loss(r["trace"]["ca"], p["mean_ca"], p["d_ca"]),
                         lam=p["lam"], nfev=sum(e["nfev"] for e in r["endpoints"]), n_endpoints=len(r["endpoints"]), n_met=sum(e["met"] for e in r["endpoints"]),
                         n_valid=sum(e["valid"] for e in r["endpoints"]), n_nonfinite_starts=sum(e["status"] == cm.STATUS_NONFINITE_START for e in r["endpoints"]),
                         evaluations=r["tally"]["evaluations"], nonfinite_evaluations=r["tally"]["nonfinite"], n_free=len(r["free"]), n_at_bound=len(flags),
                         at_bound=",".join(flags), seconds_prepare=r["seconds"]["prepare"], seconds_fit=r["seconds"]["fit"], seconds_analyze=r["seconds"]["analyze"]))
    return pd.DataFrame(rows)


def met_text(met: bool) -> str:
    return "基準を満たした" if met else "未達のみ"


def clipping_table(config_a: dict, results: list) -> pd.DataFrame:
    """z の max でクリップされた時間の割合（fold・濃度ごと。全フレームと窓 W）。"""
    return pd.DataFrame([dict(split_set=r["fold"][0], outer_fold=r["fold"][1], concentration=c, frac_all_frames=float(a), frac_window=float(w))
                         for r in results for c, a, w in zip(config_a["log10_concentrations"], r["clipped"]["all"], r["clipped"]["window"])])


def identification_tables(results: list) -> tuple:
    """1 次元の断面（fold・係数・向きごとの ‖f‖² の変化）と、JᵀJ の固有値（降順）・固有ベクトルの成分の絶対値。"""
    sections, eigen = [], []
    for r in results:
        key = dict(split_set=r["fold"][0], outer_fold=r["fold"][1])
        sections += [dict(key, **row) for row in r["sections"]]
        values = r["eigenvalues"]
        for k, value in enumerate(values):
            eigen.append(dict(key, order=k + 1, eigenvalue=float(value), ratio_to_max=float(value / values[0]),
                              **{f"loading_{cm.COEFFICIENTS[j]}": float(abs(r["eigenvectors"][i, k])) for i, j in enumerate(r["free"])}))
    return pd.DataFrame(sections), pd.DataFrame(eigen)


def wide_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """fold ごとに 1 行の J の表（モデルごとに j_v・j_ca の列）。"""
    wide = scores.pivot(index=["split_set", "outer_fold"], columns="model", values=["j_v", "j_ca"])
    wide.columns = [f"{model}_{metric}" for metric, model in wide.columns]
    return wide.dropna(axis=1, how="all").reset_index()


# ================================================================ 図（文言は英語）
def waveform_figure(config_a: dict, result: dict, score: dict, scores: pd.DataFrame, path: str) -> None:
    """1 fold：上段 V（観測 = 外側評価の平均、凍結 V̂_A、結合）、下段 Ca（観測、ゲートつき、結合、学習平均）。濃度ごとの 5 列。"""
    concentrations, trace, p = config_a["log10_concentrations"], result["trace"], result["problem"]
    time_s = np.arange(600) / 20.0
    figure, axes = plt.subplots(2, len(concentrations), figsize=(16, 6.5), sharex=True)
    for i, c in enumerate(concentrations):
        top, bottom = axes[0, i], axes[1, i]
        top.plot(time_s, score["observed_v"][i], "k", label="observed (outer eval mean)")
        top.plot(time_s, result["v_hat"][i], "tab:blue", label="frozen V_A")
        top.plot(time_s, trace["v"][i], "tab:red", label="coupled v")
        bottom.plot(time_s, score["observed_ca"][i], "k", label="observed (outer eval mean)")
        bottom.plot(time_s, score["gated"][i], "tab:blue", label="stage A gated")
        bottom.plot(time_s, trace["ca"][i], "tab:red", label="coupled b_C K[z]")
        bottom.plot(time_s, p["mean_ca"][i], "tab:gray", linestyle="--", label="train mean")
        top.set_title(f"log10 c = {c}")
        bottom.set_xlabel("time (s)")
    axes[0, 0].set_ylabel("V (dF/F0, %)")
    axes[1, 0].set_ylabel("Ca (dF/F0, %)")
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    key = result["fold"]
    table = scores[(scores.split_set == key[0]) & (scores.outer_fold == key[1])].set_index("model")
    figure.suptitle(f"fold {key[0]}-{key[1]}  J_V coupled {table.loc['coupled', 'j_v']:.3g} vs frozen V_A {table.loc['stage_a', 'j_v']:.3g};  "
                    f"J_Ca coupled {table.loc['coupled', 'j_ca']:.3g} vs gated {table.loc['stage_a', 'j_ca']:.3g}", fontsize=10)
    figure.text(0.5, 0.005, FIGURE_FOOTER, ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.02, 1, 0.96))
    figure.savefig(path, dpi=130)
    plt.close(figure)


# ================================================================ 報告
def smallest_eigen(eigen: pd.DataFrame) -> pd.DataFrame:
    """fold ごとの、最小の固有値の行（固有値・最大に対する比と、固有ベクトルの成分の絶対値）。"""
    return eigen.loc[eigen.groupby(["split_set", "outer_fold"]).order.idxmax()]


def yes_no(value) -> str:
    return "対象外" if value is None or value != value else ("満たす" if value else "満たさない")


def verdict_text(criteria: pd.DataFrame) -> str:
    """結合の基準の判定の文（結果がどちらでも同じ型）。"""
    c = criteria[criteria.model == "coupled"].iloc[0]
    head = (f"結合：J_V ≤ 凍結 V̂_A の fold が {int(c.n_v_not_above)}/{c.n_folds}（{yes_no(c.pass_v)}）、J_Ca ≤ 段階 A のゲートつきの fold が "
            f"{c.n_ca_not_above}/{c.n_folds}（{yes_no(c.pass_ca)}）。")
    if c.consistent:
        return head + "両方を満たすので、「この簡略な条件で整合する」と書く（記述であり、検定ではない）。"
    return head + "両方は満たさないので、「この簡略な条件で整合する」とは書かない。"


def report_text(config: dict, args: argparse.Namespace, out: str, manifest_sha: str, tables: dict, info: dict) -> str:
    """REPORT.md の本文。結果がどちらでも、同じ構成で書く。"""
    md = run05.markdown_table
    feedback = args.stage == 2
    fits, criteria = tables["fits"], tables["criteria"]
    spread = tables["spread"].groupby("coefficient").agg(u_std_max=("u_std", "max"), u_range_max=("u_range", "max")).reset_index()
    lines = [
        f"# 結合モデルの簡略確認 第 {args.stage} 段（{'帰還あり' if feedback else '帰還なし'}）", "",
        f"- 位置づけ：{POSITION}",
        f"- 計画書：{config['plan']['path']}（sha256 `{config['plan']['sha256']}`）。設定：{info['config_path']}。結果フォルダ：{out}",
        f"- 条件：駆動 I = 各 fold の凍結 V̂_A × {args.drive_scale}、対象 = 分割セット 1 の 4 fold（{', '.join(f'{s}-{f}' for s, f in FOLDS)}）、τ_K = {config['tau_k']} s、"
        f"L = J_V + λ J_Ca、λ = {args.lam}、窓 W = フレーム 200〜599、分母は外側学習側から、trf・Sobol {config['starts']['n_starts']} 開始点（seed {config['starts']['seed']}）、"
        f"max_nfev {config['fit']['max_nfev']}、継続 1 回、代表解は q_opt ≤ {config['fit']['tol_opt']:g} の終点のうち損失最小。",
        f"- 外側学習 48 の V′・Ca の濃度別平均に合わせた。外側評価の V・Ca は採点だけに使った。外側評価の Ca は、凍結の台帳（sha256 `{manifest_sha}`）を照合してから読んだ。",
        f"- 係数の数：{COEFFICIENT_COUNT}今回は {len(cm.free_indices(feedback))}。差は係数の数の違いと区別できない。",
        f"- コード：git HEAD `{info['git']['head']}`、未コミットの変更 {len(info['git']['status'])} 件（run_info.json）。", "",
        "## 主な数：fold ごとの J_V・J_Ca（外側評価 16 記録の平均に対して。4 fold すべて）", md(tables["wide"]), "",
        "## 記述の基準（結果を見る前に固定）",
        "- (1) J_V で凍結 V̂_A 以下の fold が 3/4 以上、かつ (2) J_Ca で段階 A のゲートつき以下の fold が 3/4 以上なら「この簡略な条件で整合する」と書く。", f"- {CRITERION_NOTE}",
        md(criteria), "", f"- {verdict_text(criteria)}",
        "- 学習平均・濃度入れ替え（帰無）：J_V は学習平均だけが対象。濃度入れ替えは Ca だけ（計画書の記述に従い、V は入れ替えない）なので、(1) は対象外。", "",
        "## 表現型（記述だけ。予測と観測）", f"- 注意：{PHENOTYPE_NOTE}",
        "- 1. 刺激後の V の下振れ：フレーム 400〜599 での V の最小値（観測 = 外側評価の V′ の濃度別平均）", md(tables["minima"].pivot(index=["split_set", "outer_fold", "concentration"], columns="source", values="after_minimum").reset_index()), "",
        "- 2. V の山の濃度依存：10⁻⁵ の山の高さ ÷ 10⁻⁷ の山の高さ（山の高さ = 窓 W での V の最大値）", md(tables["ratios"].pivot(index=["split_set", "outer_fold"], columns="source", values="peak_ratio_1e5_over_1e7").reset_index()), "",
        "## 学習の記録（代表解・損失・非有限・境界解）", md(fits[["split_set", "outer_fold", "representative", "stage", "loss", "j_v_train", "j_ca_train", "n_met", "n_endpoints", "n_nonfinite_starts", "nonfinite_evaluations", "at_bound"]]), "",
        "- 係数（実際の値と [0, 1] 座標、境界解）：coefficients.csv。κ_q = k_q E、γ_z = g_z E τ_z、χ_zm = c_zm E τ_z は無次元の積（導出した k_q・g_z・c_zm も同じ表）。",
        "- 開始点ごとの係数のばらつき（各開始点の最後の有効な終点の座標 u。fold をまとめた最大値）", md(spread), "",
        "- 全終点：endpoints.csv。z の max でクリップされた時間の割合（fold・濃度ごと）：z_clipping.csv。", md(tables["clipping"].groupby(["split_set", "outer_fold"]).agg(
            frac_all_max=("frac_all_frames", "max"), frac_window_max=("frac_window", "max")).reset_index()), "",
        "## 識別の診断（代表解のまわり）",
        "- 1 次元の断面：b_C・k_q（κ_q）・τ_z" + ("・g_z（γ_z）" if feedback else "（g_z は帰還なしで固定）") + " を [0, 1] 座標で ±0.05 動かしたときの ‖f‖² の変化（identification_sections.csv）", md(tables["sections"]), "",
        "- JᵀJ の固有値と固有ベクトル（[0, 1] 座標）：identification_eigen.csv。最小の固有値の比（最小/最大）は次のとおり。",
        md(smallest_eigen(tables["eigen"])), "",
        "- 式からの見込み：b_C と τ_z（Ca の振幅は b_C·τ_z·q に比例）、k_q と E（増幅の大きさ）は一部入れ替え可能。b_C と g_z は別々の観測に掛かるので、積だけが決まる形の退化は式の上では起きない。", "",
        "## 先に記録すること", f"- {RECORDED_FIRST}", "",
        "## 言えること・言えないこと", f"- {CAN_SAY}", f"- {CANNOT_SAY}", "",
        "## 計画の読みと計画からの差（実装での判断）",
        "- 計画書 3 節の範囲「k_q ∈ [10⁻³, 10]／E」「g_z・c_zm ∈ [0, 10]／(E·τ_z)」は、E・τ_z を当てはめる係数のまま、積 κ_q = k_q E、γ_z = g_z E τ_z、χ_zm = c_zm E τ_z を無次元の係数（[0, 1] 座標の箱）にして実装した。"
        "E・τ_z が動けば k_q・g_z・c_zm の実際の範囲も動く。",
        "- θ は係数ではなく θ = −s·logit(m_rest)（計画書 2 節の基礎状態が固定点になる条件）。V_max は窓 W での学習側の V の濃度平均の最大値、A_T は窓 W での最大の絶対値（record_cv_objective.amplitude_scale）。",
        f"- Sobol の seed は計画書に無いので {config['starts']['seed']}（実行日）とした。継続の max_nfev も 400。z のクリップは z_{{t−1}} < −{config['tolerances']['z_negative']:g} のフレームを数えた（基礎状態の丸め誤差を除く）。",
        "- 開始点で残差が非有限だった場合は、当てはめを始めずに、有効でない終点として記録する設計にした（n_nonfinite_starts）。", ""]
    return "\n".join(lines)


# ================================================================ 実行
def purpose_text(args: argparse.Namespace) -> str:
    kind = "帰還あり" if args.stage == 2 else "帰還なし"
    return f"結合モデルの簡略確認 第 {args.stage} 段（{kind}、λ = {args.lam}、I × {args.drive_scale}）"


def run_info(config: dict, config_path: str, args: argparse.Namespace, manifest_sha: str) -> dict:
    """結果フォルダに残す実行の条件：計画書・設定・コードの sha256、git の HEAD と未コミットの変更、引数、凍結の台帳の sha256、ライブラリの版。"""
    files = [config_path] + CODE_FILES + [config["plan"]["path"]]
    return dict(config_path=config_path, plan=dict(path=config["plan"]["path"], sha256=data.file_sha256(config["plan"]["path"])),
                sha256={path: data.file_sha256(path) for path in files}, git=run05.git_state(files), args=vars(args), folds=FOLDS,
                freeze_manifest_sha256=manifest_sha, versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))


def write_tables(out: str, tables: dict) -> None:
    names = dict(scores="scores", wide="scores_by_fold", criteria="criteria", fits="fits", endpoints="endpoints", coefficients="coefficients", spread="start_spread", clipping="z_clipping",
                 sections="identification_sections", eigen="identification_eigen", minima="phenotype_after_minimum", ratios="phenotype_peak_ratio")
    for key, name in names.items():
        tables[key].to_csv(os.path.join(out, f"{name}.csv"), index=False)


def run(config: dict, config_path: str, args: argparse.Namespace) -> None:
    """凍結の台帳の照合（外側評価の Ca を読む前）→ 4 fold を並列に学習・診断 → 採点 → 表・図・REPORT.md。"""
    inputs = load_inputs(config)
    manifest_sha = config["stage_a"]["freeze_manifest_sha256"]
    score_script.check_freeze(inputs["config_a"], config["stage_a"]["config"], config["stage_a"]["freeze_folder"], manifest_sha)
    stage_a_scores = load_stage_a_scores(config)
    tasks = make_tasks(config, inputs, args, list(range(config["starts"]["n_starts"])), FOLDS)
    with run_folder(RUN_NAME, purpose_text(args)) as out:
        print(out, flush=True)
        info = run_info(config, config_path, args, manifest_sha)
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(info, f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args)), f, indent=1, ensure_ascii=False)
        started, results = time.monotonic(), []
        with multiprocessing.Pool(min(config["processes"], len(tasks))) as pool:
            for result in pool.imap(run_fold, tasks):
                print(f"fold {result['fold'][0]}-{result['fold'][1]} 学習・診断を終えた（経過 {time.monotonic() - started:.0f} s）", flush=True)
                results.append(result)
        scored = [score_fold(config, inputs, stage_a_scores, r) for r in results]
        tolerance = config["tolerances"]["boundary"]
        scores = pd.DataFrame([row for s in scored for row in s["scores"]])
        minima, ratios = phenotype_tables(inputs["config_a"], results, scored)
        sections, eigen = identification_tables(results)
        tables = dict(scores=scores, wide=wide_scores(scores), criteria=criteria_table(scores), fits=fit_table(results, tolerance), endpoints=endpoint_table(results, tolerance),
                      coefficients=coefficient_table(results, tolerance), spread=spread_table(results), clipping=clipping_table(inputs["config_a"], results), sections=sections,
                      eigen=eigen, minima=minima, ratios=ratios)
        write_tables(out, tables)
        for result, score in zip(results, scored):
            waveform_figure(inputs["config_a"], result, score, scores, os.path.join(out, f"waveforms_{result['fold'][0]}-{result['fold'][1]}.png"))
        with open(os.path.join(out, "eval_inputs.json"), "w") as f:
            json.dump({f"{r['fold'][0]}-{r['fold'][1]}": dict(frozen_vhat=r["frozen"], n_eval=s["n_eval"], eval_calcium_columns=s["eval_columns"])
                       for r, s in zip(results, scored)}, f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, manifest_sha, tables, info))
        print(tables["wide"].to_string(index=False))
        print(tables["criteria"].to_string(index=False))
        print(verdict_text(tables["criteria"]))


def run_timing(config: dict, config_path: str, args: argparse.Namespace) -> None:
    """1 fold（1-1）・1 開始点だけを学習・診断して時間を測り、第 {stage} 段全体の見込みを出す。外側評価の V・Ca は読まない。"""
    inputs = load_inputs(config)
    task = make_tasks(config, inputs, args, [0], FOLDS[:1])[0]
    fitted = fit_fold(task)
    analyzed = analyze_fold(fitted, config)
    n_folds, n_starts = len(FOLDS), config["starts"]["n_starts"]
    seconds = analyzed["seconds"]
    cpu = n_folds * (seconds["prepare"] + n_starts * seconds["fit"] + seconds["analyze"])
    wall = cpu / min(config["processes"], n_folds)
    ends = [dict(start=e["start"], stage=e["stage"], status=e["status"], nfev=e["nfev"], loss=e["loss"], q_opt=e["q_opt"], met=e["met"], seconds=e["seconds"]) for e in fitted["endpoints"]]
    result = dict(fold="1-1", start_ids=[0], seconds=seconds, evaluations=fitted["tally"], endpoints=ends, projection=dict(
        cpu_seconds=cpu, wall_seconds=wall, processes=config["processes"], formula="CPU = 4 fold × (prepare + 4 開始点 × fit(1 開始点の実測) + analyze)、壁時計 = CPU / min(processes, 4)。開始点の収束の速さで変わる（1 点の実測）"))
    with run_folder(RUN_NAME, f"時間測定（第 {args.stage} 段、fold 1-1・1 開始点）") as out:
        with open(os.path.join(out, "timing.json"), "w") as f:
            json.dump(result, f, indent=1, ensure_ascii=False, default=float)
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(run_info(config, config_path, args, config["stage_a"]["freeze_manifest_sha256"]), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(timing_report(args, result))
        print(out)
        print(json.dumps(result, ensure_ascii=False, indent=1, default=float))


def timing_report(args: argparse.Namespace, result: dict) -> str:
    s, p = result["seconds"], result["projection"]
    return "\n".join([f"# 結合モデルの簡略確認：時間測定（第 {args.stage} 段）", "",
                      "- fold 1-1、開始点 1 つ（Sobol の最初の点）。外側評価の V・Ca は読んでいない。",
                      f"- prepare {s['prepare']:.1f} s、fit {s['fit']:.1f} s（残差の評価 {result['evaluations']['evaluations']} 回、非有限 {result['evaluations']['nonfinite']} 回）、analyze {s['analyze']:.1f} s。",
                      "- 終点（first = 第 1 段、continued = 継続）", run05.markdown_table(pd.DataFrame(result["endpoints"])), "",
                      f"- 見込み：{p['formula']}。CPU {p['cpu_seconds'] / 60:.1f} 分、{p['processes']} 並列の壁時計 {p['wall_seconds'] / 60:.1f} 分。", ""])


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--drive-scale", type=float, default=1.0)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args(argv[1:])
    with open(args.config) as f:
        config = json.load(f)
    (run_timing if args.timing else run)(config, args.config, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
