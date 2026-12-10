"""結合モデルと比べる相手の探索（第 1 段。docs/coupled_evaluation_plan.md 2 節・6 節・6.1 節）。

仕事 1 つ = (モデル, 格子の点, fold, seed)。split_set 1 の 4 fold × 探索用の seed 3 個で、12 回の (J_V + J_Ca) の平均が最小の点を、モデルと r ごとに選ぶ。
- モデル（それぞれ別のファイルの別の関数）：主（awa_vca/coupled/update.py）、一方向（κ_q = γ_z = 0 に固定）、k_q = 0（κ_q = 0 に固定）、
  G5（awa_vca/coupled/voltage_brake.py）、直接の経路（awa_vca/coupled/direct.py）、二段のリザバー（tandem_readout.py）、線形フィルタ（filter_readout.py）。
- 格子：主・一方向・k_q = 0・G5・直接の経路は r × α × input_scale（80 点）、二段のリザバーは α_S・α_V・input_scale・inter_scale（81 点）、線形フィルタは 1 点。
- 結合モデル：N = 128 のリザバー（single_reservoir）の状態を、5 濃度の刺激だけで中心化せずに特異値分解した上位 r 本、刺激だけの RMS でそろえた ξ (5, 600, r)。
  学習は 4 濃度（10⁻⁸〜10⁻⁵）の濃度平均、E は fold ごとに 2 × 学習側の V′ の濃度平均の窓の最大、β = 1e-4、ρ は fold ごとに固定（Ca は褪色を除いた目標）、λ = 1。
  当てはめは 2 段（第 1 段はブレーキなし → 第 2 段は全係数）、Sobol の開始点 4（seed は行列と Sobol の両方に使う）。
- 二段のリザバー・線形フィルタ：特徴から V と Ca へ別々のリッジ（重みは 4 濃度の 1/d²）。β は外側学習の内側 3 fold で選ぶ（beta_scale_check.inner_curve と同じ規則、同値は大きい β）。
- 外側評価の V・Ca は、採点（J_V・J_Ca、4 濃度の濃度平均への MSE/d²）にだけ使う。当てはめ・β の選択には使わない。
記号：C = 5（予測は 10⁻⁹ を含む。学習・採点は 4 濃度）、T = 600、W = フレーム 200〜599、V・Ca は %ΔF/F0。
結果：results/<日付>/coupled_search/<時刻>/（jobs.csv、predictions.npz（v_hat・ca_hat (仕事, 5, 600)）、folds.csv・folds.npz、point_means.csv、selection.csv、config.json、REPORT.md）。
失敗した仕事は止めずに記録するのではなく、例外を出して全体を止める。非収束・境界解は結果として保存する（jobs.csv の met・at_bound）。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig1d.search configs/coupled_search.json --smoke                動作確認（仕事 7 個、max_nfev 5）
    nohup python -m analyses.coupled_fig1d.search configs/coupled_search.json --processes 18 > logs/coupled_search.log 2>&1 &    本番（数時間）
    tail -f logs/coupled_search.log      （結果フォルダの名前が先頭に出る。仕事が終わるたびに 1 行出る）
    pkill -f analyses.coupled_fig1d.search           （止める。結果フォルダの README の状態は「失敗」になる）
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

import numpy as np
import pandas as pd
import scipy

from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.coupled import direct as cd
from awa_vca.coupled import update as cu
from awa_vca.coupled import voltage_brake as cb
from awa_vca.base import data
from awa_vca.voltage import filter_readout as fr
from awa_vca.record_cv import objective as ro
from awa_vca.record_cv import scoring as rs
from awa_vca.base import record_load
from awa_vca.reservoir import single_reservoir
from awa_vca.voltage import tandem_readout
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.record_cv.pc_readout import betas, inner_curve
from awa_vca.record_cv.data import load_splits, select_split
from awa_vca.base.timebase import ALL_C, FOUR, FOUR_INDEX, T, T_PRE, pre_slope

BETAS = betas()
RUN_NAME = "coupled_search"
CODE_FILES = ["analyses/coupled_fig1d/search.py", "awa_vca/coupled/update.py", "awa_vca/coupled/voltage_brake.py", "awa_vca/coupled/direct.py", "awa_vca/voltage/tandem_readout.py",
              "awa_vca/voltage/filter_readout.py", "awa_vca/record_cv/pc_readout.py", "awa_vca/base/timebase.py", "configs/record_cv_outer.json"]
ONE_WAY = dict(kappa_q=0.0, gamma_z=0.0)         # 一方向（H1）：Ca → V の経路を切る（χ_zm は学習する）
KQ_ZERO = dict(kappa_q=0.0)                      # k_q = 0（H2）
CONTEXT = {}                                     # 仕事が使う設定と fold のデータ（init_worker が入れる。仕事の中では読むだけ）


# ---------------------------------------------------------------- fold のデータ（外側学習は当てはめ・β の選択、外側評価は採点だけ）
def fold_data(split: pd.DataFrame, loaded: tuple, config: dict) -> dict:
    """split（select_split の返り値）と record_load.load() の返り値 → 1 fold のデータ。

    外側学習 48 のうち 4 濃度の記録だけを学習に使う（records：V′・褪色を除いた Ca′ (n, 600)、train_c、inner、scales：分母と濃度平均）。
    ρ = 外側学習の全記録の刺激前の傾きの中央値。外側評価は濃度平均 eval_mean（5 濃度、(5, 600)）だけを持つ（採点用）。
    """
    v, ca, log10_c, ids = loaded
    index = {rid: i for i, rid in enumerate(ids)}
    train, evaluation = split[split.role == "outer_train"], split[split.role == "outer_eval"]
    ti, ei = [index[p] for p in train.pair_id], [index[p] for p in evaluation.pair_id]
    rho = float(np.median([pre_slope(record) for record in ca[ti]]))
    fade = rho * (T - T_PRE)
    keep = np.isin(log10_c[ti], FOUR)
    records = dict(v=v[ti][keep], ca=(ca[ti] - fade)[keep])
    train_c = log10_c[ti][keep]
    w2, w3 = config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"]
    scales = {name: ro.denominators(records[name], train_c, FOUR, w2, w3) for name in records}
    eval_mean = dict(v=rs.concentration_means(v[ei], log10_c[ei], ALL_C), ca=rs.concentration_means(ca[ei] - fade, log10_c[ei], ALL_C))
    peak = float(scales["v"]["mean"][:, cps.WINDOW].max())
    if not peak > 0:
        raise ValueError(f"学習側の V′ の濃度平均の窓の最大が正でない: {peak}")
    return dict(split_set=int(split.split_set.iloc[0]), outer_fold=int(split.outer_fold.iloc[0]), rho=rho, peak=peak, a_t=ro.amplitude_scale(scales["v"]),
                records=records, train_c=train_c, inner=train.inner_fold.to_numpy(int)[keep], scales=scales, eval_mean=eval_mean)


def read_folds(config: dict, keys: list) -> dict:
    """{(split_set, outer_fold): fold_data}。濃度の設定が beta_scale_check・concentration_weight_check と違えば止める。"""
    if config["stimulus_concentrations"] != ALL_C or config["train_concentrations"] != FOUR:
        raise ValueError("設定の濃度が beta_scale_check・concentration_weight_check と違う")
    loaded, splits = record_load.load(), load_splits(config["splits"])
    return {key: fold_data(select_split(splits, *key), loaded, config) for key in keys}


# ---------------------------------------------------------------- 採点
def j_score(prediction: np.ndarray, mean: np.ndarray, d: np.ndarray) -> float:
    """J = (1/4) Σ_c M_c/d_c²（窓 W の MSE を学習側の d_c² で割り、4 濃度で平均）。prediction・mean (4, 600)、d (4,)。"""
    return rs.fold_score(rs.normalized_mse(rs.window_mse(prediction, mean), d))


def score_row(v_hat: np.ndarray, ca_hat: np.ndarray, fold: dict) -> dict:
    """予測 (5, 600)（Ca は褪色を除いた形）→ 外側評価の J_V・J_Ca と、学習側（濃度平均への）の J_V・J_Ca。どれも 4 濃度。"""
    if v_hat.shape != (5, 600) or ca_hat.shape != (5, 600) or not (np.isfinite(v_hat).all() and np.isfinite(ca_hat).all()):
        raise ValueError(f"予測の形が (5, 600) でないか非有限値がある: {v_hat.shape}・{ca_hat.shape}")
    pairs = dict(v=v_hat, ca=ca_hat)
    scores = {}
    for name, prediction in pairs.items():
        d, mean = fold["scales"][name]["d"], fold["scales"][name]["mean"]
        scores[f"j_{name}"] = j_score(prediction[FOUR_INDEX], fold["eval_mean"][name][FOUR_INDEX], d)
        scores[f"train_j_{name}"] = j_score(prediction[FOUR_INDEX], mean, d)
    return scores


# ---------------------------------------------------------------- 特徴
def single_states(seed: int, point: dict) -> np.ndarray:
    """1 段目のリザバーの状態 (5, 600, N)（5 濃度の刺激。行列は seed、α・input_scale は point）。"""
    r = CONTEXT["config"]["reservoir"]
    matrices = single_reservoir.make_matrices(seed, r["n_nodes"], r["density"], r["spectral_radius"], point["input_scale"])
    x = np.array([single_reservoir.run(matrices, data.stimulus(c), point["alpha"]) for c in ALL_C])
    if not np.isfinite(x).all():
        raise ValueError(f"リザバーの状態に非有限値がある: seed {seed}、{point}")
    return x


def rms_components(x: np.ndarray, r: int) -> np.ndarray:
    """x (5, T, N) → ξ (5, T, r)：中心化せずに特異値分解した上位 r 本を、刺激だけ（5 濃度 × T）の RMS で割る（beta_scale_check.features の rms と同じ。5 濃度を残す）。"""
    _, _, vt = np.linalg.svd(x.reshape(-1, x.shape[2]), full_matrices=False)
    f = x @ vt[:r].T
    scale = np.sqrt(np.mean(f.reshape(-1, r) ** 2, axis=0))
    if (scale <= 0).any():
        raise ValueError(f"主成分の RMS が 0: {scale}")
    return f / scale


# ---------------------------------------------------------------- 結合モデル（当てはめ）
def fit_main(problem: dict, r: int, seed: int) -> dict:
    c = CONTEXT
    return cu.fit_model(problem, problem["a_t"], r, seed, c["n_starts"], c["settings"], c["chi_zm_high"])


def fit_oneway(problem: dict, r: int, seed: int) -> dict:
    c = CONTEXT
    return cu.fit_model(problem, problem["a_t"], r, seed, c["n_starts"], c["settings"], c["chi_zm_high"], ONE_WAY)


def fit_kq_zero(problem: dict, r: int, seed: int) -> dict:
    c = CONTEXT
    return cu.fit_model(problem, problem["a_t"], r, seed, c["n_starts"], c["settings"], c["chi_zm_high"], KQ_ZERO)


def fit_g5(problem: dict, r: int, seed: int) -> dict:
    c = CONTEXT
    return cb.fit_model(problem, problem["a_t"], r, seed, c["n_starts"], c["settings"])


def fit_direct(problem: dict, r: int, seed: int) -> dict:
    c = CONTEXT
    return cd.fit_model(problem, problem["a_t"], r, seed, c["n_starts"], c["settings"], c["chi_zm_high"])


COUPLED = dict(main=(fit_main, cu.simulate), oneway=(fit_oneway, cu.simulate), kq_zero=(fit_kq_zero, cu.simulate), g5=(fit_g5, cb.simulate),
               direct=(fit_direct, cd.simulate))


def fit_info(solution: dict, tolerance: float) -> dict:
    """当てはめの記録：代表解の損失・収束・境界、全終点の nfev・警告・非有限の評価、開始点ごとの損失、係数（JSON）。"""
    fitted, best, region = solution["fitted"], solution["best"], solution["region"]
    endpoints = fitted["first"] + fitted["second"]
    flags = cu.at_bound(best["u"], fitted["free_second"], region.names, tolerance)
    return dict(fit_loss=best["loss"], met=best["met"], q_opt=best["q_opt"], status=best["status"], n_met=best["n_met"], n_valid=best["n_valid"], n_starts=best["n_starts"],
                nfev_total=sum(e["nfev"] for e in endpoints), solver_warnings=sum(e["solver_warnings"] for e in endpoints),
                evaluations=fitted["tally_first"]["evaluations"] + fitted["tally_second"]["evaluations"],
                nonfinite_evaluations=fitted["tally_first"]["nonfinite"] + fitted["tally_second"]["nonfinite"],
                nonfinite_stops=sum(e["status"] == cu.STATUS_NONFINITE_DURING for e in endpoints),
                n_at_bound=len(flags), at_bound=" ".join(flags), start_losses=json.dumps([e["loss"] for e in cu.last_endpoints(fitted["second"])]),
                coefficients=json.dumps(dict(zip(region.names, solution["x"].tolist()))))


def run_coupled(job: dict, fold: dict) -> tuple:
    """結合モデル 1 つの当てはめと予測。返り値：V̂ (5, 600)、Ĉa (5, 600)（褪色を除いた形）、記録 dict。"""
    c, point = CONTEXT, job["point"]
    xi = rms_components(single_states(job["seed"], point), point["r"])
    e = c["e_factor"] * fold["peak"]
    scales_v, scales_ca = fold["scales"]["v"], fold["scales"]["ca"]
    problem = dict(xi=xi[FOUR_INDEX], e=e, tau_k=c["tau_k"], beta=c["beta"], scales_v=scales_v, mean_v=scales_v["mean"], d_v=scales_v["d"],
                   mean_ca=scales_ca["mean"], d_ca=scales_ca["d"], a_t=fold["a_t"])
    fit, simulate = COUPLED[job["model"]]
    solution = fit(problem, point["r"], job["seed"])
    prediction = simulate(xi, solution["x"], e, c["tau_k"])
    return prediction["v"], prediction["ca"], dict(fit_info(solution, c["tolerance"]), e=e)


# ---------------------------------------------------------------- リッジの読み出し（二段のリザバー・線形フィルタ）
def ridge_prediction(f: np.ndarray, fold: dict, target: str) -> tuple:
    """特徴 f (5, T, F) → 予測 (5, T)、選ばれた β。β は内側 3 fold の J が最小（同値は大きい β）、重みは 4 濃度の 1/d²。target は "v" か "ca"。"""
    f4 = f[FOUR_INDEX]
    j = inner_curve(f4, fold["records"][target], fold["train_c"], fold["inner"], BETAS)
    beta = BETAS[int(np.flatnonzero(np.isclose(j, j.min(), rtol=1e-9, atol=1e-12)).max())]
    w = ro.ridge_weights(f4, fold["scales"][target], [beta])[0]
    return f @ w, float(beta)


def ridge_both(f: np.ndarray, fold: dict) -> tuple:
    """V と Ca へ別々のリッジ。返り値：V̂、Ĉa、記録 dict（beta_v・beta_ca）。"""
    v_hat, beta_v = ridge_prediction(f, fold, "v")
    ca_hat, beta_ca = ridge_prediction(f, fold, "ca")
    return v_hat, ca_hat, dict(beta_v=beta_v, beta_ca=beta_ca)


def run_tandem(job: dict, fold: dict) -> tuple:
    """二段のリザバーの 2 段目の状態 x_V (5, 600, 128) から V・Ca を読む。"""
    point, r = job["point"], CONTEXT["config"]["reservoir"]
    matrices = tandem_readout.make_matrices(job["seed"], r["n_nodes"], r["density"], r["spectral_radius"], point["input_scale"], point["inter_scale"])
    x_v = np.array([tandem_readout.run(matrices, data.stimulus(c), point["alpha_s"], point["alpha_v"])[1] for c in ALL_C])
    if not np.isfinite(x_v).all():
        raise ValueError(f"二段のリザバーの状態に非有限値がある: seed {job['seed']}、{point}")
    return ridge_both(x_v, fold)


def run_filter(job: dict, fold: dict) -> tuple:
    """線形フィルタの特徴 (5, 600, 16) から V・Ca を読む（乱数を使わない。seed は仕事の識別だけ）。"""
    return ridge_both(np.array([fr.filter_bank(data.stimulus(c), CONTEXT["taus"]) for c in ALL_C]), fold)


RUNNERS = dict(main=run_coupled, oneway=run_coupled, kq_zero=run_coupled, g5=run_coupled, direct=run_coupled, tandem=run_tandem, filter=run_filter)


# ---------------------------------------------------------------- 仕事
def init_worker(context: dict) -> None:
    CONTEXT.update(context)


def run_job(job: dict) -> dict:
    """仕事 1 つ。返り値：row（jobs.csv の 1 行）、v_hat・ca_hat (5, 600)。例外はそのまま上げる。"""
    started = time.perf_counter()
    fold = CONTEXT["folds"][(job["split_set"], job["outer_fold"])]
    v_hat, ca_hat, info = RUNNERS[job["model"]](job, fold)
    row = dict(job=job["job"], model=job["model"], group=job["group"], point=json.dumps(job["point"]), split_set=job["split_set"], outer_fold=job["outer_fold"],
               seed=job["seed"], **score_row(v_hat, ca_hat, fold), **info, seconds=time.perf_counter() - started)
    return dict(row=row, v_hat=v_hat, ca_hat=ca_hat)


def run_jobs(jobs: list, context: dict, processes: int) -> list:
    """仕事を multiprocessing.Pool で並べて、job の順に並べた結果のリストを返す。1 つでも例外が出れば全体が止まる。"""
    started = time.perf_counter()
    results = []
    with multiprocessing.Pool(processes, initializer=init_worker, initargs=(context,)) as pool:
        for n, result in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
            row = result["row"]
            print(f"{n}/{len(jobs)} {time.perf_counter() - started:.0f}s job {row['job']} {row['group']} fold {row['split_set']}-{row['outer_fold']} seed {row['seed']} "
                  f"{row['seconds']:.1f}s J_V {row['j_v']:.4g} J_Ca {row['j_ca']:.4g}", flush=True)
            results.append(result)
    return sorted(results, key=lambda result: result["row"]["job"])


def make_context(config: dict, folds: dict, e_factor: float, beta: float, n_starts: int, max_nfev: int) -> dict:
    """仕事が使う設定。当てはめの設定は、max_nfev（継続も同じ値）だけ引数で置き換える。"""
    settings = dict(config["fit"], max_nfev=max_nfev, continuation=dict(config["fit"]["continuation"], max_nfev=max_nfev))
    taus = fr.time_constants(config["filter"]["n"], config["filter"]["tau_min"], config["filter"]["tau_max"])
    return dict(config=config, folds=folds, settings=settings, n_starts=n_starts, e_factor=e_factor, beta=beta, tau_k=config["tau_k"],
                chi_zm_high=config["bounds"]["chi_zm_high"], tolerance=config["tolerances"]["boundary"], taus=taus)


# ---------------------------------------------------------------- 仕事の一覧（第 1 段）
def search_points(config: dict) -> list:
    """[(モデル, group, point)]。結合モデルは r を大きい方から（重い仕事を先に流す）、二段のリザバー、線形フィルタの順。"""
    grid, tandem = config["grid"], config["tandem_grid"]
    points = []
    for r in sorted(grid["r"], reverse=True):
        for alpha in grid["alpha"]:
            for scale in grid["input_scale"]:
                points += [(model, f"{model}_r{r}", dict(r=r, alpha=alpha, input_scale=scale)) for model in COUPLED]
    for a_s in tandem["alpha_s"]:
        for a_v in tandem["alpha_v"]:
            for scale in tandem["input_scale"]:
                for inter in tandem["inter_scale"]:
                    points.append(("tandem", "tandem", dict(alpha_s=a_s, alpha_v=a_v, input_scale=scale, inter_scale=inter)))
    return points + [("filter", "filter", dict(n_filters=config["filter"]["n"]))]


def make_jobs(points: list, fold_keys: list, seeds: list) -> list:
    """[(モデル, group, point)] × fold × seed → 仕事のリスト（job 番号つき）。"""
    jobs = [dict(model=model, group=group, point=point, split_set=s, outer_fold=o, seed=seed)
            for model, group, point in points for s, o in fold_keys for seed in seeds]
    return [dict(job, job=i) for i, job in enumerate(jobs)]


# ---------------------------------------------------------------- 表（第 1 段・第 2 段で共通）
def model_summary(jobs: pd.DataFrame) -> pd.DataFrame:
    """モデルごと：仕事の数、1 仕事の秒（中央値・最大）、J_V・J_Ca の中央値、結合モデルは収束した割合（met）・境界に張り付いた係数の数の平均・非有限の評価の数。"""
    rows = []
    for model, g in jobs.groupby("model", sort=False):
        row = dict(model=model, n_jobs=len(g), seconds_median=g.seconds.median(), seconds_max=g.seconds.max(), j_v_median=g.j_v.median(), j_ca_median=g.j_ca.median())
        if "met" in g and g.met.notna().any():
            row.update(met_fraction=g.met.astype(float).mean(), at_bound_mean=g.n_at_bound.mean(), nonfinite_evaluations=int(g.nonfinite_evaluations.sum()),
                       nonfinite_stops=int(g.nonfinite_stops.sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def write_outputs(out: str, results: list, folds: dict) -> pd.DataFrame:
    """jobs.csv・predictions.npz・folds.csv・folds.npz を書く。返り値：jobs の DataFrame。"""
    jobs = pd.DataFrame([result["row"] for result in results])
    jobs.to_csv(os.path.join(out, "jobs.csv"), index=False)
    np.savez_compressed(os.path.join(out, "predictions.npz"), job=jobs.job.to_numpy(), v_hat=np.array([r["v_hat"] for r in results]),
                        ca_hat=np.array([r["ca_hat"] for r in results]))
    keys = sorted(folds)
    pd.DataFrame([dict(split_set=k[0], outer_fold=k[1], rho=folds[k]["rho"], peak=folds[k]["peak"], a_t=folds[k]["a_t"]) for k in keys]).to_csv(os.path.join(out, "folds.csv"), index=False)
    np.savez_compressed(os.path.join(out, "folds.npz"), split_set=np.array([k[0] for k in keys]), outer_fold=np.array([k[1] for k in keys]),
                        eval_mean_v=np.array([folds[k]["eval_mean"]["v"] for k in keys]), eval_mean_ca=np.array([folds[k]["eval_mean"]["ca"] for k in keys]),
                        d_v=np.array([folds[k]["scales"]["v"]["d"] for k in keys]), d_ca=np.array([folds[k]["scales"]["ca"]["d"] for k in keys]))
    return jobs


def select_points(jobs: pd.DataFrame, n_cells: int) -> tuple:
    """group・point ごとの平均 (J_V + J_Ca)（n_cells = fold × seed 回）と、group ごとに平均が最小の点（同値は先の点）。返り値：(全点の表, 選択の表)。"""
    jobs = jobs.assign(j_total=jobs.j_v + jobs.j_ca)
    means = jobs.groupby(["group", "point"], sort=False).agg(model=("model", "first"), n=("j_total", "size"), mean_total=("j_total", "mean"),
                                                             mean_j_v=("j_v", "mean"), mean_j_ca=("j_ca", "mean")).reset_index()
    if (means.n != n_cells).any():
        raise ValueError(f"点ごとの仕事の数が {n_cells} でない: {means[means.n != n_cells][['group', 'point', 'n']].head().to_dict('records')}")
    return means, means.loc[means.groupby("group", sort=False).mean_total.idxmin()].reset_index(drop=True)


# ---------------------------------------------------------------- 実行
def report_text(config: dict, args: argparse.Namespace, out: str, info: dict, tables: dict) -> str:
    """REPORT.md：条件と数値だけ（解釈は書かない）。"""
    r = config["reservoir"]
    return "\n".join([
        "# 結合モデルと比べる相手の探索（第 1 段）", "",
        f"- 位置づけ：{config['design']}",
        f"- 結果フォルダ：{out}。設定：{args.config}（sha256 `{info['sha256'][args.config]}`）、引数：processes {args.processes}、smoke {args.smoke}。コードの sha256 は config.json。",
        f"- 仕事：{info['n_jobs']} 個（fold {info['folds']}、seed {info['seeds']}）。全体の壁時計 {info['seconds_total']:.0f} s（{info['processes']} プロセス）。",
        f"- リザバー：N = {r['n_nodes']}、density = {r['density']}、spectral_radius = {r['spectral_radius']}。結合モデル：E = {info['e_factor']} × 学習側の V′ の濃度平均の窓の最大、"
        f"β = {info['beta']:g}、τ_K = {config['tau_k']} s、χ_zm の上限 {config['bounds']['chi_zm_high']:g}、開始点 {info['n_starts']}（Sobol）、max_nfev {info['max_nfev']}、継続 1 回。",
        f"- 選択の規則：group（モデルと r）ごとに、{info['n_cells']} 回（fold × seed）の J_V + J_Ca の平均が最小の点。リッジの β は内側 3 fold で選ぶ（候補 {len(BETAS)} 点、configs/record_cv_outer.json の beta_main）。",
        "", "## 選ばれた点", "", markdown_table(tables["selection"].drop(columns=["n"]), 4), "",
        "## モデルごと", "", markdown_table(tables["models"], 4), "",
        "- seconds：1 仕事の壁時計（1 コア。当てはめ 2 段・Sobol 開始点を含む）。met_fraction：代表解が一次最適性の基準を満たした割合。at_bound_mean：境界に張り付いた自由な係数の数の平均。",
        "- 全点の平均は point_means.csv、仕事ごとの数値・係数・境界は jobs.csv、予測は predictions.npz（v_hat・ca_hat (仕事, 5, 600)、jobs.csv の行と同じ順）。", ""])


def run(config: dict, args: argparse.Namespace) -> None:
    smoke = config["smoke"]
    if args.smoke:
        config = dict(config, outer_folds=smoke["outer_folds"], seeds=config["seeds"][:smoke["n_seeds"]],
                      grid=dict(r=smoke["r"], alpha=smoke["alpha"], input_scale=smoke["input_scale"]), tandem_grid=smoke["tandem"])
    n_starts = smoke["n_starts"] if args.smoke else config["starts"]["n_starts"]
    max_nfev = smoke["max_nfev"] if args.smoke else config["fit"]["max_nfev"]
    fold_keys = [(config["split_set"], o) for o in config["outer_folds"]]
    purpose = f"結合モデルと比べる相手の探索：第 1 段（split_set {config['split_set']}、seed {config['seeds']}{'、smoke' if args.smoke else ''}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        started = time.perf_counter()
        folds = read_folds(config, fold_keys)
        jobs = make_jobs(search_points(config), fold_keys, config["seeds"])
        context = make_context(config, folds, config["e_factor"], config["beta"], n_starts, max_nfev)
        print(f"仕事 {len(jobs)} 個、プロセス {args.processes}", flush=True)
        results = run_jobs(jobs, context, args.processes)
        table = write_outputs(out, results, folds)
        n_cells = len(fold_keys) * len(config["seeds"])
        means, selection = select_points(table, n_cells)
        means.to_csv(os.path.join(out, "point_means.csv"), index=False)
        selection.to_csv(os.path.join(out, "selection.csv"), index=False)
        files = [args.config] + CODE_FILES
        info = dict(n_jobs=len(jobs), folds=[f"{s}-{o}" for s, o in fold_keys], seeds=config["seeds"], processes=args.processes, seconds_total=time.perf_counter() - started,
                    e_factor=config["e_factor"], beta=config["beta"], n_starts=n_starts, max_nfev=max_nfev, n_cells=n_cells,
                    sha256={path: data.file_sha256(path) for path in files}, versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
        tables = dict(selection=selection, models=model_summary(table))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), effective_fit=context["settings"], run=info), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, info, tables))
        print(markdown_table(tables["selection"], 4))
        print(markdown_table(tables["models"], 4))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--processes", type=int, default=18, help="並列のプロセス数（既定 18）")
    parser.add_argument("--smoke", action="store_true", help="動作確認（設定の smoke の値：仕事 7 個、開始点 1、max_nfev 5）")
    args = parser.parse_args(argv[1:])
    with open(args.config) as f:
        run(json.load(f), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
