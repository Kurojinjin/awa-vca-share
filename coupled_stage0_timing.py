"""結合モデルの第 0 段：時間の測定（docs/coupled_evaluation_plan.md 2 節）。探索的な測定で、判定には使わない。

主のモデル（awa_vca/coupled_update.py、docs/coupled_update_spec.md A.3）を、N = 128・r = 20 の主成分（刺激だけの RMS でそろえた）で、
split_set 1・outer fold 1 の外側学習 48 の 4 濃度（10⁻⁸〜10⁻⁵）の濃度平均に、2 段（第 1 段は γ_z = χ_zm = 0、第 2 段は全係数）で当てはめて、時間を測る。
外側評価の V・Ca の列は読まない（rd.read_outer_train・cd.read_outer_train_calcium は、外側評価の列を読む前に止める）。
ρ = 外側学習の全記録の刺激前の傾きの中央値、E = 2 × 学習側の 4 濃度の V′ の濃度平均の窓の最大、β = 1e-4（値は configs/coupled_stage0_timing.json）。
記号：C = 4、T = 600、W = フレーム 200〜599、ξ (C, T, r) は無次元、V・Ca は %ΔF/F0。
結果：results/<日付>/coupled_stage0_timing/<時刻>/（endpoints.csv、timing.json、config.json、REPORT.md）。

使い方（BLAS は 1 スレッド。リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python coupled_stage0_timing.py configs/coupled_stage0_timing.json --smoke                     動作確認（開始点 1、max_nfev 5。数十秒）
    python coupled_stage0_timing.py configs/coupled_stage0_timing.json                              既定（開始点 4、max_nfev 400、継続 1 回。数時間かかりうる）
    python coupled_stage0_timing.py configs/coupled_stage0_timing.json --n-starts 2 --max-nfev 100  開始点（2 のべき）と max_nfev を変える
本番は nohup で走らせ、監視と停止は次のとおり：
    nohup python coupled_stage0_timing.py configs/coupled_stage0_timing.json > logs/coupled_stage0_timing.log 2>&1 &
    tail -f logs/coupled_stage0_timing.log     （結果フォルダの名前が先頭に出る。終わると表が出る）
    pkill -f coupled_stage0_timing.py          （止める。結果フォルダの README の状態は「失敗」になる）
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import scipy

import v_metrics as vm
from awa_vca import ca_data as cd
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import coupled_update as cu
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_objective as ro
from awa_vca import single_reservoir
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from beta_scale_check import ALL_C, features
from concentration_weight_check import FOUR, T, T_PRE, pre_slope

RUN_NAME = "coupled_stage0_timing"
CODE_FILES = ["coupled_stage0_timing.py", "awa_vca/coupled_update.py"]


# ---------------------------------------------------------------- 入力（外側学習だけ）
def read_training(config: dict) -> dict:
    """外側学習 48 の V′・Ca′ → 4 濃度の目標（Ca は褪色を除く）と分母・ρ・E・A_T。"""
    if config["stimulus_concentrations"] != ALL_C or config["train_concentrations"] != FOUR:
        raise ValueError("設定の濃度が beta_scale_check・concentration_weight_check と違う")
    pairs = rd.pair_table(config["recordings"])
    split = rd.select_split(rd.load_splits(config["splits"]), config["split_set"], config["outer_fold"])
    train_v, train_ca = rd.read_outer_train(pairs, split), cd.read_outer_train_calcium(pairs, split)
    if train_v["ids"] != train_ca["ids"] or not np.array_equal(train_v["log10_c"], train_ca["log10_c"]):
        raise ValueError("V′ と Ca′ の記録の並びが違う")
    ca = vm.baseline_correct(train_ca["records"])                           # Ca′ = 刺激前（0〜199）の平均を引いたもの
    rho = float(np.median([pre_slope(record) for record in ca]))
    keep, log10_c = np.isin(train_v["log10_c"], FOUR), train_v["log10_c"]
    ca_target = (ca - rho * (T - T_PRE))[keep]
    w2, w3 = config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"]
    scales_v = ro.denominators(train_v["records"][keep], log10_c[keep], FOUR, w2, w3)
    scales_ca = ro.denominators(ca_target, log10_c[keep], FOUR, w2, w3)
    e = config["e_factor"] * float(scales_v["mean"][:, cps.WINDOW].max())
    if not e > 0:
        raise ValueError(f"E が正でない: {e}")
    return dict(scales_v=scales_v, scales_ca=scales_ca, rho=rho, e=e, a_t=ro.amplitude_scale(scales_v), n_records=len(train_v["ids"]), n_used=int(keep.sum()))


def principal_features(config: dict) -> np.ndarray:
    """ξ (4, 600, r)：リザバーの状態を、5 濃度の刺激だけで中心化せずに特異値分解し、上位 r 本を刺激だけの RMS でそろえた特徴（beta_scale_check.features の rms）。"""
    r = config["reservoir"]
    matrices = single_reservoir.make_matrices(r["matrix_seed"], r["n_nodes"], r["density"], r["spectral_radius"], r["input_scale"])
    x = np.array([single_reservoir.run(matrices, data.stimulus(c), r["alpha"]) for c in config["stimulus_concentrations"]])
    if not np.isfinite(x).all():
        raise ValueError("リザバーの状態に非有限値がある")
    return features(x, config["n_components"])["rms"]


# ---------------------------------------------------------------- 表
def endpoint_table(fitted: dict, region: cps.Region, tolerance: float) -> pd.DataFrame:
    """全終点：開始点・段（fit_stage 1/2、stage = first/continued）・状態・nfev・秒・損失・q_opt・met・有効・警告数・境界に張り付いた係数と、座標 u_<名前>。"""
    rows = []
    for e in fitted["first"] + fitted["second"]:
        free = fitted["free_first"] if e["fit_stage"] == 1 else fitted["free_second"]
        flags = cu.at_bound(e["u"], free, region.names, tolerance)
        rows.append(dict(start=e["start"], fit_stage=e["fit_stage"], stage=e["stage"], status=e["status"], nfev=e["nfev"], seconds=e["seconds"], loss=e["loss"],
                         q_opt=e["q_opt"], met=e["met"], valid=e["valid"], solver_warnings=e["solver_warnings"], n_at_bound=len(flags), at_bound=" ".join(flags),
                         **{f"u_{name}": float(u) for name, u in zip(region.names, e["u"])}))
    return pd.DataFrame(rows)


def stage_table(fitted: dict, n_starts: int) -> pd.DataFrame:
    """段ごとの時間：壁時計の秒、残差の評価回数（数値ヤコビ行列の評価を含む）、非有限の回数、1 評価の秒、1 開始点の秒、終点の数。"""
    rows = []
    for number, key in ((1, "first"), (2, "second")):
        wall, tally = fitted[f"wall_{key}"], fitted[f"tally_{key}"]
        rows.append(dict(fit_stage=number, n_free=len(fitted[f"free_{key}"]), wall_seconds=wall, evaluations=tally["evaluations"], nonfinite_evaluations=tally["nonfinite"],
                         seconds_per_evaluation=wall / tally["evaluations"], seconds_per_start=wall / n_starts, n_endpoints=len(fitted[key]), nfev_total=sum(e["nfev"] for e in fitted[key])))
    return pd.DataFrame(rows)


def report_text(config: dict, args: argparse.Namespace, out: str, info: dict, tables: dict) -> str:
    """REPORT.md：条件と数値だけ（解釈は書かない）。"""
    r, p = config["reservoir"], info
    shown = [c for c in tables["endpoints"].columns if not c.startswith("u_")]
    return "\n".join([
        "# 結合モデルの第 0 段：時間の測定", "",
        f"- 位置づけ：{config['design']}",
        f"- 結果フォルダ：{out}。設定：{args.config}（sha256 `{p['sha256'][args.config]}`）、引数：開始点 {p['n_starts']}、max_nfev {p['max_nfev']}、smoke {args.smoke}。",
        f"- 対象：split_set {config['split_set']}・outer fold {config['outer_fold']} の外側学習 {p['n_records']} 記録（4 濃度 {p['n_used']} 記録を使用）。外側評価は読んでいない。",
        f"- リザバー：N = {r['n_nodes']}、α = {r['alpha']}、input_scale = {r['input_scale']}、density = {r['density']}、spectral_radius = {r['spectral_radius']}、行列 seed {r['matrix_seed']}。"
        f"主成分 r = {config['n_components']}（刺激だけの RMS でそろえた）。",
        f"- 固定値：ρ = {p['rho']:.6g} /s（外側学習の全記録の刺激前の傾きの中央値）、E = {p['e']:.6g}（{config['e_factor']} × 学習側の 4 濃度の V′ の濃度平均の窓の最大）、"
        f"A_T = {p['a_t']:.6g}、β = {config['beta']:g}、τ_K = {config['tau_k']} s。",
        f"- 当てはめ：trf、[0, 1] の箱、Sobol {p['n_starts']} 開始点（seed {config['starts']['seed']}）、max_nfev {p['max_nfev']}、継続 1 回。"
        f"w の初期座標はリッジ解（全開始点で同じ。座標の範囲 {p['w_unit_min']:.4g}〜{p['w_unit_max']:.4g}）。第 1 段は γ_z = χ_zm = 0（{len(p['free_first'])} 係数）、第 2 段は全 {len(p['free_second'])} 係数。",
        f"- コード：{', '.join(CODE_FILES)}（sha256 は config.json）。BLAS は 1 スレッド。",
        "- リザバーの状態は single_reservoir で作った（pc_readout_reconstruction.reservoir_states は density・spectral_radius を内部の値に固定するため。値は同じ 0.2・0.9）。", "",
        "## 時間", "",
        f"- 入力の読み込み {p['seconds_read']:.2f} s、リザバーと主成分 {p['seconds_features']:.2f} s、w のリッジ {p['seconds_ridge']:.3f} s、当てはめの全体 {p['seconds_fit']:.2f} s。",
        "", markdown_table(tables["stages"]), "",
        "## 終点（fit_stage 1 = 第 1 段、2 = 第 2 段。stage = first / continued）", "", markdown_table(tables["endpoints"][shown]), "",
        "- 座標 u（全係数）は endpoints.csv。損失 = ‖f‖²（J_V + J_Ca + β‖w‖²）。status −2 は開始点で残差が非有限（当てはめを始めていない）。", ""])


# ---------------------------------------------------------------- 実行
def run(config: dict, args: argparse.Namespace) -> None:
    n_starts = config["smoke"]["n_starts"] if args.smoke else (args.n_starts or config["starts"]["n_starts"])
    max_nfev = config["smoke"]["max_nfev"] if args.smoke else (args.max_nfev or config["fit"]["max_nfev"])
    settings = dict(config["fit"], max_nfev=max_nfev, continuation=dict(config["fit"]["continuation"], max_nfev=max_nfev))
    purpose = f"結合モデルの第 0 段：時間の測定（開始点 {n_starts}、max_nfev {max_nfev}{'、smoke' if args.smoke else ''}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        started = time.perf_counter()
        training = read_training(config)
        t_read = time.perf_counter()
        xi = principal_features(config)
        t_features = time.perf_counter()
        region = cu.make_region(training["a_t"], config["n_components"], config["bounds"]["chi_zm_high"])
        w_unit = cu.ridge_start(xi, training["scales_v"], config["beta"], region)
        t_ridge = time.perf_counter()
        problem = dict(xi=xi, e=training["e"], tau_k=config["tau_k"], beta=config["beta"], mean_v=training["scales_v"]["mean"], d_v=training["scales_v"]["d"],
                       mean_ca=training["scales_ca"]["mean"], d_ca=training["scales_ca"]["d"])
        sobol = cps.sobol_unit(len(cu.free_indices(config["n_components"], False)) - config["n_components"], config["starts"]["seed"], n_starts)
        fitted = cu.fit_two_stage(problem, region, sobol, w_unit, settings)
        files = [args.config] + CODE_FILES
        info = dict(n_starts=n_starts, max_nfev=max_nfev, rho=training["rho"], e=training["e"], a_t=training["a_t"], n_records=training["n_records"], n_used=training["n_used"],
                    w_unit_min=float(w_unit.min()), w_unit_max=float(w_unit.max()), free_first=fitted["free_first"].tolist(), free_second=fitted["free_second"].tolist(),
                    seconds_read=t_read - started, seconds_features=t_features - t_read, seconds_ridge=t_ridge - t_features, seconds_fit=fitted["wall_first"] + fitted["wall_second"],
                    sha256={path: data.file_sha256(path) for path in files}, versions=dict(numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))
        tables = dict(endpoints=endpoint_table(fitted, region, config["tolerances"]["boundary"]), stages=stage_table(fitted, n_starts))
        tables["endpoints"].to_csv(os.path.join(out, "endpoints.csv"), index=False)
        tables["stages"].to_csv(os.path.join(out, "stages.csv"), index=False)
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), effective_fit=settings, run=info), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "timing.json"), "w") as f:
            json.dump(dict(run=info, stages=tables["stages"].to_dict("records"), tally_first=fitted["tally_first"], tally_second=fitted["tally_second"]), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, info, tables))
        print(markdown_table(tables["stages"]))
        print(markdown_table(tables["endpoints"][[c for c in tables["endpoints"].columns if not c.startswith("u_")]]))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--n-starts", type=int, default=None, help="Sobol の開始点の数（2 のべき）。既定は設定の値")
    parser.add_argument("--max-nfev", type=int, default=None, help="第 1 段・継続の max_nfev。既定は設定の値")
    parser.add_argument("--smoke", action="store_true", help="動作確認（設定の smoke の値。--n-starts・--max-nfev は使わない）")
    args = parser.parse_args(argv[1:])
    if args.smoke and (args.n_starts or args.max_nfev):
        parser.error("--smoke と --n-starts・--max-nfev は一緒に使えない")
    with open(args.config) as f:
        run(json.load(f), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
