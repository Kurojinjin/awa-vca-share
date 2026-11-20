"""実際に選ばれた小さい β の限定確認（2026-11-12 の指示。外側 held を開く前）。

対象：本探索の 480 snapshot（selections.jsonl）のうち β* < THRESHOLD（1e−10）のもの。1e−10 は対象を絞るための運用上の値で、精度保証の境界ではない。
  同じ数値の問題（構造・外側 fold・h* の値・β* が == で一致）は 1 つにまとめて計算する。
内側：h*・β* を固定し、選択用 seed 5 つ × 内側 3 fold で、探索と同じ float の経路（train.design_matrix・train.ridge_svd）と、
  float の Z・y を厳密に変換した ZY の定義の decimal 50 桁・100 桁の解（solver_accuracy_check の手順）を比べる。
  予測（全 600 フレーム）は decimal で計算する。外した内側の濃度は train3 の濃度なので、その観測で MSE と J（15 組の平均）の差も記録する。
  float の MSE が探索の記録（evaluations.jsonl の mse）と == で一致することも確かめる。
train3 の再適合：同じ h*・β* で、評価用 seed 5 つ、train3 の 3 濃度で解き、外側 held の濃度の**状態**からの予測だけを比べる。
  held の観測は読み込んだ直後に除き、この経路に渡さない（MSE・相関・特徴量は計算しない）。係数の差は診断として記録する。
許容（既存の高精度の手順のまま、変えない）：予測の相対差 = max_t |ŷ − ŷ_100| ÷ RMS_t(ŷ_100)（フレーム 200〜599）≤ 1e−6。
  内側では MSE の相対差 |MSE − MSE_100| ÷ MSE_100 ≤ 1e−6 も見る。参考の分母 max(RMS(ŷ_100), RMS(V̄_train))（float の比較の定義）も記録する。
不合格でも β の引き上げ・特異値の切り捨て・除外・選び直しはしない。REPORT に書いて止まる（外側の評価に進まない）。

使い方（リポジトリの根から、複製環境、スレッド 1）:
  python small_beta_check.py results/2026-11-11/153312_structure_search_128 --workers 8
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import decimal
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import solver_accuracy_check as sc
import structure_search_128 as ss
from awa_vca import nested_selection as ns
from awa_vca import train
from awa_vca.output import run_folder
from outer_evaluation_128 import load_snapshots, train3_only

THRESHOLD = 1e-10
TOLERANCE = 1e-6                                  # solver_accuracy_check.WAVE_TOLERANCE と同じ値（変えない）
PRECISIONS = sc.PRECISIONS                        # (50, 100)
WINDOW = sc.WINDOW                                # フレーム 200〜599


# ---------------------------------------------------------------- 対象
def small_beta_targets(snapshots: list, threshold: float = THRESHOLD) -> list:
    """β* < threshold の snapshot を、数値の問題（構造・外側 fold・h* の値・β*）ごとにまとめる。
    返り値：[{structure, fold, params, beta, snapshots: [(series, method, structure, rep, fold, budget, trial)]}]"""
    groups = {}
    for s in snapshots:
        if not s["beta"] < threshold:
            continue
        key = (s["structure"], s["fold"], json.dumps(s["params"], sort_keys=True), s["beta"])
        groups.setdefault(key, dict(structure=s["structure"], fold=s["fold"], params=s["params"], beta=s["beta"], snapshots=[]))
        groups[key]["snapshots"].append((s["series"], s["search_method"], s["structure"], s["rep"], s["fold"], s["budget"], s["trial"]))
    return list(groups.values())


# ---------------------------------------------------------------- 1 つの読み出しの問題
def relative_wave(pred: np.ndarray, ref: np.ndarray) -> float:
    """max_t |ŷ − ŷ_ref| ÷ RMS_t(ŷ_ref)（フレーム 200〜599）。分母 0 は未定義で止める。"""
    scale = float(np.sqrt(np.mean(ref[WINDOW] ** 2)))
    if scale == 0:
        raise ValueError("基準の予測が 0：相対差は未定義")
    return float(np.max(np.abs(pred[WINDOW] - ref[WINDOW])) / scale)


def compare_solutions(z: np.ndarray, y: np.ndarray, x_target: np.ndarray, beta: float) -> dict:
    """float の SVD（探索の経路）と、ZY の decimal 50・100 桁の解を比べる。予測は x_target (600, d) 全フレーム。
    返り値：予測（float の SVD を float で、svd・decimal50・decimal100 を decimal で）、係数、100 桁の残差。"""
    start = time.perf_counter()
    w_svd = train.ridge_svd(z, y, [beta])[0]
    systems = {p: sc.decimal_normal([(1, z, y)], p) for p in PRECISIONS}
    exact = {p: sc.decimal_solve(*systems[p], beta, p) for p in PRECISIONS}
    top = max(PRECISIONS)
    x_dec = sc.to_decimal(x_target)
    w_svd_dec = [decimal.Decimal(float(v)) for v in w_svd]
    ref = sc.decimal_predict(x_dec, exact[top], top)
    w_ref = np.array([float(v) for v in exact[top]])
    out = dict(ref=ref, pred_svd_float=x_target @ w_svd, pred_svd=sc.decimal_predict(x_dec, w_svd_dec, top),
               pred_low=sc.decimal_predict(x_dec, exact[min(PRECISIONS)], top),
               coef_rel_svd=float(np.linalg.norm(w_svd - w_ref) / np.linalg.norm(w_ref)),
               residual_svd=sc.decimal_residual(*systems[top], beta, w_svd_dec, top),
               residual_low=sc.decimal_residual(*systems[top], beta, exact[min(PRECISIONS)], top),
               residual_top=sc.decimal_residual(*systems[top], beta, exact[top], top),
               singular_ratio=float(np.linalg.svd(z, compute_uv=False)[-1] / np.linalg.svd(z, compute_uv=False)[0]),
               seconds=time.perf_counter() - start)
    return out


def wave_columns(result: dict, v_scale: float) -> dict:
    """予測の相対差の列（判定は wave_rel_svd。float の予測と、50 桁対 100 桁の収束も記録）。"""
    ref = result["ref"]
    alt = max(float(np.sqrt(np.mean(ref[WINDOW] ** 2))), v_scale)
    return dict(wave_rel_svd=relative_wave(result["pred_svd"], ref), wave_rel_svd_float=relative_wave(result["pred_svd_float"], ref),
                wave_rel_low_vs_top=relative_wave(result["pred_low"], ref),
                wave_rel_svd_alt_denominator=float(np.max(np.abs(result["pred_svd"][WINDOW] - ref[WINDOW])) / alt),
                coef_rel_svd=result["coef_rel_svd"], residual_svd=result["residual_svd"], residual_low=result["residual_low"],
                residual_top=result["residual_top"], singular_ratio=result["singular_ratio"], seconds=result["seconds"])


def train_scale(voltage3: np.ndarray, log10_c3: np.ndarray, members: list) -> float:
    """RMS(V̄)：members の濃度の個体平均を積んだもの（フレーム 200〜599）。float の比較の参考の分母。"""
    return float(np.sqrt(np.mean(np.stack([voltage3[log10_c3 == c].mean(0)[WINDOW] for c in members]) ** 2)))


def check_train3(log10_c3: np.ndarray, held: float) -> None:
    if held in set(log10_c3.tolist()):
        raise ValueError("外側 held の観測が渡された")


# ---------------------------------------------------------------- 内側と再適合
def inner_problem(task: tuple) -> dict:
    """選択用 seed 1 つ × 内側 fold 1 つ。voltage3・log10_c3 は train3 だけ（外側 held を含めば止まる）。"""
    target, seed, inner_held, voltage3, log10_c3, held, recorded_mse = task
    check_train3(log10_c3, held)
    kind, n_nodes = ns.STRUCTURES[target["structure"]]
    concentrations = sorted(set(log10_c3.tolist()))
    states = ns.readout_states(kind, n_nodes, target["params"], seed, concentrations)
    members = [c for c in concentrations if c != inner_held]
    z, y = train.design_matrix(states, voltage3, log10_c3, members)
    result = compare_solutions(z, y, states[inner_held], target["beta"])
    observed = voltage3[log10_c3 == inner_held].mean(0)
    mse = {name: float(np.mean((result[key] - observed) ** 2)) for name, key in
           (("svd_float", "pred_svd_float"), ("svd", "pred_svd"), ("top", "ref"), ("low", "pred_low"))}
    return dict(problem="inner", structure=target["structure"], fold=target["fold"], beta=target["beta"], seed=seed, target=inner_held,
                members="/".join(f"{c:g}" for c in members), **wave_columns(result, train_scale(voltage3, log10_c3, members)),
                mse_svd_float=mse["svd_float"], mse_svd=mse["svd"], mse_top=mse["top"], mse_low=mse["low"],
                mse_rel_svd=abs(mse["svd"] - mse["top"]) / mse["top"], mse_rel_svd_float=abs(mse["svd_float"] - mse["top"]) / mse["top"],
                recorded_mse=recorded_mse, recorded_equal=bool(mse["svd_float"] == recorded_mse))


def refit_problem(task: tuple) -> dict:
    """評価用 seed 1 つの train3 の再適合。held の濃度の状態からの予測だけを比べる（held の観測は受け取らない）。"""
    target, seed, voltage3, log10_c3, held = task
    check_train3(log10_c3, held)
    kind, n_nodes = ns.STRUCTURES[target["structure"]]
    members = sorted(set(log10_c3.tolist()))
    states = ns.readout_states(kind, n_nodes, target["params"], seed, members + [held])
    z, y = train.design_matrix(states, voltage3, log10_c3, members)
    result = compare_solutions(z, y, states[held], target["beta"])
    return dict(problem="refit", structure=target["structure"], fold=target["fold"], beta=target["beta"], seed=seed, target=held,
                members="/".join(f"{c:g}" for c in members), **wave_columns(result, train_scale(voltage3, log10_c3, members)))


def recorded_inner_mse(search_folder: str, snapshot: tuple, beta_index: int) -> np.ndarray:
    """探索の記録の mse (選択用 seed, 内側 fold) の β* の列。snapshot：(series, method, structure, rep, fold, budget, trial)。"""
    series, method, structure, rep, fold, _, trial = snapshot
    record = ss.method_rows(search_folder, series, structure, rep, method, fold)[trial - 1]
    if record["logical_evaluation"] != trial:
        raise ValueError(f"記録の番号が合わない：{snapshot}")
    return np.array(record["mse"])[:, :, beta_index], record["params"]


def tasks_for(search_folder: str, target: dict, snapshots: list, voltage: np.ndarray, log10_c: np.ndarray) -> tuple:
    """1 つの対象の内側（5 × 3）と再適合（5）の task。train3 だけを渡す。"""
    voltage3, log10_c3, held = train3_only(voltage, log10_c, target["fold"])
    first = next(s for s in snapshots if (s["series"], s["search_method"], s["structure"], s["rep"], s["fold"], s["budget"], s["trial"]) == target["snapshots"][0])
    mse, params = recorded_inner_mse(search_folder, target["snapshots"][0], first["beta_index"])
    if params != target["params"]:
        raise ValueError("記録の h* と snapshot の h* が違う")
    concentrations = sorted(set(log10_c3.tolist()))
    inner = [(target, seed, c, voltage3, log10_c3, held, float(mse[s, f]))
             for s, seed in enumerate(ns.SELECTION_SEEDS) for f, c in enumerate(concentrations)]
    refit = [(target, seed, voltage3, log10_c3, held) for seed in ns.EVALUATION_SEEDS]
    return inner, refit


def j_table(inner: pd.DataFrame) -> pd.DataFrame:
    """J（内側 3 fold × 選択用 seed 5 の MSE の平均）の、float の SVD と 100 桁の差。"""
    rows = []
    for (structure, fold, beta), t in inner.groupby(["structure", "fold", "beta"]):
        j_svd, j_float, j_top = t.mse_svd.mean(), t.mse_svd_float.mean(), t.mse_top.mean()
        rows.append(dict(structure=structure, fold=fold, beta=beta, n=len(t), j_svd_float=j_float, j_svd=j_svd, j_top=j_top,
                         j_rel_svd=abs(j_svd - j_top) / j_top, j_rel_svd_float=abs(j_float - j_top) / j_top))
    return pd.DataFrame(rows)


def verdict(inner: pd.DataFrame, refit: pd.DataFrame) -> dict:
    """合否：全行で wave_rel_svd ≤ 許容、内側で mse_rel_svd ≤ 許容、記録の MSE と == で一致。"""
    wave_ok = bool((inner.wave_rel_svd <= TOLERANCE).all() and (refit.wave_rel_svd <= TOLERANCE).all())
    mse_ok = bool((inner.mse_rel_svd <= TOLERANCE).all())
    recorded_ok = bool(inner.recorded_equal.all())
    return dict(wave_ok=wave_ok, mse_ok=mse_ok, recorded_ok=recorded_ok, passed=wave_ok and mse_ok and recorded_ok)


# ---------------------------------------------------------------- 実行
def write_report(folder: str, search_folder: str, snapshots: list, targets: list, inner: pd.DataFrame, refit: pd.DataFrame,
                 jt: pd.DataFrame, result: dict, wall: float) -> None:
    n_small = sum(len(t["snapshots"]) for t in targets)
    lines = ["# 実際に選ばれた小さい β の限定確認", "",
             f"- 探索：{search_folder}。snapshot {len(snapshots)} 件のうち β* < {THRESHOLD:g}：{n_small} 件。数値の問題としてまとめた数：{len(targets)}。",
             f"- {THRESHOLD:g} は対象を絞る運用上の値で、精度保証の境界ではない。",
             "- 基準：ZY の定義（float の Z・y を厳密に変換）の decimal 100 桁の解。予測は decimal で計算。50 桁は収束の確認。",
             f"- 許容（既存のまま）：予測の相対差 max|ŷ − ŷ_100| ÷ RMS(ŷ_100)（フレーム 200〜599）≤ {TOLERANCE:g}。内側は MSE の相対差も ≤ {TOLERANCE:g}。",
             "- 再適合は、外側 held の濃度の状態からの予測と係数だけを比べた。held の観測は読み込んだ直後に除き、この経路に渡していない。",
             f"- 実時間 {wall:.1f} s。", "", "## 対象", ""]
    for t in targets:
        lines.append(f"- {t['structure']}、外側 fold {t['fold']}、β* = {t['beta']:.6g}、h* = {json.dumps(t['params'])}")
        lines += [f"  - snapshot：{s}" for s in t["snapshots"]]
    lines += ["", "## 判定", "",
              f"- 予測の相対差がすべて許容内：{result['wave_ok']}",
              f"- 内側の MSE の相対差がすべて許容内：{result['mse_ok']}",
              f"- float の MSE が探索の記録と == で一致：{result['recorded_ok']}",
              f"- **合否：{'合格' if result['passed'] else '不合格（外側の評価に進まない）'}**", "", "## 数値（最大値）", "",
              "| 問題 | 行数 | 予測の相対差（svd） | 同（float の予測） | 50 桁 対 100 桁 | 参考の分母での相対差 | 係数の相対差 | 残差（svd） | 残差（50 桁） | 残差（100 桁） | 最小/最大の特異値 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in (("内側", inner), ("再適合", refit)):
        lines.append(f"| {name} | {len(t)} | {t.wave_rel_svd.max():.3g} | {t.wave_rel_svd_float.max():.3g} | {t.wave_rel_low_vs_top.max():.3g} | "
                     f"{t.wave_rel_svd_alt_denominator.max():.3g} | {t.coef_rel_svd.max():.3g} | {t.residual_svd.max():.3g} | "
                     f"{t.residual_low.max():.3g} | {t.residual_top.max():.3g} | {t.singular_ratio.min():.3g} |")
    lines += ["", "## 内側の MSE と J（予測の誤差とは別に、得点への影響）", "",
              f"- MSE の相対差の最大：svd {inner.mse_rel_svd.max():.3g}、float の予測 {inner.mse_rel_svd_float.max():.3g}"]
    for r in jt.itertuples():
        lines.append(f"- J（{r.structure}、fold {r.fold}、{r.n} 組）：float {r.j_svd_float:.10g}、100 桁 {r.j_top:.10g}、相対差 {r.j_rel_svd_float:.3g}")
    lines += ["", "表：`targets.json`、`inner.csv`、`refit.csv`、`j.csv`。再適合の行に held の観測から作った値は無い。"]
    open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main(search_folder: str, workers: int) -> None:
    snapshots = load_snapshots(search_folder)
    targets = small_beta_targets(snapshots)
    voltage, log10_c = ss.load_train()
    tasks = [tasks_for(search_folder, t, snapshots, voltage, log10_c) for t in targets]
    with run_folder("small_beta_check", f"実際に選ばれた小さい β（< {THRESHOLD:g}）の限定確認：内側と train3 の再適合で float の SVD 対 decimal の ZY（探索 {search_folder}）") as folder:
        start = time.perf_counter()
        with ProcessPoolExecutor(workers) as pool:
            inner = pd.DataFrame(list(pool.map(inner_problem, [t for i, _ in tasks for t in i])))
            refit = pd.DataFrame(list(pool.map(refit_problem, [t for _, r in tasks for t in r])))
        wall = time.perf_counter() - start
        jt = j_table(inner)
        result = verdict(inner, refit)
        json.dump([dict(t, snapshots=[list(s) for s in t["snapshots"]]) for t in targets], open(os.path.join(folder, "targets.json"), "w"), indent=1)
        inner.to_csv(os.path.join(folder, "inner.csv"), index=False)
        refit.to_csv(os.path.join(folder, "refit.csv"), index=False)
        jt.to_csv(os.path.join(folder, "j.csv"), index=False)
        json.dump(dict(search_folder=search_folder, threshold=THRESHOLD, tolerance=TOLERANCE, precisions=list(PRECISIONS),
                       selection_seeds=ns.SELECTION_SEEDS, evaluation_seeds=ns.EVALUATION_SEEDS, workers=workers, wall_seconds=wall, **result),
                  open(os.path.join(folder, "settings.json"), "w"), indent=1)
        write_report(folder, search_folder, snapshots, targets, inner, refit, jt, result, wall)
        print(folder, "合格" if result["passed"] else "不合格")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("search_folder")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.search_folder, args.workers)
