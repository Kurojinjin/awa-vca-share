"""N1 参照計算法の改訂案に関する追加診断：中心差分の Richardson 外挿を参照にして、解析ヤコビ行列と照合する。合成入力だけ。

旧 N1（voltage_numeric_checks.py、h = 1e-6 の中心差分）の結果はそのまま残し、ここでは正式の判定を変えない。
点・合成入力・中心差分・摂動点の検査は voltage_numeric_checks.py の関数をそのまま使う（同じ seed で同じ点）。

    D_j(h)：中心差分の列 j（刻み h_j = h·max(1, |p_j|)、分母 2 h_j）
    R_j(h) = (4 D_j(h/2) − D_j(h))/3
    主参照 R_j(h_main)、照合用の参照 R_j(h_main/2)。D は h_main、h_main/2、h_main/4 の 3 つの刻みで計算する。
小さい列：‖R_j(h_main)‖ < small_norm（主参照のノルムで固定）。誤差 e の判定は、小さい列なら e ≤ abs_tol、他は e ≤ rel_tol·‖R_j(h_main)‖。
解析列と主参照の差、参照同士の差の両方に、同じ分類と許容幅を当てる。
    分類：参照同士が基準外 → 数値参照未確定。参照同士が基準内で、解析列が基準外 → 解析列との不一致。両方が基準内 → 整合。
各列で解析値に最も近い刻みを選ぶ処理は入れない。

出力（新しい結果フォルダ）：checks.csv（モデル × β の集計）、columns.csv（列ごと）、REPORT.md、code_sha256.csv、environment.json。
使い方：python jacobian_richardson_check.py configs/jacobian_richardson_check.json
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time

import numpy as np
import pandas as pd

import voltage_numeric_checks as vnc
from awa_vca import data
from awa_vca import record_cv_objective as ro
from awa_vca.check_folder import run_folder

CODE_FILES = ["jacobian_richardson_check.py", "voltage_numeric_checks.py", "awa_vca/voltage_amplification.py",
              "awa_vca/record_cv_objective.py", "awa_vca/voltage_fit.py", "awa_vca/passive_voltage.py"]
CONSISTENT, REFERENCE_UNSETTLED, ANALYTIC_MISMATCH = "整合", "数値参照未確定", "解析列との不一致"


def richardson(d_full: np.ndarray, d_half: np.ndarray) -> np.ndarray:
    """R(h) = (4 D(h/2) − D(h))/3。d_full = D(h)、d_half = D(h/2)、どちらも (rows, p)。"""
    return (4.0 * d_half - d_full) / 3.0


def judged_error(a: np.ndarray, b: np.ndarray, reference_norm: np.ndarray, small: np.ndarray, rel_tol: float, abs_tol: float) -> dict:
    """列ごとの e = ‖a − b‖ と、許容幅（small なら abs_tol、他は rel_tol·reference_norm）以下か。"""
    error = np.linalg.norm(a - b, axis=0)
    allowed = np.where(small, abs_tol, rel_tol * reference_norm)
    return dict(error=error, relative=error / reference_norm, passed=error <= allowed)


def classify(analytic_passed: np.ndarray, reference_passed: np.ndarray) -> np.ndarray:
    """参照同士が基準外 → 数値参照未確定。参照同士が基準内で解析列が基準外 → 解析列との不一致。両方が基準内 → 整合。"""
    return np.where(~reference_passed, REFERENCE_UNSETTLED, np.where(analytic_passed, CONSISTENT, ANALYTIC_MISMATCH))


def step_columns(differences: dict, checks: dict, steps: list) -> dict:
    """刻みごとの名目・実際の摂動量と、摂動点が箱・定義域の中か（列の表に入れる）。"""
    columns = {}
    for h in steps:
        columns[f"h_nominal@{h:g}"] = differences[h]["nominal"]
        columns[f"h_actual@{h:g}"] = differences[h]["actual"]
        columns[f"in_box@{h:g}"] = checks[h]["plus_in_box"] & checks[h]["minus_in_box"]
        columns[f"in_domain@{h:g}"] = checks[h]["in_domain"]
    return columns


def point_table(name: str, beta: float, label: str, p: np.ndarray, analytic: np.ndarray, differences: dict, checks: dict,
                c: dict, h_main: float, n: int) -> pd.DataFrame:
    """1 点・1 つの β の列ごとの記録。"""
    steps = [h_main, h_main / 2, h_main / 4]
    d = [differences[h]["jacobians"][beta] for h in steps]
    main, check = richardson(d[0], d[1]), richardson(d[1], d[2])
    main_norm = np.linalg.norm(main, axis=0)
    small = main_norm < c["small_norm"]
    versus_analytic = judged_error(analytic, main, main_norm, small, c["rel_tol"], c["abs_tol"])
    versus_reference = judged_error(check, main, main_norm, small, c["rel_tol"], c["abs_tol"])
    return pd.DataFrame(dict(model=name, beta=beta, point=label, column=np.arange(len(p)),
                             coordinate=[vnc.coordinate_name(j, n) for j in range(len(p))], p=p,
                             **step_columns(differences, checks, steps),
                             norm_analytic=np.linalg.norm(analytic, axis=0), norm_main=main_norm, norm_check=np.linalg.norm(check, axis=0), small=small,
                             analytic_abs_error=versus_analytic["error"], analytic_rel_error=versus_analytic["relative"], analytic_passed=versus_analytic["passed"],
                             reference_abs_error=versus_reference["error"], reference_rel_error=versus_reference["relative"], reference_passed=versus_reference["passed"],
                             category=classify(versus_analytic["passed"], versus_reference["passed"])))


def model_table(base: dict, syn: dict, name: str, h_main: float) -> pd.DataFrame:
    """D1 か D2 の全点・全列・全 β の表。点は旧 N1 と同じ（vnc.jacobian_points）。"""
    c = base["n1"]
    forward, jacobian, bounds, dataset = vnc.model_inputs(syn, name)
    x, n, scales = syn["x"], syn["x"].shape[2], dataset["scales"]
    lower, upper = bounds(n, dataset["a_t"])
    labels, points = vnc.jacobian_points(base, syn, name)
    tables = []
    for label, p in zip(labels, points):
        dv = np.array([jacobian(p, x_c)[1] for x_c in x])
        differences = {h: vnc.central_difference_jacobian(forward, p, x, scales, c["betas"], h) for h in (h_main, h_main / 2, h_main / 4)}
        checks = {h: vnc.perturbation_checks(difference, lower, upper, n) for h, difference in differences.items()}
        for beta in c["betas"]:
            analytic = ro.residual_jacobian(dv, scales, n, beta)
            tables.append(point_table(name, beta, label, p, analytic, differences, checks, c, h_main, n))
    return pd.concat(tables, ignore_index=True)


def listed(t: pd.DataFrame, category: str, limit: int = 12) -> str:
    rows = t[t["category"] == category]
    items = [f"{r.point}:{r.coordinate}（‖R‖={r.norm_main:.1e}、解析 相対 {r.analytic_rel_error:.1e}、参照同士 相対 {r.reference_rel_error:.1e}）" for r in rows.itertuples()]
    return "；".join(items[:limit]) + (f"…他 {len(items) - limit}" if len(items) > limit else "") or "なし"


def summary_row(t: pd.DataFrame, c: dict, h_main: float) -> dict:
    """モデル × β の集計（記録のみ。正式の N1 の判定ではない）。"""
    in_box = t[[col for col in t.columns if col.startswith("in_box@")]].all(axis=1)
    in_domain = t[[col for col in t.columns if col.startswith("in_domain@")]].all(axis=1)
    large, small = t[~t["small"]], t[t["small"]]
    counts = t["category"].value_counts()
    return dict(model=t["model"].iloc[0], beta=t["beta"].iloc[0], 主参照=f"R({h_main:g})", 照合用の参照=f"R({h_main / 2:g})",
                基準=f"相対 {c['rel_tol']:g}、‖R({h_main:g})‖<{c['small_norm']:g} の列は絶対 {c['abs_tol']:g}",
                列=len(t), 小さい列=len(small), 摂動点が箱の外=int((~in_box).sum()), 摂動点が定義域の外=int((~in_domain).sum()),
                解析と主参照_相対の最大=float(large["analytic_rel_error"].max()), 解析と主参照_基準外=int((~t["analytic_passed"]).sum()),
                参照同士_相対の最大=float(large["reference_rel_error"].max()), 参照同士_基準外=int((~t["reference_passed"]).sum()),
                小さい列_解析と主参照_絶対の最大=float(small["analytic_abs_error"].max()) if len(small) else None,
                小さい列_参照同士_絶対の最大=float(small["reference_abs_error"].max()) if len(small) else None,
                整合=int(counts.get(CONSISTENT, 0)), 数値参照未確定=int(counts.get(REFERENCE_UNSETTLED, 0)), 解析列との不一致=int(counts.get(ANALYTIC_MISMATCH, 0)),
                数値参照未確定の列=listed(t, REFERENCE_UNSETTLED), 解析列との不一致の列=listed(t, ANALYTIC_MISMATCH))


def run_diagnostic(base: dict, h_main: float) -> tuple:
    """返り値 (集計の行のリスト, 列ごとの表, 所要時間 {モデル: 秒}, 合成入力)。"""
    syn = vnc.build_synthetic(base)
    tables, seconds = [], {}
    for name in ("D1", "D2"):
        started = time.perf_counter()
        tables.append(model_table(base, syn, name, h_main))
        seconds[name] = round(time.perf_counter() - started, 1)
    table = pd.concat(tables, ignore_index=True)
    rows = [summary_row(group, base["n1"], h_main) for _, group in table.groupby(["model", "beta"], sort=False)]
    return rows, table, seconds, syn


def report_text(cfg: dict, base: dict, rows: list, seconds: dict) -> str:
    c, h = base["n1"], cfg["h_main"]
    lines = ["# N1 参照計算法の改訂案に関する追加診断（合成入力）", "",
             "旧 N1（h = 1e-6 の中心差分、`results/2026-11-22/voltage_numeric_checks/162807/` ほか）の不合格の結果は、そのまま残す。"
             "この診断は記録で、正式の N1 の判定を変えない。実データは読まない。", "",
             "## 条件",
             f"- 合成入力・点・座標・摂動量の定義は旧 N1 と同じ（`{cfg['base_config']}`、voltage_numeric_checks の関数）。点は乱数 {c['n_random_points']} 点と、各スカラー座標を位置 {c['edge_positions']} に置いた点。β = {c['betas']}。",
             f"- D_j(h)：中心差分（h_j = h·max(1, |p_j|)、分母 2 h_j）。h = {h:g}、{h / 2:g}、{h / 4:g} で計算した。",
             f"- 主参照 R_j({h:g}) = (4 D_j({h / 2:g}) − D_j({h:g}))/3、照合用の参照 R_j({h / 2:g}) = (4 D_j({h / 4:g}) − D_j({h / 2:g}))/3。",
             f"- 基準は旧 N1 のまま：相対 {c['rel_tol']:g}、‖R_j({h:g})‖ < {c['small_norm']:g} の列は絶対 {c['abs_tol']:g}。小さい列の分類は主参照のノルムで固定し、参照同士の比較にも同じ分類と許容幅を当てた。",
             "- 分類：参照同士が基準外 → 数値参照未確定。参照同士が基準内で解析列が基準外 → 解析列との不一致。両方が基準内 → 整合。列ごとに刻みを選ぶ処理は無い。",
             f"- 所要時間（秒）：{seconds}。", "",
             "## 結果（モデル × β）", "",
             "| モデル | β | 列 | 箱の外・定義域の外 | 解析と主参照：相対の最大・基準外 | 参照同士：相対の最大・基準外 | 整合 | 数値参照未確定 | 解析列との不一致 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['beta']:g} | {r['列']} | {r['摂動点が箱の外']}・{r['摂動点が定義域の外']} | {r['解析と主参照_相対の最大']:.2e}・{r['解析と主参照_基準外']} | "
                     f"{r['参照同士_相対の最大']:.2e}・{r['参照同士_基準外']} | {r['整合']} | {r['数値参照未確定']} | {r['解析列との不一致']} |")
    lines += ["", "## 数値参照未確定・解析列との不一致の列"]
    for r in rows:
        lines += [f"- {r['model']}（β={r['beta']:g}）", f"  - 数値参照未確定：{r['数値参照未確定の列']}", f"  - 解析列との不一致：{r['解析列との不一致の列']}"]
    lines += ["", "## 何を支持し、何を支持しないか",
              "- 整合の列は、この合成入力・この点の集合で、解析ヤコビ行列が高次の数値参照と基準内で一致したことを支持する。全ての範囲の点での正しさは保証しない。",
              "- 数値参照未確定の列は、参照そのものが基準の精度で定まらなかった列で、解析列の正誤の判断材料にはならない。",
              "- Richardson 外挿は打ち切り誤差の h² の項を消すが、丸め誤差は D(h/2) の分だけ増える。参照の採否（正式の N1 の参照計算法を変えるか）は、この結果を見て利用者が判断する。"]
    return "\n".join(lines) + "\n"


def save(folder: str, config_path: str, cfg: dict, base: dict, rows: list, table: pd.DataFrame, seconds: dict) -> None:
    pd.DataFrame(rows).to_csv(os.path.join(folder, "checks.csv"), index=False)
    table.to_csv(os.path.join(folder, "columns.csv"), index=False)
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(cfg, base, rows, seconds))
    files = CODE_FILES + [config_path, cfg["base_config"]]
    pd.DataFrame(dict(file=files, sha256=[data.file_sha256(path) for path in files])).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    with open(os.path.join(folder, "environment.json"), "w") as f:
        json.dump(vnc.environment(seconds), f, indent=1, ensure_ascii=False)


def load_configs(config_path: str) -> tuple:
    with open(config_path) as f:
        cfg = json.load(f)
    with open(cfg["base_config"]) as f:
        base = json.load(f)
    return cfg, base


def main(config_path: str) -> int:
    cfg, base = load_configs(config_path)
    with run_folder("jacobian_richardson_check", "N1 参照計算法の改訂案に関する追加診断（Richardson 外挿）") as folder:
        rows, table, seconds, _ = run_diagnostic(base, cfg["h_main"])
        save(folder, config_path, cfg, base, rows, table, seconds)
        print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
