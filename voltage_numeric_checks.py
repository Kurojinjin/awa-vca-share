"""D1・D2 の実装の数値照合 N1〜N10（docs/v_record_cv_design.md 8 節）。合成の入力だけを使い、実データは読まない。

合成の入力：上流は single_reservoir（256 ノード）、刺激は data.stimulus（10⁻⁹〜10⁻⁵）。既知のパラメータの D1（D2 の照合では D2）の出力に
記録ごとに独立なガウス雑音を足し、基準補正して、分母を record_cv_objective で作る。判定基準は config に書いた値で、合否に合わせて緩めない。
出力（新しい結果フォルダ）：checks.csv、REPORT.md、code_sha256.csv、environment.json、n1_step_scan.csv（N1 の刻みごと・列ごと）、
n1_step_trend.csv（どれかの刻みで基準を超えた列の推移）、n8_points.csv（N8 の点と選定規則）（非有限値が出たら nonfinite.json）。不合格が 1 つでもあれば終了コード 1。
使い方：python voltage_numeric_checks.py configs/voltage_numeric_checks.json
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from scipy.special import expit

import v_metrics as vm
from awa_vca import data, single_reservoir
from awa_vca import passive_voltage as pv
from awa_vca import record_cv_objective as ro
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf
from awa_vca import voltage_stability as vs
from awa_vca.check_folder import run_folder

CODE_FILES = ["awa_vca/passive_voltage.py", "awa_vca/voltage_amplification.py", "awa_vca/voltage_stability.py",
              "awa_vca/record_cv_objective.py", "awa_vca/voltage_fit.py", "voltage_numeric_checks.py"]


def row(check_id: str, item: str, inputs: str, expected: str, criterion: str, measured: str, passed) -> dict:
    """checks.csv の 1 行。passed は True・False、記録だけの項目は None。"""
    verdict = "記録のみ" if passed is None else ("合格" if passed else "不合格")
    return {"id": check_id, "項目": item, "入力": inputs, "期待": expected, "基準": criterion, "実測値": measured, "合否": verdict}


# ---------------------------------------------------------------- 合成の入力
def build_upstream(cfg: dict) -> np.ndarray:
    """上流の状態 x (C, 600, n)。"""
    u = cfg["upstream"]
    matrices = single_reservoir.make_matrices(u["seed"], u["n"], u["density"], u["spectral_radius"], u["input_scale"])
    return np.array([single_reservoir.run(matrices, data.stimulus(c), u["alpha"]) for c in u["log10_concentrations"]])


def unit_current_weights(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """正規乱数の w (n,)。I = x w の、全濃度・窓 W での RMS が 1 になるように尺度を合わせる。"""
    w = rng.normal(size=x.shape[2])
    return w / np.sqrt(np.mean((x[:, vm.WINDOW, :] @ w) ** 2))


def known_d1(cfg: dict, w: np.ndarray) -> np.ndarray:
    k = cfg["known_d1"]
    return va.d1_pack(w, k["tau_v"], k["tau_m"], k["s"], k["m_rest"], k["kappa"])


def known_d2(cfg: dict, w: np.ndarray) -> np.ndarray:
    k, extra = cfg["known_d1"], cfg["known_d2_extra"]
    return va.d2_pack(w, k["tau_v"], k["tau_m"], k["s"], k["m_rest"], k["kappa"], extra["g_r"], extra["tau_r"])


def synthetic_records(cfg: dict, x: np.ndarray, p: np.ndarray, forward) -> tuple:
    """既知の p の出力 + 記録ごとに独立なガウス雑音（SD = 比 × 出力の窓 W の RMS、全 600 フレーム）→ 基準補正。(records, 600)、log10_c (records,)。"""
    rng = np.random.default_rng(cfg["noise_seed"])
    records, log10_c = [], []
    for c, x_c, count in zip(cfg["upstream"]["log10_concentrations"], x, cfg["records_per_concentration"]):
        v = forward(p, x_c)[0]
        sd = cfg["noise_fraction"] * ro.window_rms(v)
        for _ in range(count):
            records.append(v + rng.normal(0.0, sd, len(v)))
            log10_c.append(c)
    return vm.baseline_correct(np.array(records)), np.array(log10_c, dtype=float)


def make_dataset(cfg: dict, x: np.ndarray, p: np.ndarray, forward, bounds) -> dict:
    """合成の記録・分母・A_T。既知の p が範囲の内側にあることを確かめる（境界の検査）。"""
    records, log10_c = synthetic_records(cfg, x, p, forward)
    o = cfg["objective"]
    scales = ro.denominators(records, log10_c, cfg["upstream"]["log10_concentrations"], o["w2_coefficient"], o["w3_ratio"])
    a_t = ro.amplitude_scale(scales)
    n = x.shape[2]
    lower, upper = bounds(n, a_t)
    position = vf.range_position(p, lower, upper, n)
    if not ((position > 0).all() and (position < 1).all()):
        raise ValueError(f"既知のパラメータが範囲の内側にない: 位置 {position.tolist()}")
    return dict(p=p, records=records, log10_c=log10_c, scales=scales, a_t=a_t)


def build_synthetic(cfg: dict) -> dict:
    x = build_upstream(cfg)
    w = unit_current_weights(np.random.default_rng(cfg["w_seed"]), x)
    return dict(x=x, w=w, d1=make_dataset(cfg, x, known_d1(cfg, w), va.d1_forward, vf.d1_bounds),
                d2=make_dataset(cfg, x, known_d2(cfg, w), va.d2_forward, vf.d2_bounds))


def random_point(rng: np.random.Generator, lower: np.ndarray, upper: np.ndarray, x: np.ndarray) -> np.ndarray:
    """座標の箱の中の一様乱数の点。w は unit_current_weights（箱が無い）。"""
    n = x.shape[2]
    return np.concatenate([unit_current_weights(rng, x), rng.uniform(lower[n:], upper[n:])])


def edge_point(rng: np.random.Generator, lower: np.ndarray, upper: np.ndarray, x: np.ndarray, coordinate: int, position: float) -> np.ndarray:
    """1 つのスカラー座標を範囲の中の位置 position に置き、他は内側の乱数。"""
    p = random_point(rng, lower, upper, x)
    p[coordinate] = lower[coordinate] + position * (upper[coordinate] - lower[coordinate])
    return p


def model_inputs(syn: dict, name: str) -> tuple:
    """"D1" か "D2" → (forward, jacobian, bounds 関数, データセット)。"""
    if name == "D1":
        return va.d1_forward, va.d1_jacobian, vf.d1_bounds, syn["d1"]
    if name == "D2":
        return va.d2_forward, va.d2_jacobian, vf.d2_bounds, syn["d2"]
    raise ValueError(name)


def tau_grid(cfg: dict) -> np.ndarray:
    g = cfg["objective"]["tau_grid"]
    return np.geomspace(g["low"], g["high"], g["n"])


# ---------------------------------------------------------------- N1 解析ヤコビ行列と中心差分
COORDINATE_NAMES = ("log tau_v", "log tau_m", "log s", "m_rest", "kappa", "g_r", "log tau_r")   # 差分を取る座標（w の後）


def coordinate_name(j: int, n: int) -> str:
    return f"w{j}" if j < n else COORDINATE_NAMES[j - n]


def central_difference_jacobian(forward, p: np.ndarray, x: np.ndarray, scales: dict, betas: list, rel_step: float) -> dict:
    """残差 f の中心差分ヤコビ行列。刻み h_j = rel_step·max(1, |p_j|)（座標 p で。τ・s は log）。分母は 2 h_j（名目の刻み）。

    返り値：jacobians {β: (rows, p)}、nominal (p,)（名目の h_j）、actual (p,)（実際の摂動量 ((p_j + h_j) − (p_j − h_j))/2）、
    plus (p,)・minus (p,)（摂動した座標の値）。
    """
    h = rel_step * np.maximum(1.0, np.abs(p))
    plus, minus = p + np.diag(h), p - np.diag(h)
    v_plus = [np.array([forward(q, x_c)[0] for x_c in x]) for q in plus]
    v_minus = [np.array([forward(q, x_c)[0] for x_c in x]) for q in minus]
    n = x.shape[2]
    jacobians = {beta: np.column_stack([(ro.residual_vector(a, scales, qa[:n], beta) - ro.residual_vector(b, scales, qb[:n], beta)) / (2.0 * hj)
                                        for a, b, qa, qb, hj in zip(v_plus, v_minus, plus, minus, h)]) for beta in betas}
    return dict(jacobians=jacobians, nominal=h, actual=(np.diag(plus) - np.diag(minus)) / 2.0, plus=np.diag(plus).copy(), minus=np.diag(minus).copy())


def perturbation_checks(difference: dict, lower: np.ndarray, upper: np.ndarray, n: int) -> dict:
    """摂動した点が範囲の箱の中か（w は箱が無いので常に中）、定義域の中か（m_rest ∈ (0, 1)、他の座標は有限）。各 (p,) bool。"""
    plus, minus = difference["plus"], difference["minus"]
    domain = np.isfinite(plus) & np.isfinite(minus)
    domain[n + 3] &= bool(0.0 < plus[n + 3] < 1.0 and 0.0 < minus[n + 3] < 1.0)
    return dict(plus_in_box=(plus >= lower) & (plus <= upper), minus_in_box=(minus >= lower) & (minus <= upper), in_domain=domain)


def column_errors(j_analytic: np.ndarray, j_difference: np.ndarray, small_norm: float, rel_tol: float, abs_tol: float) -> dict:
    """列ごとの ‖J_a − J_fd‖。‖J_fd‖ ≥ small_norm の列は rel_tol·‖J_fd‖ 以下、小さい列は abs_tol 以下を合格とする。"""
    error = np.linalg.norm(j_analytic - j_difference, axis=0)
    norm = np.linalg.norm(j_difference, axis=0)
    small = norm < small_norm
    failed = np.where(small, error > abs_tol, error > rel_tol * norm)
    return dict(error=error, norm=norm, analytic_norm=np.linalg.norm(j_analytic, axis=0), small=small, failed=failed)


def column_table(name: str, beta: float, rel_step: float, label: str, p: np.ndarray, difference: dict, checks: dict,
                 errors: dict, f_norm: float, n: int) -> pd.DataFrame:
    """1 点・1 つの β・1 つの刻みの、列ごとの記録。rounding_scale = ε_machine·‖f(p)‖/h_j は丸め誤差の大きさの目安（参考）。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = errors["error"] / errors["norm"]
    return pd.DataFrame(dict(model=name, beta=beta, rel_step=rel_step, point=label, column=np.arange(len(p)),
                             coordinate=[coordinate_name(j, n) for j in range(len(p))], p=p, h_nominal=difference["nominal"], h_actual=difference["actual"],
                             plus_in_box=checks["plus_in_box"], minus_in_box=checks["minus_in_box"], in_domain=checks["in_domain"],
                             norm_analytic=errors["analytic_norm"], norm_fd=errors["norm"], abs_error=errors["error"], rel_error=relative,
                             small=errors["small"], passed=~errors["failed"], rounding_scale=np.finfo(float).eps * f_norm / difference["nominal"]))


def jacobian_points(cfg: dict, syn: dict, name: str) -> tuple:
    """N1 の点：範囲の内側の乱数の点と、各スカラー座標を位置 edge_positions に置いた点。返り値 (labels, points)。"""
    c = cfg["n1"]
    _, _, bounds, dataset = model_inputs(syn, name)
    x, n = syn["x"], syn["x"].shape[2]
    lower, upper = bounds(n, dataset["a_t"])
    rng = np.random.default_rng(c["seed"])
    points = [random_point(rng, lower, upper, x) for _ in range(c["n_random_points"])]
    labels = [f"乱数{i}" for i in range(len(points))]
    for k in range(n, len(lower)):
        for position in c["edge_positions"]:
            points.append(edge_point(rng, lower, upper, x, k, position))
            labels.append(f"{va.SCALAR_NAMES[k - n]}@{position:g}")
    return labels, points


def jacobian_rows(cfg: dict, syn: dict, name: str) -> tuple:
    """D1 か D2 の解析ヤコビ行列を、同じ点・同じ β で、正式の刻み rel_step と step_scan の各刻みの中心差分と照合する。

    正式の判定は rel_step の行だけ。step_scan の行は刻み依存の記録（判定は同じ基準で数えるが、正式の合否ではない）。
    返り値 (行のリスト, 列ごとの表)。
    """
    c = cfg["n1"]
    forward, jacobian, bounds, dataset = model_inputs(syn, name)
    x, n, scales = syn["x"], syn["x"].shape[2], dataset["scales"]
    lower, upper = bounds(n, dataset["a_t"])
    labels, points = jacobian_points(cfg, syn, name)
    steps = sorted(set([c["rel_step"]] + c["step_scan"]))
    results = {(beta, h): [] for beta in c["betas"] for h in steps}
    tables = []
    for label, p in zip(labels, points):
        dv = np.array([jacobian(p, x_c)[1] for x_c in x])
        v_hat = np.array([forward(p, x_c)[0] for x_c in x])
        for h in steps:
            difference = central_difference_jacobian(forward, p, x, scales, c["betas"], h)
            checks = perturbation_checks(difference, lower, upper, n)
            for beta in c["betas"]:
                errors = column_errors(ro.residual_jacobian(dv, scales, n, beta), difference["jacobians"][beta], c["small_norm"], c["rel_tol"], c["abs_tol"])
                results[(beta, h)].append(errors)
                f_norm = float(np.linalg.norm(ro.residual_vector(v_hat, scales, p[:n], beta)))
                tables.append(column_table(name, beta, h, label, p, difference, checks, errors, f_norm, n))
    table = pd.concat(tables, ignore_index=True)
    rows = [jacobian_row(name, beta, c, labels, n, results[(beta, c["rel_step"])]) for beta in c["betas"]]
    rows += [scan_row(name, beta, h, c, table) for beta in c["betas"] for h in c["step_scan"]]
    rows += [trend_row(name, beta, c, table) for beta in c["betas"]]
    return rows, table


def failed_columns(labels: list, n: int, results: list, limit: int = 8) -> str:
    """不合格の列の位置（点、座標、‖J_fd‖、相対誤差）。最初の limit 個。"""
    items = [f"{label}:{coordinate_name(j, n)}（‖J_fd‖={r['norm'][j]:.1e}、相対 {r['error'][j] / r['norm'][j]:.1e}）"
             for label, r in zip(labels, results) for j in np.flatnonzero(r["failed"])]
    return "；".join(items[:limit]) + (f"…他 {len(items) - limit}" if len(items) > limit else "")


def jacobian_row(name: str, beta: float, c: dict, labels: list, n: int, results: list) -> dict:
    large = np.concatenate([r["error"][~r["small"]] / r["norm"][~r["small"]] for r in results])
    small = np.concatenate([r["error"][r["small"]] for r in results])
    n_failed = int(sum(r["failed"].sum() for r in results))
    n_columns = int(sum(len(r["failed"]) for r in results))
    measured = (f"点 {len(labels)}、列 {n_columns}、不合格 {n_failed}。‖J_fd‖≥{c['small_norm']:g} の列（{len(large)}）の相対誤差の最大 "
                f"{(large.max() if len(large) else 0.0):.2e}。小さい列（{len(small)}）の絶対誤差の最大 {(small.max() if len(small) else 0.0):.2e}。"
                f"不合格の列：{failed_columns(labels, n, results) or 'なし'}")
    return row("N1", f"{name} 解析ヤコビ行列と中心差分（β={beta:g}）", f"乱数 {c['n_random_points']} 点＋各スカラー座標の位置 {c['edge_positions']}、h={c['rel_step']:g}·max(1,|p|)",
               "全列で一致", f"相対 {c['rel_tol']:g}、‖J_fd‖<{c['small_norm']:g} の列は絶対 {c['abs_tol']:g}", measured, n_failed == 0)


def scan_row(name: str, beta: float, h: float, c: dict, table: pd.DataFrame) -> dict:
    """刻み h での全列の照合（記録のみ）。基準は正式と同じ。摂動点の箱・定義域の検査も数える。"""
    t = table[(table["beta"] == beta) & (table["rel_step"] == h)]
    large, small = t[~t["small"]], t[t["small"]]
    outside_box = int((~t["plus_in_box"] | ~t["minus_in_box"]).sum())
    outside_domain = int((~t["in_domain"]).sum())
    measured = (f"列 {len(t)}、基準を超えた列 {int((~t['passed']).sum())}。相対誤差の最大 {large['rel_error'].max():.2e}（{len(large)} 列）、"
                f"小さい列の絶対誤差の最大 {(small['abs_error'].max() if len(small) else 0.0):.2e}（{len(small)} 列）。"
                f"摂動点が箱の外 {outside_box}、定義域の外 {outside_domain}。名目と実際の摂動量の相対差の最大 {np.max(np.abs(t['h_actual'] / t['h_nominal'] - 1.0)):.1e}")
    return row("N1-刻み", f"{name} 刻み依存：h={h:g}（β={beta:g}）", f"正式の N1 と同じ点・同じ列、h={h:g}·max(1,|p|)", "記録のみ（正式の判定は h={:g}）".format(c["rel_step"]),
               f"同じ基準で数える：相対 {c['rel_tol']:g}、‖J_fd‖<{c['small_norm']:g} の列は絶対 {c['abs_tol']:g}", measured, None)


def trend_table(table: pd.DataFrame, steps: list) -> pd.DataFrame:
    """どれかの刻みで基準を超えた列について、刻みごとの絶対誤差・相対誤差と、隣り合う刻みの間の log–log の傾き（abs_error 対 h）。"""
    keys = ["model", "beta", "point", "column", "coordinate"]
    t = table[table["rel_step"].isin(steps)]
    failing = t[~t["passed"]][keys].drop_duplicates()
    if len(failing) == 0:
        return pd.DataFrame(columns=keys)
    selected = t.merge(failing, on=keys)
    wide = selected.pivot_table(index=keys, columns="rel_step", values=["abs_error", "rel_error", "norm_fd", "rounding_scale"], aggfunc="first")
    wide.columns = [f"{value}@{h:g}" for value, h in wide.columns]
    for low, high in zip(steps[:-1], steps[1:]):
        wide[f"slope {low:g}→{high:g}"] = np.log(wide[f"abs_error@{high:g}"] / wide[f"abs_error@{low:g}"]) / np.log(high / low)
    return wide.reset_index()


def trend_row(name: str, beta: float, c: dict, table: pd.DataFrame) -> dict:
    """基準を超えた列の、刻みごとの相対誤差と傾き（記録のみ）。丸め誤差が支配的なら傾き ≈ −1、打ち切り誤差なら ≈ +2。"""
    steps = sorted(c["step_scan"])
    trend = trend_table(table[(table["model"] == name) & (table["beta"] == beta)], steps)
    t = table[(table["model"] == name) & (table["beta"] == beta)]
    grew = t.pivot_table(index=["point", "column"], columns="rel_step", values="abs_error", aggfunc="first")
    n_grew = int((grew[max(steps)] > grew[min(steps)]).sum())
    items = []
    for _, r in trend.iterrows():
        errors = "→".join(f"{r[f'rel_error@{h:g}']:.1e}" for h in steps)
        slopes = "、".join(f"{r[f'slope {a:g}→{b:g}']:.2f}" for a, b in zip(steps[:-1], steps[1:]))
        items.append(f"{r['point']}:{r['coordinate']}（‖J_fd‖={r[f'norm_fd@{steps[0]:g}']:.1e}、相対 {errors}、傾き {slopes}）")
    measured = (f"どれかの刻みで基準を超えた列 {len(trend)}：{'；'.join(items) or 'なし'}。"
                f"全 {len(grew)} 列のうち h={max(steps):g} の絶対誤差が h={min(steps):g} より大きい列 {n_grew}")
    return row("N1-刻み", f"{name} 刻み依存：基準を超えた列の推移（β={beta:g}）", f"h={steps}", "記録のみ（原因の判断の材料）",
               "なし（丸め誤差が支配的なら傾き ≈ −1、打ち切り誤差なら ≈ +2）", measured, None)


def n1_jacobian(cfg: dict, syn: dict) -> tuple:
    """返り値 (行のリスト, {"n1_step_scan": 列ごとの表, "n1_step_trend": 基準を超えた列の推移})。"""
    rows_d1, table_d1 = jacobian_rows(cfg, syn, "D1")
    rows_d2, table_d2 = jacobian_rows(cfg, syn, "D2")
    table = pd.concat([table_d1, table_d2], ignore_index=True)
    steps = sorted(cfg["n1"]["step_scan"])
    trend = pd.concat([trend_table(table[(table["model"] == m) & (table["beta"] == b)], steps)
                       for m in ("D1", "D2") for b in cfg["n1"]["betas"]], ignore_index=True)
    return rows_d1 + rows_d2, dict(n1_step_scan=table, n1_step_trend=trend)


# ---------------------------------------------------------------- N2 κ → 0
def kappa_limit_rows(cfg: dict, syn: dict, name: str) -> list:
    """内側の 1 点で κ を小さくし、log τ_m・log s・m_rest の列のノルムの log–log の傾きを見る。J 全体の条件数は記録だけ。
    D2 は g_r・τ_r を config の d2_fixed に固定する（κ = 0 でも r の経路は残り、m の経路だけが g ∝ κ で消える）。"""
    c = cfg["n2"]
    _, jacobian, bounds, dataset = model_inputs(syn, name)
    x, n = syn["x"], syn["x"].shape[2]
    lower, upper = bounds(n, dataset["a_t"])
    base = random_point(np.random.default_rng(c["seed"]), lower, upper, x)
    fixed = ""
    if name == "D2":
        base[n + 5], base[n + 6] = c["d2_fixed"]["g_r"], np.log(c["d2_fixed"]["tau_r"])
        fixed = f"、g_r={c['d2_fixed']['g_r']}、τ_r={c['d2_fixed']['tau_r']} に固定"
    columns = {"log τ_m": n + 1, "log s": n + 2, "m_rest": n + 3}
    norms = {column: [] for column in columns}
    conditions = []
    for kappa in c["kappas"]:
        p = base.copy()
        p[n + 4] = kappa
        dv = np.array([jacobian(p, x_c)[1] for x_c in x])
        j = ro.residual_jacobian(dv, dataset["scales"], n, c["beta"])
        for column, k in columns.items():
            norms[column].append(np.linalg.norm(j[:, k]))
        conditions.append(np.linalg.cond(j))
    log_kappa = np.log(c["kappas"])
    rows = []
    for column, values in norms.items():
        slopes = np.diff(np.log(values)) / np.diff(log_kappa)
        ok = bool(((slopes >= c["slope_range"][0]) & (slopes <= c["slope_range"][1])).all())
        rows.append(row("N2", f"{name} κ→0：{column} の列のノルムの傾き", f"κ={c['kappas']}、{name} の内側の 1 点{fixed}、β={c['beta']:g}", "傾き ≈ 1",
                        f"隣り合う κ の間の log–log の傾きが {c['slope_range']}", f"ノルム {[f'{v:.3e}' for v in values]}、傾き {[f'{s:.3f}' for s in slopes]}", ok))
    rows.append(row("N2", f"{name} κ→0：J 全体の条件数", f"κ={c['kappas']}{fixed}", "記録のみ", "なし", f"{[f'{v:.3e}' for v in conditions]}", None))
    return rows


def n2_kappa_limit(cfg: dict, syn: dict) -> list:
    return kappa_limit_rows(cfg, syn, "D1") + kappa_limit_rows(cfg, syn, "D2")


# ---------------------------------------------------------------- N3 x_scale = "jac"
def n3_x_scale(cfg: dict, syn: dict) -> list:
    """κ = 1e-6 の開始点（他は D1-a、w は C の初期解）から当てはめ、反復が進むことを見る。"""
    c, o = cfg["n3"], cfg["objective"]
    x, dataset, n = syn["x"], syn["d1"], syn["x"].shape[2]
    init = ro.passive_initial(x, dataset["scales"], tau_grid(cfg), c["beta"], o["eps_abs"], o["eps_rel"])
    p0 = vf.d1_start_points(init["w"], init["tau_v"], dataset["a_t"])["D1-a"]
    p0[n + 4] = c["kappa"]
    lower, upper = vf.d1_bounds(n, dataset["a_t"])
    record = vf.fit_from_start(va.d1_forward, va.d1_jacobian, p0, lower, upper, x, dataset["scales"], c["beta"], "N3", dict(cfg["fit"], max_nfev=c["max_nfev"]))
    dv = np.array([va.d1_jacobian(p0, x_c)[1] for x_c in x])
    column_norms = np.linalg.norm(ro.residual_jacobian(dv, dataset["scales"], n, c["beta"]), axis=0)[n:]
    ok = record["nfev"] > 1 and record["cost"] <= record["initial_cost"] and bool(np.isfinite(record["params"]).all())
    measured = (f"τ_v^init={init['tau_v']:.3g}、status {record['status']}、nfev {record['nfev']}、njev {record['njev']}、cost {record['initial_cost']:.4e} → {record['cost']:.4e}、"
                f"optimality {record['optimality']:.2e}、q_opt {record['q_opt']:.2e}、一次最適性の基準 {record['met_first_order']}、SciPy の成功終了 {record['solver_success']}、境界 {record['at_bound']}、開始点のスカラー列のノルム {[f'{v:.2e}' for v in column_norms]}")
    return [row("N3", "x_scale='jac'：κ=1e-6 からの当てはめ", f"κ={c['kappa']:g}、β={c['beta']:g}、max_nfev={c['max_nfev']}、ftol=xtol=gtol={cfg['fit']['ftol']:g}",
                "反復が進み、cost が増えず、非有限なし", "nfev>1、最終 cost ≤ 初期 cost、非有限なし", measured, ok)]


# ---------------------------------------------------------------- N4 安定性
def numerical_matrix(step, state: np.ndarray, h: float) -> np.ndarray:
    """1 ステップ写像の、state での中心差分の行列（列 j = ∂step/∂state_j）。"""
    return np.column_stack([(step(state + h * e) - step(state - h * e)) / (2.0 * h) for e in np.eye(len(state))])


def n4a_d1_stability(cfg: dict, syn: dict) -> list:
    c = cfg["n4a"]
    errors, agreements, margins = [], [], []
    for kappa in c["kappas"]:
        for tau_v, tau_m in c["tau_pairs"]:
            analytic = vs.spectral_radius(vs.d1_base_matrix(tau_v, tau_m, c["m_rest"], c["s"], kappa))
            step = lambda state: va.d1_step(state, 0.0, tau_v, tau_m, c["m_rest"], c["s"], kappa)
            difference = vs.spectral_radius(numerical_matrix(step, np.array([0.0, c["m_rest"]]), c["step"]))
            errors.append(abs(analytic - difference))
            agreements.append((kappa < 1) == (analytic < 1) == (difference < 1))
            margins.append(abs(analytic - 1.0))
    return [row("N4a", "D1 基礎状態の ρ：解析と差分", f"κ={c['kappas']}×(τ_v,τ_m)={c['tau_pairs']}、m_rest={c['m_rest']}、s={c['s']}、h={c['step']:g}", "一致",
                f"|ρ_解析 − ρ_差分| ≤ {c['rho_tol']:g}", f"最大 {max(errors):.2e}（{len(errors)} 点）", max(errors) <= c["rho_tol"]),
            row("N4a", "D1 基礎状態：κ<1 ⇔ ρ<1", "同上", "全点で一致", "κ<1・解析の ρ<1・差分の ρ<1 が一致", f"一致 {int(sum(agreements))}／{len(agreements)}、|ρ−1| の最小 {min(margins):.2e}", all(agreements))]


def n4b_d2_linear(cfg: dict, syn: dict) -> list:
    """κ = 0（帰還を切る）の D2 の (v, r) の 2 × 2。1 ステップ写像の差分から ρ を作り、上限の式の 0.99 倍・1.01 倍で安定・不安定を見る。"""
    c = cfg["n4b"]
    outcomes, differences = [], []
    for tau_v, tau_r in c["tau_pairs"]:
        limit = vs.recovery_gain_limit(tau_v, tau_r)
        for factor in c["factors"]:
            g_r = factor * limit
            step = lambda state: va.d2_step(state, 0.0, tau_v, c["tau_m"], tau_r, c["m_rest"], c["s"], 0.0, g_r)
            full = numerical_matrix(step, np.array([0.0, c["m_rest"], 0.0]), c["step"])
            rho = vs.spectral_radius(full[np.ix_([0, 2], [0, 2])])
            outcomes.append((factor < 1) == (rho < 1))
            differences.append(abs(rho - vs.spectral_radius(vs.d2_linear_matrix(tau_v, tau_r, g_r))))
    limit_value = vs.recovery_gain_limit(*c["limit_pair"])
    return [row("N4b", "D2 線形部分：上限の 0.99 倍は安定・1.01 倍は不安定", f"(τ_v,τ_r)={c['tau_pairs']}、g_r=上限×{c['factors']}、κ=0、h={c['step']:g}", "0.99 倍は ρ<1、1.01 倍は ρ>1",
                "差分から作った 2×2 の ρ", f"一致 {int(sum(outcomes))}／{len(outcomes)}（参考：解析の 2×2 との ρ の差の最大 {max(differences):.2e}）", all(outcomes)),
            row("N4b", "D2 線形部分：上限の式の値", f"(τ_v,τ_r)={c['limit_pair']}", f"{c['limit_value']}", f"±{c['limit_tol']}", f"{limit_value:.6f}", abs(limit_value - c["limit_value"]) <= c["limit_tol"])]


def decays(step, state0: np.ndarray, base: np.ndarray, n_steps: int, threshold: float) -> tuple:
    """u = 0 で n_steps 回して、基礎状態からの偏差の最大が threshold 以下か。返り値 (減衰か, 最終の偏差, 非有限か)。"""
    state = state0.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(n_steps):
            state = step(state)
    deviation = float(np.max(np.abs(state - base)))
    return bool(deviation <= threshold), deviation, not bool(np.isfinite(deviation))


def n4c_d2_full(cfg: dict, syn: dict) -> list:
    c = cfg["n4c"]
    x, dataset, n = syn["x"], syn["d2"], syn["x"].shape[2]
    lower, upper = vf.d2_bounds(n, dataset["a_t"])
    rng = np.random.default_rng(c["seed"])
    errors, agreements, excluded, diverged, margins = [], [], 0, 0, []
    for _ in range(c["n_points"]):
        _, tau_v, tau_m, s, m_rest, _, _, tau_r = va.d2_unpack(random_point(rng, lower, upper, x))
        kappa, g_r = rng.uniform(*c["kappa_range"]), rng.uniform(*c["g_r_range"])
        analytic = vs.spectral_radius(vs.d2_base_matrix(tau_v, tau_m, tau_r, m_rest, s, kappa, g_r))
        step = lambda state: va.d2_step(state, 0.0, tau_v, tau_m, tau_r, m_rest, s, kappa, g_r)
        base = np.array([0.0, m_rest, 0.0])
        errors.append(abs(analytic - vs.spectral_radius(numerical_matrix(step, base, c["step"]))))
        decayed, deviation, nonfinite = decays(step, base + np.array([c["perturbation"], 0.0, 0.0]), base, c["n_steps"], c["decay_threshold"])
        diverged += nonfinite
        if abs(analytic - 1.0) < c["exclusion"]:
            excluded += 1
        else:
            agreements.append((analytic < 1) == decayed)
            margins.append(abs(analytic - 1.0))
    if not agreements:
        raise ValueError(f"|ρ−1| < {c['exclusion']:g} の除外で、減衰の照合に使える点が無い")
    return [row("N4c", "D2 全体の基礎状態の ρ：解析と差分", f"κ∈{c['kappa_range']}、g_r∈{c['g_r_range']}、他は範囲の乱数 {c['n_points']} 点、h={c['step']:g}", "一致",
                f"|ρ_解析 − ρ_差分| ≤ {c['rho_tol']:g}", f"最大 {max(errors):.2e}", max(errors) <= c["rho_tol"]),
            row("N4c", "D2 全体：ρ<1 ⇔ 摂動の減衰", f"v に {c['perturbation']:g}、u=0 で {c['n_steps']} ステップ、最終の偏差 ≤ {c['decay_threshold']:g} を減衰",
                "全点で一致（|ρ−1|<" + f"{c['exclusion']:g} は除く）", "ρ<1 と減衰の一致", f"一致 {int(sum(agreements))}／{len(agreements)}、除外 {excluded}、非有限に発散 {diverged}、|ρ−1| の最小 {min(margins):.2e}", all(agreements))]


def n4_stability(cfg: dict, syn: dict) -> list:
    return n4a_d1_stability(cfg, syn) + n4b_d2_linear(cfg, syn) + n4c_d2_full(cfg, syn)


# ---------------------------------------------------------------- N5 入れ子の順伝播、N6 基礎状態
def n5_nesting(cfg: dict, syn: dict) -> list:
    c = cfg["n5"]
    x, n = syn["x"], syn["x"].shape[2]
    rng = np.random.default_rng(c["seed"])
    w = unit_current_weights(rng, x)
    tau_v, tau_m, tau_r = np.exp(rng.uniform(np.log(0.01), np.log(10.0))), np.exp(rng.uniform(np.log(0.05), np.log(10.0))), np.exp(rng.uniform(np.log(0.05), np.log(30.0)))
    s, m_rest, kappa = c["s"], c["m_rest"], c["kappa"]
    d1_zero, d2_zero = va.d1_pack(w, tau_v, tau_m, s, m_rest, 0.0), va.d2_pack(w, tau_v, tau_m, s, m_rest, 0.0, 0.0, tau_r)
    d1, d2 = va.d1_pack(w, tau_v, tau_m, s, m_rest, kappa), va.d2_pack(w, tau_v, tau_m, s, m_rest, kappa, 0.0, tau_r)
    c_vs_d1 = max(np.max(np.abs(va.d1_forward(d1_zero, x_c)[0] - pv.passive_voltage(x_c @ w, tau_v))) for x_c in x)
    c_vs_d2 = max(np.max(np.abs(va.d2_forward(d2_zero, x_c)[0] - pv.passive_voltage(x_c @ w, tau_v))) for x_c in x)
    d2_vs_d1 = max(max(np.max(np.abs(a - b)) for a, b in zip(va.d2_forward(d2, x_c)[:2], va.d1_forward(d1, x_c))) for x_c in x)
    tol = c["tol"]
    return [row("N5", "入れ子：κ=0 の D1 と C の v", f"乱数の w と時定数（τ_v={tau_v:.3g}、τ_m={tau_m:.3g}）、5 濃度", "一致", f"最大差 ≤ {tol:g}", f"{c_vs_d1:.2e}", c_vs_d1 <= tol),
            row("N5", "入れ子：(κ, g_r)=(0, 0) の D2 と C の v", f"同上、τ_r={tau_r:.3g}", "一致", f"最大差 ≤ {tol:g}", f"{c_vs_d2:.2e}", c_vs_d2 <= tol),
            row("N5", "入れ子：g_r=0 の D2 と D1 の (v, m)", f"同上、κ={kappa}", "一致", f"最大差 ≤ {tol:g}", f"{d2_vs_d1:.2e}", d2_vs_d1 <= tol)]


def n6_base_state(cfg: dict, syn: dict) -> list:
    c = cfg["n6"]
    n = syn["x"].shape[2]
    x = np.zeros((c["n_frames"], n))
    rng = np.random.default_rng(c["seed"])
    worst = {"D1": 0.0, "D2": 0.0}
    for name in worst:
        forward, _, bounds, dataset = model_inputs(syn, name)
        lower, upper = bounds(n, dataset["a_t"])
        for _ in range(c["n_points"]):
            p = random_point(rng, lower, upper, syn["x"])
            states = forward(p, x)
            m_rest = p[n + 3]
            deviations = [np.abs(states[0]).max(), np.abs(states[1] - m_rest).max()] + ([np.abs(states[2]).max()] if name == "D2" else [])
            worst[name] = max(worst[name], *deviations)
    return [row("N6", f"{name} 基礎状態：u=0 で動かない", f"範囲の乱数 {c['n_points']} 点、{c['n_frames']} フレーム", "|v|、|m−m_rest|、|r| が 0", f"最大 ≤ {c['tol']:g}", f"{value:.2e}", value <= c["tol"])
            for name, value in worst.items()]


# ---------------------------------------------------------------- N7 C のリッジ、W2 の残差
def n7a_ridge_vs_least_squares(cfg: dict, syn: dict) -> list:
    """C（w だけの線形問題）の同じ残差を、リッジと least_squares で解いて比べる。"""
    c = cfg["n7a"]
    x, dataset, n = syn["x"], syn["d1"], syn["x"].shape[2]
    scales = dataset["scales"]
    x_tilde = np.array([pv.filtered_states(x_c, c["tau_v"]) for x_c in x])
    constants = dict(ftol=c["tol"], xtol=c["tol"], gtol=c["tol"])
    rows = []
    for beta in c["betas"] + c["record_only_betas"]:
        residual = lambda w: ro.residual_vector(x_tilde @ w, scales, w, beta)
        jacobian = lambda w: ro.residual_jacobian(x_tilde, scales, n, beta)
        w_ridge = ro.ridge_weights(x_tilde, scales, [beta])[0]
        result = least_squares(residual, np.zeros(n), jac=jacobian, method="trf", **constants)
        cost_ridge = 0.5 * float(np.sum(residual(w_ridge) ** 2))
        w_diff = float(np.linalg.norm(result.x - w_ridge) / np.linalg.norm(w_ridge))
        cost_diff = abs(result.cost - cost_ridge) / cost_ridge
        recorded = beta in c["record_only_betas"]
        ok = None if recorded else (w_diff <= c["w_rel_tol"] and cost_diff <= c["cost_rel_tol"])
        rows.append(row("N7a", f"C のリッジと least_squares（β={beta:g}）", f"τ_v={c['tau_v']}、ftol=xtol=gtol={c['tol']:g}", "w と cost が一致",
                        "記録のみ" if recorded else f"w の相対差 ≤ {c['w_rel_tol']:g}、cost の相対差 ≤ {c['cost_rel_tol']:g}",
                        f"w の相対差 {w_diff:.2e}、cost の相対差 {cost_diff:.2e}（status {result.status}、nfev {result.nfev}）", ok))
    return rows


def n7b_residual_definition(cfg: dict, syn: dict) -> list:
    """‖f‖² + K_T と、記録単位の式から直接計算した L_T。C のリッジ解と、D1 の乱数の点の 2 つの予測で。"""
    c = cfg["n7b"]
    x, dataset, n = syn["x"], syn["d1"], syn["x"].shape[2]
    scales, records, log10_c = dataset["scales"], dataset["records"], dataset["log10_c"]
    x_tilde = np.array([pv.filtered_states(x_c, c["tau_v"]) for x_c in x])
    w_ridge = ro.ridge_weights(x_tilde, scales, [c["beta"]])[0]
    lower, upper = vf.d1_bounds(n, dataset["a_t"])
    p = random_point(np.random.default_rng(c["seed"]), lower, upper, x)
    predictions = {"C のリッジ解": (x_tilde @ w_ridge, w_ridge),
                   "D1 の乱数の点": (np.array([va.d1_forward(p, x_c)[0] for x_c in x]), p[:n])}
    k_t = ro.record_variance_term(records, log10_c, scales)
    rows = []
    for name, (v_hat, w) in predictions.items():
        via_f = float(np.sum(ro.residual_vector(v_hat, scales, w, c["beta"]) ** 2)) + k_t
        direct = ro.loss_direct(v_hat, records, log10_c, scales, w, c["beta"])
        relative = abs(via_f - direct) / abs(direct)
        rows.append(row("N7b", f"‖f‖²+K_T と L_T（{name}）", f"β={c['beta']:g}、K_T={k_t:.4e}", "一致", f"相対差 ≤ {c['rel_tol']:g}",
                        f"‖f‖²+K_T={via_f:.10e}、L_T={direct:.10e}、相対差 {relative:.2e}", relative <= c["rel_tol"]))
    return rows


# ---------------------------------------------------------------- N8 固定点の数
def sign_changes(current: float, m_rest: float, s: float, kappa: float, g_r: float, n_grid: int) -> int:
    """細かい格子上の根の数：隣り合う格子点で F の積が負の区間の数 ＋ F = 0 の格子点の数（brentq は使わない）。"""
    _, g = va.derived(m_rest, s, kappa)
    half = vs.root_half_width(current, g, g_r)
    f = vs.fixed_point_function(np.linspace(-half, half, n_grid), current, m_rest, s, kappa, g_r)
    return int(np.sum(f[:-1] * f[1:] < 0.0) + np.sum(f == 0.0))


def integrate_d1(point: dict, v0: np.ndarray, n_steps: int) -> np.ndarray:
    """一定の I で D1 を n_steps 回して、初期値 v0 (k,)（m は m∞(v0)）からの最終の v (k,)。"""
    theta, g = va.derived(point["m_rest"], point["s"], point["kappa"])
    a_v, a_m = pv.decay(point["tau_v"]), pv.decay(point["tau_m"])
    v, m = v0.copy(), expit((v0 - theta) / point["s"])
    for _ in range(n_steps):
        v, m = va.d1_update(v, m, point["current"], a_v, a_m, theta, point["s"], g, point["m_rest"])
    return v


def integrate_d2(point: dict, v0: np.ndarray, n_steps: int) -> np.ndarray:
    """一定の I で D2 を n_steps 回して、初期値 v0 (k,)（m は m∞(v0)、r は v0）からの最終の v (k,)。"""
    theta, g = va.derived(point["m_rest"], point["s"], point["kappa"])
    a_v, a_m, a_r = pv.decay(point["tau_v"]), pv.decay(point["tau_m"]), pv.decay(point["tau_r"])
    v, m, r = v0.copy(), expit((v0 - theta) / point["s"]), v0.copy()
    for _ in range(n_steps):
        v, m, r = va.d2_update(v, m, r, point["current"], a_v, a_m, a_r, theta, point["s"], g, point["m_rest"], point["g_r"])
    return v


def trifurcation_interval(m_rest: float, s: float, kappa: float, g_r: float) -> tuple:
    """一定の I で根が 3 つになる I の区間 (I_low, I_high)。F′(v) = 0 ⇔ g σ(1 − σ)/s = 1 + g_r の 2 点での I = (1 + g_r) v − g (σ − m_rest)。
    g σ(1−σ)/s の最大（σ = 1/2）が 1 + g_r 以下なら区間は無い (None, None)。"""
    theta, g = va.derived(m_rest, s, kappa)
    q = s * (1.0 + g_r) / g
    if not q < 0.25:
        return None, None
    sigma = 0.5 + np.array([-1.0, 1.0]) * 0.5 * np.sqrt(1.0 - 4.0 * q)
    v = theta + s * np.log(sigma / (1.0 - sigma))
    currents = (1.0 + g_r) * v - g * (sigma - m_rest)
    return float(currents.min()), float(currents.max())


def d1_fixed_point_report(point: dict, c: dict) -> dict:
    """D1 の 1 点：実装の根の数、細かい格子の符号変化の数、積分した定常値が安定な根と一致したか。"""
    args = (point["current"], point["m_rest"], point["s"], point["kappa"])
    roots = vs.d1_fixed_points(*args, c["n_grid"])
    radii = vs.d1_fixed_point_radii(roots, point["tau_v"], point["tau_m"], point["m_rest"], point["s"], point["kappa"])
    half = vs.root_half_width(point["current"], va.derived(*args[1:])[1], 0.0)
    v_final = integrate_d1(point, np.linspace(-half, half, c["n_initial"]), c["n_steps"])
    return dict(count=len(roots), fine=sign_changes(*args, 0.0, c["n_fine_grid"]), matched=matches_stable(v_final, roots[radii < 1.0], c["match_tol"]),
                b=vs.monostability_index(point["m_rest"], point["kappa"]), roots=roots, radii=radii, v_final=v_final,
                interval=trifurcation_interval(point["m_rest"], point["s"], point["kappa"], 0.0))


def d2_fixed_point_report(point: dict, c: dict) -> dict:
    """D2 の 1 点：同上。"""
    args = (point["current"], point["m_rest"], point["s"], point["kappa"])
    roots = vs.d2_fixed_points(*args, point["g_r"], c["n_grid"])
    radii = vs.d2_fixed_point_radii(roots, point["tau_v"], point["tau_m"], point["tau_r"], point["m_rest"], point["s"], point["kappa"], point["g_r"])
    half = vs.root_half_width(point["current"], va.derived(*args[1:])[1], point["g_r"])
    v_final = integrate_d2(point, np.linspace(-half, half, c["n_initial"]), c["n_steps"])
    return dict(count=len(roots), fine=sign_changes(*args, point["g_r"], c["n_fine_grid"]), matched=matches_stable(v_final, roots[radii < 1.0], c["match_tol"]),
                b=vs.monostability_index(point["m_rest"], point["kappa"]), roots=roots, radii=radii, v_final=v_final,
                interval=trifurcation_interval(point["m_rest"], point["s"], point["kappa"], point["g_r"]))


def matches_stable(v_final: np.ndarray, stable_roots: np.ndarray, tol: float) -> bool:
    """全ての最終値が、安定な根のどれかと tol 以内で一致するか（安定な根が無ければ False）。"""
    if len(stable_roots) == 0:
        return False
    return bool((np.abs(v_final[:, None] - stable_roots[None, :]).min(axis=1) <= tol).all())


def fixed_point_rows(model: str, group: str, expected_count: int, reports: list, c: dict) -> list:
    counts = [r["count"] for r in reports]
    fine = [r["fine"] for r in reports]
    return [row("N8", f"{model} 固定点の数（{group}）：実装 = 細かい格子の符号変化", f"{len(reports)} 点、格子 {c['n_grid']} と {c['n_fine_grid']}", "一致", "全点で一致", f"実装 {counts}、細かい格子 {fine}", counts == fine),
            row("N8", f"{model} 固定点の数（{group}）：選んだ点の数", f"b={[round(r['b'], 3) for r in reports]}", f"全点で {expected_count}", "全点で期待の数", f"{counts}", all(k == expected_count for k in counts)),
            row("N8", f"{model} 長時間の積分の定常値（{group}）", f"{c['n_initial']} 個の初期値、{c['n_steps']} ステップ", "安定な根のどれかと一致", f"差 ≤ {c['match_tol']:g}", f"一致した点 {sum(r['matched'] for r in reports)}／{len(reports)}", all(r["matched"] for r in reports))]


def point_record(model: str, group: str, index: int, point: dict, report: dict, expected: int, rule: str) -> dict:
    """n8_points.csv の 1 行：点のパラメータ、選定規則、b、3 根の I の区間と I の区間の端からの距離、根・半径・定常値。"""
    low, high = report["interval"]
    margin = None if low is None else float(min(point["current"] - low, high - point["current"]))
    return dict(model=model, group=group, index=index, rule=rule, **{key: point.get(key) for key in
                ("tau_v", "tau_m", "tau_r", "m_rest", "s", "kappa", "g_r", "current")},
                b=report["b"], b_limit=1.0 + point.get("g_r", 0.0), i_low=low, i_high=high, margin_to_interval_edge=margin,
                expected_count=expected, count=report["count"], fine_count=report["fine"], roots=json.dumps(np.round(report["roots"], 9).tolist()),
                radii=json.dumps(np.round(report["radii"], 9).tolist()), v_final=json.dumps(np.round(report["v_final"], 9).tolist()), matched=report["matched"])


def n8_fixed_points(cfg: dict, syn: dict) -> tuple:
    """返り値 (行のリスト, {"n8_points": 点ごとの表})。点は config に手で選んだもので、選定規則は config の selection_rules。"""
    c = cfg["n8"]
    rows, records = [], []
    for group, expected in (("monostable", 1), ("trifurcation", 3)):
        for model, points, report in (("D1", c["d1_points"][group], d1_fixed_point_report), ("D2", c["d2_points"][group], d2_fixed_point_report)):
            reports = [report(point, c) for point in points]
            rows += fixed_point_rows(model, group, expected, reports, c)
            records += [point_record(model, group, i, point, r, expected, c["selection_rules"][group]) for i, (point, r) in enumerate(zip(points, reports))]
    return rows, dict(n8_points=pd.DataFrame(records))


# ---------------------------------------------------------------- N9 同値の判定
def n9_equivalence(cfg: dict, syn: dict) -> list:
    c, o = cfg["n9"], cfg["objective"]
    x, dataset, n = syn["x"], syn["d1"], syn["x"].shape[2]
    scales, records, log10_c = dataset["scales"], dataset["records"], dataset["log10_c"]
    rng = np.random.default_rng(c["seed"])
    x_tilde = np.array([pv.filtered_states(x_c, c["tau_v"]) for x_c in x])
    k_t = ro.record_variance_term(records, log10_c, scales)
    shuffled = np.array(rng.permutation(len(records)))
    same, shifted, gaps = [], [], []
    for _ in range(c["n_pairs"]):
        w = unit_current_weights(rng, x)
        v_hat = x_tilde @ w
        forward_order = ro.loss_direct(v_hat, records, log10_c, scales, w, c["beta"])
        other_order = ro.loss_direct(v_hat, records[shuffled], log10_c[shuffled], scales, w, c["beta"])
        via_f = float(np.sum(ro.residual_vector(v_hat, scales, w, c["beta"]) ** 2)) + k_t
        for other in (other_order, via_f):
            same.append(ro.equivalent(forward_order, other, o["eps_abs"], o["eps_rel"]))
            gaps.append(abs(forward_order - other) / abs(forward_order))
        shifted.append(ro.equivalent(forward_order, forward_order * (1.0 + c["relative_shift"]), o["eps_abs"], o["eps_rel"]))
    return [row("N9", "同値の判定：和の順序だけが違う同じ L_T は同値", f"{c['n_pairs']} 個の予測 × （記録の順序を替えた直接計算、‖f‖²+K_T）、ε_abs={o['eps_abs']:g}、ε_rel={o['eps_rel']:g}", "全て同値",
                "全組が同値と判定", f"同値 {int(sum(same))}／{len(same)}、相対差の最大 {max(gaps):.2e}", all(same)),
            row("N9", "同値の判定：相対差 1e-6 の組は別", f"L_T と L_T×(1+{c['relative_shift']:g})", "全て別", "全組が別と判定", f"別と判定 {int(sum(not s for s in shifted))}／{len(shifted)}", not any(shifted))]


# ---------------------------------------------------------------- N10 代表解と採用ラベル（第 5 版の規則）
def selection_case(name: str, candidates: list, expected: dict, o: dict) -> dict:
    result = vf.select_representative(candidates, o["eps_abs"], o["eps_rel"])
    ok = all(result[key] == value for key, value in expected.items())
    return row("N10", name, f"候補（名前、種類、L_T、有効、一次最適性） {[(c['name'], c['kind'], c['loss'], c['valid'], c['met']) for c in candidates]}", f"{expected}",
               "ラベル・名前・印が一致", f"{ {key: result[key] for key in expected} }", ok)


def end(name: str, loss: float, met: bool, valid: bool = True, stage: str = "first") -> dict:
    """L_T = loss の終点の候補（K_T = 0 とし、cost = loss/2 の点から作る）。"""
    return vf.end_candidate(dict(series=name, stage=stage, cost=loss / 2.0, valid=valid, met_first_order=met), 0.0)


def n10_selection(cfg: dict, syn: dict) -> list:
    o, f = cfg["objective"], cfg["fit"]
    special = vf.special_candidate
    near = 1.0 + 1e-10          # ε_rel = 1e-9 より小さい相対差
    rows = [
        selection_case("(i) 特殊解だけ有効で終点は全て未達 → 特殊解（「届かない」は判定対象外）",
                       [special("S_C", 10.0, True), end("D1-a", 5.0, False), end("D1-b", 12.0, False), end("D1-c", 7.0, False, valid=False)],
                       dict(label="special", name="S_C", not_reaching_comparable=False, not_reaching=None), o),
        selection_case("(ii) 採用候補の終点の L_T が特殊解より低い → 最適化解",
                       [special("S_C", 10.0, True), end("D1-a", 6.0, True), end("D1-b", 9.0, False)],
                       dict(label="optimized", name="D1-a", not_reaching_comparable=True, not_reaching=False), o),
        selection_case("(iii) 採用候補の終点の L_T が特殊解より高い → 特殊解＋「届かない」",
                       [special("S_C", 10.0, True), end("D1-a", 14.0, True)],
                       dict(label="special", name="S_C", not_reaching_comparable=True, not_reaching=True), o),
        selection_case("(iv) 特殊解が無効で有効・未達だけ → 未達のみ",
                       [special("S_C", 10.0, False), end("D1-a", 8.0, False), end("D1-b", 1.0, True, valid=False), end("D1-c", 6.0, False)],
                       dict(label="unmet_only", name="D1-c", not_reaching_comparable=False, not_reaching=None), o),
        selection_case("(v) 全て無効 → 無効",
                       [special("S_C", 10.0, False), end("D1-a", 8.0, False, valid=False), end("D1-b", 1.0, True, valid=False)],
                       dict(label="invalid", name=None, index=None, not_reaching_comparable=False, not_reaching=None), o),
        selection_case("(vii) 特殊解と終点が同値（終点が僅かに高い）→ 特殊解",
                       [special("S_C", 10.0, True), end("D1-a", 10.0 * near, True)], dict(label="special", name="S_C", not_reaching_comparable=True, not_reaching=False), o),
        selection_case("(vii) 特殊解と終点が同値（終点が僅かに低い）→ 特殊解",
                       [special("S_C", 10.0, True), end("D1-a", 10.0 / near, True)], dict(label="special", name="S_C", not_reaching_comparable=True, not_reaching=False), o),
        selection_case("(viii) S_C と S_D1 が同値 → S_C",
                       [special("S_C", 10.0, True), special("S_D1", 10.0 / near, True)], dict(label="special", name="S_C"), o),
        selection_case("(viii) S_D1 が先に並んでいても S_C",
                       [special("S_D1", 10.0 / near, True), special("S_C", 10.0, True)], dict(label="special", name="S_C"), o),
        selection_case("(x) 系列の第 1 段が有効・未達、継続が採用候補 → 継続の点が R に入る",
                       [special("S_C", 10.0, True), end("D1-a", 9.0, False), end("D1-a", 8.0, True, stage="continued")],
                       dict(label="optimized", name="D1-a+cont"), o),
        selection_case("(xi) 継続が無効でも、第 1 段の有効・未達の点は残る（特殊解が無効）→ 未達のみ",
                       [special("S_C", 10.0, False), end("D1-a", 9.0, False), end("D1-a", 1.0, True, valid=False, stage="continued")],
                       dict(label="unmet_only", name="D1-a"), o)]
    rows += n10_missing_d1()
    rows += n10_first_order_labels(f["tol_opt"])
    return rows


def n10_missing_d1() -> list:
    """(vi) D1 の代表解が無い → D2-a・b と S_D1 は作られず、S_C と D2-c は残る。代表解があれば全て作られる（対照）。"""
    w_c, tau_init, a_t = np.zeros(3), 0.2, 1.0
    representative = dict(p=va.d1_pack(w_c, 0.2, 0.2, 0.2, 0.25, 0.0), standard=("tau_m", "s", "m_rest"))
    without_starts, without_specials = vf.d2_start_points(None, w_c, tau_init, a_t), vf.d2_specials(None, w_c, tau_init, a_t)
    with_starts, with_specials = vf.d2_start_points(representative, w_c, tau_init, a_t), vf.d2_specials(representative, w_c, tau_init, a_t)
    ok = (sorted(without_starts) == ["D2-c"] and sorted(without_specials) == ["S_C"]
          and sorted(with_starts) == ["D2-a", "D2-b", "D2-c"] and sorted(with_specials) == ["S_C", "S_D1"])
    return [row("N10", "(vi) D1 に代表解が無い → D2-a・b と S_D1 は作られない", "代表解 None と、ある場合の対照", "開始点 {D2-c}、特殊解 {S_C}（ある場合は {D2-a, D2-b, D2-c}、{S_C, S_D1}）", "作られる名前の一致",
                f"None：{sorted(without_starts)}、{sorted(without_specials)}。ある場合：{sorted(with_starts)}、{sorted(with_specials)}", ok)]


def n10_first_order_labels(tol_opt: float) -> list:
    """(ix) 一次最適性の基準（q_opt ≤ τ_opt）と SciPy の成功終了（status ∈ {1, 2, 3, 4}）は別。継続の条件は「第 1 段・有効・未達」だけ。"""
    cases = [("status 0 で q_opt 達成", 0, 0.5 * tol_opt, 0.1, (True, False)), ("status 2 で q_opt 未達", 2, 10.0 * tol_opt, 0.1, (False, True)),
             ("status 1 で q_opt 達成", 1, 0.5 * tol_opt, 0.1, (True, True)), ("status 3、cost > 1 で optimality ≥ τ_opt でも q_opt 達成", 3, 50.0 * tol_opt, 100.0, (True, True)),
             ("status 0 で q_opt 未達", 0, 10.0 * tol_opt, 0.1, (False, False))]
    outcomes = [(vf.meets_first_order(opt, cost, tol_opt), vf.solver_success(status)) for _, status, opt, cost, _ in cases]
    points = [("第 1 段・有効・未達", dict(stage="first", valid=True, met_first_order=False), True), ("第 1 段・有効・達成", dict(stage="first", valid=True, met_first_order=True), False),
              ("第 1 段・無効・未達", dict(stage="first", valid=False, met_first_order=False), False), ("継続・有効・未達", dict(stage="continued", valid=True, met_first_order=False), False)]
    continuation = [vf.needs_continuation(p) for _, p, _ in points]
    ok = all(o == e for o, (*_, e) in zip(outcomes, cases)) and all(c == e for c, (_, _, e) in zip(continuation, points))
    return [row("N10", "(ix) 一次最適性・SciPy の成功終了・継続の条件", f"{[(name, s, o, c) for name, s, o, c, _ in cases]}；{[name for name, _, _ in points]}、tol_opt={tol_opt:g}",
                f"(met, success) {[e for *_, e in cases]}、継続 {[e for *_, e in points]}", "q_opt ≤ τ_opt と status ∈ {1,2,3,4} を別々に判定。継続は第 1 段・有効・未達だけ",
                f"(met, success) {outcomes}、継続 {continuation}", ok)]


# ---------------------------------------------------------------- 実行と保存
def run_checks(cfg: dict) -> tuple:
    """合成入力を作り、N1〜N10 を順に実行する。返り値：行のリスト、所要時間 {id: 秒}、合成入力、表 {名前: DataFrame}（N1・N8）。"""
    syn = build_synthetic(cfg)
    steps = [("N1", n1_jacobian), ("N2", n2_kappa_limit), ("N3", n3_x_scale), ("N4", n4_stability), ("N5", n5_nesting), ("N6", n6_base_state),
             ("N7a", n7a_ridge_vs_least_squares), ("N7b", n7b_residual_definition), ("N8", n8_fixed_points), ("N9", n9_equivalence), ("N10", n10_selection)]
    rows, seconds, tables = [], {}, {}
    for name, step in steps:
        started = time.perf_counter()
        output = step(cfg, syn)
        if isinstance(output, tuple):
            output, extra = output
            tables.update(extra)
        rows += output
        seconds[name] = round(time.perf_counter() - started, 1)
    return rows, seconds, syn, tables


def environment(seconds: dict) -> dict:
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                threads={k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}, seconds=seconds)


def write_nonfinite(folder: str, error: vf.NonFiniteError) -> None:
    info = dict(start=error.start, evaluation=error.evaluation, params=np.asarray(error.params).tolist(),
                concentration=error.concentration, frame=error.frame, quantity=error.quantity)
    with open(os.path.join(folder, "nonfinite.json"), "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)


def report_text(cfg: dict, rows: list, syn: dict, seconds: dict) -> str:
    n_fail = sum(r["合否"] == "不合格" for r in rows)
    n_pass = sum(r["合否"] == "合格" for r in rows)
    u, k = cfg["upstream"], cfg["known_d1"]
    lines = ["# D1・D2 の実装の数値照合 N1〜N10（合成入力）", "",
             "実データは読まない。設計は docs/v_record_cv_design.md（第 2 版）8 節。判定基準は config に事前に書いた値で、合否に合わせて緩めていない。", "",
             "## 条件",
             f"- 上流：single_reservoir、seed {u['seed']}、{u['n']} ノード、密度 {u['density']}、ρ_W {u['spectral_radius']}、input_scale {u['input_scale']}、α {u['alpha']}。濃度 {u['log10_concentrations']}。",
             f"- 既知のパラメータ：τ_v {k['tau_v']}、τ_m {k['tau_m']}、s {k['s']}、m_rest {k['m_rest']}、κ {k['kappa']}（D2 は g_r {cfg['known_d2_extra']['g_r']}、τ_r {cfg['known_d2_extra']['tau_r']}）。"
             f"w は seed {cfg['w_seed']} の正規乱数を、I の窓 W での RMS（全濃度をまとめて）が 1 になるように尺度を合わせたもの。",
             f"- 合成の記録：濃度ごとに {cfg['records_per_concentration']} 本、雑音 SD = {cfg['noise_fraction']} × 出力の窓 W での RMS（全 600 フレーム、seed {cfg['noise_seed']}）、基準補正。",
             f"- A_T（D1 の合成記録）{syn['d1']['a_t']:.4g}、s/A_T = {k['s'] / syn['d1']['a_t']:.3f}。D2 の合成記録の A_T {syn['d2']['a_t']:.4g}。"
             f"分母の警告（D1）{syn['d1']['scales']['warnings']}、（D2）{syn['d2']['scales']['warnings']}"
             f"（W2 を算出できない理由：D1 {syn['d1']['scales']['w2_note']}、D2 {syn['d2']['scales']['w2_note']}）。",
             f"- 所要時間（秒）：{seconds}。", "",
             "## 結果", f"合格 {n_pass}、不合格 {n_fail}、記録のみ {sum(r['合否'] == '記録のみ' for r in rows)}（全 {len(rows)} 行）。", "",
             "| id | 項目 | 基準 | 実測値 | 合否 |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['項目']} | {r['基準']} | {r['実測値']} | {r['合否']} |".replace("\n", " ") for r in rows]
    lines += ["", "## 何を支持し、何を支持しないか",
              "- 合格した項目は、この合成入力・この点の集合で、解析ヤコビ行列・安定性の式・入れ子・固定点の数・同値の判定・代表解の規則が、設計草案の式どおりに実装されていることを支持する。",
              "- 実データでの当てはめの収束、時間、予測の良さは支持しない。点の集合は有限（乱数の点と選んだ点）で、全ての範囲の点での正しさを保証しない。",
              "- 不合格・記録のみの項目は、実装を直すか基準を決め直すかの判断材料であり、基準は緩めていない。",
              "- N1 の w の座標は箱が無いので、範囲の端の検査は無い（点ごとに unit_current_weights の乱数）。",
              f"- N1 の正式の判定は h = {cfg['n1']['rel_step']:g} の行だけ（基準は変えていない）。N1-刻み の行は、同じ点・同じ列を h = {cfg['n1']['step_scan']} で照合した記録で、"
              "列ごとに通った刻みを選ぶ方式ではない。列ごとの値は n1_step_scan.csv、どれかの刻みで基準を超えた列の推移は n1_step_trend.csv。"
              "刻み依存は原因を判断する証拠の 1 つで、それだけで解析ヤコビ行列の正しさを示すものではない。",
              "- N1 の差分を取る座標は、当てはめと同じ座標（w、log τ_v、log τ_m、log s、m_rest、κ、g_r、log τ_r）。摂動量は h_j = h·max(1, |p_j|)、分母は 2 h_j。",
              "- N8 の点は config に手で選んだもの。選定規則と、点ごとの b・3 根の I の区間・区間の端からの距離・根・半径・定常値は n8_points.csv。",
              "- N4c の発散した点は非有限のまま「減衰でない」と数える（値を置き換えない）。"]
    return "\n".join(lines) + "\n"


def save(folder: str, config_path: str, cfg: dict, rows: list, syn: dict, seconds: dict, tables: dict) -> None:
    pd.DataFrame(rows).to_csv(os.path.join(folder, "checks.csv"), index=False)
    for name, table in tables.items():
        table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(cfg, rows, syn, seconds))
    files = CODE_FILES + [config_path]
    pd.DataFrame(dict(file=files, sha256=[data.file_sha256(path) for path in files])).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    with open(os.path.join(folder, "environment.json"), "w") as f:
        json.dump(environment(seconds), f, indent=1, ensure_ascii=False)


def main(config_path: str) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    with run_folder("voltage_numeric_checks", "合成入力での数値照合 N1〜N10") as folder:
        try:
            rows, seconds, syn, tables = run_checks(cfg)
        except vf.NonFiniteError as error:
            write_nonfinite(folder, error)
            raise
        save(folder, config_path, cfg, rows, syn, seconds, tables)
        print(folder)
    return 1 if any(r["合否"] == "不合格" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
