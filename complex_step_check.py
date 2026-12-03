"""N1 の残る 1 列と対照列の、複素ステップ微分による独立照合（診断用。合成入力だけ）。

本体（awa_vca/voltage_amplification.py、passive_voltage.py）は複素数を通さないので、この診断の中に順伝播の写しを置く。
写しの変更は次の 3 つだけで、式は本体と同じ。解析ヤコビ行列と感度の漸化式は、参照の計算に使わない。
    1. decay：float() に変換せず、型を保つ。正の値の検査は実部で行う。
    2. 順伝播の状態の配列の型を np.result_type(p, x) にする（本体は float64）。
    3. expit・logit を、複素数でも計算できる式 1/(1 + e^{−z})、log(m/(1 − m)) にする。
座標の展開（d1_unpack・d2_unpack）と残差（record_cv_objective.residual_vector）は本体の関数をそのまま使う（複素数で問題の無い演算だけ）。

    δ_j = h·max(1, |p_j|)，  J_cs,j = Im f(p + i δ_j e_j) / δ_j（分母は実際の摂動量 δ_j = Im(p_j + i δ_j)）
主参照 h_main、他の刻みは照合用。小さい列は ‖主参照‖ < small_norm で固定し、判定は旧 N1 の基準（相対 rel_tol、小さい列は絶対 abs_tol）。
    解析列と主参照、主参照と他の各刻みの参照を別々に判定する。分類は jacobian_richardson_check と同じ 3 つ。列ごとに刻みを選ばない。
事前照合：全対象点で、実数の入力と虚部 0 の複素入力について、写しの v と残差 f（罰則の行を含む）を本体と比べる。
    max|差| ≤ copy_tol·max|本体の値|（虚部 0 の入力では、虚部の max|·| も同じ基準）。満たさなければ copy_match.csv を保存して止める。
非有限値が出たら nonfinite.json を保存して止める。

出力（新しい結果フォルダ）：copy_match.csv、columns.csv、checks.csv、copy_diff.txt、REPORT.md、code_sha256.csv、environment.json。
使い方：python complex_step_check.py configs/complex_step_check.json
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import difflib
import inspect
import json
import sys

import numpy as np
import pandas as pd

import jacobian_richardson_check as jr
import voltage_numeric_checks as vnc
from awa_vca import data
from awa_vca import passive_voltage as pv
from awa_vca import record_cv_objective as ro
from awa_vca import voltage_amplification as va
from awa_vca.check_folder import run_folder

CODE_FILES = ["complex_step_check.py", "jacobian_richardson_check.py", "voltage_numeric_checks.py", "awa_vca/voltage_amplification.py",
              "awa_vca/passive_voltage.py", "awa_vca/record_cv_objective.py", "awa_vca/voltage_fit.py"]


class CopyMismatchError(ValueError):
    """写しが本体と一致しない。"""


class ComplexPathError(ValueError):
    """複素入力の経路に非有限値が出た。"""


# ---------------------------------------------------------------- 診断用の写し（複素対応）
def decay_copy(tau):
    """a_τ = exp(−Δt/τ)。本体との違い：float() に変換せず型を保つ。検査は実部。"""
    if not (np.isfinite(tau) and np.real(tau) > 0):
        raise ValueError(f"τ は正の有限値: {tau}")
    return np.exp(-pv.DT / tau)


def expit_copy(z):
    """σ(z) = 1/(1 + e^{−z})（本体は scipy.special.expit）。"""
    return 1.0 / (1.0 + np.exp(-z))


def logit_copy(m):
    """logit(m) = log(m/(1 − m))（本体は scipy.special.logit）。"""
    return np.log(m / (1.0 - m))


def derived_copy(m_rest, s, kappa) -> tuple:
    """θ = −s·logit(m_rest)，g = κ s / (m_rest (1 − m_rest))。"""
    return -s * logit_copy(m_rest), kappa * s / (m_rest * (1.0 - m_rest))


def d1_update_copy(v, m, current, a_v, a_m, theta, s, g, m_rest) -> tuple:
    m_new = a_m * m + (1.0 - a_m) * expit_copy((v - theta) / s)
    v_new = a_v * v + (1.0 - a_v) * (current + g * (m_new - m_rest))
    return v_new, m_new


def d2_update_copy(v, m, r, current, a_v, a_m, a_r, theta, s, g, m_rest, g_r) -> tuple:
    m_new = a_m * m + (1.0 - a_m) * expit_copy((v - theta) / s)
    r_new = a_r * r + (1.0 - a_r) * v
    v_new = a_v * v + (1.0 - a_v) * (current + g * (m_new - m_rest) - g_r * r_new)
    return v_new, m_new, r_new


def d1_forward_copy(p: np.ndarray, x: np.ndarray) -> tuple:
    """p (n + 5,)（実数か複素数）、x (T, n) → (v (T,), m (T,))。型は np.result_type(p, x)。"""
    w, tau_v, tau_m, s, m_rest, kappa = va.d1_unpack(p)
    theta, g = derived_copy(m_rest, s, kappa)
    a_v, a_m = decay_copy(tau_v), decay_copy(tau_m)
    current = x @ w
    dtype = np.result_type(p, x)
    v, m = np.empty(len(x), dtype=dtype), np.empty(len(x), dtype=dtype)
    v_k, m_k = 0.0, m_rest
    for k in range(len(x)):
        v_k, m_k = d1_update_copy(v_k, m_k, current[k], a_v, a_m, theta, s, g, m_rest)
        v[k], m[k] = v_k, m_k
    return v, m


def d2_forward_copy(p: np.ndarray, x: np.ndarray) -> tuple:
    """p (n + 7,)（実数か複素数）、x (T, n) → (v (T,), m (T,), r (T,))。"""
    w, tau_v, tau_m, s, m_rest, kappa, g_r, tau_r = va.d2_unpack(p)
    theta, g = derived_copy(m_rest, s, kappa)
    a_v, a_m, a_r = decay_copy(tau_v), decay_copy(tau_m), decay_copy(tau_r)
    current = x @ w
    dtype = np.result_type(p, x)
    v, m, r = np.empty(len(x), dtype=dtype), np.empty(len(x), dtype=dtype), np.empty(len(x), dtype=dtype)
    v_k, m_k, r_k = 0.0, m_rest, 0.0
    for k in range(len(x)):
        v_k, m_k, r_k = d2_update_copy(v_k, m_k, r_k, current[k], a_v, a_m, a_r, theta, s, g, m_rest, g_r)
        v[k], m[k], r[k] = v_k, m_k, r_k
    return v, m, r


COPY_PAIRS = [(pv.decay, decay_copy), (va.derived, derived_copy), (va.d1_update, d1_update_copy), (va.d2_update, d2_update_copy),
              (va.d1_forward, d1_forward_copy), (va.d2_forward, d2_forward_copy)]


def copy_diff() -> str:
    """本体の関数と写しの、ソースの差分（unified diff）。expit・logit は本体では scipy の関数なので、差分の中の呼び出しで見る。"""
    parts = []
    for body, copy in COPY_PAIRS:
        a, b = inspect.getsource(body).splitlines(), inspect.getsource(copy).splitlines()
        parts += list(difflib.unified_diff(a, b, f"{body.__module__}.{body.__name__}", f"complex_step_check.{copy.__name__}", lineterm=""))
        parts.append("")
    return "\n".join(parts) + "\n"


def forward_pair(name: str) -> tuple:
    """(本体の順伝播, 写しの順伝播)。"""
    if name == "D1":
        return va.d1_forward, d1_forward_copy
    if name == "D2":
        return va.d2_forward, d2_forward_copy
    raise ValueError(name)


# ---------------------------------------------------------------- 事前照合
def predictions(forward, p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """v (C, 600)。"""
    return np.array([forward(p, x_c)[0] for x_c in x])


def match_rows(name: str, label: str, p: np.ndarray, x: np.ndarray, scales: dict, betas: list, tol: float) -> list:
    """写しと本体の v と f の比較（実数の入力、虚部 0 の複素入力）。"""
    body, copy = forward_pair(name)
    n = x.shape[2]
    v_body = predictions(body, p, x)
    rows = []
    for kind, q in (("実数", p), ("虚部 0 の複素", p.astype(complex))):
        v_copy = predictions(copy, q, x)
        quantities = [("v", v_body, v_copy)] + [(f"f（β={beta:g}）", ro.residual_vector(v_body, scales, p[:n], beta), ro.residual_vector(v_copy, scales, q[:n], beta))
                                                for beta in betas]
        for quantity, reference, value in quantities:
            scale = float(np.max(np.abs(reference)))
            difference = float(np.max(np.abs(np.real(value) - reference)))
            imaginary = float(np.max(np.abs(np.imag(value))))
            allowed = tol * scale
            rows.append(dict(model=name, point=label, input=kind, quantity=quantity, max_abs_body=scale, max_abs_difference=difference,
                             relative_difference=difference / scale, max_abs_imaginary=imaginary, allowed=allowed,
                             finite=bool(np.isfinite(value).all()), passed=bool(np.isfinite(value).all() and difference <= allowed and imaginary <= allowed)))
    return rows


# ---------------------------------------------------------------- 複素ステップ
def complex_step_column(name: str, p: np.ndarray, j: int, h: float, x: np.ndarray, scales: dict, betas: list) -> dict:
    """J_cs,j = Im f(p + i δ_j e_j)/δ_j（β ごと (rows,)）。δ_j = h·max(1, |p_j|)、分母は Im(p_j + i δ_j)。"""
    _, copy = forward_pair(name)
    n = x.shape[2]
    q = p.astype(complex)
    q[j] += 1j * (h * max(1.0, abs(p[j])))
    delta = float(np.imag(q[j]))
    v = predictions(copy, q, x)
    if not np.isfinite(v).all():
        raise ComplexPathError(f"{name}、列 {j}、h={h:g}：複素入力の v に非有限値")
    columns = {beta: np.imag(ro.residual_vector(v, scales, q[:n], beta)) / delta for beta in betas}
    return dict(columns=columns, delta=delta, nominal=h * max(1.0, abs(p[j])))


def target_rows(name: str, label: str, p: np.ndarray, coordinates: list, syn: dict, base: dict, steps: list, h_main: float) -> list:
    """1 点の対象列ごと・β ごとの記録。"""
    c = base["n1"]
    _, jacobian, _, dataset = vnc.model_inputs(syn, name)
    x, n, scales = syn["x"], syn["x"].shape[2], dataset["scales"]
    names = [vnc.coordinate_name(j, n) for j in range(len(p))]
    dv = np.array([jacobian(p, x_c)[1] for x_c in x])
    rows = []
    for coordinate in coordinates:
        j = names.index(coordinate)
        references = {h: complex_step_column(name, p, j, h, x, scales, c["betas"]) for h in steps}
        for beta in c["betas"]:
            analytic = ro.residual_jacobian(dv, scales, n, beta)[:, j:j + 1]
            main = references[h_main]["columns"][beta][:, None]
            main_norm = np.linalg.norm(main, axis=0)
            small = main_norm < c["small_norm"]
            record = dict(model=name, beta=beta, point=label, column=j, coordinate=coordinate, p=float(p[j]),
                          norm_analytic=float(np.linalg.norm(analytic)), norm_main=float(main_norm[0]), small=bool(small[0]))
            versus_analytic = jr.judged_error(analytic, main, main_norm, small, c["rel_tol"], c["abs_tol"])
            record.update(analytic_abs_error=float(versus_analytic["error"][0]), analytic_rel_error=float(versus_analytic["relative"][0]),
                          analytic_passed=bool(versus_analytic["passed"][0]))
            reference_passed = True
            for h in steps:
                record[f"h@{h:g}"], record[f"delta@{h:g}"], record[f"delta_nominal@{h:g}"] = h, references[h]["delta"], references[h]["nominal"]
                if h == h_main:
                    continue
                other = references[h]["columns"][beta][:, None]
                versus = jr.judged_error(other, main, main_norm, small, c["rel_tol"], c["abs_tol"])
                record.update({f"reference_abs_error@{h:g}": float(versus["error"][0]), f"reference_rel_error@{h:g}": float(versus["relative"][0]),
                               f"reference_passed@{h:g}": bool(versus["passed"][0])})
                reference_passed &= bool(versus["passed"][0])
            record["reference_passed"] = reference_passed
            record["category"] = str(jr.classify(np.array([record["analytic_passed"]]), np.array([reference_passed]))[0])
            rows.append(record)
    return rows


# ---------------------------------------------------------------- 実行
def target_points(cfg: dict, base: dict, syn: dict) -> list:
    """config の対象 [(モデル, 点の名前, p, [座標])]。点は旧 N1 と同じ（vnc.jacobian_points）。"""
    grouped = {}
    for target in cfg["targets"]:
        grouped.setdefault((target["model"], target["point"]), []).append(target["coordinate"])
    points = []
    for (name, label), coordinates in grouped.items():
        labels, values = vnc.jacobian_points(base, syn, name)
        points.append((name, label, values[labels.index(label)], coordinates))
    return points


def summary_rows(table: pd.DataFrame, cfg: dict, base: dict) -> list:
    c = base["n1"]
    return [dict(model=r["model"], beta=r["beta"], point=r["point"], coordinate=r["coordinate"], role=role_of(cfg, r),
                 主参照=f"h={cfg['h_main']:g}", 基準=f"相対 {c['rel_tol']:g}、‖主参照‖<{c['small_norm']:g} の列は絶対 {c['abs_tol']:g}",
                 norm_main=r["norm_main"], analytic_rel_error=r["analytic_rel_error"], analytic_passed=r["analytic_passed"],
                 reference_rel_error_max=max(r[f"reference_rel_error@{h:g}"] for h in cfg["steps"] if h != cfg["h_main"]),
                 reference_passed=r["reference_passed"], category=r["category"]) for r in table.to_dict("records")]


def role_of(cfg: dict, r: dict) -> str:
    return next(t["role"] for t in cfg["targets"] if (t["model"], t["point"], t["coordinate"]) == (r["model"], r["point"], r["coordinate"]))


def report_text(cfg: dict, base: dict, match: pd.DataFrame, summary: list) -> str:
    c = base["n1"]
    lines = ["# N1 の残る 1 列と対照列の、複素ステップ微分による独立照合（合成入力）", "",
             "診断用の記録で、正式の N1 の判定・手順を変えない。本体コード・正式の config・モデル式・解析ヤコビ行列は変えていない。実データは読まない。", "",
             "## 条件",
             f"- 合成入力と点は旧 N1 と同じ（`{cfg['base_config']}`、voltage_numeric_checks の関数）。β = {c['betas']}。",
             f"- δ_j = h·max(1, |p_j|)、J_cs,j = Im f(p + i δ_j e_j)/δ_j（分母は実際の摂動量）。h = {cfg['steps']}、主参照は h = {cfg['h_main']:g}。",
             f"- 判定は旧 N1 の基準：相対 {c['rel_tol']:g}、‖主参照‖ < {c['small_norm']:g} の列は絶対 {c['abs_tol']:g}。解析列と主参照、主参照と他の各刻みを別々に判定した。列ごとに刻みを選ばない。",
             "- 分類：参照同士（主参照と他の 2 刻みのどちらか）が基準外 → 数値参照未確定。参照同士が基準内で解析列が基準外 → 解析列との不一致。両方が基準内 → 整合。",
             "- 写し：本体との違いは copy_diff.txt（型を保つ decay、配列の型、複素対応の expit・logit 相当式の 3 つ）。解析ヤコビ行列と感度の漸化式は参照の計算に使っていない。", "",
             "## 写しの事前照合",
             f"基準：max|差| ≤ {cfg['copy_tol']:g}·max|本体の値|（虚部 0 の入力では、虚部の max|·| も同じ基準）。",
             f"合格 {int(match['passed'].sum())}／{len(match)}。差の相対の最大 {match['relative_difference'].max():.2e}、虚部の最大 {match['max_abs_imaginary'].max():.2e}。", "",
             "## 列ごとの結果", "",
             "| モデル | β | 点 | 座標 | 役割 | ‖主参照‖ | 解析と主参照（相対） | 参照同士（相対の最大） | 分類 |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['beta']:g} | {r['point']} | {r['coordinate']} | {r['role']} | {r['norm_main']:.3e} | {r['analytic_rel_error']:.2e} | "
              f"{r['reference_rel_error_max']:.2e} | {r['category']} |" for r in summary]
    lines += ["", "## 何を支持し、何を支持しないか",
              "- 整合の列は、この合成入力・この点で、解析ヤコビ行列の列が、差分の丸め・打ち切り誤差を含まない独立の参照と基準内で一致したことを支持する。",
              "- 参照は本体ではなく写しの微分で、写しが実数の入力で本体と一致すること（事前照合）が前提。対象は事前に固定した少数の列だけで、全列・全範囲の正しさは示さない。",
              "- 正式の N1 の手順（参照の計算法）を変えるかどうかは、この結果を見て利用者が判断する。"]
    return "\n".join(lines) + "\n"


def save_hashes(folder: str, config_path: str, cfg: dict) -> None:
    files = CODE_FILES + [config_path, cfg["base_config"]]
    pd.DataFrame(dict(file=files, sha256=[data.file_sha256(path) for path in files])).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)


def run(folder: str, config_path: str, cfg: dict, base: dict) -> None:
    """事前照合 → 複素ステップ → 保存。事前照合の不一致・非有限値は、記録を保存してから例外で止める。"""
    save_hashes(folder, config_path, cfg)
    with open(os.path.join(folder, "copy_diff.txt"), "w") as f:
        f.write(copy_diff())
    syn = vnc.build_synthetic(base)
    points = target_points(cfg, base, syn)
    match = pd.DataFrame([row for name, label, p, _ in points
                          for row in match_rows(name, label, p, syn["x"], vnc.model_inputs(syn, name)[3]["scales"], base["n1"]["betas"], cfg["copy_tol"])])
    match.to_csv(os.path.join(folder, "copy_match.csv"), index=False)
    if not match["passed"].all():
        raise CopyMismatchError(f"写しが本体と一致しない：\n{match[~match['passed']].to_string()}")
    try:
        table = pd.DataFrame([row for name, label, p, coordinates in points
                              for row in target_rows(name, label, p, coordinates, syn, base, cfg["steps"], cfg["h_main"])])
    except ComplexPathError as error:
        with open(os.path.join(folder, "nonfinite.json"), "w") as f:
            json.dump(dict(error=str(error)), f, ensure_ascii=False)
        raise
    table.to_csv(os.path.join(folder, "columns.csv"), index=False)
    summary = summary_rows(table, cfg, base)
    pd.DataFrame(summary).to_csv(os.path.join(folder, "checks.csv"), index=False)
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(cfg, base, match, summary))
    with open(os.path.join(folder, "environment.json"), "w") as f:
        json.dump(vnc.environment({}), f, indent=1, ensure_ascii=False)


def main(config_path: str) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    with open(cfg["base_config"]) as f:
        base = json.load(f)
    if cfg["h_main"] not in cfg["steps"]:
        raise ValueError(f"主参照の刻み {cfg['h_main']} が steps {cfg['steps']} に無い")
    with run_folder("complex_step_check", "N1 の残る 1 列と対照列の複素ステップ微分による独立照合") as folder:
        run(folder, config_path, cfg, base)
        print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
