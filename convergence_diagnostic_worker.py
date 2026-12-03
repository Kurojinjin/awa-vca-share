"""収束条件を満たさなかった原因の診断（ワーカー）。convergence_diagnostic.py が起動し、外から 300 秒で止める。

対象：時間測定 191127 の上流の点 0（α 0.3、input_scale 0.3）、β = 1e-2 の D1-a と D2-a の 2 件だけ（この順）。
191127 は完全な終点を保存していないので、2 件を元の条件（voltage_fit.fit_from_start、ftol = xtol = gtol = 1e-8、max_nfev 200）で再現し、
記録した cost・nfev・njev・status と一致するか確かめる。一致しなければ記録して止める（継続しない）。
D2-a の開始点は D1 の代表解から作る。191127 では収束した終点が無く、R = {S_C} なので、代表解は規則上 S_C に決まる（D1-b・D1-c は再計算しない）。
継続：再現した終点から、診断用の設定 ftol = None、xtol = None、gtol = 1e-8、x_scale = "jac"、max_nfev = 400 で least_squares を呼ぶ。
    呼び出しは fit_from_start と同じ（trf、箱の制約、解析ヤコビ行列）で、残差とヤコビ行列は voltage_fit.make_residual・make_jacobian をそのまま使う。
    途中の推移を取るため、残差・ヤコビ行列の評価ごとに events.jsonl へ 1 行ずつ書く（ラッパーは値を変えない）。
正式の推定・収束の規則は変えない。収束判定の比 optimality / max(1, cost) は、正式の tol_opt = 1e-6 と比べて記録するだけ。
使い方（監視側が呼ぶ）：python convergence_diagnostic_worker.py <config> <plan.json> <events.jsonl> <出力フォルダ> <t0>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time

import numpy as np
from scipy.optimize import least_squares

import record_cv_timing_worker as rw
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf
from awa_vca.record_cv_objective import residual_jacobian


# ---------------------------------------------------------------- 量
def scaled_gradient(g: np.ndarray, p: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """trf の optimality の中身 g·v（Coleman–Li の scaling、scipy.optimize._lsq.common.CL_scaling_vector と同じ式）。
    v_i = u_i − p_i（g_i < 0 で上限が有限）、p_i − l_i（g_i > 0 で下限が有限）、それ以外 1。"""
    v = np.ones_like(p)
    upper_side = (g < 0) & np.isfinite(upper)
    lower_side = (g > 0) & np.isfinite(lower)
    v[upper_side] = upper[upper_side] - p[upper_side]
    v[lower_side] = p[lower_side] - lower[lower_side]
    return g * v


def point_state(name: str, p: np.ndarray, x: np.ndarray, scales: dict, beta: float, lower: np.ndarray, upper: np.ndarray, forward, jacobian) -> dict:
    """点 p の cost、勾配と scaled 勾配の最大の座標、ヤコビ行列の列ノルム（w の列とスカラーの列）、範囲の中の位置、予測。"""
    n = x.shape[2]
    f = vf.make_residual(forward, x, scales, beta, name, dict(evaluation=-1))(p)
    j = vf.make_jacobian(jacobian, x, scales, beta, name, dict(evaluation=0))(p)
    g = j.T @ f
    scaled = scaled_gradient(g, p, lower, upper)
    norms = np.linalg.norm(j, axis=0)
    names = [f"w{i}" for i in range(n)] + list(va.SCALAR_NAMES[:len(p) - n])
    top = np.argsort(-np.abs(scaled))[:6]
    return dict(cost=0.5 * float(f @ f), optimality_from_gradient=float(np.max(np.abs(scaled))),
                top_scaled_gradient=[dict(coordinate=names[i], scaled=float(scaled[i]), gradient=float(g[i])) for i in top],
                column_norm_w=dict(min=float(norms[:n].min()), max=float(norms[:n].max())),
                column_norm_scalar={names[i]: float(norms[i]) for i in range(n, len(p))},
                column_norm_all=dict(min=float(norms.min()), max=float(norms.max())),
                position={names[i]: float(z) for i, z in zip(range(n, len(p)), vf.range_position(p, lower, upper, n))},
                natural=natural(p, n))


def natural(p: np.ndarray, n: int) -> dict:
    """スカラー座標の自然な値（τ・s は exp）。"""
    values = {}
    for i, name in enumerate(va.SCALAR_NAMES[:len(p) - n]):
        values[name] = float(np.exp(p[n + i])) if name in ("tau_v", "tau_m", "s", "tau_r") else float(p[n + i])
    return values


def predictions(forward, p: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.array([forward(p, x_c)[0] for x_c in x])


def prediction_change(forward, p_start: np.ndarray, p_end: np.ndarray, x: np.ndarray, a_t: float) -> dict:
    """学習側の予測 v̂ (C, 600) の変化：濃度ごとの窓 W の max|Δv̂| と RMS(Δv̂)、A_T に対する比。"""
    delta = predictions(forward, p_end, x)[:, 200:] - predictions(forward, p_start, x)[:, 200:]
    return dict(max_abs=np.abs(delta).max(axis=1).tolist(), rms=np.sqrt(np.mean(delta ** 2, axis=1)).tolist(),
                max_abs_over_a_t=float(np.abs(delta).max() / a_t), a_t=a_t)


# ---------------------------------------------------------------- 作業
def model_functions(model: str) -> tuple:
    if model == "D1":
        return va.d1_forward, va.d1_jacobian, vf.d1_bounds, vf.d1_validity
    if model == "D2":
        return va.d2_forward, va.d2_jacobian, vf.d2_bounds, vf.d2_validity
    raise ValueError(model)


def start_point(model: str, start: str, state: dict) -> np.ndarray:
    init, a_t = state["init"][(0, state["beta"])], state["a_t"]
    if model == "D1":
        return vf.d1_start_points(init["w"], init["tau_v"], a_t)[start]
    special = state["d1_specials"][(0, state["beta"])]["S_C"]
    representative = dict(p=special["p"], standard=special["standard"])        # 191127 の D1 の代表解（特殊解 S_C）
    return vf.d2_start_points(representative, init["w"], init["tau_v"], a_t)[start]


def run_reproduce(task: dict, cfg: dict, state: dict, folder: str) -> dict:
    """元の条件で再現し、191127 の記録と比べる。一致しなければ ValueError（継続しない）。"""
    forward, jacobian, bounds, validity = model_functions(task["model"])
    x, n = state["x"][0], state["x"][0].shape[2]
    lower, upper = bounds(n, state["a_t"])
    p0 = start_point(task["model"], task["start"], state)
    record = vf.fit_from_start(forward, jacobian, p0, lower, upper, x, state["scales"], state["beta"], task["start"], dict(cfg["original_fit"]))
    expected = cfg["recorded"][task["start"]]
    same = (record["nfev"] == expected["nfev"] and record["njev"] == expected["njev"] and record["status"] == expected["status"]
            and abs(record["cost"] - expected["cost"]) <= 1e-12 * abs(expected["cost"]))
    np.save(os.path.join(folder, f"endpoint_{task['start']}_original.npy"), record["params"])
    state.setdefault("end", {})[task["start"]] = record["params"]
    result = dict(cost=record["cost"], nfev=record["nfev"], njev=record["njev"], status=record["status"], optimality=record["optimality"],
                  ratio=record["optimality"] / max(1.0, record["cost"]), converged=record["converged"], recorded=expected, reproduced=same,
                  valid=validity(record["params"], x, state["scales"], state["a_t"], task["start"])["valid"])
    if not same:
        raise ValueError(f"{task['start']} の再現が 191127 の記録と違う: {result}")
    return result


def run_continue(task: dict, cfg: dict, state: dict, folder: str, events_path: str, t0: float) -> dict:
    """再現した終点から、診断用の設定で継続する。評価ごとに events に推移を書く。"""
    forward, jacobian, bounds, validity = model_functions(task["model"])
    x, n, scales, beta = state["x"][0], state["x"][0].shape[2], state["scales"], state["beta"]
    lower, upper = bounds(n, state["a_t"])
    p_start = state["end"][task["start"]]
    counter = dict(evaluation=-1)
    residual = vf.make_residual(forward, x, scales, beta, task["start"] + "+diag", counter)
    jac = vf.make_jacobian(jacobian, x, scales, beta, task["start"] + "+diag", counter)

    def logged_residual(p):
        f = residual(p)
        rw.emit(events_path, dict(event="eval", task=task["id"], evaluation=counter["evaluation"], cost=0.5 * float(f @ f), since_t0=time.time() - t0))
        return f

    def logged_jacobian(p):
        j = jac(p)
        norms = np.linalg.norm(j, axis=0)
        rw.emit(events_path, dict(event="jac", task=task["id"], evaluation=counter["evaluation"], column_norm_min=float(norms.min()),
                                  column_norm_max=float(norms.max()), scalars=natural(p, n), since_t0=time.time() - t0))
        return j

    before = point_state(task["start"], p_start, x, scales, beta, lower, upper, forward, jacobian)
    d = cfg["diagnostic_fit"]
    result = least_squares(logged_residual, p_start, jac=logged_jacobian, bounds=(lower, upper), method="trf", x_scale="jac",
                           ftol=d["ftol"], xtol=d["xtol"], gtol=d["gtol"], max_nfev=d["max_nfev"])
    np.save(os.path.join(folder, f"endpoint_{task['start']}_continued.npy"), result.x)
    after = point_state(task["start"], result.x, x, scales, beta, lower, upper, forward, jacobian)
    names = list(va.SCALAR_NAMES[:len(p_start) - n])
    return dict(status=int(result.status), message=str(result.message), nfev=int(result.nfev), njev=int(result.njev),
                cost_start=before["cost"], cost_end=float(result.cost), optimality_end=float(result.optimality),
                ratio_end=float(result.optimality) / max(1.0, float(result.cost)), tol_opt=cfg["original_fit"]["tol_opt"],
                converged_by_formal_rule=vf.is_converged(int(result.status), float(result.optimality), float(result.cost), cfg["original_fit"]["tol_opt"]),
                active_mask={name: int(result.active_mask[n + i]) for i, name in enumerate(names)}, active_w=int(np.count_nonzero(result.active_mask[:n])),
                w_change_relative=float(np.linalg.norm(result.x[:n] - p_start[:n]) / np.linalg.norm(p_start[:n])),
                before=before, after=after, prediction_change=prediction_change(forward, p_start, result.x, x, state["a_t"]),
                valid=validity(result.x, x, scales, state["a_t"], task["start"])["valid"])


# ---------------------------------------------------------------- 実行
def main(config_path: str, plan_path: str, events_path: str, folder: str, t0: float) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    with open(cfg["base_config"]) as f:
        base = json.load(f)
    with open(plan_path) as f:
        plan = json.load(f)
    rw.emit(events_path, dict(event="worker_ready", since_t0=time.time() - t0, **rw.memory()))
    state = dict(beta=cfg["beta"])
    for task in plan:
        rw.emit(events_path, dict(event="start", task=task["id"], since_t0=time.time() - t0))
        started = time.perf_counter()
        try:
            if task["kind"] == "reproduce":
                result = run_reproduce(task, cfg, state, folder)
            elif task["kind"] == "continue":
                result = run_continue(task, cfg, state, folder, events_path, t0)
            else:
                result = rw.RUNNERS[task["kind"]](dict(task, point=0, beta=cfg["beta"]), base, state)
        except vf.NonFiniteError as error:
            rw.emit(events_path, rw.nonfinite_record(task, error, t0))
            raise
        rw.emit(events_path, dict(event="end", task=task["id"], seconds=time.perf_counter() - started, since_t0=time.time() - t0, result=result, **rw.memory()))
    rw.emit(events_path, dict(event="worker_done", since_t0=time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])))
