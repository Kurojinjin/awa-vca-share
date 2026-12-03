"""時間測定のワーカー（record_cv_timing.py が起動し、外から 300 秒で止める）。作業の一覧 plan.json を上から順に実行する。

各作業の前に start、後に end の行を events.jsonl へ 1 行ずつ追記する（書くたびに flush）。end の行に、作業の時間（perf_counter）・
測定開始からの経過（壁時計、監視側の t0 から）・結果・メモリ（/proc/self/status の VmRSS と VmHWM、kB）を入れる。
非有限値（voltage_fit.NonFiniteError）が出たら、位置を nonfinite の行に書いてから例外で止まる。

読むデータ：data/recordings.csv の対応表と、config の pair_ids の 32 ペアの V の列だけ（CSV は usecols で該当の列だけを読む）。
Ca の列と、他の記録の列は読まない。検証・外側評価の誤差は計算しない。学習の目的関数は、当てはめと D1 の代表解（D2 の開始点の材料）のためだけに計算する。
使い方（監視側が呼ぶ）：python record_cv_timing_worker.py <config> <plan.json> <events.jsonl> <t0（壁時計の秒）>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import resource
import sys
import time

import numpy as np
import pandas as pd

import v_metrics as vm
from awa_vca import data, single_reservoir
from awa_vca import passive_voltage as pv
from awa_vca import record_cv_objective as ro
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf


# ---------------------------------------------------------------- 記録
def memory() -> dict:
    """VmRSS・VmHWM（/proc/self/status、kB）と ru_maxrss（getrusage、Linux では kB）。"""
    fields = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                fields[key] = int(value.split()[0])
    return dict(vm_rss_kb=fields["VmRSS"], vm_hwm_kb=fields["VmHWM"], ru_maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def emit(path: str, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------- データ
def select_pairs(table: pd.DataFrame, pairs: dict) -> list:
    """濃度の順に、名前の昇順の recording_id を 1 つの Generator の permutation で並べ替え、先頭から counts 本。"""
    rng = np.random.default_rng(pairs["seed"])
    ids = []
    for c, k in zip(pairs["log10_concentrations"], pairs["counts"]):
        pool = sorted(table[table.log10_concentration == c].recording_id)
        if len(pool) < k:
            raise ValueError(f"濃度 {c} の記録 {len(pool)} 本 < {k}")
        ids += [pool[i] for i in rng.permutation(len(pool))[:k]]
    return ids


def read_voltage(table: pd.DataFrame, ids: list) -> tuple:
    """ids の V の列だけを読む。返り値：y′ (records, 600) %ΔF/F0（基準補正済み）、log10_c (records,)、読んだ列 {file: [列]}。"""
    rows = table.set_index("recording_id").loc[ids]
    columns = {path: sorted({int(c) for c in group.v_column}) for path, group in rows.groupby("v_file")}
    values = {}
    for path, cols in columns.items():
        frame = pd.read_csv(path, header=None, usecols=cols)
        if frame.shape[0] != data.N_FRAMES or not np.isfinite(frame.values).all():
            raise ValueError(f"{path} の列 {cols}：フレーム数 {frame.shape[0]} か非有限値")
        values[path] = frame
    voltage = np.array([values[path][int(col)].to_numpy(float) for path, col in zip(rows.v_file, rows.v_column)])
    return vm.baseline_correct(data.to_percent(voltage)), rows.log10_concentration.to_numpy(float), columns


# ---------------------------------------------------------------- 作業
def run_load_data(task: dict, cfg: dict, state: dict) -> dict:
    table = data.load_recordings(cfg["recordings"])
    ids = select_pairs(table, cfg["pairs"])
    if ids != cfg["pairs"]["pair_ids"]:
        raise ValueError("seed で選び直した pair_ids が config の一覧と違う")
    records, log10_c, columns = read_voltage(table, ids)
    o = cfg["objective"]
    scales = ro.denominators(records, log10_c, cfg["pairs"]["log10_concentrations"], o["w2_coefficient"], o["w3_ratio"])
    state.update(records=records, log10_c=log10_c, scales=scales, a_t=ro.amplitude_scale(scales), k_t=ro.record_variance_term(records, log10_c, scales))
    return dict(n_records=len(ids), n_by_concentration=scales["n"].tolist(), columns_read={k: v for k, v in columns.items()},
                warnings=scales["warnings"], w2_note=scales["w2_note"])


def run_upstream(task: dict, cfg: dict, state: dict) -> dict:
    u = cfg["upstream"]
    point = u["points"][task["point"]]
    matrices = single_reservoir.make_matrices(u["matrix_seed"], u["n"], u["density"], u["spectral_radius"], point["input_scale"])
    x = np.array([single_reservoir.run(matrices, data.stimulus(c), point["alpha"]) for c in cfg["pairs"]["log10_concentrations"]])
    state.setdefault("x", {})[task["point"]] = x
    return dict(shape=list(x.shape), alpha=point["alpha"], input_scale=point["input_scale"])


def tau_grid(cfg: dict) -> np.ndarray:
    g = cfg["c_grid"]
    return np.geomspace(g["tau_low"], g["tau_high"], g["n_tau"])


def run_c_grid(task: dict, cfg: dict, state: dict) -> dict:
    """C のリッジ：G_v の 9 点の各 τ_v で x̃ を作り、35 点の β を 1 回の SVD で解く（時間だけ。誤差は計算しない）。"""
    g = cfg["c_grid"]
    betas = list(np.geomspace(g["beta_low"], g["beta_high"], g["n_beta"]))
    x = state["x"][task["point"]]
    for tau in tau_grid(cfg):
        x_tilde = np.array([pv.filtered_states(x_c, tau) for x_c in x])
        ro.ridge_weights(x_tilde, state["scales"], betas)
    return dict(n_tau=g["n_tau"], n_beta=g["n_beta"])


def run_c_init(task: dict, cfg: dict, state: dict) -> dict:
    o = cfg["objective"]
    init = ro.passive_initial(state["x"][task["point"]], state["scales"], tau_grid(cfg), task["beta"], o["eps_abs"], o["eps_rel"])
    state.setdefault("init", {})[key(task)] = init
    return dict(tau_v_init=init["tau_v"], grid_index=init["index"])


def key(task: dict) -> tuple:
    return task["point"], task["beta"]


def point_summary(point: dict) -> dict:
    """系列の 1 つの点の要約（events に書く）。"""
    return dict(stage=point["stage"], status=point["status"], message=point["message"], nfev=point["nfev"], njev=point["njev"], seconds=point["seconds"],
                optimality=point["optimality"], cost=point["cost"], initial_cost=point["initial_cost"], q_opt=point["q_opt"],
                met_first_order=point["met_first_order"], solver_success=point["solver_success"], old_rule_converged=point["old_rule_converged"],
                valid=point["valid"], adopted=point["adopted"], max_abs_v=point["max_abs_v"], radius=point["radius"], at_bound=point["at_bound"],
                start_on_bound=point["start_on_bound"], solver_warning_count=point["solver_warning_count"], solver_warnings=point["solver_warnings"],
                settings=point["settings"], scipy_version=point["scipy_version"])


def series_summary(points: list) -> dict:
    """系列の要約：点ごとの記録と、平たい列（第 1 段 *_first、継続 *_cont）。"""
    out = dict(points=[point_summary(p) for p in points], continued=len(points) == 2,
               adopted_stage=next((p["stage"] for p in points if p["adopted"]), None))
    for point in points:
        suffix = "first" if point["stage"] == "first" else "cont"
        for k in ("status", "nfev", "njev", "seconds", "q_opt", "met_first_order", "solver_success", "valid", "solver_warning_count"):
            out[f"{k}_{suffix}"] = point[k]
    return out


def special_summary(record: dict) -> dict:
    return {k: record[k] for k in ("name", "cost", "valid", "max_abs_v", "radius", "met_first_order", "solver_success", "first_order_judgement", "source")}


def run_d1_special(task: dict, cfg: dict, state: dict) -> dict:
    x, init, a_t = state["x"][task["point"]], state["init"][key(task)], state["a_t"]
    special = vf.d1_special(init["w"], init["tau_v"], a_t)["S_C"]
    cost = vf.cost_of(va.d1_forward, special["p"], x, state["scales"], task["beta"], "S_C")
    check = vf.d1_validity(special["p"], x, state["scales"], a_t, "S_C")
    source = dict(origin="C の初期解", tau_v_init=init["tau_v"], grid_index=init["index"], standard=list(special["standard"]))
    record = vf.special_record("S_C", special, cost, check, source)
    state.setdefault("d1_specials", {})[key(task)] = dict(S_C=record)
    return special_summary(record)


def run_d1_fit(task: dict, cfg: dict, state: dict) -> dict:
    x, init, a_t, n = state["x"][task["point"]], state["init"][key(task)], state["a_t"], state["x"][task["point"]].shape[2]
    p0 = vf.d1_start_points(init["w"], init["tau_v"], a_t)[task["start"]]
    lower, upper = vf.d1_bounds(n, a_t)
    points = vf.fit_series(va.d1_forward, va.d1_jacobian, vf.d1_validity, p0, lower, upper, x, state["scales"], a_t, task["beta"], task["start"], cfg["fit"])
    state.setdefault("d1_fits", {}).setdefault(key(task), {})[task["start"]] = points
    return series_summary(points)


def candidates_of(specials: dict, fits: dict, k_t: float) -> tuple:
    """候補（特殊解、開始点の順に系列の点）と、全ての点のリスト。"""
    points = [p for series in fits.values() for p in series]
    candidates = [vf.special_candidate(name, vf.loss_from_cost(s["cost"], k_t), s["valid"]) for name, s in specials.items()]
    candidates += [vf.end_candidate(p, k_t) for p in points]
    return candidates, points


def selection_summary(selection: dict, sensitivity: dict) -> dict:
    return dict(label=selection["label"], name=selection["name"], not_reaching_comparable=selection["not_reaching_comparable"],
                not_reaching=selection["not_reaching"], sensitivity_name=sensitivity["name"])


def run_d1_select(task: dict, cfg: dict, state: dict) -> dict:
    """D1 の代表解。D2 へ渡すのは label が special か optimized のときだけ（vf.d2_representative_input）。"""
    o = cfg["objective"]
    specials, fits = state["d1_specials"][key(task)], state["d1_fits"][key(task)]
    candidates, points = candidates_of(specials, fits, state["k_t"])
    selection = vf.select_representative(candidates, o["eps_abs"], o["eps_rel"])
    sensitivity = vf.sensitivity_representative(candidates, o["eps_abs"], o["eps_rel"])
    representative = vf.d2_representative_input(selection, candidates, specials, points)
    state.setdefault("d1_rep", {})[key(task)] = representative
    state.setdefault("d1_rep_name", {})[key(task)] = dict(name=selection["name"], label=selection["label"])
    return dict(selection_summary(selection, sensitivity), passed_to_d2=representative is not None)


def run_d2_special(task: dict, cfg: dict, state: dict) -> dict:
    x, init, a_t = state["x"][task["point"]], state["init"][key(task)], state["a_t"]
    specials = vf.d2_specials(state["d1_rep"][key(task)], init["w"], init["tau_v"], a_t)
    out, saved = [], {}
    for name, special in specials.items():
        cost = vf.cost_of(va.d2_forward, special["p"], x, state["scales"], task["beta"], name)
        check = vf.d2_validity(special["p"], x, state["scales"], a_t, name)
        source = (dict(origin="C の初期解", tau_v_init=init["tau_v"], standard=list(special["standard"])) if name == "S_C"
                  else dict(origin="D1 の代表解", d1_representative=state["d1_rep_name"][key(task)], standard=list(special["standard"])))
        saved[name] = vf.special_record(name, special, cost, check, source)
        out.append(special_summary(saved[name]))
    state.setdefault("d2_specials", {})[key(task)] = saved
    return dict(specials=out)


def run_d2_fit(task: dict, cfg: dict, state: dict) -> dict:
    x, init, a_t, n = state["x"][task["point"]], state["init"][key(task)], state["a_t"], state["x"][task["point"]].shape[2]
    starts = vf.d2_start_points(state["d1_rep"][key(task)], init["w"], init["tau_v"], a_t)
    if task["start"] not in starts:
        return dict(omitted="D1 に D2 へ渡す代表解が無い（設計草案 6.2 節）")
    lower, upper = vf.d2_bounds(n, a_t)
    points = vf.fit_series(va.d2_forward, va.d2_jacobian, vf.d2_validity, starts[task["start"]], lower, upper, x, state["scales"], a_t,
                           task["beta"], task["start"], cfg["fit"])
    state.setdefault("d2_fits", {}).setdefault(key(task), {})[task["start"]] = points
    return series_summary(points)


def run_d2_select(task: dict, cfg: dict, state: dict) -> dict:
    o = cfg["objective"]
    candidates, _ = candidates_of(state["d2_specials"][key(task)], state.get("d2_fits", {}).get(key(task), {}), state["k_t"])
    return selection_summary(vf.select_representative(candidates, o["eps_abs"], o["eps_rel"]), vf.sensitivity_representative(candidates, o["eps_abs"], o["eps_rel"]))


RUNNERS = dict(load_data=run_load_data, upstream=run_upstream, c_grid=run_c_grid, c_init=run_c_init, d1_special=run_d1_special,
               d1_fit=run_d1_fit, d1_select=run_d1_select, d2_special=run_d2_special, d2_fit=run_d2_fit, d2_select=run_d2_select)


# ---------------------------------------------------------------- 実行
def nonfinite_record(task: dict, error: vf.NonFiniteError, t0: float) -> dict:
    return dict(event="nonfinite", task=task["id"], since_t0=time.time() - t0, start=error.start, evaluation=error.evaluation,
                concentration=error.concentration, frame=error.frame, quantity=error.quantity)


def main(config_path: str, plan_path: str, events_path: str, t0: float) -> int:
    with open(config_path) as f:
        cfg = json.load(f)
    with open(plan_path) as f:
        plan = json.load(f)
    emit(events_path, dict(event="worker_ready", since_t0=time.time() - t0, pid=os.getpid(), **memory()))
    state = {}
    for task in plan:
        emit(events_path, dict(event="start", task=task["id"], since_t0=time.time() - t0))
        started = time.perf_counter()
        try:
            result = RUNNERS[task["kind"]](task, cfg, state)
        except vf.NonFiniteError as error:
            emit(events_path, nonfinite_record(task, error, t0))
            raise
        emit(events_path, dict(event="end", task=task["id"], seconds=time.perf_counter() - started, since_t0=time.time() - t0, result=result, **memory()))
    emit(events_path, dict(event="worker_done", since_t0=time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])))
