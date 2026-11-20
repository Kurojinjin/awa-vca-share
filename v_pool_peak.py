"""段階 A の current の Sobol の点の集合で、両目標（R_end・A_end）の LOCO を解き、山の量を記録する（計画：docs/v_pool_peak_plan.md 第 2 版）。

使い方（リポジトリの根から）:
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nohup /data/opt/conda_envs/awa_vca_tpe/bin/python -u v_pool_peak.py --workers 10 > v_pool_peak_run.log 2>&1 &
    監視：grep -c 進捗 v_pool_peak_run.log ／ tail -3 v_pool_peak_run.log
    停止：kill <PID>（途中の結果は保存されない。やり直しは同じコマンド）

点：current の 5 構造の反復 1 の Sobol 1,024 点（計 5,120）と、段階 A の current の代表候補 5 件。行列 seed は選択用 10 個。
各点・各 β（35）・各目標で、seed で平均した量を保存する：
  nrmse (F, B, T)、予測の山の高さ・時刻 (F, C, B, T)（F = 外した濃度、C = 予測した濃度。C = F が外した濃度、それ以外は学習側の当てはめ）、
  山の高さの seed 間 SD (F, C, B, T)、外した濃度の窓の RMS の比（予測 / 目標）(F, B, T)。
集約と図は v_pool_peak_collect.py。
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import v_aligned_target as at
import v_metrics as vm
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import STRUCTURES, readout_states

SEARCH = vsa.SEARCH
SERIES = "current"
REP = 1
CONC = at.CONC
TARGETS = ["R_end", "A_end"]

DATA = {}       # 各プロセスで 1 回だけ作る：記録の和・目標・窓・β・a_floor


# ---------------------------------------------------------------- 入力
def load_points() -> list:
    """Sobol の点（構造ごとの反復 1、1,024 点）と代表候補 5 件。各点：id・構造・由来・params・z（代表候補は None）・段階 A の J。"""
    points = []
    for structure in vsa.STRUCTURES:
        path = os.path.join(SEARCH, "streams", f"{SERIES}_{structure}_rep{REP}_sobol", "evaluations.jsonl")
        rows = [json.loads(line) for line in open(path)]
        if len(rows) != 1024 or any(r["structure"] != structure or r["method"] != "sobol" for r in rows):
            raise ValueError(f"Sobol の記録が想定と違う: {path}")
        points += [dict(structure=structure, source="sobol", trial=r["trial"], params=r["params"], z=r["z"], j_stage_a=r["j"]) for r in rows]
    for cand in vsa.candidates():
        if cand["series"] == SERIES:
            points.append(dict(structure=cand["structure"], source="representative", trial=cand["trial"], params=cand["params"], z=None,
                               j_stage_a=cand["j"]))
    for i, p in enumerate(points):
        p["id"] = i
    return points


def prepare() -> dict:
    """記録の和と目標（両目標）、窓の終わり、β、a_floor、選択用 seed。"""
    plan = vsa.load_plan_checked()
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(float(plan["a_floor"]), voltage, log10_c)
    records = {c: vm.baseline_correct(voltage)[log10_c == c] for c in CONC}
    counts = {c: len(records[c]) for c in CONC}
    aligned = {c: at.shifted(records[c], at.median_shifts(records[c])) for c in CONC}
    t_end = min(at.valid_range(aligned[c])[1] for c in CONC)
    if t_end != 549:
        raise ValueError(f"T_end が前の解析（549）と違う: {t_end}")
    sums = {c: np.stack([records[c].sum(0), aligned[c].sum(0)]) for c in CONC}        # (T, 600)
    return dict(sums=sums, counts=counts, targets={c: sums[c] / counts[c] for c in CONC}, t_end=t_end,
                betas=list(plan["betas"]), a_floor=float(plan["a_floor"]), seeds=plan["selection_seeds"], diagnostic_seeds=plan["rescore_seeds"])


# ---------------------------------------------------------------- 1 点
def fold_weights(states: dict, sums: dict, counts: dict, rows: slice, held: float, betas: list) -> np.ndarray:
    """held を外した読み出し w (B, NV, T)。学習は残り 3 濃度の rows の行（design_matrix と同じ √n の重み）。"""
    rest = [c for c in CONC if c != held]
    z = np.vstack([np.sqrt(counts[c]) * states[c][rows] for c in rest])
    y = np.vstack([(sums[c][:, rows] / np.sqrt(counts[c])).T for c in rest])
    if not np.isfinite(y).all():
        raise ValueError("学習の目標に有限でない値がある")
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    uy = u.T @ y
    return np.stack([vt.T @ ((s / (s ** 2 + beta))[:, None] * uy) for beta in betas])


def evaluate(point: dict, seeds: list, data: dict) -> dict:
    """1 点の量（seed で平均）。"""
    kind, n_nodes = STRUCTURES[point["structure"]]
    t_end, rows = data["t_end"], slice(200, data["t_end"] + 1)
    nb, nf = len(data["betas"]), len(CONC)
    nrmse = np.empty((len(seeds), nf, nb, 2))
    rms_ratio = np.empty((len(seeds), nf, nb, 2))
    peak = np.empty((len(seeds), nf, nf, nb, 2))
    peak_time = np.empty((len(seeds), nf, nf, nb, 2))
    for s, seed in enumerate(seeds):
        states = readout_states(kind, n_nodes, point["params"], seed, CONC)
        for f, held in enumerate(CONC):
            w = fold_weights(states, data["sums"], data["counts"], rows, held, data["betas"])
            for k, c in enumerate(CONC):
                pred = np.einsum("tn,bnp->btp", states[c], w)                       # (B, 600, T)
                window = pred[:, at.PEAK]
                peak[s, f, k] = window.max(axis=1)
                peak_time[s, f, k] = (at.PEAK.start + window.argmax(axis=1)) / vm.FS
                if c == held:
                    scores = at.fold_scores(pred, data["targets"][c], t_end, data["a_floor"])
                    nrmse[s, f] = scores["nrmse"]
                    rms_ratio[s, f] = np.sqrt(np.mean(pred[:, 200:t_end + 1] ** 2, axis=1)) / np.sqrt(np.mean(data["targets"][c][:, 200:t_end + 1] ** 2, axis=1))[None]
    return dict(id=point["id"], nrmse=nrmse.mean(0), rms_ratio=rms_ratio.mean(0), peak=peak.mean(0), peak_sd=peak.std(0, ddof=1),
                peak_time=peak_time.mean(0))


def stage_a_j(point: dict, data: dict) -> float:
    """段階 A と同じ（窓 200〜599、600 行で学習、そろえない目標）J_N(β*)。記録の j との照合用。"""
    kind, n_nodes = STRUCTURES[point["structure"]]
    raw = {c: data["sums"][c][:1] for c in CONC}
    nrmse = np.empty((len(data["seeds"]), len(CONC), len(data["betas"])))
    for s, seed in enumerate(data["seeds"]):
        states = readout_states(kind, n_nodes, point["params"], seed, CONC)
        for f, held in enumerate(CONC):
            pred = at.fold_predictions(states, raw, data["counts"], slice(0, 600), held, data["betas"])
            nrmse[s, f] = at.fold_scores(pred, data["targets"][held][:1], 599, data["a_floor"])["nrmse"][:, 0]
    return float(nrmse.mean(axis=(0, 1)).min())


def check_points(points: list, data: dict, n: int = 3) -> list:
    """Sobol の点のうち先頭 n 件（構造ごと）で、段階 A の記録の j を再現するか（相対差 1e-10）。"""
    rows = []
    for structure in vsa.STRUCTURES:
        for p in [q for q in points if q["structure"] == structure and q["source"] == "sobol"][:n]:
            j = stage_a_j(p, data)
            rel = abs(j - p["j_stage_a"]) / p["j_stage_a"]
            rows.append(dict(id=p["id"], structure=structure, trial=p["trial"], j=j, j_recorded=p["j_stage_a"], rel_diff=rel))
            if rel > 1e-10:
                raise ValueError(f"段階 A の j を再現しない: {structure} trial {p['trial']} {j} / {p['j_stage_a']}")
    return rows


def _init():
    DATA.update(prepare())


def _work(point: dict) -> dict:
    return evaluate(point, DATA["seeds"], DATA)


# ---------------------------------------------------------------- 本体
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    points = load_points()
    data = prepare()
    checks = check_points(points, data)
    print(f"段階 A の j の照合 OK（{len(checks)} 点、最大相対差 {max(r['rel_diff'] for r in checks):.1e}）", flush=True)
    with run_folder("v_pool_peak", "段階 A の current の Sobol の点の集合での、両目標の LOCO と山の量（新しい提案なし、選択用 seed 10）") as folder:
        json.dump(dict(points=[{k: v for k, v in p.items()} for p in points], checks=checks, t_end=data["t_end"], betas=data["betas"],
                       seeds=data["seeds"], targets=TARGETS, concentrations=CONC, plan="docs/v_pool_peak_plan.md 第 2 版"),
                  open(os.path.join(folder, "points.json"), "w"), indent=1)
        results, start = [], time.time()
        with Pool(args.workers, initializer=_init) as pool:
            for i, r in enumerate(pool.imap_unordered(_work, points, chunksize=4)):
                results.append(r)
                if (i + 1) % 100 == 0 or i + 1 == len(points):
                    print(f"進捗 {i + 1}/{len(points)}（{time.time() - start:.0f} s）", flush=True)
        results.sort(key=lambda r: r["id"])
        if [r["id"] for r in results] != list(range(len(points))):
            raise ValueError("結果の点の番号が欠けている")
        np.savez_compressed(os.path.join(folder, "pool.npz"), **{k: np.stack([r[k] for r in results]) for k in results[0]})
        print(folder, flush=True)


if __name__ == "__main__":
    main()
