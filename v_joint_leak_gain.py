"""既存の同時探索の点（段階 A の Sobol）への、in-sample と seed ごとの 10⁻⁶ のピーク診断の追加（計画：docs/v_joint_leak_gain_plan.md）。

使い方（リポジトリの根から）:
    試走（主が Bash で実行。各系列・構造の先頭 N 点）:
        /data/opt/conda_envs/awa_vca_tpe/bin/python -u v_joint_leak_gain.py --workers 16 --trial 2
    本計算（利用者が実行）:
        nohup /data/opt/conda_envs/awa_vca_tpe/bin/python -u v_joint_leak_gain.py --workers 16 > logs/v_joint_leak_gain.log 2>&1 &
    再開（中断したとき。保存済みの塊を飛ばす）:
        nohup /data/opt/conda_envs/awa_vca_tpe/bin/python -u v_joint_leak_gain.py --workers 16 --resume results/YYYY-MM-DD/v_joint_leak_gain/HHMMSS > logs/v_joint_leak_gain.log 2>&1 &

点：current と wide の 5 構造 × 反復 1 の Sobol 1,024 点（計 10,240）と、current の代表候補 5 件。行列 seed は選択用 10 個、β は 35 点。
目標：R_end（学習の行と窓は 200〜549、そろえない目標）。方式：in-sample（4 濃度）と 4 fold の LOCO。
保存（点 × seed × β、float32）：in-sample の 4 濃度の N0・10⁻⁶ の山・df、外した濃度の N0（4 fold）、10⁻⁶ を外した fold の山・df・数値異常の印。
照合（本計算の前に。外れたら止める）：代表候補を 051654 と、current の点の一部を v_pool_peak と、段階 A の J を current・wide の各構造 3 点と。
BLAS は各プロセスで 1 スレッドに固定する。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
import resource
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import v_aligned_target as at
import v_beta_tradeoff as bt
import v_metrics as vm
import v_pool_peak as vp
import v_search as vs
import v_stage_a_waveforms as vsa
from awa_vca.check_folder import run_folder
from awa_vca.nested_selection import STRUCTURES, readout_states

SEARCH = vsa.SEARCH
SERIES = ["current", "wide"]
REP = 1
CONC = bt.CONC
FOCAL = -6.0
I6 = CONC.index(FOCAL)
ROWS, WINDOW_END = bt.TARGETS["R_end"]
CHUNK = 16
SOURCE_051654 = "results/2026-11-19/v_beta_tradeoff/051654"
POOL = "results/2026-11-18/v_pool_peak/033605"
CHECK_RTOL = 1e-8
POOL_MIN_BETA_INDEX = 20
STAGE_A_N = 3
CODE = ["v_joint_leak_gain.py", "v_beta_tradeoff.py", "v_pool_peak.py", "v_aligned_target.py", "awa_vca/nested_selection.py",
        "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/train.py"]

DATA = {}


# ---------------------------------------------------------------- 入力
def load_points() -> list:
    """Sobol の点（系列 × 構造の反復 1、各 1,024 点）と current の代表候補 5 件。各点：id・系列・構造・由来・trial・params・段階 A の J。"""
    points = []
    for series in SERIES:
        for structure in vsa.STRUCTURES:
            path = os.path.join(SEARCH, "streams", f"{series}_{structure}_rep{REP}_sobol", "evaluations.jsonl")
            rows = [json.loads(line) for line in open(path)]
            if len(rows) != 1024 or any(r["structure"] != structure or r["method"] != "sobol" for r in rows):
                raise ValueError(f"Sobol の記録が想定と違う: {path}")
            points += [dict(series=series, structure=structure, source="sobol", trial=r["trial"], params=r["params"], j_stage_a=r["j"])
                       for r in rows]
    for cand in vsa.candidates():
        if cand["series"] == "current":
            points.append(dict(series="current", structure=cand["structure"], source="representative", trial=cand["trial"],
                               params=cand["params"], j_stage_a=cand["j"]))
    for i, p in enumerate(points):
        p["id"] = i
    return points


def prepare() -> dict:
    plan = vsa.load_plan_checked()
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(float(plan["a_floor"]), voltage, log10_c)
    corrected = vm.baseline_correct(voltage)
    return dict(corrected=corrected, log10_c=log10_c, targets={c: corrected[log10_c == c].mean(0) for c in CONC},
                betas=list(plan["betas"]), a_floor=float(plan["a_floor"]), seeds=plan["selection_seeds"])


# ---------------------------------------------------------------- 1 点
def n0(pred: np.ndarray, target: np.ndarray, a_floor: float) -> np.ndarray:
    """pred (600, B) → N0 (B,)。"""
    return at.fold_scores(pred.T[:, :, None], target[None], WINDOW_END, a_floor)["nrmse"][:, 0]


def evaluate(point: dict, data: dict) -> dict:
    """1 点の量。各 (seeds, B) か (seeds, B, 4)。"""
    kind, n_nodes = STRUCTURES[point["structure"]]
    betas, seeds, a_floor = data["betas"], data["seeds"], data["a_floor"]
    shape = (len(seeds), len(betas))
    out = dict(ins_n0=np.empty(shape + (4,)), ins_peak6=np.empty(shape), ins_df=np.empty(shape), held_n0=np.empty(shape + (4,)),
               held_peak6=np.empty(shape), held_df6=np.empty(shape), held_nonfinite6=np.empty(shape, dtype=bool))
    for s, seed in enumerate(seeds):
        states = readout_states(kind, n_nodes, point["params"], seed, CONC)
        w, df = bt.fit(states, data["corrected"], data["log10_c"], ROWS, CONC, betas)
        for k, c in enumerate(CONC):
            pred = states[c] @ w.T                                                 # (600, B)
            out["ins_n0"][s, :, k] = n0(pred, data["targets"][c], a_floor)
            if c == FOCAL:
                out["ins_peak6"][s] = pred[at.PEAK].max(axis=0)
        out["ins_df"][s] = df
        for k, held in enumerate(CONC):
            w, df = bt.fit(states, data["corrected"], data["log10_c"], ROWS, [c for c in CONC if c != held], betas)
            pred = states[held] @ w.T
            out["held_n0"][s, :, k] = n0(pred, data["targets"][held], a_floor)
            if held == FOCAL:
                out["held_peak6"][s] = pred[at.PEAK].max(axis=0)
                out["held_df6"][s] = df
                out["held_nonfinite6"][s] = ~np.isfinite(pred).all(axis=0)
    return out


def _init():
    DATA.update(prepare())


def _evaluate(point: dict) -> dict:
    return evaluate(point, DATA)


def _stage_a(point: dict) -> float:
    if "pool_data" not in DATA:
        DATA["pool_data"] = vp.prepare()
    return vp.stage_a_j(point, DATA["pool_data"])


def _work_chunk(task: tuple) -> tuple:
    """1 塊を計算して保存する。返り値：(塊の番号, 秒, 最大メモリ [MB])。"""
    index, chunk, folder = task
    start = time.time()
    results = [evaluate(p, DATA) for p in chunk]
    arrays = {k: np.stack([r[k] for r in results]).astype(np.float32 if k != "held_nonfinite6" else bool) for k in results[0]}
    path = os.path.join(folder, "chunks", f"chunk_{index:04d}.npz")
    np.savez_compressed(path + ".tmp.npz", ids=np.array([p["id"] for p in chunk]), **arrays)
    os.replace(path + ".tmp.npz", path)
    return index, time.time() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------- 照合（本計算の前）
def check_representatives(points: list, data: dict, pool) -> pd.DataFrame:
    """代表候補 5 件の全 β を、051654 の long_table（R_end・current）と照合する。"""
    src = pd.read_csv(os.path.join(SOURCE_051654, "long_table.csv"))
    src = src[(src.target == "R_end") & (src.series == "current")]
    rows = []
    reps = [q for q in points if q["source"] == "representative"]
    for p, r in zip(reps, pool.map(_evaluate, reps)):
        for s, seed in enumerate(data["seeds"]):
            part = src[(src.structure == p["structure"]) & (src.seed == seed)]
            for k, c in enumerate(CONC):
                ins = part[(part.scheme == "insample") & (part.log10_c == c)].sort_values("beta_index").n0.values
                held = part[(part.scheme == f"held{c:+.0f}") & (part.log10_c == c)].sort_values("beta_index").n0.values
                rows.append(dict(structure=p["structure"], seed=seed, log10_c=c, quantity="n0",
                                 rel_ins=float(np.max(np.abs(r["ins_n0"][s, :, k] - ins) / ins)),
                                 rel_held=float(np.max(np.abs(r["held_n0"][s, :, k] - held) / held))))
            ins_peak = part[(part.scheme == "insample") & (part.log10_c == FOCAL)].sort_values("beta_index").peak.values
            held_peak = part[(part.scheme == "held-6") & (part.log10_c == FOCAL)].sort_values("beta_index").peak.values
            rows.append(dict(structure=p["structure"], seed=seed, log10_c=FOCAL, quantity="peak",
                             rel_ins=float(np.max(np.abs(r["ins_peak6"][s] - ins_peak) / np.abs(ins_peak))),
                             rel_held=float(np.max(np.abs(r["held_peak6"][s] - held_peak) / np.abs(held_peak)))))
    table = pd.DataFrame(rows)
    worst = float(table[["rel_ins", "rel_held"]].max().max())
    if worst > CHECK_RTOL:
        raise ValueError(f"代表候補が 051654 を再現しない: {worst}")
    return table


def check_pool(points: list, n: int, workers) -> pd.DataFrame:
    """current の Sobol の点（構造ごとに先頭 n 点）の、10⁻⁶ を外した fold の山の seed 平均を、v_pool_peak（R_end）と照合する（格子の番号 ≥ 20）。"""
    pool = np.load(os.path.join(POOL, "pool.npz"))
    pool_points = json.load(open(os.path.join(POOL, "points.json")))["points"]
    index = {(q["structure"], q["source"], q["trial"]): q["id"] for q in pool_points}
    rows = []
    chosen = [p for structure in vsa.STRUCTURES
              for p in [q for q in points if q["series"] == "current" and q["structure"] == structure and q["source"] == "sobol"][:n]]
    for p, r in zip(chosen, workers.map(_evaluate, chosen)):
        mine = r["held_peak6"].mean(axis=0)[POOL_MIN_BETA_INDEX:]
        saved = pool["peak"][index[(p["structure"], "sobol", p["trial"])], I6, I6, POOL_MIN_BETA_INDEX:, 0]
        rows.append(dict(structure=p["structure"], trial=p["trial"], rel=float(np.max(np.abs(mine - saved) / np.abs(saved)))))
    table = pd.DataFrame(rows)
    if table.rel.max() > CHECK_RTOL:
        raise ValueError(f"v_pool_peak の山を再現しない: {table.rel.max()}")
    return table


def check_stage_a(points: list, n: int, workers) -> pd.DataFrame:
    """段階 A の記録の J を、current・wide の各構造の先頭 n 点で再現するか（v_pool_peak.stage_a_j を使う）。"""
    chosen = [p for series in SERIES for structure in vsa.STRUCTURES
              for p in [q for q in points if q["series"] == series and q["structure"] == structure and q["source"] == "sobol"][:n]]
    rows = []
    for p, j in zip(chosen, workers.map(_stage_a, chosen)):
        rows.append(dict(series=p["series"], structure=p["structure"], trial=p["trial"], j=j, j_recorded=p["j_stage_a"],
                         rel=abs(j - p["j_stage_a"]) / p["j_stage_a"]))
    table = pd.DataFrame(rows)
    if table.rel.max() > CHECK_RTOL:
        raise ValueError(f"段階 A の J を再現しない: {table.rel.max()}")
    return table


# ---------------------------------------------------------------- 本体
def chunks_of(points: list) -> list:
    """系列 × 構造 × 由来ごとに CHUNK 点の塊にする。"""
    out, block = [], []
    for p in points:
        if block and (len(block) == CHUNK or (block[-1]["series"], block[-1]["structure"], block[-1]["source"]) != (p["series"], p["structure"], p["source"])):
            out.append(block)
            block = []
        block.append(p)
    out.append(block)
    return out


def code_hashes() -> dict:
    return {path: hashlib.sha256(open(path, "rb").read()).hexdigest() for path in CODE}


def run(folder: str, points: list, workers: int, trial: int) -> None:
    os.makedirs(os.path.join(folder, "chunks"), exist_ok=True)
    blocks = chunks_of(points)
    todo = [(i, b, folder) for i, b in enumerate(blocks) if not os.path.exists(os.path.join(folder, "chunks", f"chunk_{i:04d}.npz"))]
    print(f"塊 {len(blocks)}（残り {len(todo)}）、点 {len(points)}", flush=True)
    start, peak_mb = time.time(), 0.0
    with Pool(workers, initializer=_init) as pool:
        for n, (index, sec, mb) in enumerate(pool.imap_unordered(_work_chunk, todo, chunksize=1)):
            peak_mb = max(peak_mb, mb)
            if (n + 1) % 10 == 0 or n + 1 == len(todo):
                print(f"進捗 {n + 1}/{len(todo)}（{time.time() - start:.0f} s、塊あたり {sec:.0f} s、プロセスの最大メモリ {peak_mb:.0f} MB）", flush=True)
    done = sorted(os.listdir(os.path.join(folder, "chunks")))
    if len([d for d in done if d.endswith(".npz") and not d.endswith(".tmp.npz")]) != len(blocks):
        raise ValueError("保存した塊の数が足りない")
    print(f"完了：{folder}（{time.time() - start:.0f} s）", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--trial", type=int, default=0, help="試走：各系列・構造の先頭 N 点だけ（照合は 1 点ずつ）")
    parser.add_argument("--resume", default="", help="中断した実行フォルダ（保存済みの塊を飛ばす）")
    args = parser.parse_args()
    points = load_points()
    if args.trial:
        keep = []
        for series in SERIES:
            for structure in vsa.STRUCTURES:
                keep += [p for p in points if p["series"] == series and p["structure"] == structure and p["source"] == "sobol"][:args.trial]
        points = keep + [p for p in points if p["source"] == "representative"]
    if args.resume:
        config = json.load(open(os.path.join(args.resume, "config.json")))
        if config["code_sha256"] != code_hashes() or config["n_points"] != len(points):
            raise ValueError("再開する実行と、コードか点の数が違う")
        run(args.resume, points, args.workers, args.trial)
        return
    data = prepare()
    start = time.time()
    with Pool(args.workers, initializer=_init) as workers:
        rep = check_representatives(points, data, workers)
        print(f"照合 1（代表候補と 051654）OK：最大相対差 {rep[['rel_ins', 'rel_held']].max().max():.1e}（{time.time() - start:.0f} s）", flush=True)
        pool_check = check_pool(points, 1 if args.trial else 4, workers)
        print(f"照合 2（v_pool_peak）OK：{len(pool_check)} 点、最大相対差 {pool_check.rel.max():.1e}（{time.time() - start:.0f} s）", flush=True)
        stage_a = check_stage_a(points, 1 if args.trial else STAGE_A_N, workers)
    print(f"照合 3（段階 A の J）OK：{len(stage_a)} 点、最大相対差 {stage_a.rel.max():.1e}（{time.time() - start:.0f} s）", flush=True)
    name = "v_joint_leak_gain_trial" if args.trial else "v_joint_leak_gain"
    with run_folder(name, "既存の同時探索の Sobol の点への、in-sample と seed ごとの 10⁻⁶ のピーク診断（docs/v_joint_leak_gain_plan.md）") as folder:
        rep.to_csv(os.path.join(folder, "check_051654.csv"), index=False)
        pool_check.to_csv(os.path.join(folder, "check_pool.csv"), index=False)
        stage_a.to_csv(os.path.join(folder, "check_stage_a.csv"), index=False)
        json.dump(dict(plan="docs/v_joint_leak_gain_plan.md", points=points, n_points=len(points), seeds=data["seeds"], betas=data["betas"],
                       concentrations=CONC, rows=[ROWS.start, ROWS.stop], window_end=WINDOW_END, a_floor=data["a_floor"], chunk=CHUNK,
                       trial=args.trial, code_sha256=code_hashes()),
                  open(os.path.join(folder, "config.json"), "w"), indent=1)
        run(folder, points, args.workers, args.trial)


if __name__ == "__main__":
    main()
