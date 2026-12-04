"""結合モデルの V を、駆動の 3 項の寄与に分ける（記述。2026-12-04、利用者が承認した進め方の ④）。

問い：V の刺激直後の鋭い山は、どの項が作っているか（κ_q を持つ main・g5・direct と、持たない oneway・kq_zero の違い）。
V の更新は駆動 D_k に対して線形：v_k = a_v v_{k−1} + (1 − a_v) D_k、D_k = I_k + k_q q_k − B_k。
    I_k = ξ_k·w（上流の入力）、k_q q_k（流入の正帰還）、B_k = g_z z_{k−1}（main・oneway・kq_zero・direct）または g_n v̄_{k−1}（g5）（ブレーキ）。
したがって v = L[I] + L[k_q q] − L[B]（L は同じ a_v の一次の平滑化、初期値 0）と、3 つの寄与の和にちょうど分かれる。
    q・z・v̄ は全体の当てはめの結果の軌道から取るので、寄与は「その軌道の上での配分」であって、項を外したときの V ではない。
手順：保存した本評価の係数（jobs.csv の coefficients、point、e）で ξ を作り直し、順方向に計算する。当てはめはしない。
    作り直した V̂・Ĉa が保存した予測（predictions.npz）と一致しなければ止める。3 つの寄与の和が V̂ と一致しなければ止める。
集約：判定の 16 fold（split_set 2〜5）× seed 5。図と表は seed 平均の fold 中央値。
使い方（リポジトリの直下で）：
    python v_drive_decomposition.py configs/coupled_judgment.json results/<日付>/coupled_evaluation/<時刻> [--draft <scratchpad のフォルダ>]
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import coupled_judgment as cj
from awa_vca import coupled_direct as cd
from awa_vca import coupled_update as cu
from awa_vca import coupled_voltage_brake as cb
from awa_vca import data, single_reservoir
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder
from beta_scale_check import ALL_C
from concentration_weight_check import T
from coupled_search import rms_components

RUN_NAME = "v_drive_decomposition"
GROUPS = ["main_r3", "g5_r3", "direct_r3", "oneway_r3", "kq_zero_r3"]
MODULES = dict(main=cu, oneway=cu, kq_zero=cu, direct=cd, g5=cb)
NAMES = dict(main=cu.DYNAMIC, oneway=cu.DYNAMIC, kq_zero=cu.DYNAMIC, direct=cu.DYNAMIC, g5=cb.BRAKE)
TERMS = ("input", "inflow", "brake")
COLORS = dict(input="tab:blue", inflow="tab:red", brake="tab:green")
PEAK = slice(200, 280)          # 10〜14 s
SHOWN_C = [-7, -6, -5]


def coefficient_vector(model: str, coefficients: str, r: int) -> np.ndarray:
    """jobs.csv の coefficients（JSON）→ x（物理の値、モデルの座標の順）。名前の順が違えば止める。"""
    values = json.loads(coefficients)
    names = list(NAMES[model]) + [f"w{i + 1}" for i in range(r)] + ([f"wz{i + 1}" for i in range(r)] if model == "direct" else [])
    if list(values) != names:
        raise ValueError(f"{model} の係数の名前・順が違う: {list(values)}")
    return np.array([values[name] for name in names])


def features(seed: int, point: dict, reservoir: dict) -> np.ndarray:
    """ξ (5, 600, r)（coupled_search.single_states・rms_components と同じ作り方）。"""
    matrices = single_reservoir.make_matrices(seed, reservoir["n_nodes"], reservoir["density"], reservoir["spectral_radius"], point["input_scale"])
    x = np.array([single_reservoir.run(matrices, data.stimulus(c), point["alpha"]) for c in ALL_C])
    return rms_components(x, point["r"])


def smooth(drive: np.ndarray, a_v: float) -> np.ndarray:
    """L[D]：c_k = a_v c_{k−1} + (1 − a_v) D_k（c_0 = 0）。drive (C, 600) → (C, 600)。"""
    out = np.zeros_like(drive)
    for k in range(1, drive.shape[1]):
        out[:, k] = a_v * out[:, k - 1] + (1.0 - a_v) * drive[:, k]
    return out


def decompose(model: str, xi: np.ndarray, x: np.ndarray, e: float, tau_k: float) -> tuple:
    """1 仕事の順方向の計算 → (予測 dict、寄与 {input, inflow, brake} 各 (5, 600))。brake は V を下げる向きを負で持つ。"""
    module = MODULES[model]
    p = cu.coefficients(cd.split_coefficients(x)[0], e, tau_k) if model == "direct" else module.coefficients(x, e, tau_k)
    prediction = module.simulate(xi, x, e, tau_k)
    lagged = np.zeros_like(prediction["v"])
    source = prediction["v_bar"] if model == "g5" else prediction["z"]
    lagged[:, 1:] = source[:, :-1]
    gain = p["g_n"] if model == "g5" else p["g_z"]
    drives = dict(input=xi @ p["w"], inflow=p["k_q"] * prediction["q"], brake=-gain * lagged)
    parts = {name: smooth(drive, p["a_v"]) for name, drive in drives.items()}
    if not np.allclose(sum(parts.values()), prediction["v"], rtol=1e-9, atol=1e-9):
        raise ValueError(f"{model}: 3 つの寄与の和が V̂ と合わない")
    return prediction, parts


def group_parts(run: dict, group: str, judge: np.ndarray) -> dict:
    """group の判定の fold × seed の寄与 → {term: (F_judge, S, 5, 600)}。保存した予測との一致を確かめる。"""
    cells = cj.group_cells(run, group)
    config = run["config"]
    out = {name: [] for name in TERMS}
    for f in np.flatnonzero(judge):
        per_seed = {name: [] for name in TERMS}
        for s in range(cells.shape[1]):
            job = run["jobs"].loc[cells[f, s]]
            point = json.loads(job.point)
            xi = features(int(job.seed), point, config["reservoir"])
            prediction, parts = decompose(job.model, xi, coefficient_vector(job.model, job.coefficients, point["r"]), job.e, config["tau_k"])
            if not (np.allclose(prediction["v"], run["v_hat"][cells[f, s]], rtol=1e-7, atol=1e-9)
                    and np.allclose(prediction["ca"], run["ca_hat"][cells[f, s]], rtol=1e-7, atol=1e-9)):
                raise ValueError(f"{group} の仕事 {job.job}: 作り直した予測が保存した予測と合わない")
            for name in TERMS:
                per_seed[name].append(parts[name])
        for name in TERMS:
            out[name].append(per_seed[name])
    return {name: np.array(value) for name, value in out.items()}


def peak_table(parts: dict, group: str) -> list:
    """V̂ の山（10〜14 s、seed 平均の fold 中央値の波形）の時刻での各項の寄与と、山の窓での各項の最大・最小。"""
    median = {name: np.median(value.mean(axis=1), axis=0) for name, value in parts.items()}    # (5, 600)
    total = sum(median.values())
    rows = []
    for c, log10_c in enumerate(ALL_C):
        k = PEAK.start + int(np.argmax(total[c, PEAK]))
        rows.append(dict(group=group, log10_c=log10_c, v_peak=float(total[c, k]), peak_time_s=float(T[k]),
                         **{f"{name}_at_peak": float(median[name][c, k]) for name in TERMS},
                         **{f"{name}_window_max": float(median[name][c, PEAK].max()) for name in TERMS},
                         **{f"{name}_window_min": float(median[name][c, PEAK].min()) for name in TERMS}))
    return rows


def draw(all_parts: dict, run: dict, judge: np.ndarray, path: str) -> None:
    """段 = モデル、列 = 10⁻⁷・10⁻⁶・10⁻⁵。各パネルに 3 つの寄与と V̂（黒）と評価平均（灰）。縦軸は全パネルでそろえる。"""
    observed = np.median(run["eval_mean_v"][judge], axis=0)
    fig, axes = plt.subplots(len(all_parts), len(SHOWN_C), figsize=(3.6 * len(SHOWN_C), 2.0 * len(all_parts)), sharex=True, sharey=True)
    for row, (group, parts) in enumerate(all_parts.items()):
        median = {name: np.median(value.mean(axis=1), axis=0) for name, value in parts.items()}
        for col, log10_c in enumerate(SHOWN_C):
            c, ax = ALL_C.index(log10_c), axes[row, col]
            ax.plot(T, observed[c], color="tab:gray", lw=0.8, label="eval mean")
            for name in TERMS:
                ax.plot(T, median[name][c], color=COLORS[name], lw=1.1, label=name)
            ax.plot(T, sum(median.values())[c], color="black", lw=1.3, label="V hat")
            ax.axhline(0, color="black", lw=0.4)
            ax.set_xlim(8, 25)
            if row == 0:
                ax.set_title(f"10^{log10_c}")
            if col == 0:
                ax.set_ylabel(group)
            if row == len(all_parts) - 1:
                ax.set_xlabel("time (s)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("V hat = input + inflow (k_q q) + brake (-g z or -g_n v_bar); seed mean, median over 16 judged folds", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_outputs(run: dict, judge: np.ndarray, out: str) -> pd.DataFrame:
    all_parts = {g: group_parts(run, g, judge) for g in GROUPS}
    table = pd.DataFrame([row for g, parts in all_parts.items() for row in peak_table(parts, g)])
    table.to_csv(os.path.join(out, "peak_contributions.csv"), index=False)
    draw(all_parts, run, judge, os.path.join(out, "v_drive_terms.png"))
    return table


def report_text(args: argparse.Namespace, out: str, table: pd.DataFrame) -> str:
    shown = table[table.log10_c.isin(SHOWN_C)][["group", "log10_c", "v_peak", "peak_time_s", "input_at_peak", "inflow_at_peak", "brake_at_peak",
                                                 "input_window_max", "inflow_window_max", "brake_window_min"]]
    return "\n".join([
        "# 結合モデルの V を駆動の 3 項の寄与に分ける（記述）",
        "",
        f"- 入力：{args.eval_folder}（保存した係数で順方向に計算し直した。作り直した V̂・Ĉa が保存した予測と一致することを全仕事で確かめた）。結果：{out}。",
        "- v = L[I] + L[k_q q] − L[B]。L は a_v の一次の平滑化。B は z（main・oneway・kq_zero・direct）か v̄（g5）。3 つの和が V̂ と一致することを確かめた。",
        "- 寄与は当てはめた軌道の上での配分で、項を外したときの V ではない（q・z・v̄ は V に依存する）。",
        "- 集約：判定の 16 fold × seed 5。seed 平均の fold 中央値の波形で、V̂ の山（10〜14 s）の時刻と、その時刻の各項の寄与、山の窓での各項の最大・最小。",
        "",
        "## 山の時刻の寄与（10⁻⁷〜10⁻⁵）",
        "",
        markdown_table(shown, 3),
        "",
        "## 図",
        "",
        "![](v_drive_terms.png)",
        "",
        "- 青 = 上流の入力 L[I]、赤 = 流入の正帰還 L[k_q q]、緑 = ブレーキ −L[B]、黒 = V̂、灰 = 評価平均の fold 中央値。",
        "",
    ])


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("eval_folder")
    parser.add_argument("--draft")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    run = cj.read_run(args.eval_folder)
    judge = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
    if args.draft:
        print(markdown_table(make_outputs(run, judge, args.draft), 3))
        return 0
    with run_folder(RUN_NAME, f"結合モデルの V の駆動の 3 項の寄与（{args.eval_folder}、判定の 16 fold）") as out:
        table = make_outputs(run, judge, out)
        sha256 = {path: data.file_sha256(path) for path in [args.config, "v_drive_decomposition.py", "coupled_judgment.py", "coupled_search.py"]}
        sha256["jobs.csv"] = data.file_sha256(os.path.join(args.eval_folder, "jobs.csv"))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(args=vars(args), groups=GROUPS, sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(args, out, table))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
