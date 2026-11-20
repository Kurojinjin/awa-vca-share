"""入力倍率・層間の倍率の「符号」と「大きさ」の影響を、段階 A の代表候補 10 件で確かめる（記述だけ。探索・選び直しはしない）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python scale_sign_checks.py

1. 符号：行列を |倍率| で作ってから W_in・W_VS に −1 をかけた 4 通り（単段は 2 通り）で、状態・LOCO 予測・N0 を基準と比べる。
   倍率を負の値で渡すと numpy の一様乱数が止まる（high < low）ので、「同じ乱数で、ゲインの符号だけ逆」をこの形で作る。
   予想（式から）：状態は x → −x（層間だけなら xV → −xV）、予測と N0 は丸め誤差の範囲で同じ。
2. 大きさ：他のパラメータと β* を固定し、入力倍率（全構造）と層間の倍率（二段）を 0.01〜10 の 13 点で振る。
   各点で、飽和の割合（評価窓での |tanh の手前の値| > 2 の割合）、濃度の離れ具合、J（β* 固定）、参照の J（35 点の β の最小）を出す。
   代表候補の再現（倍率を変えない点）は、記録の J と相対 1e-12 で照合する。
入力：探索 155550_v_search の plan.json（seed・a_floor・β の格子）、021459_v_stage_a_waveforms の candidates_ledger.csv（h*・β*）、train 48 記録。
配列：状態 (time, nodes)、記録 (recordings, time)、V は %ΔF/F0。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import numpy as np
import pandas as pd

import v_metrics as vm
import v_search as vs
from awa_vca import data, reservoir, single_reservoir, train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import STRUCTURES, verified_plan_betas
from awa_vca.output import run_folder
from awa_vca.plot import _pyplot

SEARCH = "results/2026-11-12/155550_v_search"
LEDGER = "results/2026-11-17/021459_v_stage_a_waveforms/candidates_ledger.csv"
CONC = [-9.0, -8.0, -6.0, -5.0]
SCALES = np.logspace(-2, 1, 13)        # 0.01〜10、対数で等間隔
SATURATION = 2.0                       # |tanh の手前の値| > 2（tanh > 0.964）を飽和とみなす（記述の目安）
RTOL = 1e-12
COLORS = {"S128": "#7f7f7f", "S256": "#d62728", "T128-tied": "#8c564b", "T128": "#1f77b4", "T128-both": "#2ca02c"}


# ---------------------------------------------------------------- 状態（tanh の手前の値も返す）
def run_single(m: dict, u: np.ndarray, alpha: float) -> tuple:
    """x (T, n) と tanh の手前の値 p (T, n)。single_reservoir.run と同じ式。"""
    x = np.zeros(m["W"].shape[0])
    xs, ps = np.empty((len(u), len(x))), np.empty((len(u), len(x)))
    for k in range(len(u)):
        p = m["W"] @ x + m["Win"] * u[k]
        x = (1 - alpha) * x + alpha * np.tanh(p)
        xs[k], ps[k] = x, p
    return xs, ps


def run_two(m: dict, u: np.ndarray, alpha_s: float, alpha_v: float) -> tuple:
    """xS・xV (T, n) と tanh の手前の値 pS・pV (T, n)。reservoir.run と同じ式。"""
    n = m["WS"].shape[0]
    xs, xv = np.zeros(n), np.zeros(n)
    out = {k: np.empty((len(u), n)) for k in ("xs", "xv", "ps", "pv")}
    for k in range(len(u)):
        ps = m["WS"] @ xs + m["Win"] * u[k]
        xs = (1 - alpha_s) * xs + alpha_s * np.tanh(ps)
        pv = m["WV"] @ xv + m["WVS"] @ xs
        xv = (1 - alpha_v) * xv + alpha_v * np.tanh(pv)
        out["xs"][k], out["xv"][k], out["ps"][k], out["pv"][k] = xs, xv, ps, pv
    return out["xs"], out["xv"], out["ps"], out["pv"]


def matrices(kind: str, n: int, params: dict, seed: int, plan: dict, sign_in: float, sign_inter: float) -> dict:
    """|倍率| で行列を作り、W_in・W_VS に符号をかける。"""
    if kind == "single":
        m = single_reservoir.make_matrices(seed, n, plan["density"], plan["spectral_radius"], params["input_scale"])
        return dict(m, Win=sign_in * m["Win"])
    m = reservoir.make_matrices(seed, n, n, plan["density"], plan["spectral_radius"], params["input_scale"], params["inter_scale"])
    return dict(m, Win=sign_in * m["Win"], WVS=sign_inter * m["WVS"])


def states(kind: str, n: int, params: dict, seed: int, plan: dict, sign_in: float = 1.0, sign_inter: float = 1.0) -> dict:
    """{c: dict(features (T, d), layers {名前: (x, p)})}。"""
    m = matrices(kind, n, params, seed, plan, sign_in, sign_inter)
    out = {}
    for c in CONC:
        u = data.stimulus(c)
        if kind == "single":
            x, p = run_single(m, u, params["alpha"])
            out[c] = dict(features=x, layers={"x": (x, p)})
            continue
        a_s, a_v = (params["alpha"], params["alpha"]) if kind == "tied" else (params["alpha_s"], params["alpha_v"])
        xs, xv, ps, pv = run_two(m, u, a_s, a_v)
        feats = np.hstack([xs, xv]) if kind == "both" else xv
        out[c] = dict(features=feats, layers={"xS": (xs, ps), "xV": (xv, pv)})
    return out


def check_library_states(kind: str, n: int, params: dict, seed: int, plan: dict, st: dict) -> None:
    """ここの run が awa_vca の run と完全に同じ状態を作ること。"""
    for c in CONC:
        u = data.stimulus(c)
        if kind == "single":
            m = single_reservoir.make_matrices(seed, n, plan["density"], plan["spectral_radius"], params["input_scale"])
            ref = [single_reservoir.run(m, u, params["alpha"])]
            mine = [st[c]["layers"]["x"][0]]
        else:
            m = reservoir.make_matrices(seed, n, n, plan["density"], plan["spectral_radius"], params["input_scale"], params["inter_scale"])
            a_s, a_v = (params["alpha"], params["alpha"]) if kind == "tied" else (params["alpha_s"], params["alpha_v"])
            ref = list(reservoir.run(m, u, a_s, a_v))
            mine = [st[c]["layers"]["xS"][0], st[c]["layers"]["xV"][0]]
        for a, b in zip(ref, mine):
            if not np.array_equal(a, b):
                raise ValueError(f"状態が awa_vca の run と違う: {kind} seed {seed} c {c}")


# ---------------------------------------------------------------- LOCO
def loco(st: dict, corrected: np.ndarray, log10_c: np.ndarray, targets: dict, betas: list) -> tuple:
    """予測 (4, B, T) と N0 (4, B)。v_search.loco_n0 と同じ式。"""
    feats = {c: st[c]["features"] for c in CONC}
    pred = np.empty((len(CONC), len(betas), 600))
    n0 = np.empty((len(CONC), len(betas)))
    for f, held in enumerate(CONC):
        z, y = train.design_matrix(feats, corrected, log10_c, [c for c in CONC if c != held])
        target, d = targets[held]
        for b, w in enumerate(train.ridge_svd(z, y, betas)):
            pred[f, b] = feats[held] @ w
            n0[f, b] = np.sqrt(vm.squared_error(pred[f, b], target, 0.0)) / d
    return pred, n0


# ---------------------------------------------------------------- 記述の指標
def saturation(st: dict, layer: str) -> float:
    """評価窓・4 濃度・全ノードでの |p| > SATURATION の割合。"""
    return float(np.mean([np.abs(st[c]["layers"][layer][1][vm.WINDOW]) > SATURATION for c in CONC]))


def separation(st: dict) -> float:
    """濃度の離れ具合：隣り合う濃度の特徴の差の RMS（評価窓）÷ 特徴の RMS（評価窓・4 濃度）。0 なら濃度が区別できない。"""
    f = {c: st[c]["features"][vm.WINDOW] for c in CONC}
    diff = np.mean([np.sqrt(np.mean((f[a] - f[b]) ** 2)) for a, b in zip(CONC[:-1], CONC[1:])])
    size = np.sqrt(np.mean([np.mean(f[c] ** 2) for c in CONC]))
    return float(diff / size)


# ---------------------------------------------------------------- 1. 符号
def sign_check(cand: dict, plan: dict, seeds: list, data_: tuple, betas: list, beta_index: int) -> list:
    kind, n = STRUCTURES[cand["structure"]]
    variants = [(1, 1), (-1, 1)] if kind == "single" else [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    rows = []
    for seed in seeds:
        base = states(kind, n, cand["params"], seed, plan)
        check_library_states(kind, n, cand["params"], seed, plan, base)
        p0, n00 = loco(base, *data_, betas)
        for s_in, s_inter in variants[1:]:
            st = states(kind, n, cand["params"], seed, plan, s_in, s_inter)
            p, n0 = loco(st, *data_, betas)
            row = dict(series=cand["series"], structure=cand["structure"], seed=seed, sign_input=s_in, sign_inter=s_inter)
            for name in base[CONC[0]]["layers"]:
                expect = s_in if name in ("x", "xS") else s_in * s_inter
                row[f"{name}_flip_max_abs"] = max(float(np.max(np.abs(st[c]["layers"][name][0] - expect * base[c]["layers"][name][0]))) for c in CONC)
            row["prediction_max_abs_diff"] = float(np.max(np.abs(p - p0)))
            row["prediction_max_abs"] = float(np.max(np.abs(p0)))
            row["n0_max_abs_diff"] = float(np.max(np.abs(n0 - n00)))
            row["prediction_max_abs_diff_at_selected_beta"] = float(np.max(np.abs(p[:, beta_index] - p0[:, beta_index])))
            row["n0_max_abs_diff_at_selected_beta"] = float(np.max(np.abs(n0[:, beta_index] - n00[:, beta_index])))
            row["beta_of_max_n0_diff"] = betas[int(np.argmax(np.max(np.abs(n0 - n00), axis=0)))]
            rows.append(row)
    return rows


# ---------------------------------------------------------------- 2. 大きさ
def scale_sweep(cand: dict, plan: dict, seeds: list, data_: tuple, betas: list, beta_index: int, which: str) -> list:
    kind, n = STRUCTURES[cand["structure"]]
    rows = []
    for scale in [None, *SCALES]:          # None は代表候補そのもの（照合用）
        params = dict(cand["params"]) if scale is None else dict(cand["params"], **{which: float(scale)})
        n0s, sats, seps = [], {}, []
        for seed in seeds:
            st = states(kind, n, params, seed, plan)
            n0s.append(loco(st, *data_, betas)[1])
            for name in st[CONC[0]]["layers"]:
                sats.setdefault(name, []).append(saturation(st, name))
            seps.append(separation(st))
        n0s = np.stack(n0s)                                 # (seeds, 4, B)
        j_beta = n0s.mean(axis=(0, 1))
        row = dict(series=cand["series"], structure=cand["structure"], varied=which,
                   scale=params[which], is_representative=scale is None,
                   j_at_selected_beta=float(j_beta[beta_index]),
                   j_min_over_beta=float(j_beta.min()), beta_at_min=betas[int(np.flatnonzero(j_beta == j_beta.min()).max())],
                   separation=float(np.mean(seps)))
        for f, c in enumerate(CONC):
            row[f"n0_c{int(c)}_at_selected_beta"] = float(n0s[:, f, beta_index].mean())
        for name, v in sats.items():
            row[f"saturation_{name}"] = float(np.mean(v))
        if scale is None and not np.isclose(row["j_at_selected_beta"], cand["j"], rtol=RTOL, atol=0):
            raise ValueError(f"代表候補の J が記録と違う: {cand['series']} {cand['structure']} {row['j_at_selected_beta']} ≠ {cand['j']}")
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 図
def sweep_figure(folder: str, sweep: pd.DataFrame, which: str, cands: list) -> list:
    plt = _pyplot()
    sub = sweep[(sweep.varied == which) & ~sweep.is_representative]
    structures = [s for s in COLORS if s in set(sub.structure)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for r, series in enumerate(["current", "wide"]):
        for s in structures:
            d = sub[(sub.series == series) & (sub.structure == s)].sort_values("scale")
            rep = [c for c in cands if c["series"] == series and c["structure"] == s][0]
            sat_col = "saturation_x" if STRUCTURES[s][0] == "single" else ("saturation_xS" if which == "input_scale" else "saturation_xV")
            axes[r, 0].plot(d.scale, d.j_at_selected_beta, color=COLORS[s], marker="o", ms=3, label=s)
            axes[r, 0].plot(d.scale, d.j_min_over_beta, color=COLORS[s], ls=":", lw=1)
            axes[r, 1].plot(d.scale, d[sat_col], color=COLORS[s], marker="o", ms=3)
            axes[r, 2].plot(d.scale, d.separation, color=COLORS[s], marker="o", ms=3)
            for ax in axes[r]:
                ax.axvline(rep["params"][which], color=COLORS[s], lw=0.8, alpha=0.6)
        axes[r, 0].set_ylabel(f"{series}\nJ（実線：β* 固定、点線：β の最小）")
        axes[r, 1].set_ylabel("飽和の割合（|tanh の手前| > 2）")
        axes[r, 2].set_ylabel("濃度の離れ具合")
        axes[r, 0].legend(fontsize=8, frameon=False)
    for ax in axes.ravel():
        ax.set_xscale("log")
    for ax in axes[1]:
        ax.set_xlabel(which)
    fig.suptitle(f"{which} だけを 0.01〜10 で振ったときの J・飽和・濃度の離れ具合（他は代表候補の値、縦線は代表候補の {which}）", fontsize=12)
    note = ("飽和は、入力倍率では入力を受ける層（単段は x、二段は xS）、層間の倍率では xV の値。"
            "濃度の離れ具合は、隣り合う濃度の読み出し特徴の差の RMS ÷ 特徴の RMS（評価窓）。J は 10 seed × 4 濃度の N0 の平均。"
            "点線（β の最小）は参照で、選び直しではない。")
    fig.text(0.01, 0.005, note, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    paths = []
    for ext, kw in (("png", dict(dpi=200)), ("pdf", {})):
        p = os.path.join(folder, f"sweep_{which}.{ext}")
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def beta_position(betas: list, beta: float) -> int:
    """格子の中で β と相対 1e-12 以内に一致する 1 点の番号（CSV の往復で最後の桁がずれるため）。"""
    hits = np.flatnonzero(np.isclose(betas, beta, rtol=RTOL, atol=0))
    if len(hits) != 1:
        raise ValueError(f"β {beta} が格子に 1 点だけ一致しない: {hits}")
    return int(hits[0])


def main() -> None:
    plan = vs.load_plan(SEARCH)
    betas, _ = verified_plan_betas(plan)
    seeds = list(plan["selection_seeds"])
    a_floor = float(plan["a_floor"])
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(a_floor, voltage, log10_c)
    data_ = (vm.baseline_correct(voltage), log10_c, vs.held_targets(voltage, log10_c, a_floor))
    ledger = pd.read_csv(LEDGER)
    cands = [dict(series=r.series, structure=r.structure, params=json.loads(r.params), beta=float(r.beta), j=float(r.j)) for r in ledger.itertuples()]
    if len(cands) != 10:
        raise ValueError(f"代表候補が 10 件でない: {len(cands)}")

    sign_rows, sweep_rows = [], []
    for cand in cands:
        print(cand["series"], cand["structure"], flush=True)
        beta_index = beta_position(betas, cand["beta"])
        sign_rows += sign_check(cand, plan, seeds, data_, betas, beta_index)
        sweep_rows += scale_sweep(cand, plan, seeds, data_, betas, beta_index, "input_scale")
        if STRUCTURES[cand["structure"]][0] != "single":
            sweep_rows += scale_sweep(cand, plan, seeds, data_, betas, beta_index, "inter_scale")

    with run_folder("scale_sign_checks", "入力倍率・層間の倍率の符号と大きさの影響（段階 A の代表候補、記述だけ）") as folder:
        sign = pd.DataFrame(sign_rows)
        sweep = pd.DataFrame(sweep_rows)
        sign.to_csv(os.path.join(folder, "sign_check.csv"), index=False)
        sweep.to_csv(os.path.join(folder, "scale_sweep.csv"), index=False)
        json.dump(dict(search=SEARCH, ledger=LEDGER, ledger_sha256=file_sha256(LEDGER), seeds=seeds, scales=SCALES.tolist(),
                       saturation_threshold=SATURATION, a_floor=a_floor, n_betas=len(betas)),
                  open(os.path.join(folder, "config.json"), "w"), indent=1, ensure_ascii=False)
        for which in ("input_scale", "inter_scale"):
            for p in sweep_figure(folder, sweep, which, cands):
                print(p)
        print(sign.groupby(["structure", "sign_input", "sign_inter"])[[c for c in sign.columns if "diff" in c or c.startswith("beta_of")]].max().to_string())


if __name__ == "__main__":
    main()
