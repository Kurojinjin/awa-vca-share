"""N0 の計算の手順を、段階 A の実際の数値で図示する（説明用。新しい探索・選択・調整はしない）。

入力：段階 A の波形図の結果（021459）の observed.csv・predictions.csv・reproduction.csv・candidates_ledger.csv と、
      探索の plan.json の a_floor。例は current S128 の代表候補・seed 20261109。
  N0 = sqrt(E) / d、E = mean_{t∈W}(ŷ_t − y′_t)²、d = max(a, a_floor)、a = sqrt(mean_{t∈W} y′_t²)
  単位：y′・ŷ は %ΔF/F0、E は (%ΔF/F0)²、N0 は無次元。W はフレーム 200〜599（刺激開始から 0〜20 s）。
"""
import os
import json
import textwrap

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import v_metrics as vm
from awa_vca.data import file_sha256
from awa_vca.output import run_folder
from awa_vca.plot import _pyplot

SOURCE = "results/2026-11-17/021459_v_stage_a_waveforms"
PLAN = "results/2026-11-12/155550_v_search/plan.json"
SERIES, STRUCTURE, SEED = "current", "S128", 20261109
MAIN_C, FLOOR_C = -8.0, -9.0
CONC = [-9.0, -8.0, -6.0, -5.0]
LABEL = {-9.0: "10$^{-9}$", -8.0: "10$^{-8}$", -6.0: "10$^{-6}$", -5.0: "10$^{-5}$"}
TIME = (np.arange(600) - 200) / vm.FS
W = vm.WINDOW
RTOL = 1e-12
C_OBS, C_PRED, C_ERR, C_RESP, C_FLOOR = "k", "#1f77b4", "#d62728", "#7f7f7f", "#ff7f0e"


# ---------------------------------------------------------------- 入力
def load_inputs() -> dict:
    """observed (c → (600,))・prediction (c → (600,))・記録の N0・J を読む。"""
    obs = pd.read_csv(os.path.join(SOURCE, "observed.csv"))
    pred = pd.read_csv(os.path.join(SOURCE, "predictions.csv"))
    rep = pd.read_csv(os.path.join(SOURCE, "reproduction.csv"))
    ledger = pd.read_csv(os.path.join(SOURCE, "candidates_ledger.csv"))
    pick = (pred.series == SERIES) & (pred.structure == STRUCTURE) & (pred.seed == SEED)
    y = {c: obs[obs.concentration == c].sort_values("frame")["mean"].to_numpy() for c in CONC}
    yhat = {c: pred[pick & (pred.concentration == c)].sort_values("frame")["prediction"].to_numpy() for c in CONC}
    for c in CONC:
        if y[c].shape != (600,) or yhat[c].shape != (600,):
            raise ValueError(f"{c}: 長さが 600 でない {y[c].shape} {yhat[c].shape}")
    rep = rep[(rep.series == SERIES) & (rep.structure == STRUCTURE)]
    matrix = rep.pivot(index="seed", columns="concentration", values="n0_recorded")[CONC]
    if matrix.shape != (10, 4):
        raise ValueError(f"N0 の表が 10 seed × 4 濃度でない: {matrix.shape}")
    j = ledger[(ledger.series == SERIES) & (ledger.structure == STRUCTURE)]["j"]
    if len(j) != 1:
        raise ValueError(f"代表候補が 1 つでない: {len(j)}")
    a_floor = float(json.load(open(PLAN))["a_floor"])
    return dict(y=y, yhat=yhat, matrix=matrix, j=float(j.iloc[0]), a_floor=a_floor)


# ---------------------------------------------------------------- 式
def parts(y: np.ndarray, yhat: np.ndarray, a_floor: float) -> dict:
    """1 つの (seed, 濃度) の N0 の各段階の値。"""
    resid = yhat - y
    e = float(np.mean(resid[W] ** 2))
    a = float(np.sqrt(np.mean(y[W] ** 2)))
    d = max(a, a_floor)
    return dict(resid=resid, e=e, rmse=np.sqrt(e), a=a, d=d, n0=np.sqrt(e) / d, n0_zero=a / d)


def check(inputs: dict) -> list:
    """図に使う N0 と J を、記録の値と照合する。"""
    rows = []
    for c in CONC:
        p = parts(inputs["y"][c], inputs["yhat"][c], inputs["a_floor"])
        rec = float(inputs["matrix"].loc[SEED, c])
        if not np.isclose(p["n0"], rec, rtol=RTOL, atol=0):
            raise ValueError(f"{c}: N0 が記録と違う {p['n0']} ≠ {rec}")
        rows.append(dict(concentration=c, seed=SEED, e=p["e"], rmse=p["rmse"], a=p["a"], d=p["d"],
                         floor_applied=p["a"] < inputs["a_floor"], n0=p["n0"], n0_recorded=rec, n0_zero_prediction=p["n0_zero"]))
    j = float(inputs["matrix"].to_numpy().mean())
    if not np.isclose(j, inputs["j"], rtol=RTOL, atol=0):
        raise ValueError(f"J が記録と違う {j} ≠ {inputs['j']}")
    return rows


# ---------------------------------------------------------------- 図
def window_marks(ax) -> None:
    ax.axvspan(0, 10, color="#fff2cc", zorder=0)
    ax.axvspan(TIME[0], 0, color="0.93", zorder=0)
    ax.axhline(0, color="0.6", lw=0.6, zorder=1)
    ax.set_xlim(TIME[0], TIME[-1])
    ax.set_xlabel("時間 (s)")


def panel_waves(ax, y, yhat, p) -> None:
    window_marks(ax)
    ax.fill_between(TIME[W], y[W], yhat[W], color=C_ERR, alpha=0.25, lw=0, label=r"誤差 $\hat{y}$ − y′（評価窓）")
    ax.plot(TIME, y, color=C_OBS, lw=1.3, label="観測 y′（個体平均）")
    ax.plot(TIME, yhat, color=C_PRED, lw=1.6, label=r"予測 $\hat{y}$")
    ax.set_ylabel("%ΔF/F$_0$")
    ax.set_title("① 観測と予測を重ねる（評価窓 0〜20 s）", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)


def panel_squared(ax, p) -> None:
    window_marks(ax)
    r2 = np.full(600, np.nan)
    r2[W] = p["resid"][W] ** 2
    ax.fill_between(TIME, 0, r2, color=C_ERR, alpha=0.35, lw=0)
    ax.plot([0, 20], [p["e"]] * 2, color=C_ERR, lw=2)
    ax.text(20, p["e"], f"  E = 平均 = {p['e']:.4f}\n  √E = {p['rmse']:.3f}", color=C_ERR, va="bottom", ha="right", fontsize=8.5)
    ax.set_ylabel(r"($\hat{y}$ − y′)$^2$  (%ΔF/F$_0$)$^2$")
    ax.set_title("② 誤差を 2 乗し、評価窓 400 フレームで平均 → √E（分子）", loc="left", fontsize=10)


def panel_response(ax, y, p) -> None:
    window_marks(ax)
    y2 = np.full(600, np.nan)
    y2[W] = y[W] ** 2
    ax.fill_between(TIME, 0, y2, color=C_RESP, alpha=0.4, lw=0)
    ax.plot([0, 20], [p["a"] ** 2] * 2, color="0.3", lw=2)
    ax.text(20, p["a"] ** 2, f"  a$^2$ = 平均 = {p['a']**2:.4f}\n  a = {p['a']:.3f}", color="0.2", va="bottom", ha="right", fontsize=8.5)
    ax.set_ylabel("y′$^2$  (%ΔF/F$_0$)$^2$")
    ax.set_title("③ 観測を 2 乗し、同じ窓で平均 → a（応答の大きさ）", loc="left", fontsize=10)


def panel_ratio(ax, p, a_floor, c) -> None:
    names = ["√E\n（予測の誤差）", "a\n（観測の応答）", "a$_{floor}$\n（下限）"]
    vals = [p["rmse"], p["a"], a_floor]
    colors = [C_ERR, C_RESP, C_FLOOR]
    ax.bar(names, vals, color=colors, alpha=0.8, width=0.6)
    ax.axhline(p["d"], color="k", ls=":", lw=1)
    ax.text(2.45, p["d"], f"d = max(a, a$_{{floor}}$) = {p['d']:.3f}", ha="right", va="bottom", fontsize=8.5)
    for i, v in enumerate(vals):
        ax.text(i, v / 2, f"{v:.3f}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_ylabel("%ΔF/F$_0$")
    ax.set_title(f"④ N0 = √E ÷ d = {p['rmse']:.3f} ÷ {p['d']:.3f} = {p['n0']:.3f}（{LABEL[c]}）", loc="left", fontsize=10)
    ax.text(0.02, 0.97, "予測が 0 なら √E = a なので、N0 = a ÷ d（ここでは 1.000）", transform=ax.transAxes,
            fontsize=8, va="top", color="0.3")


def panel_floor(ax, y, yhat, p, a_floor) -> None:
    window_marks(ax)
    ax.plot(TIME, y, color=C_OBS, lw=1.3)
    ax.plot(TIME, yhat, color=C_PRED, lw=1.3, alpha=0.8)
    for sign in (1, -1):
        ax.plot([0, 20], [sign * p["a"]] * 2, color=C_RESP, lw=2.5, label=f"±a = ±{p['a']:.3f}（観測の応答の RMS）" if sign > 0 else None)
        ax.plot([0, 20], [sign * a_floor] * 2, color=C_FLOOR, lw=1.5, ls="--", label=f"±a$_{{floor}}$ = ±{a_floor:.3f}（下限）" if sign > 0 else None)
    ax.plot([], [], color=C_OBS, lw=1.3, label="観測 y′（個体平均）")
    ax.plot([], [], color=C_PRED, lw=1.3, label=r"予測 $\hat{y}$")
    ax.legend(fontsize=8, loc="lower left", ncol=4, frameon=True, framealpha=0.9)
    ax.set_ylabel("%ΔF/F$_0$")
    ax.set_title(f"⑤ {LABEL[FLOOR_C]}：a < a$_{{floor}}$ なので d = a$_{{floor}}$。N0 = {p['rmse']:.3f} ÷ {p['d']:.3f} = {p['n0']:.3f}"
                 f"（予測 0 なら {p['n0_zero']:.3f}）", loc="left", fontsize=10)


def panel_matrix(ax, matrix, j) -> None:
    m = matrix.to_numpy()
    ax.imshow(m, cmap="Reds", vmin=0, vmax=max(1.4, m.max()), aspect="auto")
    for (i, k), v in np.ndenumerate(m):
        ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.9 else "k")
    ax.set_xticks(range(4), [LABEL[c] for c in CONC])
    ax.set_yticks(range(10), [str(s) for s in matrix.index], fontsize=7.5)
    ax.set_xlabel("外した濃度（予測の対象）")
    ax.set_ylabel("行列 seed")
    row = list(matrix.index).index(SEED)
    ax.add_patch(Rectangle((CONC.index(MAIN_C) - 0.5, row - 0.5), 1, 1, fill=False, ec=C_PRED, lw=2))
    ax.set_title(f"⑥ 同じ計算を 10 seed × 4 濃度で 40 回（青枠が①〜④）→ 40 個の平均が J = {j:.4f}", loc="left", fontsize=10)


def panel_means(ax, matrix, j) -> None:
    means = matrix.mean(0)
    ax.bar([LABEL[c] for c in CONC], means, color=["#c44e52", "#e8a09a", "#e8a09a", "#e8a09a"])
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.3f}\n（J の {v / 4 / j:.0%}）", ha="center", va="bottom", fontsize=8)
    ax.axhline(j, color="k", ls="--", lw=1)
    ax.text(3.45, j, f"J = {j:.3f}", ha="right", va="bottom", fontsize=9)
    ax.set_ylim(0, means.max() * 1.3)
    ax.set_ylabel("10 seed 平均の N0")
    ax.set_title("⑦ 濃度ごとの seed 平均（4 濃度は等しい重み）", loc="left", fontsize=10)


def figure(folder, inputs, a_floor) -> list:
    plt = _pyplot()
    y, yhat = inputs["y"], inputs["yhat"]
    p = parts(y[MAIN_C], yhat[MAIN_C], a_floor)
    pf = parts(y[FLOOR_C], yhat[FLOOR_C], a_floor)
    fig = plt.figure(figsize=(15, 15.5))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.25], hspace=0.45, wspace=0.22, top=0.94, bottom=0.07, left=0.06, right=0.97)
    panel_waves(fig.add_subplot(gs[0, 0]), y[MAIN_C], yhat[MAIN_C], p)
    panel_squared(fig.add_subplot(gs[0, 1]), p)
    panel_response(fig.add_subplot(gs[1, 0]), y[MAIN_C], p)
    panel_ratio(fig.add_subplot(gs[1, 1]), p, a_floor, MAIN_C)
    panel_floor(fig.add_subplot(gs[2, :]), y[FLOOR_C], yhat[FLOOR_C], pf, a_floor)
    panel_matrix(fig.add_subplot(gs[3, 0]), inputs["matrix"], inputs["j"])
    panel_means(fig.add_subplot(gs[3, 1]), inputs["matrix"], inputs["j"])
    fig.suptitle(f"N0 の計算の流れ（段階 A、{SERIES} {STRUCTURE} の代表候補、β*、例は seed {SEED}・{LABEL[MAIN_C]} を外した LOCO 予測）", fontsize=13)
    note = ("N0 = √E ÷ d。E は評価窓 W（刺激開始から 0〜20 s、400 フレーム）での (予測 − 観測)² の平均、d = max(a, a_floor)、a は同じ窓での観測 y′ の RMS。"
            "y′ は記録ごとに刺激前 10 s の平均を引いてから個体平均した観測（%ΔF/F0）。刺激前（灰色の背景）は評価に含めない。薄黄は名目の刺激区間 0〜10 s。"
            f"a_floor = {a_floor:.4f} は、学習用 4 濃度の個体平均の刺激前 RMS の中央値で、開発段階で固定した値。"
            "N0 = 0 は完全一致、N0 = 1 は誤差が応答と同じ大きさ（下限が効かない濃度では 0 を予測したときの値）。"
            "予測はすべて記録した値（021459 の predictions.csv）で、ここで計算した N0・J は記録と一致した（相対 1e-12）。")
    fig.text(0.01, 0.005, textwrap.fill(note, 150), fontsize=8.5, va="bottom")
    paths = []
    for ext, kw in (("png", dict(dpi=200)), ("pdf", {})):
        path = os.path.join(folder, f"n0_illustration.{ext}")
        fig.savefig(path, **kw)
        paths.append(path)
    plt.close(fig)
    return paths


def main() -> None:
    inputs = load_inputs()
    rows = check(inputs)
    with run_folder("n0_illustration", "N0 の計算の流れを段階 A の記録した予測で図示する（説明用。新しい計算・選択なし）") as folder:
        json.dump(dict(source=SOURCE, plan=PLAN, series=SERIES, structure=STRUCTURE, seed=SEED, main_concentration=MAIN_C,
                       floor_concentration=FLOOR_C, a_floor=inputs["a_floor"], j=inputs["j"],
                       sha256={f: file_sha256(os.path.join(SOURCE, f)) for f in
                               ("observed.csv", "predictions.csv", "reproduction.csv", "candidates_ledger.csv")}),
                  open(os.path.join(folder, "config.json"), "w"), indent=1, ensure_ascii=False)
        pd.DataFrame(rows).to_csv(os.path.join(folder, "n0_parts.csv"), index=False)
        for path in figure(folder, inputs, inputs["a_floor"]):
            print(path)


if __name__ == "__main__":
    main()
