"""最適化の段階（4 濃度 LOCO の探索）の代表候補の、N0 の内訳（既存の探索記録を読むだけ。新しい予測・採点はしない）。

使い方：python v_stage_a_breakdown.py
対象：results/2026-11-12/155550_v_search の representatives.csv の 10 件（2 範囲 × 5 構造）。
各候補の記録（evaluations.jsonl の 1 行）には、β* での (選択用 seed 10, 濃度 4) の NRMSE・E・E_stim・E_post と、濃度ごとの分母 d がある。

内訳（濃度 c、seed s。W = フレーム 200〜599、刺激中 200〜399、刺激後 400〜599。単位は %ΔF/F0）
  E_cs = mean_W (ŷ − y′)² = (E_stim + E_post) / 2          二乗誤差（M0 の要素）
  RMSE_cs = sqrt(E_cs)
  d_c = max(a_c, a_floor)、a_c = sqrt(mean_W y′_c²)       分母（10⁻⁹ は下限が効く）
  N0_cs = RMSE_cs / d_c
  J = mean_{c,s} N0_cs                                     各濃度の J への寄与 = mean_s N0_cs / 4
予測 0 の値（同じ式で ŷ = 0）は、train の観測から計算して並べる（観測の読み込みは探索と同じ v_search.load_train）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json

import numpy as np
import pandas as pd

import v_metrics as vm
import v_search as vs
from awa_vca import output
from awa_vca.plot import _pyplot

SEARCH = "results/2026-11-12/155550_v_search"
CONC = [-9.0, -8.0, -6.0, -5.0]          # 記録の配列の濃度の順（d の値で照合する）
STRUCTURES = ["S128", "S256", "T128-tied", "T128", "T128-both"]


def find_record(rep_row: pd.Series) -> dict:
    """代表候補の記録を、representatives.csv の方法の stream から (rep, trial) で探す。
    TPE の最初の 128 点は Sobol と共有で、Sobol の stream にだけ記録がある。ちょうど 1 件でなければ止める。"""
    method = "sobol" if rep_row.method == "sobol" or int(rep_row.trial) <= 128 else "tpe"
    path = os.path.join(SEARCH, "streams", f"{rep_row.series}_{rep_row.structure}_rep{int(rep_row.rep)}_{method}", "evaluations.jsonl")
    hits = [r for r in map(json.loads, open(path)) if r["trial"] == int(rep_row.trial)]
    if len(hits) != 1:
        raise ValueError(f"記録が 1 件でない: {rep_row.series} {rep_row.structure} rep{rep_row.rep} trial{rep_row.trial} → {len(hits)}")
    r = hits[0]
    if r["j"] != rep_row.j:
        raise ValueError(f"J が representatives.csv と違う: {r['j']} と {rep_row.j}")
    return r


def observed_targets() -> dict:
    """濃度ごとの観測の目標 y′_c (600,)：個体平均から刺激前の平均を引いたもの。"""
    voltage, log10_c = vs.load_train()
    return {c: vm.baseline_correct(voltage[log10_c == c].mean(0)) for c in CONC}


def breakdown_rows(rep_row: pd.Series, record: dict, a_floor: float) -> list:
    n0 = np.array(record["nrmse_at_beta"])      # (seeds, concentrations)
    e = np.array(record["e_at_beta"])
    e_stim = np.array(record["e_stim_at_beta"])
    e_post = np.array(record["e_post_at_beta"])
    d = np.array(record["d"])
    if not np.allclose(e, (e_stim + e_post) / 2, rtol=1e-12, atol=0):
        raise ValueError("E ≠ (E_stim + E_post) / 2")
    if not np.allclose(n0, np.sqrt(e) / d, rtol=1e-12, atol=0):
        raise ValueError("N0 ≠ sqrt(E) / d")
    rows = []
    for k, c in enumerate(CONC):
        rows.append(dict(series=rep_row.series, structure=rep_row.structure, concentration=c, beta=record["beta"],
                         n0=n0[:, k].mean(), n0_seed_min=n0[:, k].min(), n0_seed_max=n0[:, k].max(),
                         contribution_to_j=n0[:, k].mean() / len(CONC), share_of_j=n0[:, k].mean() / len(CONC) / n0.mean(),
                         m0=e[:, k].mean(), rmse=np.sqrt(e[:, k]).mean(), d=d[k], floor_active=bool(d[k] == a_floor),
                         e_stim=e_stim[:, k].mean(), e_post=e_post[:, k].mean(),
                         stim_share_of_e=e_stim[:, k].mean() / (e_stim[:, k].mean() + e_post[:, k].mean()), j=record["j"]))
    return rows


def zero_rows(targets: dict, a_floor: float) -> pd.DataFrame:
    """予測 0 の同じ内訳。"""
    rows = []
    for c, y in targets.items():
        zero = np.zeros_like(y)
        e = float(vm.squared_error(zero, y, 0.0))
        d = float(vm.denominator(y, a_floor))
        rows.append(dict(concentration=c, a_c=float(vm.response_rms(y)), d=d, floor_active=d == a_floor, m0=e, rmse=np.sqrt(e), n0=np.sqrt(e) / d,
                         e_stim=float(vm.squared_error(zero, y, 0.0, vm.STIM)), e_post=float(vm.squared_error(zero, y, 0.0, vm.POST))))
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, zero: pd.DataFrame, folder: str) -> None:
    """濃度ごとの N0（seed の最小〜最大）と、E の刺激中・刺激後の内訳。"""
    plt = _pyplot()
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    labels = {-9.0: "10$^{-9}$", -8.0: "10$^{-8}$", -6.0: "10$^{-6}$", -5.0: "10$^{-5}$"}
    for k, c in enumerate(CONC):
        z = zero[zero.concentration == c].iloc[0]
        for row, series in enumerate(("current", "wide")):
            ax = axes[row, k]
            t = table[(table.series == series) & (table.concentration == c)].set_index("structure").loc[STRUCTURES]
            x = np.arange(len(STRUCTURES))
            ax.bar(x - 0.2, t.e_stim / 2 / z.d ** 2, 0.4, label="刺激中の寄与（E_stim/2 ÷ d²）", color="C0")
            ax.bar(x - 0.2, t.e_post / 2 / z.d ** 2, 0.4, bottom=t.e_stim / 2 / z.d ** 2, label="刺激後の寄与（E_post/2 ÷ d²）", color="C1")
            ax.errorbar(x + 0.2, t.n0, yerr=[t.n0 - t.n0_seed_min, t.n0_seed_max - t.n0], fmt="o", color="k", ms=4, label="N0（seed 平均・最小〜最大）")
            ax.axhline(z.n0, color="r", ls="--", lw=0.8, label="予測 0 の N0")
            ax.set_xticks(x)
            ax.set_xticklabels(STRUCTURES, rotation=30, fontsize=8)
            ax.set_title(f"{series}・外した濃度 {labels[c]}（d = {z.d:.3f}{'、下限' if z.floor_active else ''}）", fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("最適化の段階（4 濃度 LOCO、選択用 seed 10 個）の代表候補：濃度ごとの N0 と、E/d²（= N0² の seed 平均の目安）の刺激中・刺激後の内訳", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "stage_a_breakdown.png"), dpi=130)
    plt.close(fig)


def report(table: pd.DataFrame, zero: pd.DataFrame, a_floor: float) -> str:
    lines = ["# 最適化の段階（4 濃度 LOCO）の代表候補：N0 の内訳", "",
             f"- 元：`{SEARCH}`（representatives.csv の 10 件。各候補の記録の β* での値）。新しい予測・採点はしていない。スクリプト：`v_stage_a_breakdown.py`。",
             "- 得点は候補の選択に使ったもの（性能の推定ではない）。選択用 seed 10 個の平均と最小〜最大。単位は %ΔF/F0。",
             f"- 式：E = mean_W(ŷ − y′)² = (E_stim + E_post)/2、RMSE = √E、d = max(a_c, a_floor)（a_floor = {a_floor:.4f}）、N0 = RMSE/d、J = 4 濃度 × 10 seed の N0 の平均。",
             "  各候補で E = (E_stim + E_post)/2 と N0 = √E/d を記録の値で照合した（相対 1e-12）。", "",
             "## 1. 予測 0 と観測の尺度（濃度ごと）", "",
             "| 濃度 | a_c（応答の RMS） | d | 下限 | E（= a_c²） | E_stim | E_post | N0 |", "|---|---|---|---|---|---|---|---|"]
    for _, z in zero.iterrows():
        lines.append(f"| {z.concentration:.0f} | {z.a_c:.4f} | {z.d:.4f} | {'効く' if z.floor_active else '—'} | {z.m0:.4f} | {z.e_stim:.4f} | {z.e_post:.4f} | {z.n0:.3f} |")
    lines += ["", "## 2. 濃度ごとの N0 と J への寄与", "",
              "| 範囲 | 構造 | J | 10⁻⁹ | 10⁻⁸ | 10⁻⁶ | 10⁻⁵ | 10⁻⁹ の寄与の割合 |", "|---|---|---|---|---|---|---|---|"]
    for (series, structure), g in table.groupby(["series", "structure"], sort=False):
        g = g.set_index("concentration")
        cells = " | ".join(f"{g.loc[c, 'n0']:.3f} [{g.loc[c, 'n0_seed_min']:.3f}, {g.loc[c, 'n0_seed_max']:.3f}]" for c in CONC)
        lines.append(f"| {series} | {structure} | {g.j.iloc[0]:.3f} | {cells} | {g.loc[-9.0, 'share_of_j']:.0%} |")
    lines += ["", "## 3. 誤差の大きさ（RMSE、%ΔF/F0）と刺激中・刺激後の内訳", "",
              "RMSE は seed ごとの √E の平均。「刺激中の割合」は E_stim ÷ (E_stim + E_post)。", "",
              "| 範囲 | 構造 | 濃度 | RMSE | d | N0 | E_stim | E_post | 刺激中の割合 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r.series} | {r.structure} | {r.concentration:.0f} | {r.rmse:.4f} | {r.d:.4f} | {r.n0:.3f} | {r.e_stim:.4f} | {r.e_post:.4f} | {r.stim_share_of_e:.0%} |")
    z = zero.set_index("concentration")
    lines += ["", "## 4. 読み方の注意", "",
              f"- 10⁻⁹ は a_c = {z.loc[-9.0, 'a_c']:.4f} < a_floor なので、d は下限 {a_floor:.4f}。10⁻⁹ の N0 は、応答に対する相対誤差ではなく、下限の尺度に対する誤差。",
              "- J は 4 濃度に等しい重みの平均なので、10⁻⁹ の N0（1 を超える）が J に占める割合は、他の濃度より大きい（2 節の最後の列）。",
              "- 刺激後の誤差（E_post）には、刺激前の基線の傾き（基準補正は一定のずれだけを除く）の影響も含まれうる。",
              "- 図：stage_a_breakdown.png（棒は E_stim/2 ÷ d² と E_post/2 ÷ d² の積み上げ。和は E/d² の seed 平均で、N0² の seed 平均に等しい）。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    a_floor = float(json.load(open(os.path.join(SEARCH, "plan.json")))["a_floor"])
    reps = pd.read_csv(os.path.join(SEARCH, "representatives.csv"), float_precision="round_trip")
    rows = []
    for _, rep_row in reps.iterrows():
        record = find_record(rep_row)
        if not np.allclose(record["d"][0], a_floor, rtol=0, atol=0):
            raise ValueError(f"10⁻⁹ の d が a_floor でない: {record['d'][0]}")
        rows += breakdown_rows(rep_row, record, a_floor)
    order = {s: i for i, s in enumerate(STRUCTURES)}
    table = pd.DataFrame(rows).sort_values(["series", "structure", "concentration"], key=lambda col: col.map(order) if col.name == "structure" else col)
    zero = zero_rows(observed_targets(), a_floor)
    for c in CONC:
        if not np.isclose(zero.set_index("concentration").loc[c, "d"], table[table.concentration == c].d.iloc[0], rtol=1e-12):
            raise ValueError(f"観測から計算した d が記録と違う: {c}")
    with output.run_folder("v_stage_a_breakdown", "最適化の段階（4 濃度 LOCO）の代表候補の N0 の内訳（既存の記録を読むだけ）") as folder:
        table.to_csv(os.path.join(folder, "breakdown.csv"), index=False)
        zero.to_csv(os.path.join(folder, "zero_prediction.csv"), index=False)
        plot(table, zero, folder)
        with open(os.path.join(folder, "REPORT.md"), "w") as fh:
            fh.write(report(table, zero, a_floor))
        print(folder)


if __name__ == "__main__":
    main()
