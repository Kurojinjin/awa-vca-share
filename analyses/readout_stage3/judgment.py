"""段階 3 の判定（docs/coupled/ca_readout_state_plan.md 第 4 版 5 節・6 節）：Ca の読み出し元を分けたモデル（新）と、保存した main_r3 の比較。新しい当てはめはしない。

入力：新の評価側の結果フォルダ（analyses/readout_stage3/state.py evaluation）と、保存した main の結果フォルダ（ca_readout_state.PANELS）。
- 波形の誤差（5.2 節）：ΔX = 新 − main の J_Ca・J_V・10⁻⁶ の V の山の誤差・J を、coupled_judgment.evaluate_pair（fold の値は seed の平均）と 10⁻⁹ の関門で判定する。
- 時間の条件（5.1 節、案 1）：条件ごとに time_condition。fold の値は seed の中央値、新だけ未算出は +∞（新の負け）、main だけ未算出・両方未算出は除外。
- 分類（5.3 節）：classify。終了の条件（6 節）：非収束（met < 40/80）、境界への集中（τ_c の張り付き ≥ 41/80）。
- 併記：入れ子の破れの仕事を除いた判定、新・main ともに met の仕事だけの判定（δ は全仕事のもの。判定は変えない）。
結果：results/<日付>/ca_readout_judgment/<時刻>/（measures.csv、time_cells.csv、time_conditions.csv、labels.csv、summary.csv、REPORT.md）。

使い方（リポジトリの直下で）：
    python -m analyses.readout_stage3.judgment Fig1D results/<日付>/ca_readout_state/<時刻>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig5 import data as fig5_data
from analyses.readout_stage3 import prediction_timing as pt
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.base.timebase import ALL_C
from analyses.readout_stage3.state import MAIN_GROUP, NEST_TOLERANCE, PANELS

RUN_NAME = "ca_readout_judgment"
NEW_GROUP = "readout_state_r3"
JUDGMENT_CONFIG = dict(Fig1D="configs/coupled_judgment.json", Fig5AB_case_b="configs/fig5_coupled_judgment.json")
READ_INPUTS = dict(Fig1D=cj.read_inputs, Fig5AB_case_b=fig5_data.read_inputs)
MIN_SEEDS = 3                   # fold を使うのに要る、除外していないセルの数（5 のうち）
MIN_USABLE_FOLDS = 14           # 判定の 16 fold のうち、使える fold がこれ未満なら比較不能
MAX_EXCLUDED_CELLS = 16         # 判定の 80 セルのうち、除外したセルがこれを超えたら比較不能
MIN_PAIR_FOLDS = 8              # δ_P,t の seed の組に要る fold の数
MIN_MET = 40                    # 判定の 80 仕事のうち met がこれ未満なら非収束
MIN_BOUND = 41                  # 判定の 80 仕事のうち τ_c の張り付きがこれ以上なら境界への集中
QUANTITIES = dict(J_Ca="j_ca", J_V="j_v", peak="peak")


# ---------------------------------------------------------------- 時間の条件（5.1 節）
def cell_values(e_new: np.ndarray, e_main: np.ndarray, obs_ok: np.ndarray) -> tuple:
    """e₅₀ (F, S)（未算出は NaN）、観測の t50 が算出できた fold (F,) → ΔX (F, S)（除外は NaN、新だけ未算出は +∞）と状態 (F, S) の文字列。"""
    both, only_main_missing = np.isfinite(e_new) & np.isfinite(e_main), np.isfinite(e_new) & ~np.isfinite(e_main)
    only_new_missing = ~np.isfinite(e_new) & np.isfinite(e_main)
    delta = np.full(e_new.shape, np.nan)
    delta[both] = np.abs(e_new[both]) - np.abs(e_main[both])
    delta[only_new_missing] = np.inf
    status = np.where(both, "both", np.where(only_new_missing, "new_missing", np.where(only_main_missing, "main_missing", "both_missing")))
    status[~obs_ok] = "obs_missing"
    delta[~obs_ok] = np.nan
    return delta, status


def fold_values(delta: np.ndarray, keep: np.ndarray, reduce) -> tuple:
    """ΔX (F, S)、keep (F, S) bool（数えるセル）→ fold の値 (F,)（使えない fold は NaN）と、数えたセルの数 (F,)。"""
    counts = keep.sum(axis=1)
    values = np.array([reduce(row[k]) if k.sum() >= MIN_SEEDS else np.nan for row, k in zip(delta, keep)])
    return values, counts


def delta_p_finite(delta: np.ndarray, folds: np.ndarray) -> float:
    """δ_P,t：seed の組ごとに、folds のうち両方のセルが有限な fold の差の中央値、その絶対値の組の最大。fold が MIN_PAIR_FOLDS 未満の組は使わない。無ければ NaN。"""
    medians = []
    for a in range(delta.shape[1]):
        for b in range(a + 1, delta.shape[1]):
            ok = folds & np.isfinite(delta[:, a]) & np.isfinite(delta[:, b])
            if ok.sum() >= MIN_PAIR_FOLDS:
                medians.append(abs(float(np.median(delta[ok, a] - delta[ok, b]))))
    return max(medians) if medians else float("nan")


def time_condition(e_new: np.ndarray, e_main: np.ndarray, obs_ok: np.ndarray, sets: np.ndarray, judge: np.ndarray, config: dict) -> dict:
    """1 条件の時間の判定。e₅₀ (F, S)、obs_ok (F,)、sets (F,)、judge (F,) bool（判定の fold）。
    label：近づいた・遠ざかった・保留・区別できない・比較不能。"""
    delta, status = cell_values(e_new, e_main, obs_ok)
    x, counts = fold_values(delta, ~np.isnan(delta), np.median)
    usable = judge & ~np.isnan(x)                       # +∞ の fold（新の負けが中央値）も使う
    excluded = int(np.isin(status[judge], ["main_missing", "both_missing", "obs_missing"]).sum())
    dp = delta_p_finite(delta, usable)
    counts_by = {name: int((status[judge] == name).sum()) for name in ("both", "new_missing", "main_missing", "both_missing", "obs_missing")}
    row = dict(n_usable_folds=int(usable.sum()), n_excluded_cells=excluded, delta_p_t=dp, **counts_by)
    if usable.sum() < MIN_USABLE_FOLDS or excluded > MAX_EXCLUDED_CELLS or not np.isfinite(dp):
        return dict(row, label="比較不能", x_median=float("nan"), wins=None, losses=None, delta=delta, status=status, x=x)
    rules = config["criteria"]["judge"]
    scope = cj.judge_scope(x[usable], sets[usable], dp, rules["min_wins"], rules["min_sets"])
    label = dict(支持="近づいた", 悪い="遠ざかった").get(scope["label"], scope["label"])
    return dict(row, label=label, x_median=float(np.median(x[usable])), wins=scope["wins"], losses=scope["losses"], set_neg=scope["set_neg"], set_pos=scope["set_pos"],
                delta=delta, status=status, x=x)


def panel_time(labels: list) -> str:
    """条件ごとの時間の判定 → パネル：満たす・悪い・比較不能・満たさない。"""
    if "比較不能" in labels:
        return "比較不能"
    if "遠ざかった" in labels:
        return "悪い"
    if all(label == "近づいた" for label in labels):
        return "満たす"
    return "満たさない"


# ---------------------------------------------------------------- 分類（5.3 節）
def classify(nonconverged: bool, time: str, j_ca: str, j_v: str, peak: str) -> str:
    """上から順にあてはめる。j_ca・j_v・peak は関門をかけたあとの判定（「支持」は新が良い、「悪い」は新が悪い）。"""
    v_bad = j_v == "悪い" or peak == "悪い"
    if nonconverged or time == "比較不能":
        return "評価困難"
    if j_ca == "支持" and time == "満たす" and not v_bad:
        return "Ca の波形・立ち上がりの改善が基準を満たした"
    if time == "満たす" and j_ca not in ("支持", "悪い") and not v_bad:
        return "立ち上がりのみ改善"
    if j_ca == "支持" and time == "満たさない" and not v_bad:
        return "Ca の誤差のみ改善"
    if (j_ca == "支持" or time == "満たす") and (v_bad or j_ca == "悪い" or time == "悪い"):
        return "改善に伴うトレードオフ"
    return "一貫した改善を確認できず"


# ---------------------------------------------------------------- 併記（判定は変えない）
def masked_label(delta: np.ndarray, keep: np.ndarray, sets: np.ndarray, judge: np.ndarray, dp: float, config: dict, reduce) -> dict:
    """keep のセルだけで fold の値を作り直した判定（δ は全仕事のもの）。"""
    x, _ = fold_values(delta, keep & ~np.isnan(delta), reduce)
    usable = judge & ~np.isnan(x)
    if usable.sum() == 0 or not np.isfinite(dp):
        return dict(label="比較不能", n_folds=int(usable.sum()))
    rules = config["criteria"]["judge"]
    return dict(label=cj.judge_scope(x[usable], sets[usable], dp, rules["min_wins"], rules["min_sets"])["label"], n_folds=int(usable.sum()))


# ---------------------------------------------------------------- パネル
def t50_cells(ca_hat: np.ndarray, condition: int) -> np.ndarray:
    """予測 (F, S, 5, 600) → t50 (F, S)（未算出は NaN）。"""
    k = ALL_C.index(condition)
    return np.array([[pt.read_t50(ca_hat[f, s, k], "none")["t50"] for s in range(ca_hat.shape[1])] for f in range(ca_hat.shape[0])])


def job_flags(run: dict, group: str) -> dict:
    """(F, S) の fit_loss・met・τ_c の張り付き。"""
    jobs = run["jobs"].loc[cj.group_cells(run, group).ravel()]
    shape = (len(run["keys"]), len(run["seeds"]))
    return dict(fit_loss=jobs.fit_loss.to_numpy().reshape(shape), met=jobs.met.astype(bool).to_numpy().reshape(shape),
                tau_c_bound=jobs.at_bound.fillna("").str.contains("tau_c:").to_numpy().reshape(shape))


def check_same_folds(main: dict, new: dict) -> None:
    if main["keys"] != new["keys"] or main["seeds"] != new["seeds"]:
        raise ValueError("新と main の fold・seed が違う")
    for name in ("eval_mean_v", "eval_mean_ca", "d_v", "d_ca", "rho"):
        if not np.allclose(main[name], new[name], rtol=1e-12, atol=0):
            raise ValueError(f"新と main の {name} が違う（同じデータ・分割で当てはめていない）")


def judge_panel(panel: str, main: dict, new: dict, inputs: dict, config: dict, new_group: str = NEW_GROUP) -> dict:
    """1 パネルの判定。main・new は coupled_judgment.read_run の返り値。返り値：表と分類。"""
    check_same_folds(main, new)
    sets = np.array([k[0] for k in main["keys"]])
    judge = np.isin(sets, config["judge_split_sets"])
    m_main, m_new = cj.group_measures(main, inputs, MAIN_GROUP, config), cj.group_measures(new, inputs, new_group, config)
    gate_new, gate_main = cj.gate_row(new_group, m_new, inputs, config), cj.gate_row(MAIN_GROUP, m_main, inputs, config)
    f_main, f_new = job_flags(main, MAIN_GROUP), job_flags(new, new_group)
    broken = f_new["fit_loss"] > f_main["fit_loss"] * (1 + NEST_TOLERANCE)
    met_both = f_new["met"] & f_main["met"]
    labels = []
    deltas = {name: m_new[key] - m_main[key] for name, key in QUANTITIES.items()}
    deltas["J"] = deltas["J_Ca"] + deltas["J_V"]
    for name, delta in deltas.items():
        row = cj.evaluate_pair(delta, sets, config)
        labels.append(dict(quantity=name, label=cj.gated(row["label_judge"], gate_new["gate_ok"], gate_main["gate_ok"]), label_ungated=row["label_judge"],
                           delta_med=row["delta_med_judge"], delta_p=row["delta_p_judge"], wins=row["wins_judge"], losses=row["losses_judge"],
                           without_broken=masked_label(delta, ~broken, sets, judge, row["delta_p_judge"], config, np.mean)["label"],
                           met_both_only=masked_label(delta, met_both, sets, judge, row["delta_p_judge"], config, np.mean)["label"]))
    _, ca_main = cj.group_predictions(main, MAIN_GROUP)
    _, ca_new = cj.group_predictions(new, new_group)
    conditions, cells = [], []
    for c in PANELS[panel]["eligible"]:
        obs = np.array([pt.read_t50(main["eval_mean_ca"][f, ALL_C.index(c)], "none")["t50"] for f in range(len(main["keys"]))])
        e_new, e_main = t50_cells(ca_new, c) - obs[:, None], t50_cells(ca_main, c) - obs[:, None]
        result = time_condition(e_new, e_main, np.isfinite(obs), sets, judge, config)
        dp = result["delta_p_t"]
        reversal = np.isfinite(e_new) & np.isfinite(e_main) & judge[:, None]
        conditions.append(dict({k: v for k, v in result.items() if k not in ("delta", "status", "x")}, c=c,
                               late_to_early=int((reversal & (e_main > 0) & (e_new < 0)).sum()), early_to_late=int((reversal & (e_main < 0) & (e_new > 0)).sum()),
                               e50_new_median=float(np.nanmedian(e_new[judge])), e50_main_median=float(np.nanmedian(e_main[judge])),
                               without_broken=masked_label(result["delta"], ~broken, sets, judge, dp, config, np.median)["label"],
                               met_both_only=masked_label(result["delta"], met_both, sets, judge, dp, config, np.median)["label"]))
        for f, key in enumerate(main["keys"]):
            for s, seed in enumerate(main["seeds"]):
                cells.append(dict(c=c, split_set=key[0], outer_fold=key[1], seed=seed, e50_new=e_new[f, s], e50_main=e_main[f, s], delta=result["delta"][f, s],
                                  status=result["status"][f, s], fold_value=result["x"][f], nest_broken=bool(broken[f, s])))
    labels, conditions = pd.DataFrame(labels), pd.DataFrame(conditions)
    time = panel_time(conditions.label.tolist())
    n_met, n_bound, n_broken = int(f_new["met"][judge].sum()), int(f_new["tau_c_bound"][judge].sum()), int(broken[judge].sum())
    label_of = dict(zip(labels.quantity, labels.label))
    summary = dict(panel=panel, classification=classify(n_met < MIN_MET, time, label_of["J_Ca"], label_of["J_V"], label_of["peak"]), time=time,
                   j_ca=label_of["J_Ca"], j_v=label_of["J_V"], peak=label_of["peak"], j=label_of["J"], n_judged_jobs=int(judge.sum() * len(main["seeds"])),
                   met_new=n_met, met_main=int(f_main["met"][judge].sum()), nonconverged=n_met < MIN_MET, tau_c_bound=n_bound, boundary_concentration=n_bound >= MIN_BOUND,
                   nest_broken=n_broken, nest_broken_half=n_broken >= 40, gate_new=gate_new["gate_ok"], gate_main=gate_main["gate_ok"])
    return dict(summary=pd.DataFrame([summary]), labels=labels, conditions=conditions, cells=pd.DataFrame(cells))


# ---------------------------------------------------------------- 実行
def report_text(args: argparse.Namespace, out: str, tables: dict) -> str:
    s = tables["summary"].iloc[0]
    lines = [f"# 段階 3 の判定（{args.panel}）", "", f"- 計画：docs/coupled/ca_readout_state_plan.md 第 4 版。新：{args.new_folder}、main：{PANELS[args.panel]['folder']}。結果フォルダ：{out}。",
             f"- 判定の fold は split_set {tables['config']['judge_split_sets']}。数値は条件ごとの表と CSV。解釈はこのファイルには書かない（統合の文書で行う）。", "",
             "## 分類（5.3 節）と終了の条件（6 節）", "", markdown_table(tables["summary"], 4), ""]
    if s.nest_broken_half:
        lines += ["- 判定の 80 仕事のうち入れ子の破れが 40 以上：新と main の差は最適化の差を含み、構造の効果として読まない（計画 6 節）。", ""]
    if s.boundary_concentration:
        lines += ["- 境界への集中：τ_c の値は解釈しない（計画 6 節）。分類には入れない。", ""]
    lines += ["## 波形の誤差（5.2 節。ΔX = 新 − main、fold の値は seed の平均。label は 10⁻⁹ の関門のあと）", "", markdown_table(tables["labels"], 4), "",
              "## 時間の条件（5.1 節、案 1。fold の値は seed の中央値。without_broken・met_both_only は併記で判定に使わない）", "",
              markdown_table(tables["conditions"], 4), "",
              "- late_to_early：e₅₀(main) > 0 かつ e₅₀(新) < 0 のセル（遅すぎ → 早すぎ）、early_to_late はその逆。判定の fold だけ。セルごとの値は time_cells.csv。", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    with open(JUDGMENT_CONFIG[args.panel]) as f:
        config = json.load(f)
    main, new = cj.read_run(PANELS[args.panel]["folder"]), cj.read_run(args.new_folder)
    with run_folder(RUN_NAME, f"段階 3 の判定（{args.panel}、新 {args.new_folder}）") as out:
        print(out, flush=True)
        inputs = READ_INPUTS[args.panel](main)
        tables = judge_panel(args.panel, main, new, inputs, config)
        for name in ("summary", "labels", "conditions", "cells"):
            tables[name].to_csv(os.path.join(out, f"{dict(cells='time_cells', conditions='time_conditions').get(name, name)}.csv"), index=False)
        tables["config"] = config
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), sha256={p: data.file_sha256(p) for p in ["analyses/readout_stage3/judgment.py", "analyses/coupled_fig1d/judgment.py", "analyses/readout_stage3/prediction_timing.py",
                                                                                                    "awa_vca/base/response_timing.py", JUDGMENT_CONFIG[args.panel]]}), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(args, out, tables))
        print(markdown_table(tables["summary"], 4))


def main_cli(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("panel", choices=list(PANELS))
    parser.add_argument("new_folder")
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main_cli(sys.argv[1:]))
