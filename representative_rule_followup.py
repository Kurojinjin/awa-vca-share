"""代表解の規則の感度（115346）への critic と外部レビューの指摘を、保存済みの結果だけで確かめる（当てはめ直しはしない）。

1. 入れ子の大小関係：main は oneway・kq_zero を含むので、学習損失は main ≤ 相手のはず。新旧の規則で、成り立つ仕事の割合。
2. main の代表解が入れ替わった仕事（新の学習損失 < 旧）の、評価側の ΔJ・ΔJ_V・ΔJ_Ca（新 − 旧）。
3. 判定の各比較（r = 3、pair）の新旧の ΔX の中央値と δ_P、|ΔX|/δ_P の比、新の ΔX の中央値を旧の δ_P と比べた比（交差確認）。
   向きの反転の行は、main に有利・不利のどちらへ動いたかを書く（ΔX < 0 が main に有利）。
4. 外側の探索（split_set 1）：代表解が 4 開始点の損失最小と違った仕事の割合（点ごと）。選択は評価側の J の平均で、
   最小損失の開始点の評価側の J は保存していないので、best_loss での順位は計算できない。動きうる大きさの目安だけ出す。

対象：判定の split_set 2〜5（1・2）、comparison.csv の全 r = 3 の pair（3）、外側の探索の全仕事（4）。
使い方：python representative_rule_followup.py
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from awa_vca.check_folder import run_folder

PANELS = {"fig1d": ("results/2026-12-03/coupled_evaluation/231132", "results/2026-12-09/representative_rule_sensitivity/093744"),
          "fig5_a": ("results/2026-12-04/fig5_coupled_evaluation/152645", "results/2026-12-09/representative_rule_sensitivity/104235"),
          "fig5_b": ("results/2026-12-04/fig5_coupled_evaluation/153303", "results/2026-12-09/representative_rule_sensitivity/104858")}
COMPARISON = "results/2026-12-09/representative_rule_comparison/115346/comparison.csv"
SEARCHES = {"fig1d": "results/2026-12-03/coupled_search/121543", "fig5_b": "results/2026-12-04/fig5_coupled_search/141606"}
KEYS = ["split_set", "outer_fold", "seed"]
RELATIVE = 1e-9


def judge_jobs(folder: str) -> pd.DataFrame:
    """判定の仕事（split_set 2〜5）の r = 3 の main・oneway・kq_zero。索引 (group, split_set, outer_fold, seed)。"""
    jobs = pd.read_csv(os.path.join(folder, "jobs.csv"))
    jobs = jobs[(jobs.split_set >= 2) & jobs.group.isin(["main_r3", "oneway_r3", "kq_zero_r3"])].copy()
    jobs["j"] = jobs.j_v + jobs.j_ca
    if not np.isfinite(jobs[["fit_loss", "j"]].to_numpy()).all():
        raise ValueError(f"{folder}: 非有限の損失か J がある")
    return jobs.set_index(["group"] + KEYS)


def nesting(panel: str, rule: str, jobs: pd.DataFrame) -> list:
    """main の学習損失 ≤ 相手の学習損失（相対 1e-9 の余裕）の割合。"""
    loss = jobs.fit_loss.unstack("group")
    return [dict(panel=panel, rule=rule, opponent=o, n=len(loss), main_le_opponent=float((loss.main_r3 <= loss[o] * (1 + RELATIVE)).mean()))
            for o in ("oneway_r3", "kq_zero_r3")]


def swapped(panel: str, old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """main の代表解が入れ替わった仕事の評価側の差（新 − 旧）。"""
    o, n = old.loc["main_r3"], new.loc["main_r3"]
    mask = n.fit_loss < o.fit_loss * (1 - RELATIVE)
    d = {q: (n[q] - o[q])[mask] for q in ("j", "j_v", "j_ca")}
    return dict(panel=panel, n_jobs=len(o), n_swapped=int(mask.sum()), j_improved=int((d["j"] < 0).sum()),
                dj_median=float(d["j"].median()), dj_q25=float(d["j"].quantile(0.25)), dj_q75=float(d["j"].quantile(0.75)),
                djv_median=float(d["j_v"].median()), djca_median=float(d["j_ca"].median()),
                dloss_median=float((n.fit_loss - o.fit_loss)[mask].median()))


def cross_check(comparison: pd.DataFrame) -> pd.DataFrame:
    """r = 3 の pair の新旧の ΔX・δ_P と比。"""
    rows = comparison[(comparison.kind == "pair") & (comparison.r == 3)].copy()
    rows["old_ratio"] = rows.old_delta_med / rows.delta_p_old
    rows["new_ratio"] = rows.new_delta_med / rows.delta_p_new
    rows["new_over_old_delta_p"] = rows.new_delta_med / rows.delta_p_old
    rows["new_beyond_old_delta_p"] = rows.new_delta_med < -rows.delta_p_old
    rows["reversal_toward"] = np.where(rows.category != "向きの反転", "",
                                       np.where(rows.new_delta_med < 0, "main に有利へ", "main に不利へ"))
    return rows[["panel", "hypothesis", "opponent", "quantity", "old_label", "new_label", "old_wins", "new_wins", "old_delta_med", "new_delta_med",
                 "delta_p_old", "delta_p_new", "old_ratio", "new_ratio", "new_over_old_delta_p", "new_beyond_old_delta_p", "category", "reversal_toward"]]


def search_mismatch(panel: str, folder: str) -> pd.DataFrame:
    """外側の探索：代表解の損失が開始点の最小より相対 1e-9 を超えて大きい仕事の割合（群・点ごと）と、選ばれた点の印。"""
    jobs = pd.read_csv(os.path.join(folder, "jobs.csv"))
    jobs = jobs[~jobs.model.isin(["tandem", "filter"])].copy()  # リッジの読み出しは多開始点の当てはめをしない
    best = jobs.start_losses.map(lambda s: np.nanmin(json.loads(s)))
    jobs["mismatch"] = jobs.fit_loss > best * (1 + RELATIVE)
    selection = pd.read_csv(os.path.join(folder, "selection.csv"))
    table = jobs.groupby(["group", "point"]).agg(n=("mismatch", "size"), mismatch=("mismatch", "mean")).reset_index()
    table["selected"] = [any((selection.group == g) & (selection.point == p)) for g, p in zip(table.group, table.point)]
    table.insert(0, "panel", panel)
    return table


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> None:
    nest_rows, swap_rows = [], []
    for panel, (old_folder, new_folder) in PANELS.items():
        old, new = judge_jobs(old_folder), judge_jobs(new_folder)
        nest_rows += nesting(panel, "best_met", old) + nesting(panel, "best_loss", new)
        swap_rows.append(swapped(panel, old, new))
    cross = cross_check(pd.read_csv(COMPARISON))
    search = pd.concat([search_mismatch(p, f) for p, f in SEARCHES.items()], ignore_index=True)
    with run_folder("representative_rule_followup", "代表解の規則の感度への critic・外部レビューの指摘を、保存済みの結果で確かめる（入れ子の大小、入れ替わった仕事の ΔJ、δ_P の交差確認、外側の探索の食い違い）") as out:
        pd.DataFrame(nest_rows).to_csv(os.path.join(out, "nesting.csv"), index=False)
        pd.DataFrame(swap_rows).to_csv(os.path.join(out, "swapped_main.csv"), index=False)
        cross.to_csv(os.path.join(out, "cross_check.csv"), index=False)
        search.to_csv(os.path.join(out, "search_mismatch.csv"), index=False)
        inputs = [os.path.join(f, "jobs.csv") for pair in PANELS.values() for f in pair] + [COMPARISON] + \
                 [os.path.join(f, n) for f in SEARCHES.values() for n in ("jobs.csv", "selection.csv")]
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(panels=PANELS, comparison=COMPARISON, searches=SEARCHES, relative=RELATIVE, argv=sys.argv,
                           script_sha256=sha256(__file__), inputs_sha256={p: sha256(p) for p in inputs}), f, ensure_ascii=False, indent=1)
        pd.set_option("display.width", 250)
        print(pd.DataFrame(nest_rows).to_string())
        print(pd.DataFrame(swap_rows).round(4).to_string())
        print(cross.round(4).to_string())
        print(search[search.selected].round(3).to_string())
        print(search.groupby(["panel", "group"]).mismatch.median().round(3).to_string())
        print(f"出力：{out}")


if __name__ == "__main__":
    main()
