"""代表解の規則の感度：best_loss で当てはめ直した本評価に既存の判定を当て、元の判定と 4 段で比べる（docs/coupled/representative_rule_sensitivity_plan.md 第 4 版 7・8 節、2026-12-09）。

入力：analyses/search_checks/representative_rule_sensitivity.py の結果フォルダ 3 つ（Fig1D、Fig5AB 案 A、案 B）。
手順：
1. 既存の判定のスクリプトを変えずに当てる（結果はこのフォルダの下の同名のフォルダに入る）：
   coupled_judgment（Fig1D）、fig5_coupled_judgment（案 A・B）、null_comparison（Fig1D の学習平均の帰無）、null_noise_comparison（3 評価 × 帰無 3 つ）。
2. 元の判定（014927、154015、100038、195204）と、比較ごとに 4 段で分類する（判定の split_set 2〜5 の列 *_judge）：
   向きの反転：ΔX の中央値の符号が変わった（どちらかが 0 なら反転としない）。
   同じ：分類が同じで、勝ち数の差 ≤ 2。
   小さな動き：分類が同じで勝ち数が 3 以上動いた。または分類が変わったが、元の判定が閾値の近く
     （勝ち・負けのどちらかが min_wins から 1 以内、または |ΔX の中央値 ± δ_P| ≤ 0.1 δ_P）。
   分類の変化：上のどれにも当たらない。
3. 代表解が入れ替わった仕事の数と、選ばれた解の q_opt・張り付きの数を、新旧・モデル別に出す（判定の split_set 2〜5）。
使い方（リポジトリの直下で）：python -m analyses.search_checks.representative_rule_comparison <Fig1D の新> <案 A の新> <案 B の新>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import contextlib
import json
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as coupled_judgment
from analyses.coupled_fig5 import judgment as fig5_coupled_judgment
from analyses.coupled_fig1d import null_comparison as null_comparison
from analyses.coupled_fig1d import null_noise_comparison as null_noise_comparison
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "representative_rule_comparison"
MIN_WINS = 12
NEAR_WINS = 1
NEAR_DELTA = 0.1
JUDGE_SETS = [2, 3, 4, 5]
OLD = dict(
    original=dict(fig1d="results/2026-12-03/coupled_evaluation/231132", fig5_a="results/2026-12-04/fig5_coupled_evaluation/152645",
                  fig5_b="results/2026-12-04/fig5_coupled_evaluation/153303"),
    pairs=dict(fig1d="results/2026-12-04/coupled_judgment/014927", fig5_a="results/2026-12-04/fig5_coupled_judgment/154015/case_a",
               fig5_b="results/2026-12-04/fig5_coupled_judgment/154015/case_b"),
    nulls=dict(fig1d="results/2026-12-04/null_comparison/100038", fig5_a="results/2026-12-04/fig5_coupled_judgment/154015/case_a",
               fig5_b="results/2026-12-04/fig5_coupled_judgment/154015/case_b"),
    noise="results/2026-12-04/null_noise_comparison/195204",
)
NOISE_NAMES = dict(fig1d="fig1d", fig5_a="fig5_case_a", fig5_b="fig5_case_b")
PAIR_KEYS = ["hypothesis", "r", "main", "opponent", "quantity"]
NULL_KEYS = ["group", "quantity"]
NOISE_KEYS = ["null", "group", "quantity"]
FIELDS = ["label_judge", "wins_judge", "losses_judge", "delta_med_judge", "delta_p_judge"]


def subfolder_run(parent: str):
    """既存のスクリプトの run_folder の代わり：parent/<そのスクリプトの名前>/ に書く。"""
    @contextlib.contextmanager
    def run(name: str, purpose: str):
        folder = os.path.join(parent, name)
        os.makedirs(folder)
        yield folder
    return run


def run_judgments(out: str, new: dict) -> dict:
    """既存の判定を新しい本評価に当てる。返り値：評価ごとの {pairs, nulls, noise} のフォルダ。"""
    for module in (coupled_judgment, fig5_coupled_judgment, null_comparison, null_noise_comparison):
        module.run_folder = subfolder_run(out)
    coupled_judgment.main(["analyses/coupled_fig1d/judgment.py", "configs/coupled_judgment.json", new["fig1d"]])
    null_comparison.main(["configs/coupled_judgment.json", new["fig1d"]])
    fig5_coupled_judgment.main(["configs/fig5_coupled_judgment.json", new["fig5_a"], new["fig5_b"]])
    null_noise_comparison.RUNS = [dict(spec, folder=new[key]) for key, spec in zip(("fig1d", "fig5_a", "fig5_b"), null_noise_comparison.RUNS)]
    null_noise_comparison.main()
    return dict(pairs=dict(fig1d=f"{out}/coupled_judgment", fig5_a=f"{out}/fig5_coupled_judgment/case_a", fig5_b=f"{out}/fig5_coupled_judgment/case_b"),
                nulls=dict(fig1d=f"{out}/null_comparison", fig5_a=f"{out}/fig5_coupled_judgment/case_a", fig5_b=f"{out}/fig5_coupled_judgment/case_b"),
                noise=f"{out}/null_noise_comparison")


def classify(old: pd.Series, new: pd.Series) -> str:
    """4 段の分類（docstring の定義）。"""
    if old.delta_med_judge * new.delta_med_judge < 0:
        return "向きの反転"
    moved = abs(new.wins_judge - old.wins_judge)
    if old.label_judge == new.label_judge:
        return "同じ" if moved <= 2 else "小さな動き"
    near_wins = min(abs(old.wins_judge - MIN_WINS), abs(old.losses_judge - MIN_WINS)) <= NEAR_WINS
    near_delta = min(abs(old.delta_med_judge + old.delta_p_judge), abs(old.delta_med_judge - old.delta_p_judge)) <= NEAR_DELTA * old.delta_p_judge
    return "小さな動き" if near_wins or near_delta else "分類の変化"


def compare(old: pd.DataFrame, new: pd.DataFrame, keys: list, kind: str, panel: str) -> pd.DataFrame:
    """同じ比較の行を突き合わせて分類する。行の集合が違えば止める。"""
    old, new = old.set_index(keys)[FIELDS], new.set_index(keys)[FIELDS]
    if set(old.index) != set(new.index):
        raise ValueError(f"{panel} {kind}：比較の行が元と違う")
    rows = []
    for key in old.index:
        o, n = old.loc[key], new.loc[key]
        rows.append(dict(panel=panel, kind=kind, **dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                         old_label=o.label_judge, new_label=n.label_judge, old_wins=o.wins_judge, new_wins=n.wins_judge,
                         old_delta_med=o.delta_med_judge, new_delta_med=n.delta_med_judge, delta_p_old=o.delta_p_judge, delta_p_new=n.delta_p_judge,
                         category=classify(o, n)))
    return pd.DataFrame(rows)


def verdict_table(old_folder: str, new_folder: str, panel: str) -> pd.DataFrame:
    """関門と H1 の V・Ca の条件を含む最終の判定（hypothesis_verdicts.csv の label）の新旧。"""
    keys = ["hypothesis", "r", "main", "opponent"]
    old = pd.read_csv(f"{old_folder}/hypothesis_verdicts.csv").set_index(keys)
    new = pd.read_csv(f"{new_folder}/hypothesis_verdicts.csv").set_index(keys)
    if set(old.index) != set(new.index):
        raise ValueError(f"{panel}：仮説の行が元と違う")
    return pd.DataFrame([dict(panel=panel, **dict(zip(keys, key)), primary=old.loc[key, "primary"], old_label=old.loc[key, "label"], new_label=new.loc[key, "label"])
                         for key in old.index])


def swap_table(old_folder: str, new_folder: str, panel: str) -> pd.DataFrame:
    """判定の仕事で、代表解が入れ替わった数（損失が相対 1e-9 より下がった）と、選ばれた解の met・q_opt・張り付きの新旧（モデル別）。"""
    keys = ["group", "split_set", "outer_fold", "seed"]
    old = pd.read_csv(f"{old_folder}/jobs.csv").set_index(keys)
    new = pd.read_csv(f"{new_folder}/jobs.csv").set_index(keys).loc[old.index]
    judged = old.index.get_level_values("split_set").isin(JUDGE_SETS) & old.fit_loss.notna().to_numpy()
    old, new = old[judged], new[judged]
    frame = pd.DataFrame(dict(swapped=(old.fit_loss - new.fit_loss) / old.fit_loss > 1e-9, gain=(old.fit_loss - new.fit_loss) / old.fit_loss,
                              old_met=old.met.astype(bool), new_met=new.met.astype(bool), old_q=np.log10(old.q_opt), new_q=np.log10(new.q_opt),
                              old_bound=old.n_at_bound, new_bound=new.n_at_bound), index=old.index)
    table = frame.groupby(level="group").agg(n_jobs=("swapped", "size"), n_swapped=("swapped", "sum"), max_gain=("gain", "max"),
                                             old_met=("old_met", "mean"), new_met=("new_met", "mean"), old_log10_q_median=("old_q", "median"),
                                             new_log10_q_median=("new_q", "median"), old_bound_mean=("old_bound", "mean"), new_bound_mean=("new_bound", "mean"))
    return table.reset_index().assign(panel=panel)


def main(argv: list) -> int:
    if len(argv) != 4:
        raise SystemExit("引数：<Fig1D の新> <案 A の新> <案 B の新>")
    new_eval = dict(fig1d=argv[1], fig5_a=argv[2], fig5_b=argv[3])
    for folder in new_eval.values():
        if not os.path.exists(os.path.join(folder, "reproduction.csv")):
            raise FileNotFoundError(f"再現の確認が無い（analyses/search_checks/representative_rule_sensitivity.py の結果でない）: {folder}")
    with run_folder(RUN_NAME, f"代表解の規則の感度：best_loss の本評価（{', '.join(new_eval.values())}）に既存の判定を当て、元と 4 段で比べる") as out:
        print(out, flush=True)
        new = run_judgments(out, new_eval)
        tables = []
        for panel in new_eval:
            tables.append(compare(pd.read_csv(f"{OLD['pairs'][panel]}/pair_judgments.csv"), pd.read_csv(f"{new['pairs'][panel]}/pair_judgments.csv"), PAIR_KEYS, "pair", panel))
            tables.append(compare(pd.read_csv(f"{OLD['nulls'][panel]}/null_judgments.csv"), pd.read_csv(f"{new['nulls'][panel]}/null_judgments.csv"), NULL_KEYS, "null_train_mean", panel))
            noise_name = NOISE_NAMES[panel]
            tables.append(compare(pd.read_csv(f"{OLD['noise']}/{noise_name}/null_judgments.csv"), pd.read_csv(f"{new['noise']}/{noise_name}/null_judgments.csv"), NOISE_KEYS, "null_noise", panel))
        comparison = pd.concat(tables, ignore_index=True)
        verdicts = pd.concat([verdict_table(OLD["pairs"][p], new["pairs"][p], p) for p in new_eval], ignore_index=True)
        swaps = pd.concat([swap_table(OLD["original"][p], new_eval[p], p) for p in new_eval], ignore_index=True)
        comparison.to_csv(os.path.join(out, "comparison.csv"), index=False)
        verdicts.to_csv(os.path.join(out, "verdicts.csv"), index=False)
        swaps.to_csv(os.path.join(out, "swaps.csv"), index=False)
        counts = comparison.groupby(["panel", "kind", "category"]).size().unstack(fill_value=0).reset_index()
        primary = comparison[(comparison.kind == "pair") & (comparison.r == 3)]
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(new=new_eval, old=OLD, min_wins=MIN_WINS, near_wins=NEAR_WINS, near_delta=NEAR_DELTA, judge_sets=JUDGE_SETS), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(__doc__ + "\n## 4 段の数（評価 × 種類）\n\n" + markdown_table(counts)
                    + "\n\n## 比較（r = 3、判定の split_set 2〜5）\n\n" + markdown_table(primary.round(4))
                    + "\n\n## 最終の判定（関門・H1 の条件を含む）\n\n" + markdown_table(verdicts)
                    + "\n\n## 代表解の入れ替わり（判定の仕事）\n\n" + markdown_table(swaps.round(3)) + "\n")
        print(markdown_table(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
