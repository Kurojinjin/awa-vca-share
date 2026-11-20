"""v_nested_compare.py の合成データでの通しの確認（実データ・10⁻⁷ を使わない）。

使い方（リポジトリの根から）:
    /data/opt/conda_envs/awa_vca_tpe/bin/python v_nested_synthetic_check.py

- 合成の観測（4 濃度、記録数は実データと同じ 8・16・8・16）で、6 構造 × 反復 3 の Sobol（8 点）・TPE（外側 4 fold、各 4 評価）、
  外側の評価・DL と NL・参照・表までを、本実行と同じ関数で流す。予算と選択用 seed だけを小さくする（n_init 4、予算 4・8、選択用 seed 2 個）。
- 確かめること：全ジョブの選択が予算ごとにそろう、外側の表に欠けと非有限の値が無い、比較の行数、Q2 の選択が fold ごとに 1 つ、
  外側の濃度の観測を変えても、内側の選択と外側の予測が変わらない（1 構造・1 fold で確認）。
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import json
import time

import numpy as np
import pandas as pd

import v_nested_compare as nc
from awa_vca import output
from awa_vca.nested_selection import load_beta_grid

COUNTS = {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}


def synthetic(seed: int = 0) -> tuple:
    """(voltage (48, 600), log10_c (48,))。刺激の後に濃度で形の変わる応答（a_c の 1.3 乗の振幅、減衰が濃度に依存）と雑音、刺激前のずれ。"""
    rng = np.random.default_rng(seed)
    t = np.arange(600)
    voltage, log10_c = [], []
    for c, n in COUNTS.items():
        a = c + 10
        tau = 40.0 + 20.0 * a
        response = np.where(t >= 200, np.exp(-(t - 200) / tau) - np.exp(-(t - 200) / 8.0), 0.0) - np.where(t >= 400, 0.3 * (1 - np.exp(-(t - 400) / 30.0)), 0.0)
        for _ in range(n):
            voltage.append(0.25 * a ** 1.3 * response + rng.normal(0, 0.08, 600) + rng.normal(0, 0.05))
            log10_c.append(c)
    return np.array(voltage), np.array(log10_c)


def check_invariance(folder: str, plan: dict, voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """外側 fold 2 の観測を変えて、T128-both rep1 の Sobol の内側の得点と、代表候補の外側の予測が同じこと。"""
    fold, changed = 2, voltage.copy()
    changed[log10_c == nc.TRAIN_C[fold]] = -changed[log10_c == nc.TRAIN_C[fold]] * 5.0
    record = nc.ss.read_records(os.path.join(nc.ss.stream_dir(folder, "wide", "T128-both", 1, "sobol", fold), "evaluations.jsonl"))[3]
    states = [nc.model_states("T128-both", record["params"], s, nc.TRAIN_C) for s in plan["selection_seeds"]]
    a = nc.inner_scores(states, voltage, log10_c, fold, plan["a_floor"], plan["betas"])["nrmse"]
    b = nc.inner_scores(states, changed, log10_c, fold, plan["a_floor"], plan["betas"])["nrmse"]
    p = nc.outer_predictions(states, voltage, log10_c, fold, nc.arm_betas(record["beta"]))
    q = nc.outer_predictions(states, changed, log10_c, fold, nc.arm_betas(record["beta"]))
    same = bool(np.array_equal(a, b) and np.array_equal(p, q))
    if not same:
        raise ValueError("外側の濃度の観測で、内側の得点か外側の予測が変わった")
    return dict(inner_and_outer_unchanged=same)


def main() -> None:
    voltage, log10_c = synthetic()
    betas, sha = load_beta_grid(nc.BETA_GRID)
    plan = nc.build_plan("reduced", betas, sha, 0.1025553013399771, [11, 12], n_init=4, budgets=[4, 8], series=["wide"])
    with output.run_folder("v_nested_synthetic_check", "入れ子の比較の合成データでの通しの確認（実データ・10⁻⁷ を使わない）") as folder:
        json.dump(plan, open(os.path.join(folder, "plan.json"), "w"), indent=1, ensure_ascii=False)
        perf = time.perf_counter()
        for structure in nc.MODELS:
            for rep in nc.REPS:
                nc.run_sobol(folder, "wide", structure, rep, voltage, log10_c, plan)
                for fold in nc.FOLDS:
                    nc.run_tpe(folder, "wide", structure, rep, fold, voltage, log10_c, plan)
        sec_search = time.perf_counter() - perf
        perf = time.perf_counter()
        result = nc.evaluate_outer(folder, plan, voltage, log10_c)
        final = max(plan["budgets"])
        q2 = nc.q2_table(result["seed_rows"], final, plan["series"])
        comparisons = nc.comparison_table(result["seed_rows"], result["references"], q2, final, plan["series"])
        model_fold = nc.model_fold_table(result["seed_rows"], result["references"], final)
        params = nc.selected_parameters(folder, plan)
        budgets = nc.budget_table(result["seed_rows"])
        reps = nc.rep_variation(result["seed_rows"])
        sec_outer = time.perf_counter() - perf
        numeric = result["seed_rows"][["n0", "n0_floor_half", "n0_floor_double", "m0", "e_stim", "e_post"]].to_numpy()
        checks = dict(
            n_seed_rows=len(result["seed_rows"]), seed_rows_finite=bool(np.isfinite(numeric).all()),
            n_comparisons=len(comparisons), comparisons_expected=len(plan["series"]) * len(nc.ARMS) * len(nc.comparison_pairs()),
            comparisons_finite=bool(np.isfinite(comparisons.select_dtypes("number").to_numpy()).all()),
            q2_rows=len(q2), q2_choices=q2.chosen.tolist(), model_fold_rows=len(model_fold),
            model_fold_finite=bool(np.isfinite(model_fold[["n0", "m0"]].to_numpy()).all()),
            parameter_rows=len(params), budget_rows=len(budgets), rep_rows=len(reps), n_predictions=len(result["predictions"]),
            sec_search=sec_search, sec_outer=sec_outer, **check_invariance(folder, plan, voltage, log10_c))
        if checks["n_comparisons"] != checks["comparisons_expected"] or not (checks["seed_rows_finite"] and checks["comparisons_finite"]
                                                                              and checks["model_fold_finite"] and checks["q2_rows"] == 4):
            raise ValueError(f"合成データの確認に失敗: {checks}")
        json.dump(checks, open(os.path.join(folder, "checks.json"), "w"), indent=1, ensure_ascii=False)
        for name, table in dict(q2_choice=q2, comparisons=comparisons, model_fold=model_fold, selected_parameters=params).items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        open(os.path.join(folder, "REPORT.md"), "w").write(
            "# 入れ子の比較の合成データでの通しの確認\n\n- 合成の観測（実データ・10⁻⁷ は使わない）、n_init 4・予算 4・8・選択用 seed 2 個、wide だけ。\n"
            "- 数値は実装の確認用で、モデルの比較の結果ではない。\n\n```\n" + json.dumps(checks, indent=1, ensure_ascii=False) + "\n```\n")
        print(folder, json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
