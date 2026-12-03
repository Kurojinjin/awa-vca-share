"""段階 0.5（ca_prior_sensitivity full）の回復の判定の切り分け（docs/ca_record_cv_plan.md 第 3.4 版、結果を見た後の診断）。

新しい当てはめはしない。保存済みの結果（recovery.csv・endpoints.csv・config.json）と、段階 0.5 と同じ seed で作り直した合成の雑音だけを使う。
雑音の作り直しには、段階 0.5 と同じく、各 fold の外側学習 48 記録の Ca を読む（外側評価側は読まない）。

1. 雑音の尺度 r_noise：係数が真値のままの予測 F̂_true を、合成の Ca（F̂_true + ε）と比べた r。
       r_noise,c = RMS_W(ε_c) / d_c，  r_noise = √((1/C) Σ_c r_noise,c²) = √L(x_true)
   r（F̂_fit と F̂_true の差）と同じ重み。当てはめが L(x_fit) ≤ L(x_true) を満たせば、三角不等式から r ≤ r_noise + √L(x_fit) ≤ 2 r_noise。
   作り直しの確かめ：代表解の係数（endpoints.csv）から予測を作り直し、保存した loss と r に一致すること（相対 1e-8 以内、超えたら止める）。
2. 雑音の実現 1 回ごとの合格率（r ≤ 閾値 かつ代表解が基準を満たす）と、「5 通りすべて」の論理積で落ちた点（1〜4 回は合格）の数。
3. 条件 2 を主の 2 候補（線形・ゲートつき）だけで見たときの、両方とも回復した点が無い fold の数と判定（閾値は変えない）。
使い方：python ca_recovery_noise_floor.py results/2026-11-28/ca_prior_sensitivity/042247
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import ca_prior_sensitivity as run05
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

KEYS = ["split_set", "outer_fold", "candidate", "stage", "point", "realization"]
REPRODUCTION_TOLERANCE = 1e-8
MAIN_CANDIDATES = ("linear", "gated")


def fold_contexts(config: dict):
    """段階 0.5 と同じ入力・同じ seed で、fold の文脈（雑音の実現を含む）を順に作る。"""
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    for _, split_set, outer_fold, score_folder in run05.tasks_for(config):
        fold = run05.load_fold(config, pairs, splits, score_folder, split_set, outer_fold)
        yield run05.fold_context(fold, config)


def noise_rows(ctx: dict, representatives: pd.DataFrame, recovery: pd.DataFrame) -> list:
    """1 fold の行：点・実現ごとの r_noise（濃度別も）、L(x_true)、作り直した L(x_fit) と r、保存値との相対差。"""
    config, rows = ctx["config"], []
    concentrations, d, tau_k = config["log10_concentrations"], ctx["d"], config["tau_k"]
    for candidate in cps.CANDIDATES:
        entry = ctx["true"][candidate]
        region = entry["region"]
        for point in range(len(entry["x"])):
            truth = cps.predict(candidate, entry["x"][point], ctx["v_hat"], tau_k)
            for realization, noise in enumerate(ctx["recovery_noise"]):
                target = truth + noise
                r_noise_c = cps.relative_rms_error(target, truth, d)
                for stage in ("free", "fixed"):
                    key = dict(ctx["key"], candidate=candidate, stage=stage, point=point, realization=realization)
                    index = tuple(key[k] for k in KEYS)
                    if index not in representatives.index:
                        continue                                   # 固定の再推定をしていない候補・fold（全係数が識別されない）
                    rep = representatives.loc[index]
                    x_fit = np.array([rep[f"x_{name}"] for name in region.names], float)
                    fitted = cps.predict(candidate, x_fit, ctx["v_hat"], tau_k)
                    loss_fit = cps.window_loss(fitted, target, d)
                    r_fit = cps.overall_recovery(cps.relative_rms_error(fitted, truth, d))
                    saved_r = float(recovery.loc[index, "r"])
                    rows.append(dict(key, r=saved_r, r_noise=cps.overall_recovery(r_noise_c),
                                     **{f"r_noise_c{int(c)}": v for c, v in zip(concentrations, r_noise_c)},
                                     loss_true=cps.window_loss(truth, target, d), loss_fit=loss_fit,
                                     loss_rel_diff=abs(loss_fit - rep["loss"]) / rep["loss"], r_rel_diff=abs(r_fit - saved_r) / saved_r))
    return rows


def check_reproduction(table: pd.DataFrame) -> None:
    worst = max(table.loss_rel_diff.max(), table.r_rel_diff.max())
    if worst > REPRODUCTION_TOLERANCE:
        raise ValueError(f"作り直した loss・r が保存値と合わない（最大の相対差 {worst:.3g}）。雑音の作り直しが段階 0.5 と同じでない")


def floor_summary(table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """候補・段ごとの r_noise の分位、r_noise ≤ 閾値の割合、r / r_noise の分位、L(x_fit) ≤ L(x_true) の割合。"""
    t = table.assign(ratio=table.r / table.r_noise, below=table.r_noise <= threshold, fit_not_worse=table.loss_fit <= table.loss_true)
    return t.groupby(["candidate", "stage"]).agg(
        rows=("r", "size"), r_noise_q10=("r_noise", lambda x: x.quantile(0.1)), r_noise_median=("r_noise", "median"),
        r_noise_q90=("r_noise", lambda x: x.quantile(0.9)), fraction_r_noise_below_threshold=("below", "mean"),
        ratio_q10=("ratio", lambda x: x.quantile(0.1)), ratio_median=("ratio", "median"), ratio_q90=("ratio", lambda x: x.quantile(0.9)),
        ratio_max=("ratio", "max"), fraction_fit_not_worse=("fit_not_worse", "mean")).reset_index()


def floor_by_concentration(table: pd.DataFrame) -> pd.DataFrame:
    """濃度ごとの r_noise,c の中央値（候補によらず雑音だけで決まるので、free の線形の行から 1 回ずつ数える）。"""
    one = table[(table.candidate == "linear") & (table.stage == "free") & (table.point == 0)]
    columns = [c for c in one.columns if c.startswith("r_noise_c")] + ["r_noise"]
    return one.groupby(["split_set", "outer_fold"])[columns].first().describe().loc[["min", "50%", "max"]].reset_index()


def per_realization_table(recovery: pd.DataFrame, threshold: float, n_realizations: int) -> tuple:
    """1 回ごとの合格（r ≤ 閾値 かつ代表解が基準を満たす）の率と、点ごとの合格回数の内訳（0、1〜4、5）。"""
    t = recovery.assign(passed=(recovery.r <= threshold) & recovery.representative_met)
    rate = t.groupby(["candidate", "stage", "realization"]).passed.mean().unstack("realization").add_prefix("pass_rate_r")
    rate["pass_rate_all"] = t.groupby(["candidate", "stage"]).passed.mean()
    counts = t.groupby(["split_set", "outer_fold", "candidate", "stage", "point"]).passed.sum().rename("n_passed").reset_index()
    if not (t.groupby(["split_set", "outer_fold", "candidate", "stage", "point"]).size() == n_realizations).all():
        raise ValueError("点ごとの雑音の実現の数が設定と違う")
    breakdown = counts.assign(
        none=counts.n_passed == 0, some=(counts.n_passed > 0) & (counts.n_passed < n_realizations), all=counts.n_passed == n_realizations
    ).groupby(["candidate", "stage"])[["none", "some", "all"]].sum()
    breakdown["points"] = counts.groupby(["candidate", "stage"]).size()
    return rate.join(breakdown).reset_index(), counts


def folds_without_recovery(counts: pd.DataFrame, n_realizations: int, candidates: tuple, rule: str) -> pd.DataFrame:
    """fold ごとに、候補のどれにも回復した点が無いか。rule = all（5 通りすべて、事前の規則）／any（どれか 1 回、参考）。"""
    free = counts[(counts.stage == "free") & counts.candidate.isin(candidates)]
    ok = free.n_passed == n_realizations if rule == "all" else free.n_passed > 0
    per_fold = free.assign(ok=ok).groupby(["split_set", "outer_fold", "candidate"]).ok.any().unstack("candidate")
    per_fold["none"] = ~per_fold.any(axis=1)
    return per_fold.reset_index()


def condition2_table(counts: pd.DataFrame, n_realizations: int, minimum: int) -> pd.DataFrame:
    rows = []
    for name, candidates in (("3 候補（事前の規則）", cps.CANDIDATES), ("主の 2 候補（線形・ゲートつき）", MAIN_CANDIDATES)):
        for rule in ("all", "any"):
            per_fold = folds_without_recovery(counts, n_realizations, candidates, rule)
            n = int(per_fold.none.sum())
            rows.append(dict(candidates=name, rule="5 通りすべて（事前）" if rule == "all" else "どれか 1 回（参考）",
                             folds_without_recovery=n, threshold=minimum, hit=cps.no_recovery_condition(n, minimum)))
    return pd.DataFrame(rows)


def main(run: str) -> int:
    with open(os.path.join(run, "config.json")) as f:
        config = json.load(f)
    threshold, n_real = config["synthetic"]["recovery_threshold"], config["synthetic"]["n_realizations"]
    recovery = pd.read_csv(os.path.join(run, "recovery.csv"))
    endpoints = pd.read_csv(os.path.join(run, "endpoints.csv"))
    representatives = endpoints[endpoints.representative].set_index(KEYS)
    if representatives.index.duplicated().any() or len(representatives) != len(recovery):
        raise ValueError("代表解の行が recovery.csv の行と 1 対 1 に対応しない")
    recovery_indexed = recovery.set_index(KEYS)
    rows = []
    for ctx in fold_contexts(config):
        rows += noise_rows(ctx, representatives, recovery_indexed)
        print(ctx["key"], flush=True)
    table = pd.DataFrame(rows)
    if len(table) != len(recovery):
        raise ValueError(f"作り直した行の数 {len(table)} が recovery.csv の {len(recovery)} と違う")
    check_reproduction(table)
    rate, counts = per_realization_table(recovery, threshold, n_real)
    tables = dict(noise_floor_rows=table, noise_floor_summary=floor_summary(table, threshold), noise_floor_by_concentration=floor_by_concentration(table),
                  per_realization=rate, passes_per_point=counts, condition2_variants=condition2_table(counts, n_real, config["opening"]["no_recovery_folds_min"]))
    with run_folder("ca_recovery_noise_floor", "段階 0.5 の回復の判定の切り分け（雑音の尺度・1 回ごとの合格・条件 2 の主の 2 候補。新しい当てはめなし）") as out:
        for name, frame in tables.items():
            frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        with open(os.path.join(out, "inputs.json"), "w") as f:
            json.dump(dict(source=run, reproduction_max_rel_diff=dict(loss=float(table.loss_rel_diff.max()), r=float(table.r_rel_diff.max())),
                           threshold=threshold, n_realizations=n_real), f, indent=1, ensure_ascii=False)
        print(out)
        for name in ("noise_floor_summary", "noise_floor_by_concentration", "per_realization", "condition2_variants"):
            print(f"== {name}\n{tables[name].to_string(index=False)}")
        print("reproduction max rel diff:", table.loss_rel_diff.max(), table.r_rel_diff.max())
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python ca_recovery_noise_floor.py <段階 0.5 の結果フォルダ>")
    sys.exit(main(sys.argv[1]))
