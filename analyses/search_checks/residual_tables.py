"""再現誤差と揺らぎの床の表（記述。判定には使わない。docs/coupled/residual_waveforms_plan.md 第 3 版）。

入力は残差の図（residual_waveforms）と同じ：64 開始点の探索の best_loss/・best_met/、3 データ、判定の 16 fold。新しい当てはめはしない。
fold f・濃度 c ごと（窓 W = フレーム 200〜599）：
    J        = (1/S) Σ_s mean_W (ŷ_{f,s} − ȳ_f)² / d²         4 濃度で平均すると判定の J（seed 平均）
    J_floor  = mean_W (σ/√m)² / d²                          予測が母集団の平均を当てたときに期待される J（揺らぎの床）
    ratio    = J / J_floor
    rms      = √((1/S) Σ_s mean_W (ŷ_{f,s} − ȳ_f)²)          %ΔF/F0
    noise_rms= √(mean_W (σ/√m)²)                            %ΔF/F0
    bias     = mean_W (ŷ_f − ȳ_f)（ŷ_f = seed 平均）          %ΔF/F0
    share_z  = 窓の中で |z| > 2 のフレームの割合（z = (ŷ_f − ȳ_f)/(σ/√m)）
    σ = 外側学習の濃度 c の記録の時刻ごとの標準偏差（ddof = 1）、m = 評価側の濃度 c の記録数、d = J の分母（10⁻⁹ は d5）。
帰無（学習平均）も同じ式（S = 1）。concentration = "all4" の行は 4 濃度（10⁻⁸〜10⁻⁵）で平均したもの（ratio は J の平均 / J_floor の平均、rms・noise_rms は二乗平均の平方根）。

使い方（リポジトリの直下で）：
    python -m analyses.search_checks.residual_tables
    python -m analyses.search_checks.residual_tables --out <新しいフォルダ>     （results に書かない確認用）
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as cj
from analyses.search_checks import residual_waveforms as rw
from analyses.search_checks.coverage_waveforms import RULES, RUNS
from awa_vca.base import data
from awa_vca.base.timebase import ALL_C, FOUR_INDEX, WINDOW
from awa_vca.check_folder import run_folder
from awa_vca.figures import waveforms as wfig

RUN_NAME = "residual_tables"
MEASURES = ("j", "j_floor", "ratio", "rms", "noise_rms", "bias", "share_z")
ALL4 = "all4"


# ---------------------------------------------------------------- 量（純粋関数）
def fold_measures(prediction: np.ndarray, mean: np.ndarray, d: np.ndarray, scale: np.ndarray) -> dict:
    """prediction (F, S, 5, 600)、mean (F, 5, 600)、d (F, 5)、scale = σ/√m (F, 5, 600) → {量: (F, 6)}（列 = 5 濃度 + all4）。"""
    mse = ((prediction - mean[:, None]) ** 2)[..., WINDOW].mean(axis=(1, 3))          # (F, 5)：seed ごとに二乗して平均
    noise = (scale[..., WINDOW] ** 2).mean(axis=2)                                    # (F, 5)
    residual = prediction.mean(axis=1) - mean
    j, floor = mse / d ** 2, noise / d ** 2
    per_c = dict(j=j, j_floor=floor, rms=np.sqrt(mse), noise_rms=np.sqrt(noise), bias=residual[..., WINDOW].mean(axis=2),
                 share_z=(np.abs(residual / scale)[..., WINDOW] > rw.Z_LIMIT).mean(axis=2))
    four = {name: value[:, FOUR_INDEX] for name, value in per_c.items()}
    all4 = dict(j=four["j"].mean(axis=1), j_floor=four["j_floor"].mean(axis=1), rms=np.sqrt((mse[:, FOUR_INDEX]).mean(axis=1)),
                noise_rms=np.sqrt(noise[:, FOUR_INDEX].mean(axis=1)), bias=four["bias"].mean(axis=1), share_z=four["share_z"].mean(axis=1))
    out = {name: np.column_stack([per_c[name], all4[name]]) for name in per_c}
    out["ratio"] = np.column_stack([j / floor, all4["j"] / all4["j_floor"]])
    return out


# ---------------------------------------------------------------- 1 つのデータ × 規則
def rule_table(data_name: str, rule: str, folder: str, config: dict, read_inputs) -> tuple:
    """表 1 の行（全 20 fold、judged の印つき）と、J の検査の最大の相対差。"""
    run = cj.read_run(os.path.join(folder, rule))
    inputs = read_inputs(run)
    judged = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
    groups = [g for g in wfig.MODELS if g in set(run["jobs"].group)]
    rows, diffs = [], {}
    for index, name in enumerate(rw.SIGNALS):
        mean = run[f"eval_mean_{name}"]
        d = rw.full_denominator(run[f"d_{name}"], inputs[f"d5_{name}"])
        scale = rw.noise_scale(inputs["records"], name)
        predictions = {g: cj.group_predictions(run, g)[index] for g in groups}
        predictions["null"] = wfig.train_means(inputs["records"], name)[:, None]
        for group, prediction in predictions.items():
            measures = fold_measures(prediction, mean, d, scale)
            saved = inputs[f"train_j_{name}"] if group == "null" else run["jobs"][f"j_{name}"].to_numpy()[cj.group_cells(run, group)].mean(axis=1)
            diffs[f"{name} {group}"] = rw.max_rel_diff(measures["j"][:, -1], saved)
            if diffs[f"{name} {group}"] > rw.RTOL:
                raise ValueError(f"{data_name} {rule} {name} {group}：all4 の J が保存した J と違う（{diffs[f'{name} {group}']:.3g}）")
            for f, (split_set, outer_fold) in enumerate(run["keys"]):
                for col, concentration in enumerate([*ALL_C, ALL4]):
                    rows.append(dict(data=data_name, rule=rule, signal=name, group=group, split_set=split_set, outer_fold=outer_fold, judged=bool(judged[f]),
                                     concentration=str(concentration), **{m: float(measures[m][f, col]) for m in MEASURES}))
    return pd.DataFrame(rows), diffs


# ---------------------------------------------------------------- まとめ
def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """表 2：判定の 16 fold の中央値・10 %・90 %、ratio_of_means = J の fold 平均 / J_floor の fold 平均、
    帰無との差 ΔJ（fold ごとの差の中央値）・帰無より良い fold の数。"""
    judged = folds[folds.judged]
    keys = ["data", "rule", "signal", "group", "concentration"]
    q = judged.groupby(keys, sort=False)[list(MEASURES)]
    table = pd.concat([q.median().add_suffix("_median"), q.quantile(0.1).add_suffix("_q10"), q.quantile(0.9).add_suffix("_q90")], axis=1).reset_index()
    fold_keys = ["data", "rule", "signal", "concentration", "split_set", "outer_fold"]
    null = judged[judged.group == "null"].set_index(fold_keys).j
    delta = judged[judged.group != "null"].set_index(fold_keys + ["group"]).j - null
    stats = delta.groupby(["data", "rule", "signal", "group", "concentration"], sort=False).agg(delta_j_median="median", n_better=lambda x: int((x < 0).sum()), n_folds="size")
    means = judged.groupby(keys, sort=False)[["j", "j_floor"]].mean()
    table = table.merge((means.j / means.j_floor).rename("ratio_of_means").reset_index(), on=keys)
    return table.merge(stats.reset_index(), on=keys, how="left")


def markdown(table: pd.DataFrame) -> list:
    return ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns),
            *["| " + " | ".join(v if isinstance(v, str) else f"{v:.3g}" for v in row) + " |" for row in table.itertuples(index=False)]]


def report_text(summary: pd.DataFrame, labels: dict, diffs: dict) -> str:
    best = summary[summary.rule == "best_loss"].copy()
    best["data"] = best.data.map(labels)
    lines = ["# 再現誤差と揺らぎの床の表（記述）", "",
             "- 計画：docs/coupled/residual_waveforms_plan.md 第 3 版。入力は残差の図と同じ（64 開始点の探索の best_loss/・best_met/、判定の 16 fold）。新しい当てはめはしない。判定は変えない。",
             *[f"- {labels[n]}：{spec[1]}" for n, spec in RUNS.items()],
             "- 定義はスクリプトの docstring と同じ。J_floor = 窓の (σ/√m)²/d² の平均（予測が母集団の平均を当てたときに期待される J）、ratio = J / J_floor、"
             "rms・noise_rms・bias は %ΔF/F0、share_z = 窓の中で |z| > 2 の割合。σ は外側学習の記録、m は評価側の本数。",
             f"- 検査：all4 の J が保存した J（モデルは jobs.csv の seed 平均、帰無は train_j）と相対 {rw.RTOL:g} 以内（全 20 fold）。最大の相対差 {max(diffs.values()):.3g}。",
             "- 表の値は判定の 16 fold の中央値（[ ] は 10〜90 % 点。ratio だけは fold 平均どうしの比）。ΔJ = モデル − 帰無（fold ごとの差の中央値、負 = モデルが良い）、n_better = 帰無より J が小さい fold の数（/16）。",
             "", "## 読み方の注意", "",
             "- J_floor は学習側の少数の記録（濃度あたり 3〜20 本程度）から推定した σ による見込み。fold ごとに揺れる。",
             "- 帰無の J の期待値は床のおよそ (1 + m/n_学習) 倍（学習平均にも揺れがある）。モデルが床に届かないことと、帰無に勝てないことは別に読む。",
             "- ratio は「揺らぎの何倍の誤差か」。1 に近いほど、評価平均の揺れで説明できる大きさ。表の ratio は J の fold 平均 / J_floor の fold 平均（ratio_of_means）。"
             "fold ごとの比の中央値（ratio_median、CSV）は、外れ値の記録があると 1 を大きく下回る：その記録が学習側に入る fold（4 fold 中 3）では σ が大きく J_floor が大きくなり、"
             "評価側に入る fold（1）では J が大きくなるため（例：Fig5AB の 10⁻⁷ の V には窓の RMS が他の約 5.5 倍の記録が 2 本ある）。",
             "- 10⁻⁹ は採点の外（参考。分母は d5）。p 値・区間は出さない。全 fold・全濃度・best_met は CSV。", ""]
    for name in rw.SIGNALS:
        part = best[(best.signal == name) & (best.concentration == ALL4)]
        cols = part.assign(J=part.j_median.map("{:.3f}".format) + " [" + part.j_q10.map("{:.2f}".format) + "–" + part.j_q90.map("{:.2f}".format) + "]",
                           J_floor=part.j_floor_median.map("{:.3f}".format), ratio=part.ratio_of_means.map("{:.2f}".format),
                           rms=part.rms_median.map("{:.3f}".format), noise_rms=part.noise_rms_median.map("{:.3f}".format),
                           bias=part.bias_median.map("{:+.3f}".format), share_z=part.share_z_median.map("{:.3f}".format),
                           ΔJ=part.delta_j_median.map(lambda v: "" if pd.isna(v) else f"{v:+.3f}"),
                           n_better=part.n_better.map(lambda v: "" if pd.isna(v) else f"{int(v)}/16"))
        lines += [f"## {name.upper()}：4 濃度の平均（best_loss）", "",
                  *markdown(cols[["data", "group", "J", "J_floor", "ratio", "rms", "noise_rms", "bias", "share_z", "ΔJ", "n_better"]]), ""]
        for column, title in (("ratio_of_means", "ratio（J の fold 平均 / J_floor の fold 平均）"), ("bias_median", "bias（%ΔF/F0、fold 中央値、正 = 予測が高い）")):
            wide = best[(best.signal == name) & (best.concentration != ALL4)].pivot_table(index=["data", "group"], columns="concentration", values=column, sort=False)
            wide = wide[[str(c) for c in ALL_C]].rename(columns={str(c): f"10^{c}" for c in ALL_C}).reset_index()
            lines += [f"### {name.upper()}：濃度ごとの {title}（10⁻⁹ は採点の外）", "", *markdown(wide), ""]
    return "\n".join(lines)


def run_all(out: str) -> None:
    labels = {name: spec[0] for name, spec in RUNS.items()}
    tables, diffs, sha256 = [], {}, {p: data.file_sha256(p) for p in ["analyses/search_checks/residual_tables.py", "analyses/search_checks/residual_waveforms.py"]}
    for name, (_, folder, config_path, read_inputs) in RUNS.items():
        with open(config_path) as f:
            config = json.load(f)
        for rule in RULES:
            table, rule_diffs = rule_table(name, rule, folder, config, read_inputs)
            tables.append(table)
            diffs.update({f"{name}/{rule} {k}": v for k, v in rule_diffs.items()})
            sha256[f"{folder}/{rule}/jobs.csv"] = data.file_sha256(os.path.join(folder, rule, "jobs.csv"))
    folds = pd.concat(tables, ignore_index=True)
    summary = summarize(folds)
    folds.to_csv(os.path.join(out, "fold_measures.csv"), index=False, float_format="%.6g")
    summary.to_csv(os.path.join(out, "summary.csv"), index=False, float_format="%.6g")
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(summary, labels, diffs))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(runs={k: v[1] for k, v in RUNS.items()}, rules=RULES, rtol=rw.RTOL, z_limit=rw.Z_LIMIT, max_rel_diff_j=max(diffs.values()), sha256=sha256), f, indent=1, ensure_ascii=False)
    print(out, "最大の相対差", max(diffs.values()))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="results に書かず、この（新しい）フォルダに書く")
    args = parser.parse_args(argv)
    if args.out:
        os.makedirs(args.out)
        run_all(args.out)
    else:
        with run_folder(RUN_NAME, "再現誤差と揺らぎの床の表（214527・225619・001203、best_loss・best_met、判定の 16 fold）") as out:
            run_all(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
