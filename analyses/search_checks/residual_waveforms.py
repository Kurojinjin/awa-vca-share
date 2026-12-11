"""64 開始点の探索（search_coverage_check）の代表解の fold ごとの残差の図（記述。判定には使わない。docs/coupled/residual_waveforms_plan.md）。

再現波形の図（coverage_waveforms）は時刻ごとの fold 中央値で、観測と帰無が fold 平均で一致するため当てはまりを良く見せる。
ここでは判定で比べている fold ごとの誤差を、時刻・濃度ごとに見せる。新しい当てはめはしない（保存済みの予測と評価平均だけを使う）。
    図 a（残差）：r_f(k) = ŷ_f(k) − ȳ_f(k)（ŷ_f = seed 平均の予測）。帰無は学習平均 − ȳ_f。単位 %ΔF/F0。
    図 b（正規化した二乗誤差）：e_f(k) = (1/S) Σ_s (ŷ_{f,s}(k) − ȳ_f(k))² / d_{f,c}²。帰無は (学習平均 − ȳ_f)² / d²。
    分母：10⁻⁸〜10⁻⁵ は run の d（J と同じ）、10⁻⁹ は inputs の d5（採点の外）。
    図 c（揺らぎの帯、計画 第 2 版）：予測の fold 中央値 ± (σ/√m) の fold 中央値と、fold ごとの評価平均。
        σ_{f,c}(k) = その fold の外側学習の濃度 c の記録の、時刻 k の標準偏差（ddof = 1）。m_{f,c} = 評価側の濃度 c の記録数。
    図 d（標準化した残差）：z_f(k) = (ŷ_f(k) − ȳ_f(k)) / (σ_{f,c}(k)/√m_{f,c})。帰無は (学習平均 − ȳ_f)/(σ/√m)。
        z_exceedance.csv：窓 W の (fold, フレーム) のうち |z| > 2 の割合（揺らぎだけで正規なら約 5 %）。
記号：F = fold（20、図は判定の 16）、S = seed（5）、5 濃度（10⁻⁹〜10⁻⁵、timebase.ALL_C）、600 フレーム、W = フレーム 200〜599。

使い方（リポジトリの直下で）：
    python -m analyses.search_checks.residual_waveforms
    python -m analyses.search_checks.residual_waveforms --out <新しいフォルダ>     （results に書かない確認用。README は書かない）
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as cj
from analyses.search_checks.coverage_waveforms import RULES, RUNS
from awa_vca.base import data
from awa_vca.base.timebase import ALL_C, FOUR_INDEX, WINDOW
from awa_vca.check_folder import run_folder
from awa_vca.figures import waveforms as wfig

RUN_NAME = "coupled_residuals"
RTOL = 1e-9
KINDS = ("residual", "squared_error")
Z_LIMIT = 2.0
AXES = (("", False), ("_shared", True))      # 図 a・b・c はパネルごとの縦軸と、全パネル共通の縦軸（_shared）の 2 版
SIGNALS = ("v", "ca")


# ---------------------------------------------------------------- 量（純粋関数）
def squared_error(prediction: np.ndarray, mean: np.ndarray, d: np.ndarray) -> np.ndarray:
    """e_f(k) = (1/S) Σ_s (ŷ_{f,s}(k) − ȳ_f(k))² / d_{f,c}²。prediction (F, S, 5, 600)、mean (F, 5, 600)、d (F, 5) → (F, 5, 600)（無次元）。"""
    return (((prediction - mean[:, None]) ** 2).mean(axis=1)) / d[:, :, None] ** 2


def window_score(e: np.ndarray) -> np.ndarray:
    """e (F, 5, 600) → 窓 W で平均し 4 濃度（FOUR_INDEX）で平均した値 (F,)。seed 平均の J に等しい（J は予測の二乗誤差の線形な平均）。"""
    return e[:, :, WINDOW].mean(axis=2)[:, FOUR_INDEX].mean(axis=1)


def full_denominator(d4: np.ndarray, d5: np.ndarray) -> np.ndarray:
    """d4 (F, 4)（run の d。J の分母）、d5 (F, 5)（inputs。5 濃度で決めた下限を含む）→ (F, 5)。4 濃度は d4（J と一致させる）、10⁻⁹ だけ d5。"""
    full = d5.copy()
    full[:, FOUR_INDEX] = d4
    return full


def d_gap(d4: np.ndarray, d5: np.ndarray) -> dict:
    """d5 の 4 濃度分と d4 の差の記録（検査ではない）。20 fold のうち相対 1e-9 を超えて違う fold の数と最大の相対差。"""
    rel = np.abs(d5[:, FOUR_INDEX] - d4) / d4
    return dict(n_folds_differ=int((rel.max(axis=1) > RTOL).sum()), max_rel_diff=float(rel.max()))


def noise_scale(records: list, name: str) -> np.ndarray:
    """fold ごとの記録 → σ_{f,c}(k)/√m_{f,c} (F, 5, 600)（%ΔF/F0）。σ は外側学習の濃度 c の記録の標準偏差（ddof = 1）、m は評価側の濃度 c の記録数。
    学習側が 2 本未満、評価側が 0 本の濃度があれば止める。"""
    out = []
    for rec in records:
        rows = []
        for c in ALL_C:
            train, m = rec[f"train_{name}"][rec["train_c"] == c], int(np.sum(rec["eval_c"] == c))
            if len(train) < 2 or m == 0:
                raise ValueError(f"濃度 {c}：学習側 {len(train)} 本・評価側 {m} 本で σ/√m を作れない")
            rows.append(train.std(axis=0, ddof=1) / np.sqrt(m))
        out.append(rows)
    return np.array(out)


def exceedance(z: np.ndarray) -> np.ndarray:
    """z (F, 5, 600) → 濃度ごとに、窓 W の (fold, フレーム) のうち |z| > Z_LIMIT の割合 (5,)。"""
    return (np.abs(z[:, :, WINDOW]) > Z_LIMIT).mean(axis=(0, 2))


def max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.abs(b)))


def check_scores(e: np.ndarray, saved: np.ndarray, label: str) -> float:
    """window_score(e) (F,) が保存済みの値 saved (F,) と相対 1e-9 以内でなければ止める。返り値：最大の相対差。"""
    diff = max_rel_diff(window_score(e), saved)
    if diff > RTOL:
        raise ValueError(f"{label}：図 b の量の窓・4 濃度の平均が保存した J と違う（最大の相対差 {diff:.3g}）")
    return diff


# ---------------------------------------------------------------- 1 つのデータ × 規則
def signal_curves(run: dict, inputs: dict, groups: list, name: str, index: int) -> tuple:
    """信号 1 つの 20 fold の曲線と検査。返り値：(残差 {group: (F,5,600)}、帰無の残差、二乗誤差 {group: ...}、帰無の二乗誤差、検査の最大の相対差 {label: 値})。"""
    mean = run[f"eval_mean_{name}"]
    null = wfig.train_means(inputs["records"], name)
    d = full_denominator(run[f"d_{name}"], inputs[f"d5_{name}"])
    jobs, diffs = run["jobs"], {}
    residual, error = {}, {}
    for g in groups:
        prediction = cj.group_predictions(run, g)[index]
        residual[g] = prediction.mean(axis=1) - mean
        error[g] = squared_error(prediction, mean, d)
        saved = jobs[f"j_{name}"].to_numpy()[cj.group_cells(run, g)].mean(axis=1)
        diffs[f"{name} {g}"] = check_scores(error[g], saved, f"{name} {g}")
    error_null = squared_error(null[:, None], mean, d)
    diffs[f"{name} null"] = check_scores(error_null, inputs[f"train_j_{name}"], f"{name} null")
    scale = noise_scale(inputs["records"], name)
    z = {g: r / scale for g, r in residual.items()}
    return residual, null - mean, error, error_null, diffs, scale, z, (null - mean) / scale


def summary_rows(data_name: str, rule: str, name: str, kind: str, curves: dict, judge: np.ndarray) -> pd.DataFrame:
    """curves {group or "null": (F,5,600)} の判定の fold の中央値・10 %・90 % を長い形で (group 数 × 5 × 600 行)。"""
    frames = []
    for group, stack in curves.items():
        median, low, high = wfig.fold_summary(stack[judge])
        c, k = np.meshgrid(ALL_C, np.arange(600), indexing="ij")
        frames.append(pd.DataFrame(dict(data=data_name, rule=rule, signal=name, kind=kind, group=group, concentration=c.ravel(), frame=k.ravel(),
                                        median=median.ravel(), q10=low.ravel(), q90=high.ravel())))
    return pd.concat(frames, ignore_index=True)


def run_rule(data_name: str, rule: str, folder: str, config: dict, read_inputs, out: str) -> tuple:
    """1 つのデータ × 規則。図 4 枚を out/<data>/<rule>/ に書く。返り値：(summary DataFrame、検査の最大の相対差 {label: 値}、d5 と d の差の記録 {信号: dict}、図のファイル名、描いた fold 数)。"""
    run = cj.read_run(os.path.join(folder, rule))
    inputs = read_inputs(run)
    judge = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
    groups = [g for g in wfig.MODELS if g in set(run["jobs"].group)]
    sub = os.path.join(data_name, rule)
    os.makedirs(os.path.join(out, sub))
    frames, diffs, files, exceed = [], {}, [], []
    for index, name in enumerate(SIGNALS):
        residual, residual_null, error, error_null, signal_diffs, scale, z, z_null = signal_curves(run, inputs, groups, name, index)
        diffs.update(signal_diffs)
        predicted = {g: (r + run[f"eval_mean_{name}"])[judge] for g, r in residual.items()}
        for suffix, sharey in AXES:
            file = f"band_{name}{suffix}.png"
            wfig.draw_band(name, predicted, run[f"eval_mean_{name}"][judge], scale[judge], os.path.join(out, sub, file), sharey)
            files.append(f"{sub}/{file}")
        file = f"standardized_{name}.png"
        wfig.draw_standardized(name, {g: s[judge] for g, s in z.items()}, z_null[judge], os.path.join(out, sub, file))
        files.append(f"{sub}/{file}")
        frames.append(summary_rows(data_name, rule, name, "standardized", dict(z, null=z_null), judge))
        frames.append(summary_rows(data_name, rule, name, "noise_scale", dict(noise=scale), judge))
        for group, stack in dict(z, null=z_null).items():
            exceed += [dict(data=data_name, rule=rule, signal=name, group=group, concentration=c, share_abs_z_gt_2=share)
                       for c, share in zip(ALL_C, exceedance(stack[judge]))]
        for kind, models, null in (("residual", residual, residual_null), ("squared_error", error, error_null)):
            for suffix, sharey in AXES:
                file = f"{kind}_{name}{suffix}.png"
                wfig.draw_residuals(name, {g: s[judge] for g, s in models.items()}, null[judge], kind, os.path.join(out, sub, file), sharey)
                files.append(f"{sub}/{file}")
            frames.append(summary_rows(data_name, rule, name, kind, dict(models, null=null), judge))
    d_diff = {n: d_gap(run[f"d_{n}"], inputs[f"d5_{n}"]) for n in SIGNALS}
    return pd.concat(frames, ignore_index=True), diffs, d_diff, files, int(judge.sum()), pd.DataFrame(exceed)


# ---------------------------------------------------------------- 全体
def report_text(labels: dict, results: dict, folders: dict, sha256: dict) -> str:
    lines = ["# 64 開始点の探索の代表解の fold ごとの残差の図（記述）", "",
             "## 入力", "",
             "- 64 開始点の探索（search_coverage_check）の best_loss/（主）と best_met/。判定の 16 fold（split_set 2〜5）。保存済みの予測 predictions.npz と評価平均だけを使い、当てはめはしていない。判定には使わない。",
             *[f"- {labels[name]}：{folders[name]}" for name in folders], "",
             "## 図の定義",
             "",
             "段 = モデル（r = 3 の 5 つ）、列 = 濃度（10⁻⁹〜10⁻⁵）。縦軸はパネルごと（パネルの中ではモデルと帰無が同じ軸）。薄い網 = 採点の窓（フレーム 200〜599）。"
             "色 = モデルの fold 中央値と 10〜90 % の幅、灰（破線 = 中央値）= 帰無（外側学習の濃度平均）。",
             "",
             "- 図 a（residual_v・residual_ca）：r_f(k) = ŷ_f(k) − ȳ_f(k)。ŷ_f = seed 平均の予測、ȳ_f = 評価平均。帰無は 学習平均 − ȳ_f。単位 %ΔF/F0（Ca は褪色を除いた目標）。y = 0 の線あり。",
             "- 図 b（squared_error_v・squared_error_ca）：e_f(k) = (1/S) Σ_s (ŷ_{f,s}(k) − ȳ_f(k))² / d_{f,c}²（seed ごとに二乗してから seed で平均）。帰無は (学習平均 − ȳ_f)² / d²。無次元。",
             "- 図 c（band_v・band_ca）：太線 = 予測（seed 平均）の fold 中央値、帯 = その ± σ/√m の fold 中央値、細い灰 = fold ごとの評価平均（16 本）。"
             "σ_{f,c}(k) = その fold の外側学習の濃度 c の記録の時刻 k の標準偏差（ddof = 1。評価側の記録は使わない）、m_{f,c} = 評価側の濃度 c の記録数（2〜5 本程度）。"
             "帯は「m 本の評価平均が、個体のばらつきだけならおよそ収まる範囲」（±1 SD 相当）。予測は fold で少し違うので、帯は中央値で代表させた近似。縦軸はパネルごと。",
             "- 図 d（standardized_v・standardized_ca）：z_f(k) = (ŷ_f(k) − ȳ_f(k)) / (σ_{f,c}(k)/√m_{f,c})（無次元、fold ごとに正確に計算）。帰無は (学習平均 − ȳ_f)/(σ/√m)。"
             "±1（点線）・±2（破線）。縦軸は全パネル共通。z_exceedance.csv は窓 W の (fold, フレーム) のうち |z| > 2 の割合（σ を少数の記録から推定するので、揺らぎだけでも 5 % より多くなる。帰無と並べて読む）。10⁻⁷ などの刺激前の区間は σ が小さく z が大きく振れるが、採点の窓の外。"
             "σ には 4.5 Hz の成分も含まれる（補正・除外はしない）。",
             "- 数値は residual_summary.csv（data, rule, signal, kind, group（帰無は null）, concentration, frame, median, q10, q90）。", "",
             "## 読み方の注意", "",
             "- 曲線は時刻ごとの fold 中央値と 10〜90 % で、どの fold の曲線とも一致しない。",
             "- 符号つきの残差（図 a）は fold 間で打ち消しうる。誤差の大きさは図 b で読む。",
             "- 図 a・b・c は 2 版：縦軸がパネルごとの版（パネルの間で高さを比べてはいけない）と、共通の縦軸の版（ファイル名の末尾 _shared。モデル・濃度の間で大きさを比べられるが、小さい濃度の形はつぶれる。図 b の _shared は採点の 4 濃度だけで共通にし、10⁻⁹ の列は 10⁻⁹ どうしで別の範囲：10⁻⁹ は分母が小さく値が 40 近くまで振れ、含めると 4 濃度がつぶれるため、2026-12-11 利用者の指示）。図 d は共通の縦軸だけ。",
             "- 10⁻⁹ は採点の外（J は 10⁻⁸〜10⁻⁵ の 4 濃度）。図 b の 10⁻⁹ の分母は inputs の d5 の 10⁻⁹ の値。10⁻⁸〜10⁻⁵ は run の d（J と同じ）。",
             "- results/2026-12-10/coupled_waveforms/144400 の図は時刻ごとの中央値で、観測と帰無は fold 平均で一致するため当てはまりを良く見せる"
             "（Fig1D・V で中央値の曲線どうしの J_V 0.126 に対し、判定の量 0.459）。この図はそれを補う記述であり、判定は変えない。", "",
             "## 検査", "",
             f"- 図 b の量を窓 W で平均し 4 濃度で平均した値が、jobs.csv の j_v・j_ca の seed 平均と相対 {RTOL:g} 以内（全 20 fold、モデル 5 つ × V・Ca）。帰無は inputs の train_j_v・train_j_ca と同じ基準。通らなければ ValueError で止まる設計で、全て通った。",
             "", "| データ | 規則 | fold（描画） | 図 b の検査の最大の相対差 |", "|---|---|---|---|"]
    for (name, rule), (_, diffs, _, _, n_fold, _) in results.items():
        lines.append(f"| {labels[name]} | {rule} | {n_fold} | {max(diffs.values()):.3g} |")
    lines += ["", "## 10⁻⁹ の分母と d5・d の差（記録。検査ではない）", "",
              "10⁻⁹ の分母は既存の j5 と同じ d5（5 濃度で決めた下限 a_floor を含む。analyses/coupled_fig1d/judgment.py の 5 濃度の誤差の分母）。"
              "4 濃度の d は 4 濃度で決めた下限なので、d5 の 10⁻⁸〜10⁻⁵ とは下限が効く濃度で違う。図 b の 4 濃度は J と一致させるため run の d を使う（判定には影響しない）。"
              f"下の表は、20 fold のうち d5 の 4 濃度分が run の d と相対 {RTOL:g} を超えて違う fold の数と、最大の相対差。", "",
              "| データ | 規則 | 信号 | 違う fold（/20） | 最大の相対差 |", "|---|---|---|---|---|"]
    for (name, rule), (_, _, gaps, _, _, _) in results.items():
        lines += [f"| {labels[name]} | {rule} | {n} | {g['n_folds_differ']} | {g['max_rel_diff']:.3g} |" for n, g in gaps.items()]
    for name in folders:
        lines += ["", f"## {labels[name]}"]
        for rule in RULES:
            files = results[(name, rule)][3]
            lines += ["", f"### {rule}", "", *[f"![]({file})" for file in files]]
    lines += ["", "## ファイルの sha256", "", *[f"- {path}：{value}" for path, value in sha256.items()], ""]
    return "\n".join(lines)


def exceedance_text(exceed: pd.DataFrame, labels: dict) -> str:
    """|z| > 2 の割合の表（best_loss、4 濃度で平均。濃度ごとは z_exceedance.csv）。"""
    scored = exceed[(exceed.rule == "best_loss") & (exceed.concentration != ALL_C[0])]
    table = scored.groupby(["data", "signal", "group"], sort=False).share_abs_z_gt_2.mean().unstack("group").reset_index()
    table["data"] = table.data.map(labels)
    lines = ["", "## |z| > 2 の割合（best_loss、窓 W、判定の 16 fold、採点の 4 濃度で平均）", "",
             "0.05（揺らぎだけで正規の場合）は目安にならない：σ を学習側の少数の記録（濃度あたり 3〜20 本程度）から推定するので裾が重く、フレーム間にも相関がある。"
             "帰無（null）の値（学習平均自体の揺れも含む）と並べて、モデルが帰無より少ないかで読む。濃度ごと・best_met は z_exceedance.csv。", "",
             "| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def run_all(out: str) -> None:
    sha256 = {path: data.file_sha256(path) for path in ["analyses/search_checks/residual_waveforms.py", "awa_vca/figures/waveforms.py"]}
    labels = {name: spec[0] for name, spec in RUNS.items()}
    folders = {name: spec[1] for name, spec in RUNS.items()}
    results, tables = {}, []
    for name, (_, folder, config_path, read_inputs) in RUNS.items():
        with open(config_path) as f:
            config = json.load(f)
        sha256[config_path] = data.file_sha256(config_path)
        for rule in RULES:
            results[(name, rule)] = run_rule(name, rule, folder, config, read_inputs, out)
            tables.append(results[(name, rule)][0])
            sha256[f"{folder}/{rule}/jobs.csv"] = data.file_sha256(os.path.join(folder, rule, "jobs.csv"))
    pd.concat(tables, ignore_index=True).to_csv(os.path.join(out, "residual_summary.csv"), index=False, float_format="%.6g")
    exceed = pd.concat([r[5] for r in results.values()], ignore_index=True)
    exceed.to_csv(os.path.join(out, "z_exceedance.csv"), index=False)
    checks = {f"{name}/{rule}": dict(max_rel_diff_squared_error=max(r[1].values()), d5_vs_d=r[2]) for (name, rule), r in results.items()}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(runs=folders, rules=RULES, rtol=RTOL, checks=checks, sha256=sha256), f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(labels, results, folders, sha256) + exceedance_text(exceed, labels))
    print(out, "最大の相対差", max(c["max_rel_diff_squared_error"] for c in checks.values()), "d5 と d", max(g["max_rel_diff"] for c in checks.values() for g in c["d5_vs_d"].values()))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="results に書かず、この（新しい）フォルダに書く。README は書かない")
    args = parser.parse_args(argv)
    if args.out:
        os.makedirs(args.out)
        run_all(args.out)
    else:
        with run_folder(RUN_NAME, "64 開始点の探索の代表解の fold ごとの残差の図（214527・225619・001203、best_loss・best_met、判定の 16 fold）") as out:
            run_all(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
