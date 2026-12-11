"""保存予測の t50 の記述的な点検（docs/current/explanatory_models_plan.md 第 2 版、作業 B。利用者が承認 2026-12-07）。

V–Ca の間の遅れ（Δ = t50_Ca − t50_V）と、観測に対する予測の遅れ（予測 − 観測、V・Ca それぞれ）を分けて出す。
新しい当てはめ・判定・探索はしない。δ_P・関門・採否のラベル・閾値は付けない。

入力：
    本評価の結果フォルダ 3 つ（Fig1D 231132、Fig5AB 案 A 152645・案 B 153303）の predictions.npz・jobs.csv・folds.npz。
    モデルは r = 3 の main・oneway・kq_zero・g5・direct。
    観測：各 fold の評価側の濃度平均 eval_mean_v・eval_mean_ca (F, 5, 600)。予測の採点に使ったもので、Ca は fold の学習側の傾きの中央値で褪色を除いた形。
指標：第 1 段と同じ関数（awa_vca/base/response_timing.py の t50・peak_of・smooth）。
    M = σ 0.25 s の波形の 10〜15 s の最大。t50 = 読み取る版の波形が 0.5 M を最初に越える時刻（刺激の開始から、s）。
    平滑化の 3 版（none・sigma0.1・sigma0.25）。窓は延長しない。
    補助の列 peak_at_end：M をとったのが窓の最後のフレーム（299）かどうか（指標は変えない）。
集計：
    セル = fold f × seed s（予測）。観測は fold ごと。
    範囲は、判定の split_set 2〜5 の 16 fold（主）と split_set 1（補足、探索に使った）。
    セルごとの値の中央値・10〜90 % 点と、状態の件数。平均した波形からの値は作らない。

配列：予測は (F, S, 5, 600)、観測は (F, 5, 600)。単位は %ΔF/F0、時刻は s。

使い方（リポジトリの直下で）：
    python -m analyses.readout_stage3.prediction_timing
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as cj
from awa_vca.base import response_timing as dp
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.base.timebase import ALL_C

RUN_NAME = "prediction_timing"
CASES = {
    "Fig1D": ("results/2026-12-03/coupled_evaluation/231132", "configs/coupled_judgment.json"),
    "Fig5AB_case_a": ("results/2026-12-04/fig5_coupled_evaluation/152645", "configs/fig5_coupled_judgment.json"),
    "Fig5AB_case_b": ("results/2026-12-04/fig5_coupled_evaluation/153303", "configs/fig5_coupled_judgment.json"),
}
GROUPS = ["main_r3", "oneway_r3", "kq_zero_r3", "g5_r3", "direct_r3"]
STAGE1_ELIGIBLE = {"Fig1D": [-8, -6, -5], "Fig5AB_case_a": [-5], "Fig5AB_case_b": [-5]}   # 第 1 段の主の目安 S_c ≥ 3 を V・Ca とも満たした濃度
STATUSES = ["ok", "boundary", "no_cross", "no_peak"]
LAST_PEAK_FRAME = dp.frames(dp.PEAK_WINDOW).stop - 1


# ---------------------------------------------------------------- 1 本の波形
def read_t50(trace: np.ndarray, version: str) -> dict:
    """波形 (600,) → t50（s）・状態・peak_at_end。第 1 段の mean_t50 と同じ読み方。"""
    peak = dp.peak_of(trace)
    value, status = dp.t50(dp.smooth(trace, dp.SIGMAS[version]), peak)
    window = dp.smooth(trace, dp.PEAK_SIGMA)[dp.frames(dp.PEAK_WINDOW)]
    at_end = bool(dp.frames(dp.PEAK_WINDOW).start + int(np.argmax(window)) == LAST_PEAK_FRAME)
    return dict(t50=value, status=status, peak_at_end=at_end)


# ---------------------------------------------------------------- セルごとの値
def cell_rows(v_hat: np.ndarray, ca_hat: np.ndarray, obs_v: np.ndarray, obs_ca: np.ndarray, keys: list, seeds: list, version: str) -> list:
    """予測 (F, S, 5, 600)・観測 (F, 5, 600) → セル（fold × seed × 濃度）の行。

    dt = t50_Ca − t50_V（観測・予測それぞれ）、lag = 予測 − 同じ fold の観測（V・Ca それぞれ）。どちらかが未算出なら NaN。
    """
    rows = []
    for f, (split_set, outer_fold) in enumerate(keys):
        for c, log10_c in enumerate(ALL_C):
            ov, oc = read_t50(obs_v[f, c], version), read_t50(obs_ca[f, c], version)
            for s, seed in enumerate(seeds):
                pv, pc = read_t50(v_hat[f, s, c], version), read_t50(ca_hat[f, s, c], version)
                rows.append(dict(split_set=split_set, outer_fold=outer_fold, seed=seed, c=log10_c,
                                 obs_t50_v=ov["t50"], obs_t50_ca=oc["t50"], pred_t50_v=pv["t50"], pred_t50_ca=pc["t50"],
                                 obs_dt=oc["t50"] - ov["t50"], pred_dt=pc["t50"] - pv["t50"],
                                 lag_v=pv["t50"] - ov["t50"], lag_ca=pc["t50"] - oc["t50"],
                                 obs_status_v=ov["status"], obs_status_ca=oc["status"], pred_status_v=pv["status"], pred_status_ca=pc["status"],
                                 obs_end_v=ov["peak_at_end"], obs_end_ca=oc["peak_at_end"], pred_end_v=pv["peak_at_end"], pred_end_ca=pc["peak_at_end"]))
    return rows


# ---------------------------------------------------------------- 集計
def spread(x: pd.Series) -> dict:
    """値の中央値・10 % 点・90 % 点と、値のある数。NaN（未算出）は数えるだけ。"""
    x = x.dropna()
    if len(x) == 0:
        return dict(median=np.nan, q10=np.nan, q90=np.nan, n=0)
    q10, median, q90 = np.percentile(x, [10, 50, 90])
    return dict(median=median, q10=q10, q90=q90, n=len(x))


def summary_rows(cells: pd.DataFrame) -> list:
    """セル → 量ごとの要約。観測は fold ごとに 1 つ（seed の重複を除く）。"""
    observed = cells.drop_duplicates(["split_set", "outer_fold"])
    rows = []
    quantities = [("obs_t50_v", observed), ("obs_t50_ca", observed), ("obs_dt", observed),
                  ("pred_t50_v", cells), ("pred_t50_ca", cells), ("pred_dt", cells), ("lag_v", cells), ("lag_ca", cells)]
    for name, table in quantities:
        rows.append(dict(quantity=name, **spread(table[name])))
    return rows


def status_counts(cells: pd.DataFrame) -> dict:
    """状態と peak_at_end の件数（観測は fold ごと、予測はセルごと）。"""
    observed = cells.drop_duplicates(["split_set", "outer_fold"])
    out = {}
    for side, table in (("obs", observed), ("pred", cells)):
        for signal in ("v", "ca"):
            for status in STATUSES:
                out[f"{side}_{signal}_{status}"] = int((table[f"{side}_status_{signal}"] == status).sum())
            out[f"{side}_{signal}_peak_at_end"] = int(table[f"{side}_end_{signal}"].sum())
    return out


def case_tables(case: str, folder: str, config_path: str) -> tuple:
    """1 つの本評価 → (セルの表, 要約の表)。"""
    with open(config_path) as f:
        judge_sets = json.load(f)["judge_split_sets"]
    run = cj.read_run(folder)
    cells, summary = [], []
    for group in GROUPS:
        v_hat, ca_hat = cj.group_predictions(run, group)
        for version in dp.SIGMAS:
            table = pd.DataFrame(cell_rows(v_hat, ca_hat, run["eval_mean_v"], run["eval_mean_ca"], run["keys"], run["seeds"], version))
            table.insert(0, "version", version)
            table.insert(0, "group", group)
            table.insert(0, "case", case)
            table["scope"] = np.where(table.split_set.isin(judge_sets), "judge", "split_set_1")
            cells.append(table)
            for (scope, log10_c), part in table.groupby(["scope", "c"]):
                head = dict(case=case, group=group, version=version, scope=scope, c=log10_c,
                            stage1_eligible=log10_c in STAGE1_ELIGIBLE[case], **status_counts(part))
                summary += [dict(head, **row) for row in summary_rows(part)]
    return pd.concat(cells, ignore_index=True), pd.DataFrame(summary)


# ---------------------------------------------------------------- 報告
def wide_view(summary: pd.DataFrame) -> pd.DataFrame:
    """REPORT 用：判定の 16 fold・第 1 段の対象の濃度。量ごとに「中央値 [10, 90]」。"""
    part = summary[(summary.scope == "judge") & summary.stage1_eligible]
    part = part.assign(text=[f"{m:.2f} [{a:.2f}, {b:.2f}]" if n > 0 else "未算出" for m, a, b, n in zip(part["median"], part.q10, part.q90, part.n)])
    return part.pivot_table(index=["case", "c", "version", "group"], columns="quantity", values="text", aggfunc="first").reset_index()


def count_view(summary: pd.DataFrame) -> pd.DataFrame:
    """REPORT 用：状態の件数（判定の 16 fold、全濃度、版ごと）。"""
    part = summary[(summary.scope == "judge") & (summary.quantity == "pred_dt")]
    columns = ["case", "c", "version", "group", "stage1_eligible"] + [f"{side}_{s}_{st}" for side in ("obs", "pred") for s in ("v", "ca") for st in STATUSES + ["peak_at_end"]]
    return part[columns]


def code_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def write_report(out: str, summary: pd.DataFrame) -> None:
    wide = wide_view(summary)
    columns = ["case", "c", "version", "group", "obs_t50_v", "pred_t50_v", "lag_v", "obs_t50_ca", "pred_t50_ca", "lag_ca", "obs_dt", "pred_dt"]
    lines = [
        "# 保存予測の t50 の記述的な点検（作業 B。記述）",
        "",
        "- 計画：docs/current/explanatory_models_plan.md 第 2 版（作業 B、利用者が承認 2026-12-07）。設定は config.json。新しい当てはめ・判定はしていない。採否のラベルは付けない。",
        "- 入力：" + "、".join(f"{case} {folder}" for case, (folder, _) in CASES.items()) + "。モデルは r = 3 の 5 つ。",
        "- 観測は各 fold の評価側の濃度平均（予測の採点に使ったもの）。fold ごとに評価側の記録は少ない。第 1 段の全記録の平均波形の値とは別の量である。",
        "- t50 は第 1 段と同じ関数。M は σ 0.25 s の波形の 10〜15 s の最大で、窓は延長していない。peak_at_end は M が窓の最後のフレームにあった件数（窓の外まで上がり続ける波形を示す）。",
        "- 量：obs・pred_t50_v／ca = 立ち上がりの時刻、obs_dt・pred_dt = t50_Ca − t50_V（V–Ca の間の遅れ）、lag_v・lag_ca = 予測 − 同じ fold の観測（観測に対する予測の遅れ）。",
        "- 集計：判定の 16 fold（split_set 2〜5）。予測はセル（fold × seed、最大 80）、観測は fold（最大 16）の中央値 [10 %, 90 %]。seed の幅は記録の間の変動ではない。",
        "  split_set 1（探索に使った）の値は summary.csv の scope = split_set_1 にある（補足）。",
        "- 下の表は第 1 段の対象の濃度（Fig1D −8・−6・−5、Fig5AB −5）だけ。ほかの濃度は summary.csv（stage1_eligible = False）。",
        "- モデルの Ca は z を 0.4 s で平滑化した量で、指示薬の遅れを表すものではない。時間差を生理的な順序とは読まない。",
        "",
        "## t50 と時間差（s。中央値 [10 %, 90 %]）",
        "",
        markdown_table(wide[columns]),
        "",
        "## 状態の件数（判定の 16 fold。観測は fold、予測はセル）",
        "",
        markdown_table(count_view(summary)),
        "",
        "## 読み",
        "",
        "（統合の文書 docs/current/existing_evaluation_synthesis.md と critic のあとに追記する）",
        "",
    ]
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))


def main() -> int:
    with run_folder(RUN_NAME, "保存予測の t50 の記述的な点検（作業 B、5 モデル × Fig1D・Fig5AB 案 A・B）") as out:
        cells, summary = [], []
        for case, (folder, config_path) in CASES.items():
            c_table, s_table = case_tables(case, folder, config_path)
            cells.append(c_table)
            summary.append(s_table)
        cells, summary = pd.concat(cells, ignore_index=True), pd.concat(summary, ignore_index=True)
        cells.to_csv(os.path.join(out, "cells.csv"), index=False)
        summary.to_csv(os.path.join(out, "summary.csv"), index=False)
        sha256 = {path: data.file_sha256(path) for path in ["analyses/readout_stage3/prediction_timing.py", "awa_vca/base/response_timing.py", "analyses/coupled_fig1d/judgment.py"]}
        for folder, config_path in CASES.values():
            sha256[config_path] = data.file_sha256(config_path)
            for name in ("jobs.csv", "predictions.npz", "folds.npz"):
                sha256[f"{folder}/{name}"] = data.file_sha256(os.path.join(folder, name))
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(code_commit=code_commit(), cases=CASES, groups=GROUPS, stage1_eligible=STAGE1_ELIGIBLE, versions=dp.SIGMAS,
                           peak_window=dp.PEAK_WINDOW, peak_sigma=dp.PEAK_SIGMA, sha256=sha256), f, indent=1, ensure_ascii=False)
        write_report(out, summary)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
