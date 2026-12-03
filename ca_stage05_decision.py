"""段階 0.5 の結果（ca_prior_sensitivity full）から、第 2 回の承認の判断資料を作る（docs/ca_record_cv_plan.md 第 3.4 版 10.1 節）。

保存済みの CSV・JSON と configs/ca_bounds/ を読むだけ。新しい推定・Ca の読み込みはしない。
段階 A の計算量は、段階 0.5 の 1 回の推定の平均時間 × 計画書 4・5 節から数えた推定の回数で見積もる（D1・D2 の内側の読み出しの学び直しは未測定）。
使い方：python ca_stage05_decision.py results/2026-11-28/ca_prior_sensitivity/042247
"""
import hashlib
import json
import os
import sys

import pandas as pd

from awa_vca.check_folder import run_folder

N_FOLDS = 20
FITS_PER_SLOT = 4                         # 内側 3 ＋ 外側 1
MODEL_ARMS = 4                            # A・B・D1・D2
DIAGNOSTIC_ARMS = 1 + 4                   # 観測 V（濃度別平均）＋ 摂動 4
RECORD_ARM_FACTOR = 48 / 5                # 観測 V の各記録版：残差の行が濃度別平均の 48/5 倍（時間は行数に比例と仮定）
CANDIDATE_TIME = {"linear": "linear", "gated": "gated", "exp": "exp", "relu": "linear"}   # 整流版は線形と同じ時間と仮定


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def bounds_check(run: str) -> pd.DataFrame:
    """結果フォルダの manifest の写しと configs/ca_bounds/ の各ファイルを照合する。"""
    with open(os.path.join(run, "bounds_manifest.json")) as f:
        listed = json.load(f)["files"]
    rows = [dict(file=name, sha256=sha, matches=sha256(os.path.join("configs/ca_bounds", name)) == sha) for name, sha in listed.items()]
    rows.append(dict(file="manifest.json", sha256=sha256("configs/ca_bounds/manifest.json"),
                     matches=open(os.path.join(run, "bounds_manifest.sha256")).read().split()[0] == sha256("configs/ca_bounds/manifest.json")))
    return pd.DataFrame(rows)


def recovery_table(run: str) -> pd.DataFrame:
    """候補・段ごとの回復率（予測の回復、fold の点の割合）と、回復した点が無い fold の数、r と濃度ごとの r_c の中央値。"""
    summary = pd.read_csv(os.path.join(run, "recovery_summary.csv"))
    rec = pd.read_csv(os.path.join(run, "recovery.csv"))
    r_columns = [c for c in rec.columns if c.startswith("r_c")]
    medians = rec.groupby(["candidate", "stage"])[["r"] + r_columns].median().add_prefix("median_")
    table = summary.groupby(["candidate", "stage"]).agg(rate_mean=("rate", "mean"), rate_max=("rate", "max"),
                                                       folds_without_recovery=("n_recovered", lambda x: int((x == 0).sum())))
    return table.join(medians).reset_index()


def bounds_status_table(run: str) -> pd.DataFrame:
    """候補ごとの境界の状態の件数（係数 × fold）と、fold の件数。"""
    bounds = pd.read_csv(os.path.join(run, "bounds.csv"))
    by_rows = bounds.groupby(["candidate", "status"]).size().unstack(fill_value=0)
    folds_initial = bounds.groupby(["candidate", "split_set", "outer_fold"]).status.apply(lambda s: (s != "絞った").all()).groupby("candidate").sum()
    by_rows["folds_all_initial"] = folds_initial
    by_rows["theta_extended_by_v_range"] = bounds[bounds.name == "theta_g"].groupby("candidate").extended_by_v_range.sum()
    return by_rows.fillna(0).reset_index()


def identification_table(run: str) -> pd.DataFrame:
    """識別されない係数（20 fold 中の数、雑音の尺度 3 通り）と、方向の判定の内訳、固定の前後の回復率。"""
    ident = pd.read_csv(os.path.join(run, "identification_summary.csv"))
    table = ident[ident.region == "initial"].pivot_table(index=["candidate", "coefficient"], columns="weighting", values="unidentified", aggfunc="sum")
    return table.reset_index()


def endpoint_table(run: str, max_nfev: int) -> pd.DataFrame:
    """候補ごとの終点の数、一次最適性の基準を満たした割合、max_nfev で止まった割合、1 回の推定（16 開始点）の平均時間。"""
    ends = pd.read_csv(os.path.join(run, "endpoints.csv"))
    rec = pd.read_csv(os.path.join(run, "recovery.csv"))
    per_fit = rec[rec.stage == "free"].groupby("candidate").seconds.mean().rename("seconds_per_fit")
    table = ends.groupby("candidate").agg(endpoints=("met", "size"), fraction_met=("met", "mean"),
                                          fraction_at_max_nfev=("nfev", lambda x: float((x >= max_nfev).mean())))
    return table.join(per_fit).reset_index()


def linearity_table(run: str) -> pd.DataFrame:
    """線形近似の確かめ：全幅の移動での実際の RMS 変化 ÷ 線形近似の値（1 なら一致）。"""
    lin = pd.read_csv(os.path.join(run, "linearity.csv"))
    return lin.groupby("candidate").ratio.quantile([0.1, 0.5, 0.9]).unstack().add_prefix("ratio_q").reset_index()


def stage_a_estimate(per_fit: dict) -> dict:
    """段階 A の推定の回数と時間の見積もり（計画書 4・5 節の腕・変種から数える）。

    腕 × 変種：主（モデル 4 ＋ 観測 V 1 ＋ 摂動 4 ＝ 9 腕）、内側の凍結 V̂（モデル 4 腕）、τ_K 2 通り（9 腕）、境界を広げた版（9 腕）。
    観測 V の各記録版は 主・τ_K 2・広げた版の 4 変種で、時間を 48/5 倍とする。候補は線形・ゲートつき・exp・整流版の 4。
    """
    arms = MODEL_ARMS + DIAGNOSTIC_ARMS
    slots_regular = arms + MODEL_ARMS + 2 * arms + arms                     # 主・内側の凍結 V̂・τ_K 2・広げた版
    slots_record = 4                                                          # 観測 V の各記録版（主・τ_K 2・広げた版）
    seconds_per_slot = sum(per_fit[CANDIDATE_TIME[c]] for c in CANDIDATE_TIME) * FITS_PER_SLOT
    cpu = N_FOLDS * seconds_per_slot * (slots_regular + RECORD_ARM_FACTOR * slots_record)
    fits = N_FOLDS * len(CANDIDATE_TIME) * FITS_PER_SLOT * (slots_regular + slots_record)
    return dict(fits=int(fits), slots_regular_per_fold=slots_regular, slots_record_per_fold=slots_record,
                seconds_per_slot_all_candidates=seconds_per_slot, cpu_hours=cpu / 3600, wall_hours_4_workers=cpu / 3600 / 4,
                not_included="D1・D2 の内側の読み出しの学び直し（非線形、20 fold × 内側 3 × 2 モデル = 120 回、未測定）、直接 Ca のリッジと状態の再生成")


def main(run: str) -> int:
    with open(os.path.join(run, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(run, "conditions.json")) as f:
        conditions = json.load(f)
    tables = dict(bounds_check=bounds_check(run), recovery=recovery_table(run), bounds_status=bounds_status_table(run),
                  identification=identification_table(run), endpoints=endpoint_table(run, config["fit"]["max_nfev"]),
                  linearity=linearity_table(run), false_positive=pd.read_csv(os.path.join(run, "false_positive.csv")),
                  power_counts=pd.read_csv(os.path.join(run, "power_counts.csv")), fixing=pd.read_csv(os.path.join(run, "fixing_rates.csv")))
    per_fit = tables["endpoints"].set_index("candidate").seconds_per_fit.to_dict()
    estimate = stage_a_estimate(per_fit)
    with run_folder("ca_stage05_decision", "段階 0.5 の結果から第 2 回の承認の判断資料を作る（保存済みの結果だけ）") as out:
        for name, table in tables.items():
            table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(dict(source=run, conditions=conditions, stage_a_estimate=estimate), f, indent=1, ensure_ascii=False, default=float)
        print(out)
        for name, table in tables.items():
            print(f"== {name}\n{table.to_string(index=False)}")
        print(json.dumps(estimate, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python ca_stage05_decision.py <段階 0.5 の結果フォルダ>")
    sys.exit(main(sys.argv[1]))
