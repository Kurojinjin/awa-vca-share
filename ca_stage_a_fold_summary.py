"""Ca 段階 A：fold ごとの結果の一覧（保存済みの採点と凍結の表を並べ直すだけ。新しい計算・採点・分類なし）。

読むもの：採点の scores.csv（J_Ca）、凍結の fits.csv（直接 Ca の β、ゲートつきの境界解・σ の下限解・係数）。
fold ごとに、主の行・腕 A の各候補と参照の J_Ca、ΔJ（直接 − ゲートつき、直接 − 学習平均、ゲートつき − 学習平均）、
直接 Ca の β（格子の番号から 10^(−12 + 0.5·番号)）、ゲートつきの係数と境界解、他の腕と観測 V の腕の ΔJ（直接 − ゲートつき）を並べる。
使い方：python ca_stage_a_fold_summary.py <採点の結果フォルダ> <凍結の結果フォルダ>
"""
import json
import os
import sys

import pandas as pd

from awa_vca.check_folder import run_folder

KEYS = ["split_set", "outer_fold"]
CANDIDATES = ["direct", "gated", "linear", "exp", "linear_relu"]
OTHER_ARMS = ["B", "C", "D1", "D2", "obs_mean"]
GATED_NAMES = ["theta_g", "s_g", "g_g", "tau_c"]


def main_arm_j(scores: pd.DataFrame) -> pd.DataFrame:
    """主の行・腕 A の候補と参照の J_Ca（fold × 名前）。"""
    a = scores[(scores.row == "main") & (scores.arm == "A")].pivot_table(index=KEYS, columns="candidate", values="j")[CANDIDATES]
    ref = scores[scores.row == "reference"].pivot_table(index=KEYS, columns="candidate", values="j")[["train_mean", "zero"]]
    return a.join(ref)


def arm_deltas(scores: pd.DataFrame) -> pd.DataFrame:
    """他の腕の ΔJ（直接 − ゲートつき）。観測 V の腕の直接 Ca は腕 A の上流と同じ。"""
    main = scores[scores.row == "main"]
    direct = main[main.candidate == "direct"].pivot_table(index=KEYS, columns="arm", values="j")
    gated = main[main.candidate == "gated"].pivot_table(index=KEYS, columns="arm", values="j")
    out = {f"delta_{arm}": gated[arm].rsub(direct[arm if arm != "obs_mean" else "A"]) for arm in OTHER_ARMS}
    return pd.DataFrame(out)


def fit_columns(fits: pd.DataFrame) -> pd.DataFrame:
    main = fits[(fits.row == "main") & (fits.arm == "A")].set_index(KEYS)
    direct = main[main.candidate == "direct"]
    gated = main[main.candidate == "gated"]
    coefficients = pd.DataFrame([dict(zip(GATED_NAMES, json.loads(x))) for x in gated.x], index=gated.index)
    return pd.DataFrame(dict(beta_index=direct.beta_index.astype(int), log10_beta=-12 + 0.5 * direct.beta_index,
                             beta_at_grid_end=direct.at_grid_end.astype(bool), gated_at_bound=gated.at_bound.fillna(""),
                             gated_sigma_at_lower=gated.sigma_at_lower.astype(bool))).join(coefficients.add_prefix("gated_"))


def markdown(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    body = ["| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + body)


def main(argv: list) -> int:
    if len(argv) != 3:
        raise ValueError("使い方: python ca_stage_a_fold_summary.py <採点の結果フォルダ> <凍結の結果フォルダ>")
    scores = pd.read_csv(os.path.join(argv[1], "scores.csv"))
    fits = pd.read_csv(os.path.join(argv[2], "frozen", "fits.csv"))
    j = main_arm_j(scores)
    table = j.assign(delta_direct_gated=j.direct - j.gated, delta_direct_train_mean=j.direct - j.train_mean,
                     delta_gated_train_mean=j.gated - j.train_mean).join(fit_columns(fits)).join(arm_deltas(scores)).reset_index()
    if len(table) != 20 or table.isna().any().any():
        raise ValueError(f"fold の数か欠けが想定と違う：{len(table)} 行、欠け {int(table.isna().sum().sum())}")
    with run_folder("ca_stage_a_fold_summary", f"段階 A の fold ごとの結果の一覧（採点 {argv[1]}・凍結 {argv[2]} の表を並べ直すだけ）") as out:
        table.to_csv(os.path.join(out, "fold_summary.csv"), index=False)
        shown = table[KEYS + ["direct", "gated", "linear", "exp", "train_mean", "delta_direct_gated", "delta_direct_train_mean",
                              "log10_beta", "gated_at_bound"] + [f"delta_{a}" for a in OTHER_ARMS]]
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(f"# 段階 A の fold ごとの結果（主の行・腕 A。採点 `{argv[1]}`、凍結 `{argv[2]}`）\n\n"
                    "新しい計算・採点・分類はしていない。全列は fold_summary.csv。\n\n" + markdown(shown) + "\n")
        print(markdown(shown))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
