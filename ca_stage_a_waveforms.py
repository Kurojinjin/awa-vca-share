"""Ca 段階 A：採点の後の、再現波形の記述（探索的。判定・分類には使わない）。

新しい当てはめ・再採点・分類の再計算はしない。凍結の予測（045928 の frozen/predictions/*.npz）と、外側評価の Ca を読んで描くだけ。
外側評価の Ca を読む前に、凍結の台帳を ca_stage_a_score.check_freeze で照合する。
fold の選び方（図 2）は、採点の scores.csv の ΔJ（直接 − ゲートつき、主の行・腕 A）から、事前の規則で決める：
  fold 1-1、ΔJ が 20 fold の中央値に最も近い fold、最大の fold、最小の fold。
単位：Ca は %ΔF/F0 = (F/F0 − 1)·100（ca_data.read_calcium と同じ）。予測も同じ尺度。J_Ca はこの尺度の窓 W（フレーム 200〜599）の MSE を、
  凍結の分母 d_c²（外側学習 48 から）で割ったもの。図は d_c で割る前の値を描く。
配列：予測・観測 (C, 600)、fold を束ねたもの (folds, C, 600)。C = 5 濃度（10⁻⁹〜10⁻⁵）。
使い方：python ca_stage_a_waveforms.py configs/ca_stage_a.json <凍結の結果フォルダ> <凍結の台帳の sha256> <採点の結果フォルダ>
"""
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ca_stage_a_score as score
from awa_vca import ca_data as cd
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

FOOTER = "Post-hoc exploratory description after scoring. Not used for judgment or classification."
CANDIDATES = ["direct", "gated", "linear", "exp"]
REFERENCES = {"train mean": "reference:train_mean", "zero prediction": "reference:zero"}
MODEL_ARMS = ["A", "B", "C", "D1", "D2"]
COLORS = {"observed": "black", "direct": "tab:blue", "gated": "tab:red", "linear": "tab:green", "exp": "tab:purple",
          "train mean": "tab:gray", "zero prediction": "lightgray"}
ARM_COLORS = {"A": "tab:blue", "B": "tab:cyan", "C": "tab:orange", "D1": "tab:olive", "D2": "tab:pink"}
QUANTILES = (10, 50, 90)
STYLES = {"train mean": "--", "zero prediction": ":"}
DRAW_ORDER = ["zero prediction", "train mean", "linear", "exp", "gated", "direct"]


# ---------------------------------------------------------------- 読み込み
def fold_observed(pairs: pd.DataFrame, splits: pd.DataFrame, split_set: int, outer_fold: int, concentrations: list) -> dict:
    """1 fold の外側評価 16 記録の Ca。返り値：ids、records (16, 600) %ΔF/F0、log10_c (16,)、mean (C, 600)、se (C, 600)。"""
    split = rd.select_split(splits, split_set, outer_fold)
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    records, log10_c, _, _ = cd.read_calcium(pairs, evaluation, evaluation, train)
    mean, se = concentration_mean_se(records, log10_c, concentrations)
    return dict(ids=evaluation, records=records, log10_c=log10_c, mean=mean, se=se)


def concentration_mean_se(records: np.ndarray, log10_c: np.ndarray, concentrations: list) -> tuple:
    """濃度ごとの記録の平均と標準誤差 SE = sd(ddof=1)/√n。records (n, 600) → (C, 600), (C, 600)。記録が 2 未満の濃度があれば止める。"""
    groups = [records[log10_c == c] for c in concentrations]
    if any(len(g) < 2 for g in groups):
        raise ValueError("記録が 2 未満の濃度がある")
    return np.array([g.mean(axis=0) for g in groups]), np.array([g.std(axis=0, ddof=1) / np.sqrt(len(g)) for g in groups])


def pooled_observed(observed: dict, concentrations: list) -> dict:
    """各 split set の 4 fold の外側評価は 64 記録の分割なので、全記録を 1 回ずつ集める。set ごとに同じ 64 記録・同じ値であることを確かめる。"""
    by_set = {}
    for (split_set, _), o in observed.items():
        by_set.setdefault(split_set, {}).update(zip(o["ids"], zip(o["records"], o["log10_c"])))
    ids = sorted(next(iter(by_set.values())))
    for s, table in by_set.items():
        if sorted(table) != ids or any(not np.array_equal(table[i][0], by_set[1][i][0]) for i in ids):
            raise ValueError(f"split set {s} の外側評価の和集合が、set 1 と違う")
    records = np.array([by_set[1][i][0] for i in ids])
    log10_c = np.array([by_set[1][i][1] for i in ids])
    mean, se = concentration_mean_se(records, log10_c, concentrations)
    return dict(n_records=len(ids), n_by_concentration=[int(np.sum(log10_c == c)) for c in concentrations], mean=mean, se=se)


def fold_predictions(frozen: str, keys: list) -> np.ndarray:
    """凍結の予測 → (folds, len(keys), C, 600)。名前が無い・形が違う・非有限なら止める。"""
    out = []
    for split_set, outer_fold in inp.FOLDS:
        with np.load(os.path.join(frozen, "predictions", f"{split_set}-{outer_fold}.npz")) as z:
            out.append([z[k] for k in keys])
    array = np.array(out)
    if array.shape[-1] != data.N_FRAMES or not np.isfinite(array).all():
        raise ValueError(f"予測の形か値が不正: {array.shape}")
    return array


def selected_folds(scores_path: str) -> pd.DataFrame:
    """図 2 の fold を事前の規則で選ぶ。ΔJ = J_direct − J_gated（主の行・腕 A、採点の scores.csv）。"""
    s = pd.read_csv(scores_path)
    main = s[(s.row == "main") & (s.arm == "A")].pivot_table(index=["split_set", "outer_fold"], columns="candidate", values="j")
    delta = (main["direct"] - main["gated"]).rename("delta_j").reset_index()
    if len(delta) != len(inp.FOLDS):
        raise ValueError(f"ΔJ の fold の数が 20 でない: {len(delta)}")
    median = delta.delta_j.median()
    rules = {"fold 1-1": delta[(delta.split_set == 1) & (delta.outer_fold == 1)].index[0],
             "closest to median": (delta.delta_j - median).abs().idxmin(),
             "largest delta J": delta.delta_j.idxmax(), "smallest delta J": delta.delta_j.idxmin()}
    return pd.DataFrame([dict(rule=r, **delta.loc[i].to_dict(), median_delta_j=median) for r, i in rules.items()])


# ---------------------------------------------------------------- 図
def time_axis() -> np.ndarray:
    return data.time_axis()


def setup_panel(ax, log10_c: float, ylabel: bool) -> None:
    ax.axvspan(data.STIM_FIRST / data.FS, (data.STIM_LAST + 1) / data.FS, color="khaki", alpha=0.35, lw=0)
    ax.set_title(f"10^{int(log10_c)}")
    ax.set_xlabel("time (s)")
    if ylabel:
        ax.set_ylabel("Ca (%ΔF/F0)")


def band(ax, t, stack: np.ndarray, color: str, label: str, lw: float = 1.4, ls: str = "-") -> None:
    """stack (folds, 600) → 中央値の線と 10〜90 パーセンタイルの帯。"""
    lo, mid, hi = np.percentile(stack, QUANTILES, axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(t, mid, color=color, lw=lw, ls=ls, label=label)


def observed_line(ax, t, mean: np.ndarray, se: np.ndarray) -> None:
    ax.fill_between(t, mean - se, mean + se, color="black", alpha=0.15, lw=0)
    ax.plot(t, mean, color="black", lw=1.8, label="observed (mean ± SE across records)")


def finish(fig, caption: str, path: str) -> None:
    fig.text(0.01, 0.01, textwrap.fill(caption, 230) + "\n" + FOOTER, ha="left", va="bottom", fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_concentrations(t, concentrations, pooled, preds: dict, caption: str, path: str) -> None:
    """図 1：濃度ごとの波形（fold の中央値と 10〜90 % の帯）。preds {label: (folds, C, 600)}。"""
    fig, axes = plt.subplots(1, len(concentrations), figsize=(22, 5.2), sharey=False)
    for i, (ax, c) in enumerate(zip(axes, concentrations)):
        setup_panel(ax, c, i == 0)
        for label in DRAW_ORDER:
            band(ax, t, preds[label][:, i], COLORS[label], label + " (median, 10-90% across folds)", ls=STYLES.get(label, "-"))
        observed_line(ax, t, pooled["mean"][i], pooled["se"][i])
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Concentration-wise waveforms (row: main, arm: A)")
    fig.subplots_adjust(bottom=0.27, top=0.88, wspace=0.25)
    finish(fig, caption, path)


def figure_folds(t, concentrations, chosen: pd.DataFrame, observed: dict, preds: dict, caption: str, path: str) -> None:
    """図 2：選んだ fold ごとの 5 パネル。preds {label: (folds, C, 600)}。"""
    fig, axes = plt.subplots(len(chosen), len(concentrations), figsize=(22, 4.2 * len(chosen)), squeeze=False)
    for r, row in enumerate(chosen.itertuples()):
        fold = (int(row.split_set), int(row.outer_fold))
        k = inp.FOLDS.index(fold)
        for i, (ax, c) in enumerate(zip(axes[r], concentrations)):
            setup_panel(ax, c, i == 0)
            for label in DRAW_ORDER:
                ax.plot(t, preds[label][k, i], color=COLORS[label], lw=1.3, ls=STYLES.get(label, "-"), label=label)
            observed_line(ax, t, observed[fold]["mean"][i], observed[fold]["se"][i])
        axes[r][0].set_ylabel(f"fold {fold[0]}-{fold[1]} ({row.rule})\ndelta J (direct - gated) = {row.delta_j:.3f}\nCa (%ΔF/F0)")
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Individual folds (row: main, arm: A)")
    fig.subplots_adjust(bottom=0.08, top=0.95, wspace=0.25, hspace=0.45)
    finish(fig, caption, path)


def figure_residuals(t, concentrations, residuals: dict, caption: str, path: str) -> None:
    """図 3：（予測 − 観測）の fold の中央値と帯（上段）、|gated − obs| − |direct − obs| の中央値と帯（下段）。residuals {label: (folds, C, 600)}。"""
    fig, axes = plt.subplots(2, len(concentrations), figsize=(22, 8.5))
    gap = np.abs(residuals["gated"]) - np.abs(residuals["direct"])
    for i, c in enumerate(concentrations):
        top, bottom = axes[0, i], axes[1, i]
        setup_panel(top, c, i == 0)
        setup_panel(bottom, c, False)
        for label, stack in residuals.items():
            band(top, t, stack[:, i], COLORS[label], label)
        top.axhline(0, color="black", lw=0.8)
        band(bottom, t, gap[:, i], "tab:brown", "|gated - observed| - |direct - observed|")
        bottom.axhline(0, color="black", lw=0.8)
    axes[0, 0].set_ylabel("prediction - observation (%ΔF/F0)")
    axes[1, 0].set_ylabel("|gated - obs| - |direct - obs| (%ΔF/F0)\n> 0: gated farther from observed")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[1, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Prediction - observation (row: main, arm: A; median and 10-90% across folds)")
    fig.subplots_adjust(bottom=0.14, top=0.92, wspace=0.25, hspace=0.35)
    finish(fig, caption, path)


def figure_arms(t, concentrations, pooled, direct: dict, gated: dict, obs_gated: np.ndarray, direct_a: np.ndarray, caption: str, path: str) -> None:
    """図 4：腕の比較（fold の中央値）。上段 direct、中段 gated（腕 A〜D2）、下段 diagnostic：観測 V（濃度別平均）の腕の gated。"""
    fig, axes = plt.subplots(3, len(concentrations), figsize=(22, 12.5))
    for i, c in enumerate(concentrations):
        for r, (title, stacks) in enumerate([("direct", direct), ("gated", gated)]):
            ax = axes[r, i]
            setup_panel(ax, c, i == 0)
            for arm, stack in stacks.items():
                ax.plot(t, np.median(stack[:, i], axis=0), color=ARM_COLORS[arm], lw=2.2 if arm in ("C", "D2") else 1.2, label=f"{title}, arm {arm}")
            observed_line(ax, t, pooled["mean"][i], pooled["se"][i])
        ax = axes[2, i]
        setup_panel(ax, c, i == 0)
        band(ax, t, obs_gated[:, i], "tab:red", "gated, diagnostic arm obs_mean (observed V)")
        ax.plot(t, np.median(direct_a[:, i], axis=0), color="tab:blue", lw=1.2, label="direct, arm A (median)")
        observed_line(ax, t, pooled["mean"][i], pooled["se"][i])
    for r, name in enumerate(["direct (median across folds)", "gated (median across folds)", "diagnostic: obs_mean"]):
        axes[r, 0].set_ylabel(f"{name}\nCa (%ΔF/F0)")
        axes[r, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Arm comparison (row: main). Arms C and D2 drawn thick.")
    fig.subplots_adjust(bottom=0.10, top=0.94, wspace=0.25, hspace=0.4)
    finish(fig, caption, path)


# ---------------------------------------------------------------- 実行
def captions(pooled: dict, per_fold_n: str) -> dict:
    n = ", ".join(f"10^{c}: {k}" for c, k in zip([-9, -8, -7, -6, -5], pooled["n_by_concentration"]))
    scale = ("Scale: Ca in %ΔF/F0, the same observation and prediction arrays that enter J_Ca, before division by the frozen "
             "per-concentration denominator d_c (J_Ca = mean over concentrations of MSE over frames 200-599 / d_c^2). Shaded: stimulus (10-20 s). "
             "Frames 0-199 (0-10 s) are outside the scoring window; model predictions (direct, gated, linear, exp) are 0 there by construction, the train mean is not.")
    pooled_text = (f"Observed: concentration means of the held-out records pooled over the 4 folds of one split set "
                   f"(each record held out once per set; {pooled['n_records']} records; {n}); band = SE across records.")
    folds = "Predictions: 20 outer folds (5 split sets x 4 folds), frozen run 045928; line = median, band = 10-90th percentile across folds."
    return dict(
        fig1=f"Row: main. Arm: A. {folds} {pooled_text} {scale}",
        fig2=("Row: main. Arm: A. Folds chosen by a rule fixed before plotting: fold 1-1, delta J closest to the 20-fold median, "
              "largest and smallest delta J (delta J = J_direct - J_gated from the scoring run 180613). Observed: the 16 held-out records of that fold "
              f"(mean ± SE across records; records per concentration: {per_fold_n}). {scale}"),
        fig3=("Row: main. Arm: A. 20 outer folds; each fold uses its own 16 held-out records as the observation. "
              f"Top: prediction - observation. Bottom: |gated - observation| - |direct - observation|. {scale}"),
        fig4=(f"Row: main. Arms A, B, C, D1, D2 (direct uses each arm's own upstream state). Lines = median across 20 folds. "
              f"Bottom: diagnostic arm obs_mean (observed V, concentration-wise mean) with gated (median, 10-90%), direct of arm A for reference. "
              f"{pooled_text} {scale}"))


def report_text(folder, manifest_sha, scoring, names, text, checks, chosen) -> str:
    """REPORT.md：条件、図、確認、選んだ fold。図からの機構の説明は書かない。"""
    lines = ["# 段階 A の再現波形（採点の後の探索的な記述。判定・分類には使わない）", "",
             f"- 凍結：`{folder}`（台帳 `{manifest_sha}` を照合してから外側評価の Ca を読んだ）。採点：`{scoring}`（scores.csv は図 2 の fold の選択だけに使った）。",
             "- 新しい当てはめ・再採点・分類の再計算・β の格子の拡張・候補や腕の追加はしていない。特徴の表（山の高さ・時刻・持続・減衰）は出していない。",
             f"- 予測の非有限 {checks['prediction_non_finite']}、観測の非有限 {checks['observed_non_finite']}。図 1・4 の観測は {checks['pooled_records']} 記録"
             f"（{checks['pooled_records_by_concentration']}）。", "", "## 図（キャプションは英語）"]
    lines += [f"- `{names[k]}`：{text[k]}" for k in names]
    lines += ["", f"全ての図の下部：{FOOTER}", "", "## 図 2 の fold（事前の規則）", "| rule | split_set | outer_fold | delta_j | median_delta_j |", "|---|---|---|---|---|"]
    lines += [f"| {r.rule} | {int(r.split_set)} | {int(r.outer_fold)} | {r.delta_j:.3f} | {r.median_delta_j:.3f} |" for r in chosen.itertuples()]
    return "\n".join(lines) + "\n"


def main(argv: list) -> int:
    if len(argv) != 5:
        raise ValueError("使い方: python ca_stage_a_waveforms.py <設定> <凍結の結果フォルダ> <凍結の台帳の sha256> <採点の結果フォルダ>")
    config_path, folder, manifest_sha, scoring = argv[1:]
    with open(config_path) as f:
        config = json.load(f)
    score.check_freeze(config, config_path, folder, manifest_sha)
    concentrations = config["log10_concentrations"]
    frozen = os.path.join(folder, "frozen")
    scores_path = os.path.join(scoring, "scores.csv")
    chosen = selected_folds(scores_path)

    keys = {label: f"main:A:{label}" for label in CANDIDATES} | REFERENCES
    keys |= {f"direct:{a}": f"main:{a}:direct" for a in MODEL_ARMS} | {f"gated:{a}": f"main:{a}:gated" for a in MODEL_ARMS}
    keys |= {"gated:obs_mean": "main:obs_mean:gated"}
    stack = fold_predictions(frozen, list(keys.values()))
    p = {label: stack[:, j] for j, label in enumerate(keys)}

    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    observed = {fold: fold_observed(pairs, splits, *fold, concentrations) for fold in inp.FOLDS}
    pooled = pooled_observed(observed, concentrations)
    obs_by_fold = np.array([observed[fold]["mean"] for fold in inp.FOLDS])

    t = time_axis()
    main_preds = {label: p[label] for label in CANDIDATES + list(REFERENCES)}
    residuals = {label: p[label] - obs_by_fold for label in CANDIDATES}
    n_fold = {f"{int(c)}": sorted({int(np.sum(o["log10_c"] == c)) for o in observed.values()}) for c in concentrations}
    text = captions(pooled, ", ".join(f"10^{c}: {'/'.join(map(str, k))}" for c, k in n_fold.items()))
    with run_folder("ca_stage_a_waveforms", f"段階 A の再現波形（採点の後の探索的な記述。凍結 {folder}・採点 {scoring}。当てはめ・再採点・分類なし）") as out:
        names = dict(fig1="concentration_waveforms.png", fig2="individual_folds.png", fig3="prediction_minus_observation.png", fig4="arm_comparison.png")
        figure_concentrations(t, concentrations, pooled, main_preds, text["fig1"], os.path.join(out, names["fig1"]))
        figure_folds(t, concentrations, chosen, observed, main_preds, text["fig2"], os.path.join(out, names["fig2"]))
        figure_residuals(t, concentrations, residuals, text["fig3"], os.path.join(out, names["fig3"]))
        figure_arms(t, concentrations, pooled, {a: p[f"direct:{a}"] for a in MODEL_ARMS}, {a: p[f"gated:{a}"] for a in MODEL_ARMS},
                    p["gated:obs_mean"], p["direct:A"], text["fig4"], os.path.join(out, names["fig4"]))
        chosen.to_csv(os.path.join(out, "selected_folds.csv"), index=False)
        checks = dict(prediction_keys=list(keys.values()), prediction_array_shape=list(stack.shape),
                      prediction_non_finite=int((~np.isfinite(stack)).sum()), observed_non_finite=int(sum((~np.isfinite(o["records"])).sum() for o in observed.values())),
                      pooled_records=pooled["n_records"], pooled_records_by_concentration=dict(zip(map(str, concentrations), pooled["n_by_concentration"])))
        inputs = {path: data.file_sha256(path) for path in
                  [os.path.join(frozen, "predictions", f"{s}-{f_}.npz") for s, f_ in inp.FOLDS] + [scores_path, config_path, config["recordings"],
                                                                                                   os.path.join(config["record_cv"]["folder"], "splits.csv")]}
        with open(os.path.join(out, "run_info.json"), "w") as f:
            json.dump(dict(freeze_folder=folder, freeze_manifest_sha256=manifest_sha, scoring_folder=scoring, input_files_sha256=inputs,
                           figures=names, captions=text, footer=FOOTER, checks=checks), f, indent=1)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(folder, manifest_sha, scoring, names, text, checks, chosen))
        print(json.dumps(checks, indent=1))
        print(chosen.to_string(index=False))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
