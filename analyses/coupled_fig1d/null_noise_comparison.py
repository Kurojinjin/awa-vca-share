"""雑音を除いた帰無で比べ直す（docs/coupled/null_noise_plan.md、2026-12-04 利用者が承認）。

新しい当てはめはしない。入力は本評価の結果フォルダ 3 つ（Fig1D 231132、Fig5AB 案 A 152645・案 B 153303）。
記号：F = fold（20）、c = 4 濃度（10⁻⁸〜10⁻⁵）、W = フレーム 200〜599、d_c = J の分母（外側学習から）。

帰無は 3 つ並べる（どれも seed によらない）：
    元の帰無：外側学習の記録の濃度平均 m_c をそのまま予測にする（null_comparison と同じ）。
    雑音を差し引いた帰無（主）：J_corr = J_元 − N_train。
        N_train = (1/4) Σ_c mean_W( s²_c(t) / n_c ) / d_c²（s²_c：外側学習の記録のフレームごとの分散 ddof = 1、n_c：その記録数）。
        学習側の母平均を予測にしたときの J の期待値の不偏な推定（記録が独立なら）。V・Ca で別に作る。
    平滑化した帰無（副）：m_c にガウス平滑化（幅 σ）をかけて予測にする。目標（評価平均）は平滑化しない。
        σ は候補 SIGMA_S から、外側学習の内側 3 fold（分割表の inner_fold）で、内側学習の平滑化した濃度平均の、内側評価の濃度平均への J の平均が最小のものを、
        fold ごと・V と Ca で別に選ぶ。内側の J の分母は外側の d_c（評価側は見ない）。
評価側の雑音の床 N_eval（同じ式を外側評価の記録で）も並べる（報告だけ）。
判定は null_comparison.null_judgments（共通の基準 ①〜③、δ_P はモデルの seed の揺れ。関門はかけずに並べる）。p 値・検定・信頼区間は使わない。
平滑化は予測の作り方で、原データの補正・除外ではない。4.5 Hz を含む速い成分をならすが、4.5 Hz を雑音と認定したわけではない。

使い方（リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig1d.null_noise_comparison
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import data as fd
from analyses.coupled_fig1d import null_comparison as nc
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.record_cv.data import load_splits, select_split
from awa_vca.base.timebase import FOUR_INDEX, T

RUN_NAME = "null_noise_comparison"
CODE_FILES = ["analyses/coupled_fig1d/null_noise_comparison.py", "analyses/coupled_fig1d/null_comparison.py", "analyses/coupled_fig1d/judgment.py", "analyses/coupled_fig1d/search.py", "analyses/coupled_fig5/data.py"]
SIGMA_S = (0.05, 0.1, 0.25, 0.5, 1.0)
DT = float(T[1] - T[0])
FOUR_C = nc.FOUR_C
W = slice(200, 600)
NULLS = ("original", "noise_corrected", "smoothed")
RUNS = [
    dict(name="fig1d", label="Fig1D", config="configs/coupled_judgment.json", folder="results/2026-12-03/coupled_evaluation/231132"),
    dict(name="fig5_case_a", label="Fig5AB 案 A", config="configs/fig5_coupled_judgment.json", folder="results/2026-12-04/fig5_coupled_evaluation/152645"),
    dict(name="fig5_case_b", label="Fig5AB 案 B", config="configs/fig5_coupled_judgment.json", folder="results/2026-12-04/fig5_coupled_evaluation/153303"),
]


# ---------------------------------------------------------------- 量
def concentration_means(records: np.ndarray, log10_c: np.ndarray) -> np.ndarray:
    """記録 (n, 600)、濃度 (n,) → 4 濃度の平均 (4, 600)。"""
    return np.array([records[log10_c == c].mean(axis=0) for c in FOUR_C])


def noise_term(records: np.ndarray, log10_c: np.ndarray, d: np.ndarray) -> float:
    """N = (1/4) Σ_c mean_W( s²_c(t) / n_c ) / d_c²。濃度平均が持つ標本雑音の、J の単位での期待値。records (n, 600)、d (4,)。"""
    terms = []
    for c, d_c in zip(FOUR_C, d):
        x = records[log10_c == c][:, W]
        terms.append(np.mean(x.var(axis=0, ddof=1) / len(x)) / d_c ** 2)
    return float(np.mean(terms))


def smooth(traces: np.ndarray, sigma_s: float) -> np.ndarray:
    """時間方向のガウス平滑化（最後の軸、幅 sigma_s 秒、端は最寄りの値）。sigma_s = 0 なら変えない。"""
    return gaussian_filter1d(traces, sigma_s / DT, axis=-1, mode="nearest") if sigma_s > 0 else traces


def inner_scores(records: np.ndarray, log10_c: np.ndarray, inner: np.ndarray, d: np.ndarray) -> np.ndarray:
    """外側学習の記録だけで、σ の候補ごとの内側 3 fold の J の平均 (len(SIGMA_S),)。inner (n,)：1〜3。"""
    scores = np.zeros(len(SIGMA_S))
    folds = np.unique(inner)
    for k in folds:
        fit, held = inner != k, inner == k
        mean_fit, mean_held = concentration_means(records[fit], log10_c[fit]), concentration_means(records[held], log10_c[held])
        scores += [cs.j_score(smooth(mean_fit, s), mean_held, d) for s in SIGMA_S]
    return scores / len(folds)


# ---------------------------------------------------------------- fold ごと
def inner_labels(run: dict, key: tuple, panel: str) -> np.ndarray:
    """外側学習の記録の inner_fold (n_train,)。順は coupled_judgment.raw_records の train と同じ（分割表の pair_id の昇順）。"""
    splits = load_splits(run["config"]["splits"])
    split = fd.select_split(splits, *key) if panel.startswith("fig5") else select_split(splits, *key)
    return split[split.role == "outer_train"].inner_fold.to_numpy(int)


def fold_row(run: dict, inputs: dict, f: int, panel: str) -> dict:
    """1 fold の 3 つの帰無の J（V・Ca）、N_train・N_eval、選んだ σ と内側の J。元の帰無の J は inputs と一致することを確かめる。"""
    key, rec = run["keys"][f], inputs["records"][f]
    inner = inner_labels(run, key, panel)
    row = dict(split_set=key[0], outer_fold=key[1])
    for name, d_key, mean_key in (("v", "d_v", "eval_mean_v"), ("ca", "d_ca", "eval_mean_ca")):
        d, target = run[d_key][f], run[mean_key][f][FOUR_INDEX]
        train, eval_ = rec[f"train_{name}"], rec[f"eval_{name}"]
        null = concentration_means(train, rec["train_c"])
        original = cs.j_score(null, target, d)
        if not np.isclose(original, inputs[f"train_j_{name}"][f], rtol=1e-9):
            raise ValueError(f"fold {key} の元の帰無の J（{name}）が coupled_judgment.read_inputs と違う")
        scores = inner_scores(train, rec["train_c"], inner, d)
        sigma = SIGMA_S[int(np.argmin(scores))]
        n_train, n_eval = noise_term(train, rec["train_c"], d), noise_term(eval_, rec["eval_c"], d)
        row.update({f"j_original_{name}": original, f"n_train_{name}": n_train, f"j_noise_corrected_{name}": original - n_train,
                    f"sigma_{name}": sigma, f"j_smoothed_{name}": cs.j_score(smooth(null, sigma), target, d), f"n_eval_{name}": n_eval,
                    **{f"inner_j_{name}_{s}": v for s, v in zip(SIGMA_S, scores)}})
    return row


# ---------------------------------------------------------------- 1 つの本評価
def analyze_run(spec: dict) -> dict:
    with open(spec["config"]) as f:
        config = json.load(f)
    run = cj.read_run(spec["folder"])
    inputs = fd.read_inputs(run) if spec["name"].startswith("fig5") else cj.read_inputs(run)
    folds = pd.DataFrame([fold_row(run, inputs, f, spec["name"]) for f in range(len(run["keys"]))])
    sets = np.array([key[0] for key in run["keys"]])
    judge = np.isin(sets, config["judge_split_sets"])
    groups = sorted(run["jobs"].group.unique())
    measures = {g: cj.group_measures(run, inputs, g, config) for g in groups}
    gates = pd.DataFrame([cj.gate_row(g, measures[g], inputs, config) for g in groups])
    judgments = []
    for null in NULLS:
        swapped = dict(inputs, train_j_v=folds[f"j_{null}_v"].to_numpy(), train_j_ca=folds[f"j_{null}_ca"].to_numpy())
        judgments.append(nc.null_judgments(measures, swapped, gates, sets, judge, config).assign(null=null))
    judgments = pd.concat(judgments, ignore_index=True)
    return dict(folds=folds, judgments=judgments, judge=judge, config=config)


def noise_summary(folds: pd.DataFrame, judge: np.ndarray) -> pd.DataFrame:
    """判定の fold の中央値：3 つの帰無の J、N_train・N_eval、σ の選ばれた回数。"""
    rows = []
    for name in ("v", "ca"):
        f = folds[judge]
        rows.append(dict(signal=name, **{f"{q}_median": float(f[f"{q}_{name}"].median()) for q in ("j_original", "n_train", "j_noise_corrected", "j_smoothed", "n_eval")},
                         **{f"sigma_{s}": int((f[f"sigma_{name}"] == s).sum()) for s in SIGMA_S}))
    return pd.DataFrame(rows)


def label_table(judgments: pd.DataFrame) -> pd.DataFrame:
    """group × 量 → 3 つの帰無での判定（判定の fold）と ΔJ の中央値。"""
    wide = judgments.pivot_table(index=["group", "primary", "quantity"], columns="null", values=["label_judge", "delta_med_judge", "wins_judge"], aggfunc="first")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    order = [f"{a}_{n}" for a in ("label_judge", "delta_med_judge", "wins_judge") for n in NULLS]
    return wide[order].reset_index()


# ---------------------------------------------------------------- REPORT
def run_text(spec: dict, result: dict) -> list:
    labels = label_table(result["judgments"])
    primary = labels[labels.primary].drop(columns="primary")
    others = labels[~labels.primary][["group", "quantity", "label_judge_original", "label_judge_noise_corrected", "label_judge_smoothed"]]
    return [f"## {spec['label']}（{spec['folder']}）", "",
            "### 帰無の J と雑音の項（判定の fold の中央値）", "", markdown_table(noise_summary(result["folds"], result["judge"]), 4), "",
            "- j_*：帰無の J（V か Ca）。n_train：元の帰無が持つ学習側の標本雑音。n_eval：評価平均の雑音の床（報告だけ）。sigma_*：その幅が選ばれた fold の数。", "",
            "### 帰無との比較（主の比較：r = 3 ほか、判定の fold）", "", markdown_table(primary, 4), "",
            "- label_judge_*：共通の基準の判定（支持 → 帰無より良い、悪い → 帰無より悪い）。delta_med_judge：ΔJ̄_null[f] の中央値（負ならモデルが良い）。wins_judge：モデルが良い fold の数。", "",
            *(["### 感度：r = 5・10・20", "", markdown_table(others, 4), ""] if len(others) else []),
            f"- fold ごとの値は {spec['name']}/folds.csv、判定の全列は {spec['name']}/null_judgments.csv。", ""]


def report_text(out: str, sha256: dict, texts: list) -> str:
    return "\n".join([
        "# 雑音を除いた帰無で比べ直す",
        "",
        f"- 計画：docs/coupled/null_noise_plan.md（2026-12-04 利用者が承認）。結果：{out}。コードと入力の sha256 は config.json。",
        "- 当てはめはしていない。保存した予測と、データ・分割表から計算し直した量だけを使う。元の帰無の J は coupled_judgment.read_inputs（Fig5AB は fig5_data.read_inputs）と一致を確かめた。",
        "- 帰無：元の帰無（外側学習の濃度平均）、雑音を差し引いた帰無（主、J − N_train）、平滑化した帰無（副、σ を内側 3 fold で選ぶ。候補 "
        + "・".join(f"{s}" for s in SIGMA_S) + " s）。定義はスクリプトの冒頭。",
        "- 雑音を差し引いた帰無は、実際には作れない予測（学習側の母平均）の J の推定で、帰無としては厳しめ。記録が独立であることを仮定する。",
        "- 平滑化は予測の作り方で、原データの補正・除外ではない。4.5 Hz を含む速い成分をならすが、4.5 Hz を雑音と認定したわけではない。",
        "- 判定は共通の基準 ①〜③（δ_P はモデルの seed の揺れだけ）。10⁻⁹ の関門はかけない。p 値・検定・信頼区間は使わない。",
        "",
        *[line for text in texts for line in text],
        "## 何を支持し、何を支持しないか",
        "",
        "- 数値の表だけをここに置く。読み方は計画書 5 節で事前に決めたとおりで、解釈は critic を通した後に handoff と中間報告に書く。",
        "",
    ])


def main() -> int:
    with run_folder(RUN_NAME, "雑音を除いた帰無（差し引き・平滑化）での帰無比較のやり直し（Fig1D 231132、Fig5AB 152645・153303）") as out:
        print(out, flush=True)
        texts = []
        for spec in RUNS:
            result = analyze_run(spec)
            os.makedirs(os.path.join(out, spec["name"]))
            result["folds"].to_csv(os.path.join(out, spec["name"], "folds.csv"), index=False)
            result["judgments"].to_csv(os.path.join(out, spec["name"], "null_judgments.csv"), index=False)
            label_table(result["judgments"]).to_csv(os.path.join(out, spec["name"], "labels.csv"), index=False)
            noise_summary(result["folds"], result["judge"]).to_csv(os.path.join(out, spec["name"], "noise_summary.csv"), index=False)
            texts.append(run_text(spec, result))
            print(spec["label"], "done", flush=True)
        inputs = {f"{spec['folder']}/{name}": data.file_sha256(os.path.join(spec["folder"], name)) for spec in RUNS for name in ("jobs.csv", "predictions.npz", "folds.npz")}
        sha256 = dict(inputs, **{path: data.file_sha256(path) for path in CODE_FILES + sorted({spec["config"] for spec in RUNS})})
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(runs=RUNS, sigma_s=SIGMA_S, window=[W.start, W.stop], sha256=sha256), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(out, sha256, texts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
