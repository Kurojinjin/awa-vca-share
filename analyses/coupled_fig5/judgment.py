"""Fig5AB の N2 での当てはめ直しの判定の集計（docs/coupled/fig5_coupled_plan.md 4・5・8 節）。案 A と案 B の本評価の結果フォルダを両方読む。

新しい当てはめはしない。入力は analyses/coupled_fig5/evaluation.py の結果フォルダ（jobs.csv・predictions.npz・folds.csv・folds.npz・config.json）。
量・共通の基準・関門は coupled_judgment、帰無との比較・収束の有無は null_comparison、再現波形の図は awa_vca/waveform_figures の関数をそのまま使う（H6 と r の感度は無い）。
違いはデータ（fig5_data.read_inputs。保存値との照合つき）と、次の 3 つを足したこと。
    帰無の 10⁻⁹ の関門の確認（計画書 8 節）：fold ごとに、帰無（外側学習の 10⁻⁹ の記録の平均）の窓 W の RMS ÷ √(σ_9²/m_9)。V・Ca とも 1 以下なら通る。
    10⁻⁶ と 10⁻⁵ の山の高さの比：山 = V のフレーム start〜stop−1 の最大。観測（評価平均）・帰無（学習平均）・予測（seed 平均）の fold 中央値。
    案 A・案 B・Fig1D のラベルを並べた表（Fig1D は config["fig1d_reference"] の保存済みの結果）。
記号：F = fold（20）、S = seed（5）、C = 5 濃度（10⁻⁹〜10⁻⁵）、W = フレーム 200〜599。V・Ca は %ΔF/F0（Ca は褪色を除いた目標）。
結果：results/<日付>/fig5_coupled_judgment/<時刻>/（case_a/・case_b/ に表と図、null_gate.csv、label_comparison.csv、config.json、REPORT.md）。

使い方（リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig5.judgment configs/fig5_coupled_judgment.json results/<日付>/fig5_coupled_evaluation/<案 A の時刻> results/<日付>/fig5_coupled_evaluation/<案 B の時刻>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import judgment as cj
from analyses.coupled_fig1d import search as cs
from analyses.coupled_fig5 import data as fig5_data
from analyses.coupled_fig1d import null_comparison as nc
from awa_vca.base import data
from awa_vca.figures import waveforms as wfig
from awa_vca.calcium.prior_sensitivity import WINDOW
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.base.timebase import ALL_C

RUN_NAME = "fig5_coupled_judgment"
CODE_FILES = ["analyses/coupled_fig5/judgment.py", "analyses/coupled_fig5/data.py", "analyses/coupled_fig1d/judgment.py", "analyses/coupled_fig1d/null_comparison.py", "awa_vca/figures/waveforms.py", "analyses/coupled_fig1d/search.py"]
CASES = {"A": "case_a", "B": "case_b"}


# ---------------------------------------------------------------- 入力
def read_case(folder: str, case: str) -> dict:
    """本評価の結果フォルダ → coupled_judgment.read_run の dict。analyses/coupled_fig5/evaluation.py の --case が case と違えば止める。"""
    with open(os.path.join(folder, "config.json")) as f:
        given = json.load(f)["args"].get("case")
    if given != case:
        raise ValueError(f"{folder} は --case {given} の結果（期待は {case}）")
    return cj.read_run(folder)


# ---------------------------------------------------------------- 帰無の 10⁻⁹ の関門
def null_gate(inputs: dict, keys: list, config: dict) -> pd.DataFrame:
    """fold ごとの帰無（外側学習の 10⁻⁹ の記録の平均）の窓 W の RMS ÷ √(σ_9²/m_9)（V・Ca）。1 以下なら通る（passed は両方）。"""
    c = config["gate"]["log10_c"]
    rows = []
    for f, (key, rec) in enumerate(zip(keys, inputs["records"])):
        row = dict(split_set=key[0], outer_fold=key[1], m9=int(inputs["m9"][f]))
        for name in ("v", "ca"):
            mean = rec[f"train_{name}"][rec["train_c"] == c].mean(axis=0)
            row[f"ratio_{name}"] = float(np.sqrt(np.mean(mean[WINDOW] ** 2)) / np.sqrt(inputs[f"sigma2_9_{name}"][f] / inputs["m9"][f]))
        rows.append(dict(row, passed=row["ratio_v"] <= 1 and row["ratio_ca"] <= 1))
    return pd.DataFrame(rows)


def null_gate_summary(gate: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([dict(n_folds=len(gate), n_pass=int(gate.passed.sum()), ratio_v_max=gate.ratio_v.max(), ratio_ca_max=gate.ratio_ca.max(),
                              ratio_v_median=gate.ratio_v.median(), ratio_ca_median=gate.ratio_ca.median())])


# ---------------------------------------------------------------- 10⁻⁶ と 10⁻⁵ の山の高さの比
def peak_height(stack: np.ndarray, log10_c: int, window: slice) -> np.ndarray:
    """(F, 5, 600) → fold ごとの山の高さ (F,)（濃度 log10_c の窓の最大）。"""
    return stack[:, ALL_C.index(log10_c), window].max(axis=-1)


def peak_ratio(run: dict, inputs: dict, groups: list, judge: np.ndarray, config: dict) -> pd.DataFrame:
    """観測（評価平均）・帰無（学習平均）・各モデル（seed 平均）の V の 10⁻⁶ と 10⁻⁵ の山の高さ（fold 中央値）と、その比（fold ごとの比の中央値、中央値どうしの比）。判定の fold と 20 fold。"""
    p = config["peak_ratio"]
    window = slice(p["start"], p["stop"])
    sources = {"observed": run["eval_mean_v"], "train_mean": wfig.train_means(inputs["records"], "v"),
               **{g: cj.group_predictions(run, g)[0].mean(axis=1) for g in groups}}
    rows = []
    for scope, mask in (("judge", judge), ("all", np.ones_like(judge))):
        for name, stack in sources.items():
            top, bottom = (peak_height(stack[mask], p[key], window) for key in ("numerator_log10_c", "denominator_log10_c"))
            if not (bottom > 0).all():
                raise ValueError(f"{name}：分母の山の高さが正でない fold がある")
            rows.append(dict(scope=scope, source=name, n_folds=int(mask.sum()), peak_numerator_median=float(np.median(top)), peak_denominator_median=float(np.median(bottom)),
                             ratio_median=float(np.median(top / bottom)), ratio_of_medians=float(np.median(top) / np.median(bottom))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 1 つの案の表
def nonfinite_stop_jobs(jobs: pd.DataFrame) -> pd.DataFrame:
    """途中で非有限になり有効でない終点にした開始点（STATUS_NONFINITE_DURING）を含む仕事（全 20 fold）。"""
    hit = jobs[jobs.nonfinite_stops > 0]
    return hit[["group", "split_set", "outer_fold", "seed", "nonfinite_stops", "n_valid", "n_starts", "met"]].reset_index(drop=True)


def case_tables(run: dict, inputs: dict, config: dict) -> tuple:
    """案 1 つの表。返り値：({名前: DataFrame}, 比べる group の順)。coupled_judgment.analyze + null_comparison の 3 表 + モデルごとの収束 + 山の比。"""
    sets = np.array([key[0] for key in run["keys"]])
    judge = np.isin(sets, config["judge_split_sets"])
    groups = [g for g in wfig.MODELS if g in set(run["jobs"].group)]
    tables = cj.analyze(run, inputs, config)
    measures = {g: cj.group_measures(run, inputs, g, config) for g in groups}
    tables.update(null_judgments=nc.null_judgments(measures, inputs, tables["gate"], sets, judge, config),
                  null_by_concentration=nc.by_concentration(run, inputs["folds"], groups, judge),
                  convergence_split=nc.convergence_split(run, measures, inputs, judge),
                  model_summary=cs.model_summary(run["jobs"]),
                  nonfinite_stops=nonfinite_stop_jobs(run["jobs"]),
                  peak_ratio=peak_ratio(run, inputs, groups, judge, config))
    return tables, groups


def make_figures(run: dict, inputs: dict, groups: list, judge: np.ndarray, out: str) -> list:
    """V と Ca の再現波形の図（waveform_figures.draw。縦軸は図全体でそろう）を out に書く。返り値：ファイル名。"""
    names = []
    for index, name in enumerate(("v", "ca")):
        predicted = {g: cj.group_predictions(run, g)[index][judge].mean(axis=1) for g in groups}
        wfig.draw(name, run[f"eval_mean_{name}"][judge], wfig.train_means(inputs["records"], name)[judge], predicted, os.path.join(out, f"waveforms_{name}.png"))
        names.append(f"waveforms_{name}.png")
    return names


# ---------------------------------------------------------------- 案 A・案 B・Fig1D の並べた表
def label_rows(verdicts: pd.DataFrame, nulls: pd.DataFrame, groups: list) -> pd.DataFrame:
    """仮説（主 r = 3）と帰無との比較（J・J_V・J_Ca）のラベルと ΔX_med。列：kind、name、label、delta_med。"""
    primary, chosen = verdicts[verdicts.primary], nulls[nulls.group.isin(groups)]
    hypotheses = pd.DataFrame(dict(kind="hypothesis", name=primary.hypothesis, label=primary.label, delta_med=primary.delta_med))
    against_null = pd.DataFrame(dict(kind="null", name=chosen.group + " " + chosen.quantity, label=chosen.label_judge, delta_med=chosen.delta_med_judge))
    return pd.concat([hypotheses, against_null], ignore_index=True)


def label_comparison(fig1d: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Fig1D・案 A・案 B の label_rows を (kind, name) で並べる（Fig1D に無い行は出さない）。"""
    table = fig1d.merge(a, on=["kind", "name"], suffixes=("_fig1d", "_a")).merge(b.rename(columns=dict(label="label_b", delta_med="delta_med_b")), on=["kind", "name"])
    return table[["kind", "name", "label_fig1d", "label_a", "label_b", "delta_med_fig1d", "delta_med_a", "delta_med_b"]]


def read_fig1d(config: dict, groups: list) -> pd.DataFrame:
    """config["fig1d_reference"] の保存済みの Fig1D の判定の集計 → label_rows。"""
    reference = config["fig1d_reference"]
    verdicts = pd.read_csv(os.path.join(reference["judgment"], "hypothesis_verdicts.csv"))
    nulls = pd.read_csv(os.path.join(reference["null"], "null_judgments.csv"))
    return label_rows(verdicts, nulls, groups)


# ---------------------------------------------------------------- REPORT
def case_text(case: str, folder: str, tables: dict, figures: list, config: dict) -> list:
    v, p = tables["hypothesis_verdicts"], tables["pair_judgments"]
    verdict = v[["hypothesis", "main", "opponent", "judged", "delta_med", "delta_p", "label_common", "gate_ok_main", "gate_ok_opponent", "label", "label_all"]]
    counts = p[p.quantity.isin(["J", "J_V", "J_Ca", "peak", "post"])][["hypothesis", "quantity", "delta_med_judge", "delta_min_judge", "delta_max_judge", "delta_p_judge", "wins_judge",
                                                                         "losses_judge", "set_neg_judge", "set_pos_judge", "label_judge", "delta_med_all", "wins_all", "set_neg_all", "label_all"]]
    nj, cs_, bc = tables["null_judgments"], tables["convergence_split"], tables["null_by_concentration"]
    null = nj[["group", "quantity", "delta_med_judge", "fold_q25", "fold_q75", "fold_min", "fold_max", "delta_p_judge", "wins_judge", "set_neg_judge", "label_judge", "label_all", "gate_n_pass"]]
    conv = cs_[["group", "flag", "quantity", "flagged_fraction", "all_median", "flagged_n", "flagged_median", "unflagged_n", "unflagged_median", "within_n_folds",
                "within_n_flagged_better", "within_median", "only_n_folds", "only_median", "only_n_better", "reading"]]
    conc = bc[["group", "signal", "log10_c", "model_median", "null_median", "delta_median", "delta_q25", "delta_q75", "n_better", "n_folds"]]
    return [f"## 案 {case}（{folder}）", "",
            "### 仮説ごとの判定（主 r = 3）", "", markdown_table(verdict, 4), "",
            "- label_common：共通の基準だけでの判定。label：最終（H1 は案 A の V・Ca の条件を含む）。label_all：20 fold での共通の基準。H6 は無い。", "",
            "### 内訳（判定の 16 fold と 20 fold）", "", markdown_table(counts, 4), "",
            "### 10⁻⁹ の関門（モデルごと）", "", markdown_table(tables["gate"], 4), "",
            "### 帰無（学習平均）との比較（J・J_V・J_Ca、判定の 16 fold）", "", markdown_table(null, 4), "",
            "- 支持 → 帰無より良い、悪い → 帰無より悪い、と読み替える。関門はかけず、通った fold の数（gate_n_pass、20 のうち）を並べる。", "",
            "### 濃度ごとの内訳（Q_c = 窓の MSE / d_c²、判定の fold の中央値）", "", markdown_table(conc, 4), "",
            "### 収束の有無による再集計（判定の 16 fold、seed の単位）", "", markdown_table(conv, 3), "",
            "### モデルごとの収束・境界・秒", "", markdown_table(tables["model_summary"], 4), "",
            "### 途中で非有限になった開始点（全 20 fold）", "", markdown_table(tables["nonfinite_stops"], 4) if len(tables["nonfinite_stops"]) else "（なし）", "",
            "- 当てはめの途中で残差かヤコビアンが有限でなくなった開始点は、有効でない終点として記録し、ほかの開始点で続けた（2026-12-04 利用者が承認）。nonfinite_stops：その仕事での開始点の数（2 段の合計）。n_valid・n_starts：第 2 段の有効な終点の数と開始点の数。", "",
            "### 10⁻⁶ と 10⁻⁵ の V の山の高さの比", "", markdown_table(tables["peak_ratio"], 4), "",
            f"- 山 = フレーム {config['peak_ratio']['start']}〜{config['peak_ratio']['stop'] - 1} の V の最大。fold ごとに作り、fold の中央値を取る。予測は seed 平均。", "",
            "### 再現波形（判定の 16 fold、縦軸は図全体でそろえている）", "", *[f"![]({CASES[case]}/{name})" for name in figures], ""]


def report_text(config: dict, args: argparse.Namespace, out: str, sha256: dict, runs: dict, texts: dict, comparison: pd.DataFrame, gate: pd.DataFrame) -> str:
    keys = runs["A"]["keys"]
    summary = null_gate_summary(gate)
    return "\n".join([
        "# Fig5AB の N2 での当てはめ直しの判定の集計", "",
        f"- 位置づけ：{config['design']}",
        f"- 入力：案 A {args.eval_a}（jobs.csv の sha256 `{sha256['A']['jobs.csv']}`）、案 B {args.eval_b}（`{sha256['B']['jobs.csv']}`）。設定：{args.config}。結果フォルダ：{out}。コードの sha256 は config.json。",
        f"- fold {len(keys)}、seed {runs['A']['seeds']}。判定の fold は split_set {config['judge_split_sets']} の fold。主は r = {config['r_primary']}、H6 と r の感度は無い。",
        "- 新しい当てはめはしていない。J は保存した予測から計算し直し、jobs.csv と一致を確かめた。データと分割表から読み直した評価平均・分母・ρ が保存した値と一致することも確かめた（違えば止まる）。",
        "- 判定の基準・δ_P・関門の定義は coupled_judgment・null_comparison と同じ（results/2026-12-04/coupled_judgment/014927/REPORT.md の「定義」）。関門は支持される側にかける（対称）。",
        "- 案 A：Fig1D の第 1 段で選んだ点をそのまま使う。案 B：Fig5AB の split_set 1 の探索で選んだ点を使う。",
        "", "## 帰無の 10⁻⁹ の関門の確認（計画書 8 節。当てはめによらず、案 A・B で同じ）", "", markdown_table(summary, 4), "",
        "- ratio = 帰無（外側学習の 10⁻⁹ の記録の平均）の窓 W の RMS ÷ √(σ_9²/m_9)。V・Ca とも 1 以下の fold が n_pass。Fig1D では 20/20（比の最大 V 0.66・Ca 0.89）。fold ごとの値は null_gate.csv。", "",
        "## Fig1D・案 A・案 B のラベルの並べた表", "", markdown_table(comparison, 4), "",
        "- label_fig1d：results/2026-12-04 の Fig1D の集計（H1・H2・H5・upstream は主 r = 3 の最終の判定、null は帰無との比較の判定の fold のラベル）。向きが一致するかを読む。強さ（支持・保留）の違いは記述する。", "",
        *texts["A"], *texts["B"],
        "## Fig1D の本評価との違い", "", *fig5_data.DIFFERENCES, "",
        "## 何を支持して何を支持しないか", "",
        "- 数値の表だけをここに置く。解釈は critic を通した後に handoff と計画書に書く。",
        "- 各判定は、設定（β・E の倍率・第 1 段で選んだ点・共有のリザバー）と、判定の fold（split_set 2〜5）での、事前に置いた共通の基準を満たしたかどうかを述べる。split_set 1 は案 B の点の選択に使ったので判定に入れず、20 fold は併記する。",
        "- Fig5AB は旧リポジトリと 2026-11-11 の転移・較正で見ている。読みは「Fig1D と同じ向きに出た／出なかった」にとどめる。", ""])


def run_judgment(config: dict, args: argparse.Namespace) -> None:
    runs = {"A": read_case(args.eval_a, "A"), "B": read_case(args.eval_b, "B")}
    if runs["A"]["keys"] != runs["B"]["keys"] or runs["A"]["seeds"] != runs["B"]["seeds"]:
        raise ValueError("案 A と案 B で fold か seed が違う")
    purpose = f"Fig5AB の N2 での当てはめ直しの判定の集計（案 A {args.eval_a}、案 B {args.eval_b}、fold {len(runs['A']['keys'])}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        folders = dict(A=args.eval_a, B=args.eval_b)
        tables, texts, labels = {}, {}, {}
        for case, run in runs.items():
            inputs = fig5_data.read_inputs(run)
            tables[case], groups = case_tables(run, inputs, config)
            os.makedirs(os.path.join(out, CASES[case]))
            for name, frame in tables[case].items():
                frame.to_csv(os.path.join(out, CASES[case], f"{name}.csv"), index=False)
            judge = np.isin(np.array([key[0] for key in run["keys"]]), config["judge_split_sets"])
            figures = make_figures(run, inputs, groups, judge, os.path.join(out, CASES[case]))
            texts[case] = case_text(case, folders[case], tables[case], figures, config)
            labels[case] = label_rows(tables[case]["hypothesis_verdicts"], tables[case]["null_judgments"], groups)
            if case == "A":
                gate = null_gate(inputs, run["keys"], config)
        gate.to_csv(os.path.join(out, "null_gate.csv"), index=False)
        comparison = label_comparison(read_fig1d(config, groups), labels["A"], labels["B"])
        comparison.to_csv(os.path.join(out, "label_comparison.csv"), index=False)
        sha256 = {case: {name: data.file_sha256(os.path.join(folders[case], name)) for name in ("jobs.csv", "predictions.npz", "folds.npz")} for case in runs}
        sha256["code"] = {path: data.file_sha256(path) for path in [args.config] + CODE_FILES}
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), sha256=sha256, versions=dict(numpy=np.__version__, pandas=pd.__version__)), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, sha256, runs, texts, comparison, gate))
        print(markdown_table(null_gate_summary(gate), 4))
        print(markdown_table(comparison, 4))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("eval_a", help="案 A の本評価（analyses/coupled_fig5/evaluation.py --case A）の結果フォルダ")
    parser.add_argument("eval_b", help="案 B の本評価（analyses/coupled_fig5/evaluation.py --case B）の結果フォルダ")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        run_judgment(json.load(f), args)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
