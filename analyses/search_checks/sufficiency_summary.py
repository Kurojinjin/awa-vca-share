"""探し方の十分性の集計（docs/current/search_coverage_check_plan.md 第 3 版 5・6・11 節、2026-12-09）。解釈は書かない。計画に固定した基準で機械的に読みを出す。

入力：analyses/search_checks/coverage.py の結果フォルダ 3 つ（Fig1D、Fig5AB 案 A、案 B）と、analyses/search_checks/reference.py の結果フォルダ（1 つ以上。Fig1D・案 B の 5 モデル）。
元の 4 開始点の側は、既存の結果を読む：元の判定（rrc.OLD）、4 開始点・best_loss の判定（results/2026-12-09/representative_rule_comparison/115346）、
  4 開始点の指標は 64 開始点の実行の先頭 4 終点から作る（比較は同じ実行の中で閉じる）。先頭 4 終点が元の start_losses と合うかは first_starts_all.csv に全仕事で出す。
記号：g = (4 開始点の最良の学習損失 − 64 開始点の最良) / 4 開始点の最良、k = 64 終点のうち最良と相対 1 % 以内の終点の数。損失は第 2 段の開始点ごとの最後の終点（有効なもの）。
  X = 評価側の量（j = J_V + J_Ca、j_v、j_ca、peak、post。小さいほど良い）。

作る表（CSV）と読み：
    loss_gain（g の中央値・上位 10 %・最大、g ≥ 1 % の割合と読み 5 % / 25 %）、loss_gain_by_split_set、saturation（4・8・16・32 → 64、32 → 64 の g ≥ 1 % が 5 % 超か）、
    valley（k、k ≥ 3 の割合、k = 1 の割合、境界に張り付いた最良の別集計、(1 − k/64)^n）、x_range（1 % 以内の終点の X の振れと、判定の余裕 = その量の δ_P の最小）、
    convergence（met・status 0 の割合、met の終点だけの g、改善した仕事の最良の止まり方）、eval_effect（改善した仕事での X の差と δ_P との比）、nesting（学習損失の入れ子）、
    reference_problems・reference_shifts・sensitivity（11.3 (a)・(c)）、sufficiency（11.4 の読み）、
    judgments（判定の 4 通りと 4 段の比較）、first_starts_all。
判定の 4 通り：① 4 開始点・best_met（元）、② 4 開始点・best_loss（115346）、③ 64 開始点・best_loss、④ 64 開始点・best_met。③④ は既存の判定のスクリプトを 64 開始点の本評価に当てる。
  64 開始点の本評価は H1・H2・H5・上流（r = 3）と 5 モデルの帰無比較だけなので、判定の config は Fig1D の H6（tandem）と r の感度を除いた版を結果フォルダに書いて使う。
  ①② の側も同じ行（r = 3、H1・H2・H5・上流、5 モデルの帰無）に絞って比べる。

使い方（リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.search_checks.sufficiency_summary <Fig1D の結果> <案 A の結果> <案 B の結果> --reference <参照の結果> [<参照の結果> ...]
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
from analyses.coupled_fig5 import judgment as fcj
from analyses.coupled_fig1d import null_comparison as nc
from analyses.coupled_fig1d import null_noise_comparison as nnc
from analyses.search_checks import representative_rule_comparison as rrc
from analyses.search_checks import coverage as scc
from awa_vca.base import data
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder

RUN_NAME = "search_sufficiency_summary"
PANELS = ("fig1d", "fig5_a", "fig5_b")
REFERENCE_PANELS = ("fig1d", "fig5_b")                # 案 A は (a)・(c) の対象外（11.8）
MODELS = scc.MODELS
X_NAMES = scc.X_NAMES
KEYS = ["split_set", "outer_fold", "seed"]
K_CURVE = (4, 8, 16, 32, 64)
IMPROVED, VALLEY = 0.01, 0.01                         # g ≥ 1 %、最良と相対 1 % 以内
ALMOST, NOT_ENOUGH, UNSATURATED = 0.05, 0.25, 0.05   # 6 節の閾値（改善した仕事の割合、32 → 64 の g ≥ 1 % の割合）
K_MIN, K_SHARE, NEST_VIOLATION = 3, 0.75, 0.01        # 11.4、11.2 ①
NEST_TOLERANCE = 1e-9
HYPOTHESES = ("H1", "H2", "H5", "upstream")
OPPONENT = dict(H1="oneway", H2="kq_zero", H5="g5", upstream="direct")
QUANTITIES = dict(H1=("J", "J_V", "J_Ca"), H2=("J", "J_V", "J_Ca", "peak"), H5=("J", "J_V", "J_Ca", "post"), upstream=("J", "J_V", "J_Ca"))   # coupled_judgment.pair_quantities
X_OF = dict(J="j", J_V="j_v", J_Ca="j_ca", peak="peak", post="post")
JUDGMENT_CONFIGS = dict(fig1d="configs/coupled_judgment.json", fig5_a="configs/fig5_coupled_judgment.json", fig5_b="configs/fig5_coupled_judgment.json")
NOISE_SPECS = {spec["name"]: spec for spec in nnc.RUNS}
N_ORIGINAL_FOLDS, N_JUDGMENT_FOLDS = 20, 16                    # 関門の元の基準の fold の数、64 開始点の実行の fold の数（split_set 2〜5 × 4）
NOISE_PANEL = dict(fig1d="fig1d", fig5_a="fig5_case_a", fig5_b="fig5_case_b")
OLD_FOLDERS = dict(pairs=rrc.OLD["pairs"], nulls=rrc.OLD["nulls"], noise=rrc.OLD["noise"])
FOUR_START_ROOT = "results/2026-12-09/representative_rule_comparison/115346"


# ---------------------------------------------------------------- 入力（境界の検査はここ）
def read_endpoints(folder: str) -> pd.DataFrame:
    """search_coverage_check の endpoints.csv。仕事ごとに開始点が 0 から連続し、全仕事で同じ数であること。"""
    ep = pd.read_csv(os.path.join(folder, "endpoints.csv")).sort_values(["model"] + KEYS + ["start"]).reset_index(drop=True)
    counts = ep.groupby(["model"] + KEYS).start.agg(["count", "max"])
    if counts["count"].nunique() != 1 or (counts["max"] != counts["count"] - 1).any() or counts["count"].iloc[0] != K_CURVE[-1]:
        raise ValueError(f"{folder}：仕事ごとの開始点が 0〜{K_CURVE[-1] - 1} の連続でない")
    return ep


def sticks(at_bound) -> bool:
    """at_bound（CSV で空は NaN）が空でない = 最良の終点が範囲の境界に張り付いている。"""
    return isinstance(at_bound, str) and at_bound != ""


# ---------------------------------------------------------------- 仕事ごとの指標
def prefix_best(g: pd.DataFrame, n: int, met_only: bool = False):
    """最初の n 開始点のうち、有効な終点（met_only なら met も）の学習損失最小の行（同値は先）。無ければ None。g は開始点の順。"""
    h = g.iloc[:n]
    h = h[h.valid & h.met] if met_only else h[h.valid]
    return h.loc[h.loss.idxmin()] if len(h) else None


def job_metrics(g: pd.DataFrame) -> dict:
    """1 仕事の 64 終点 → g、k、飽和の曲線の損失、met の終点だけの g、最良の終点の X・止まり方、1 % 以内の終点の X の振れ。
    最良の終点の予測が非有限なら止める（NaN で置き換えない）。met の終点が先頭 4 に無い仕事の gain_met は NaN（未定義。集計で数を分ける）。"""
    best = {k: prefix_best(g, k) for k in K_CURVE}
    if any(row is None or not row.prediction_finite for row in best.values()):
        raise ValueError(f"有効でない、または予測が非有限の最良の終点: {g.iloc[0][['model'] + KEYS].to_dict()}")
    loss = {k: row.loss for k, row in best.items()}
    near = g[g.valid & (g.loss <= loss[64] * (1 + VALLEY))]
    finite = near[near.prediction_finite]
    met4, met64 = prefix_best(g, 4, True), prefix_best(g, 64, True)
    k = len(near)
    out = {f"loss_{n}": value for n, value in loss.items()}
    out.update(gain=(loss[4] - loss[64]) / loss[4], k=k, ref_miss_4=(1 - k / 64) ** 4, ref_miss_64=(1 - k / 64) ** 64,
               gain_met=(met4.loss - met64.loss) / met4.loss if met4 is not None else np.nan,
               best_sticks=sticks(best[64].at_bound), best_status=int(best[64].status), best_met=bool(best[64].met))
    for q in X_NAMES:
        out.update({f"{q}_64": best[64][q], f"{q}_4": best[4][q], f"range_{q}": finite[q].max() - finite[q].min()})
    return out


def coverage_metrics(ep: pd.DataFrame) -> pd.DataFrame:
    """全仕事の job_metrics（行 = 仕事。列 model・split_set・outer_fold・seed を含む）。"""
    keys = ["model"] + KEYS
    return pd.DataFrame([dict(zip(keys, key), **job_metrics(g)) for key, g in ep.groupby(keys, sort=False)])


# ---------------------------------------------------------------- 読み（6 節。結果を見る前に固定した基準）
def coverage_reading(fraction: float) -> str:
    """改善した仕事（g ≥ 1 %）の割合 → 読み。5 % 以下はほぼ足りている、25 % 以上は足りない。"""
    if fraction <= ALMOST:
        return "4 開始点でほぼ足りている"
    return "一部の仕事で足りない" if fraction < NOT_ENOUGH else "4 開始点では足りない"


def bias_reading(fractions: dict) -> bool:
    """帰還・ブレーキを持つモデル（main・g5・direct）の割合が、oneway・kq_zero より全部高ければ True（6 節の「偏っていた」の機械的な読み）。"""
    return min(fractions[m] for m in ("main", "g5", "direct")) > max(fractions[m] for m in ("oneway", "kq_zero"))


def sufficiency_reading(n_direct: int, k_share: float, changed_median: bool, changed_max: bool) -> str:
    """11.4・11.8 の読み。足りない = 中央値の d で分類が変わる。最大でだけ変わる = 最悪の場合に注意。
    直接の証拠が無く k の基準を満たさず、感度分析でも変わらない場合は計画に行が無いので、別の語で出す。"""
    if changed_median:
        return "足りない"
    if changed_max:
        return "判定には足りている（最悪の場合に注意）"
    if n_direct == 0 and k_share >= K_SHARE:
        return "足りている"
    return "判定には足りている" if n_direct > 0 else "判定には足りている（k の基準を満たさない）"


# ---------------------------------------------------------------- 指標の表（モデルごと。metrics = coverage_metrics の行）
def loss_gain_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, m in metrics.groupby("model", sort=False):
        n_improved = int((m.gain >= IMPROVED).sum())
        rows.append(dict(model=model, n_jobs=len(m), n_improved=n_improved, fraction_improved=n_improved / len(m), gain_median=m.gain.median(), gain_q90=m.gain.quantile(0.9),
                         gain_max=m.gain.max(), reading=coverage_reading(n_improved / len(m))))
    return pd.DataFrame(rows)


def split_set_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """split_set ごとの内訳（区間の代わり）：g ≥ 1 % の割合。"""
    return metrics.assign(improved=metrics.gain >= IMPROVED).groupby(["model", "split_set"], sort=False).improved.agg(n_jobs="size", n_improved="sum", fraction="mean").reset_index()


def saturation_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """k = 4・8・16・32 の最良の損失から 64 の最良への g_k = (L_k − L_64)/L_k。g_k ≥ 1 % の割合と、32 → 64 が 5 % 超か。"""
    rows = []
    for model, m in metrics.groupby("model", sort=False):
        for k in K_CURVE[:-1]:
            gain = (m[f"loss_{k}"] - m.loss_64) / m[f"loss_{k}"]
            fraction = float((gain >= IMPROVED).mean())
            rows.append(dict(model=model, k=k, gain_median=gain.median(), fraction_ge_1pct=fraction, unsaturated=bool(k == 32 and fraction > UNSATURATED)))
    return pd.DataFrame(rows)


def valley_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """k の分布。k ≥ 3 の割合（全仕事と、最良の終点が境界に張り付いていない仕事）、k = 1 の割合、張り付いた最良の割合、(1 − k/64)^n の中央値（n = 4・64）。"""
    rows = []
    for model, m in metrics.groupby("model", sort=False):
        free = m[~m.best_sticks]
        rows.append(dict(model=model, n_jobs=len(m), k_median=m.k.median(), fraction_k_ge3=float((m.k >= K_MIN).mean()), k_ok=bool((m.k >= K_MIN).mean() >= K_SHARE),
                         n_not_stuck=len(free), fraction_k_ge3_not_stuck=float((free.k >= K_MIN).mean()) if len(free) else np.nan, fraction_k_eq1=float((m.k == 1).mean()),
                         fraction_best_stuck=float(m.best_sticks.mean()), ref_miss_4_median=m.ref_miss_4.median(), ref_miss_64_median=m.ref_miss_64.median()))
    return pd.DataFrame(rows)


def margin_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """判定の余裕：モデル × X ごとに、そのモデルが入る比較（r = 3、H1・H2・H5・上流）の δ_P（delta_p_judge）の最小。pairs = pair_judgments.csv（4 開始点・best_loss）。"""
    rows = []
    for r in pairs.itertuples():
        x = X_OF[r.quantity]
        rows += [dict(model=model, x=x, margin=r.delta_p_judge) for model in ("main", r.opponent.replace("_r3", ""))]
    return pd.DataFrame(rows).groupby(["model", "x"]).margin.min().reset_index()


def x_range_table(metrics: pd.DataFrame, margins: pd.DataFrame) -> pd.DataFrame:
    """1 % 以内の終点の X の振れ（最大 − 最小）の中央値・最大と、判定の余裕（margins）。k ≥ 3 の仕事で振れが余裕を超えた数（補助の記述。判定の条件には入れない）。"""
    rows = []
    for model, m in metrics.groupby("model", sort=False):
        for q in X_NAMES:
            margin = margins[(margins.model == model) & (margins.x == q)].margin
            wide = m[m.k >= K_MIN]
            rows.append(dict(model=model, x=q, range_median=m[f"range_{q}"].median(), range_max=m[f"range_{q}"].max(), margin=margin.iloc[0] if len(margin) else np.nan,
                             n_k_ge3=len(wide), n_range_over_margin=int((wide[f"range_{q}"] > margin.iloc[0]).sum()) if len(margin) else np.nan))
    return pd.DataFrame(rows)


def convergence_table(ep: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """終点の met・status 0（max_nfev で打ち切り）の割合、met の終点だけの g（先頭 4 に met が無い仕事は数を分ける）、改善した仕事の最良の止まり方。"""
    rows = []
    for model, m in metrics.groupby("model", sort=False):
        e, improved, defined = ep[ep.model == model], m[m.gain >= IMPROVED], m[m.gain_met.notna()]
        rows.append(dict(model=model, fraction_met=float(e.met.mean()), fraction_status0=float((e.status == 0).mean()), n_gain_met_undefined=int(m.gain_met.isna().sum()),
                         n_improved_met=int((defined.gain_met >= IMPROVED).sum()), fraction_improved_met=float((defined.gain_met >= IMPROVED).mean()) if len(defined) else np.nan,
                         gain_met_median=defined.gain_met.median(), n_improved=len(improved), improved_best_status0=int((improved.best_status == 0).sum()),
                         improved_best_met=int(improved.best_met.sum())))
    return pd.DataFrame(rows)


def eval_effect_table(metrics: pd.DataFrame, margins: pd.DataFrame) -> pd.DataFrame:
    """改善した仕事（g ≥ 1 %）での X の差（64 − 4、best_loss。負が改善）の中央値、良くなった数、判定の余裕で割った値（参考）。"""
    rows = []
    for model, m in metrics[metrics.gain >= IMPROVED].groupby("model", sort=False):
        for q in X_NAMES:
            diff, margin = m[f"{q}_64"] - m[f"{q}_4"], margins[(margins.model == model) & (margins.x == q)].margin
            rows.append(dict(model=model, x=q, n_improved=len(m), n_better=int((diff < 0).sum()), diff_median=diff.median(), margin=margin.iloc[0] if len(margin) else np.nan,
                             diff_over_margin=diff.median() / margin.iloc[0] if len(margin) else np.nan))
    return pd.DataFrame(rows)


def nesting_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """入れ子（学習損失）：main ≤ oneway・kq_zero が成り立つ仕事の割合（相対 1e-9 の余裕）と、main が相対 1 % 以上高い仕事の数（直接の証拠 ①）。4 開始点・64 開始点。"""
    rows = []
    for k in (4, 64):
        loss = metrics.set_index(["model"] + KEYS)[f"loss_{k}"].unstack("model")
        for opponent in ("oneway", "kq_zero"):
            rows.append(dict(k=k, opponent=opponent, n_jobs=len(loss), fraction_main_le=float((loss.main <= loss[opponent] * (1 + NEST_TOLERANCE)).mean()),
                             n_violation=int((loss.main > loss[opponent] * (1 + NEST_VIOLATION)).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 代表解と別系統の参照（11.3 (a)・(c)）
def representatives(ep: pd.DataFrame, rule: str) -> pd.DataFrame:
    """仕事ごとの代表解の行（索引 model・split_set・outer_fold・seed）。best_loss = 有効な終点のうち損失最小、best_met = met のうち損失最小（無ければ best_loss）。"""
    keys = ["model"] + KEYS
    rows = []
    for key, g in ep.groupby(keys, sort=False):
        row = prefix_best(g, len(g), met_only=True) if rule == "best_met" else None
        rows.append((key, row if row is not None else prefix_best(g, len(g))))
    return pd.DataFrame([row for _, row in rows], index=pd.MultiIndex.from_tuples([key for key, _ in rows], names=keys))


def reference_deltas(rep64: pd.DataFrame, reference: pd.DataFrame, panel: str) -> pd.DataFrame:
    """問題ごと・モデルごとの参照との差。参照 = A3・B・64 開始点の全終点のうち学習損失最小（64 開始点の最良が最小なら d = 0）。
    d = X(参照) − X(64 開始点の best_loss)（負 = 参照のほうが良い）。loss_gain = (64 の最良 − 参照) / 64 の最良。参照の X が非有限なら止める。"""
    rows = []
    for key, g in reference[reference.dataset == panel].groupby(["model", "split_set", "outer_fold", "seed"], sort=False):
        best = rep64.loc[key]
        valid = g[g.valid]
        top = valid.loc[valid.loss.idxmin()]
        wins = top.loss < best.loss
        if wins and not top.prediction_finite:
            raise ValueError(f"参照の予測が非有限: {key}")
        rows.append(dict(zip(["model", "split_set", "outer_fold", "seed"], key), source=top.method if wins else "coverage_64", loss_64=best.loss,
                         loss_a3=valid[valid.method == "A3"].loss.min(), loss_b=valid[valid.method == "B"].loss.min(), loss_ref=min(top.loss, best.loss),
                         loss_gain=(best.loss - min(top.loss, best.loss)) / best.loss, **{f"d_{q}": (top[q] - best[q]) if wins else 0.0 for q in X_NAMES}))
    return pd.DataFrame(rows)


def shift_table(deltas: pd.DataFrame) -> pd.DataFrame:
    """モデル × X ごとの、そのモデルを良くする向きの d の大きさ。max_shift = max(0, −min d)、median_shift = max(0, −median d)。"""
    rows = []
    for model, g in deltas.groupby("model", sort=False):
        for q in X_NAMES:
            rows.append(dict(model=model, x=q, n_problems=len(g), max_shift=max(0.0, -g[f"d_{q}"].min()), median_shift=max(0.0, -g[f"d_{q}"].median())))
    return pd.DataFrame(rows)


def pair_matrix(rep: pd.DataFrame, model: str, x: str) -> tuple:
    """代表解の X を (fold, seed) の行列にする。返り値：(F, S)、fold の split_set (F,)。fold は (split_set, outer_fold) の昇順、seed は昇順（coupled_judgment と同じ）。"""
    table = rep.loc[model][x].unstack("seed")
    table = table.sort_index().sort_index(axis=1)
    return table.to_numpy(float), table.index.get_level_values("split_set").to_numpy()


def classify_shifted(delta: np.ndarray, sets: np.ndarray, config: dict, shift_main: float, shift_opponent: float) -> dict:
    """ΔX[f, s] = X_新 − X_相手（小さいほど新が良い、(F, S)）に、新だけを良くする（ΔX − shift）、相手だけを良くする（ΔX + shift）を一律に加え、
    判定の共通の基準（coupled_judgment.evaluate_pair の label_judge。δ_P は seed の組から作り直す）をやり直す。"""
    def judged(d: np.ndarray) -> dict:
        row = cj.evaluate_pair(d, sets, config)
        return dict(label=row["label_judge"], delta_med=row["delta_med_judge"], wins=row["wins_judge"])
    base, new, opponent = judged(delta), judged(delta - shift_main), judged(delta + shift_opponent)
    return dict(base_label=base["label"], main_only_label=new["label"], opponent_only_label=opponent["label"], changed_main_only=new["label"] != base["label"],
                changed_opponent_only=opponent["label"] != base["label"], delta_med_base=base["delta_med"], delta_med_main_only=new["delta_med"],
                delta_med_opponent_only=opponent["delta_med"], wins_base=base["wins"], wins_main_only=new["wins"], wins_opponent_only=opponent["wins"])


def sensitivity_table(panel: str, reps: dict, shifts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """比較（H1・H2・H5・上流）× 判定の量 × 代表解の規則 × 最大・中央値 の感度分析。reps = {規則: representatives}、shifts = shift_table。"""
    shift = shifts.set_index(["model", "x"])
    rows = []
    for rule, rep in reps.items():
        for hypothesis in HYPOTHESES:
            opponent = OPPONENT[hypothesis]
            for quantity in QUANTITIES[hypothesis]:
                x = X_OF[quantity]
                main_x, sets = pair_matrix(rep, "main", x)
                opponent_x, _ = pair_matrix(rep, opponent, x)
                for stat in ("max", "median"):
                    s_main, s_opponent = shift.loc[("main", x), f"{stat}_shift"], shift.loc[(opponent, x), f"{stat}_shift"]
                    rows.append(dict(panel=panel, rule=rule, hypothesis=hypothesis, opponent=opponent, quantity=quantity, stat=stat, shift_main=s_main, shift_opponent=s_opponent,
                                     **classify_shifted(main_x - opponent_x, sets, config, s_main, s_opponent)))
    return pd.DataFrame(rows)


def check_baseline(sensitivity: pd.DataFrame, pairs: pd.DataFrame, rule: str, panel: str) -> None:
    """感度分析の基準の分類が、既存の判定のスクリプトの pair_judgments の label_judge と一致すること（違えば止める）。pairs は同じ規則の本評価の判定。"""
    base = sensitivity[(sensitivity.panel == panel) & (sensitivity.rule == rule) & (sensitivity.stat == "max")]
    judged = pairs[pairs.r == 3].set_index(["hypothesis", "quantity"]).label_judge
    wrong = [(r.hypothesis, r.quantity) for r in base.itertuples() if judged.loc[(r.hypothesis, r.quantity)] != r.base_label]
    if wrong:
        raise ValueError(f"{panel} {rule}：感度分析の基準の分類が pair_judgments と違う: {wrong}")


def sufficiency_table(panel: str, valley: pd.DataFrame, nesting: pd.DataFrame, deltas: pd.DataFrame, sensitivity: pd.DataFrame) -> pd.DataFrame:
    """11.4・11.8 の読み（モデル × データ）。直接の証拠：① 入れ子の破れ（main）、② 参照が相対 1 % 以上低い問題。感度分析は best_loss の行。"""
    best = sensitivity[(sensitivity.rule == "best_loss") & (sensitivity.panel == panel)]
    n_nest = int(nesting[nesting.k == 64].n_violation.sum())
    rows = []
    for model in MODELS:
        own = best[((best.hypothesis.map(OPPONENT) == model) & best.changed_opponent_only) | ((model == "main") & best.changed_main_only)]
        changed = lambda stat: bool((own.stat == stat).any())
        n_reference = int((deltas[deltas.model == model].loss_gain >= IMPROVED).sum())
        n_direct = n_reference + (n_nest if model == "main" else 0)
        share = float(valley[valley.model == model].fraction_k_ge3.iloc[0])
        rows.append(dict(panel=panel, model=model, n_nesting_violation=n_nest if model == "main" else 0, n_reference_wins=n_reference, k_ge3_share=share,
                         changed_median=changed("median"), changed_max=changed("max"), reading=sufficiency_reading(n_direct, share, changed("median"), changed("max")),
                         affected=" ".join(f"{r.hypothesis}:{r.quantity}:{r.stat}" for r in own.itertuples())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 判定（既存のスクリプトを当てる）
def judgment_folders(root: str) -> dict:
    """既存の判定のスクリプトの出力の置き場（representative_rule_comparison.run_judgments の返り値と同じ形）。"""
    return dict(pairs=dict(fig1d=f"{root}/coupled_judgment", fig5_a=f"{root}/fig5_coupled_judgment/case_a", fig5_b=f"{root}/fig5_coupled_judgment/case_b"),
                nulls=dict(fig1d=f"{root}/null_comparison", fig5_a=f"{root}/fig5_coupled_judgment/case_a", fig5_b=f"{root}/fig5_coupled_judgment/case_b"),
                noise=f"{root}/null_noise_comparison")


def scaled_gate(config: dict) -> dict:
    """10⁻⁹ の関門の合格の数を、判定の fold の数に比例させる（元は 20 fold 中 18 = 90 %。64 開始点の実行は判定の 16 fold だけ）。
    90 % 以上を満たす最小の整数 ceil(18/20 × 16) = 15。2026-12-10 の逸脱の修正（120221 は 18 のままで、全モデルが関門で不合格になった）。"""
    gate = dict(config["gate"], min_folds=int(np.ceil(config["gate"]["min_folds"] / N_ORIGINAL_FOLDS * N_JUDGMENT_FOLDS)))
    return dict(config, gate=gate)


def write_judgment_config(out: str) -> dict:
    """判定の config を書く。Fig1D は H6（tandem。当てはめ直さない）と r の感度を除き、両方とも関門を scaled_gate にする。返り値：{"fig1d": パス, "fig5": パス}。"""
    paths = {}
    for name, source in (("fig1d", JUDGMENT_CONFIGS["fig1d"]), ("fig5", JUDGMENT_CONFIGS["fig5_a"])):
        with open(source) as f:
            config = scaled_gate(json.load(f))
        if name == "fig1d":
            config = dict(config, opponents={k: v for k, v in config["opponents"].items() if k in HYPOTHESES}, r_sensitivity=[])
        paths[name] = os.path.join(out, f"judgment_config_{name}.json")
        with open(paths[name], "w") as f:
            json.dump(config, f, indent=1, ensure_ascii=False)
    return paths


def run_judgments(root: str, evals: dict, configs: dict) -> dict:
    """既存の判定のスクリプトを本評価 evals {panel: フォルダ} に当てる（出力は root の下）。返り値：judgment_folders(root)。"""
    os.makedirs(root)
    for module in (cj, fcj, nc, nnc):
        module.run_folder = rrc.subfolder_run(root)
    cj.main(["analyses/coupled_fig1d/judgment.py", configs["fig1d"], evals["fig1d"]])
    nc.main([configs["fig1d"], evals["fig1d"]])
    fcj.main([configs["fig5"], evals["fig5_a"], evals["fig5_b"]])
    nnc.RUNS = [dict(NOISE_SPECS[NOISE_PANEL[p]], folder=evals[p], config=configs["fig1d"] if p == "fig1d" else configs["fig5"]) for p in PANELS]
    nnc.main()
    return judgment_folders(root)


def read_judgments(folders: dict, panel: str) -> dict:
    """判定の出力 → 比べる行だけ（r = 3、H1・H2・H5・上流、5 モデルの帰無）。pairs・nulls・noise・verdicts。"""
    pairs = pd.read_csv(f"{folders['pairs'][panel]}/pair_judgments.csv")
    nulls = pd.read_csv(f"{folders['nulls'][panel]}/null_judgments.csv")
    noise = pd.read_csv(f"{folders['noise']}/{NOISE_PANEL[panel]}/null_judgments.csv")
    verdicts = pd.read_csv(f"{folders['pairs'][panel]}/hypothesis_verdicts.csv")
    return dict(pairs=pairs[(pairs.r == 3) & pairs.hypothesis.isin(HYPOTHESES)], nulls=nulls[nulls.group.isin(scc.GROUPS)], noise=noise[noise.group.isin(scc.GROUPS)],
                verdicts=verdicts[(verdicts.r == 3) & verdicts.hypothesis.isin(HYPOTHESES)])


def transition_table(old: dict, new: dict, panel: str) -> pd.DataFrame:
    """4 段の比較（rrc.compare。旧 → 新）。全比較（pair・帰無・雑音を除いた帰無）。向きの反転・分類の変化の行には |ΔX の中央値|/δ_P を添える。"""
    table = pd.concat([rrc.compare(old["pairs"], new["pairs"], rrc.PAIR_KEYS, "pair", panel), rrc.compare(old["nulls"], new["nulls"], rrc.NULL_KEYS, "null_train_mean", panel),
                       rrc.compare(old["noise"], new["noise"], rrc.NOISE_KEYS, "null_noise", panel)], ignore_index=True)
    return table.assign(old_over_delta_p=table.old_delta_med.abs() / table.delta_p_old, new_over_delta_p=table.new_delta_med.abs() / table.delta_p_new)


def judgment_runs(out: str, folders: dict, configs: str) -> dict:
    """③④ の判定を走らせ、①②③④ を読む。返り値：{名前: {panel: read_judgments}}。"""
    runs = dict(best_loss_64=run_judgments(os.path.join(out, "judgments_best_loss_64"), {p: f"{folders[p]}/best_loss" for p in PANELS}, configs),
                best_met_64=run_judgments(os.path.join(out, "judgments_best_met_64"), {p: f"{folders[p]}/best_met" for p in PANELS}, configs))
    sources = dict(original=OLD_FOLDERS, best_loss_4=judgment_folders(FOUR_START_ROOT), **runs)
    return {name: {p: read_judgments(f, p) for p in PANELS} for name, f in sources.items()}


TRANSITIONS = (("original", "best_loss_4", "規則の効果（4 開始点）"), ("best_loss_4", "best_loss_64", "開始点の効果（best_loss）"),
               ("original", "best_met_64", "開始点の効果（best_met）"), ("best_loss_64", "best_met_64", "規則の効果（64 開始点）"))


def judgment_tables(judged: dict) -> tuple:
    """(4 段の比較の全行, 数, 最終の判定の 4 通り)。"""
    rows = pd.concat([transition_table(judged[a][p], judged[b][p], p).assign(transition=f"{a} → {b}", meaning=meaning) for a, b, meaning in TRANSITIONS for p in PANELS], ignore_index=True)
    counts = rows.groupby(["transition", "meaning", "panel", "kind", "category"]).size().unstack(fill_value=0).reset_index()
    keys = ["hypothesis", "r", "main", "opponent"]
    verdicts = []
    for p in PANELS:
        wide = pd.concat([judged[name][p]["verdicts"].set_index(keys).label.rename(name) for name in judged], axis=1).reset_index()
        verdicts.append(wide.assign(panel=p))
    return rows, counts, pd.concat(verdicts, ignore_index=True)




# ---------------------------------------------------------------- 実行
START_EFFECT = "開始点の効果（best_loss）"
DEPENDENT = ("分類の変化", "向きの反転")
TITLES = dict(
    loss_gain="g と読み（改善した仕事 = g ≥ 1 %。5 %・25 % の閾値）", loss_gain_by_split_set="split_set ごとの内訳（g ≥ 1 % の割合）", saturation="飽和の曲線（k → 64 の g_k）",
    valley="k（最良と相対 1 % 以内の終点の数）と境界の別集計", x_range="1 % 以内の終点の X の振れと判定の余裕（補助）", convergence="収束の内訳（met の終点だけの g を含む）",
    eval_effect="改善した仕事での評価側の X の差（64 − 4、best_loss）と判定の余裕との比（参考）", nesting="入れ子（学習損失、best_loss）",
    reference_problems="参照との差（問題ごと。参照 = A3・B・64 の学習損失最小、d = X(参照) − X(64)）", reference_shifts="そのモデルを良くする向きの d の大きさ（最大・中央値）",
    sensitivity="感度分析（新だけ・相手だけ、最大・中央値で判定をやり直す）", sufficiency="読み（11.4・11.8。best_loss）",
    judgments_counts="4 段の比較の数（旧 → 新）", judgments_verdicts="最終の判定（関門・H1 の条件を含む）の 4 通り", judgments_dependence="開始点の効果（②→③）で「分類の変化」「向きの反転」の行")


def coverage_tables(eps: dict, metrics: dict, margins: dict) -> dict:
    """データごとの指標の表 {panel: {名前: DataFrame}}。"""
    return {p: dict(loss_gain=loss_gain_table(metrics[p]), loss_gain_by_split_set=split_set_table(metrics[p]), saturation=saturation_table(metrics[p]), valley=valley_table(metrics[p]),
                    x_range=x_range_table(metrics[p], margins[p]), convergence=convergence_table(eps[p], metrics[p]), eval_effect=eval_effect_table(metrics[p], margins[p]),
                    nesting=nesting_table(metrics[p])) for p in eps}


def reference_tables(eps: dict, reference: pd.DataFrame, per_panel: dict) -> dict:
    """(a)・(c)：{名前: DataFrame}（4 つ）。基準の分類が既存の判定のスクリプトの結果と合うかは、判定を当てた後に check_baseline で確かめる。"""
    if reference.duplicated(["dataset", "model", "split_set", "outer_fold", "seed", "method", "start"]).any():
        raise ValueError("参照の結果フォルダの間で、問題・探し方・開始点が重なっている")
    out = dict(reference_problems=[], reference_shifts=[], sensitivity=[], sufficiency=[])
    for p in REFERENCE_PANELS:
        with open(JUDGMENT_CONFIGS[p]) as f:
            config = json.load(f)
        reps = {rule: representatives(eps[p], rule) for rule in scc.RULES}
        deltas = reference_deltas(reps["best_loss"], reference, p)
        shifts = shift_table(deltas)
        sensitivity = sensitivity_table(p, reps, shifts, config)
        out["reference_problems"].append(deltas.assign(panel=p))
        out["reference_shifts"].append(shifts.assign(panel=p))
        out["sensitivity"].append(sensitivity)
        out["sufficiency"].append(sufficiency_table(p, per_panel[p]["valley"], per_panel[p]["nesting"], deltas, sensitivity))
    return {name: pd.concat(frames, ignore_index=True) for name, frames in out.items()}


def involved_models(row) -> list:
    """比較の行に関わるモデル（pair は主と相手、帰無の比較は group）。"""
    return ["main", row.opponent.replace("_r3", "")] if row.kind == "pair" else [row.group.replace("_r3", "")]


def dependence_rows(rows: pd.DataFrame, fractions: dict) -> pd.DataFrame:
    """開始点の効果（best_loss どうし）で「分類の変化」「向きの反転」になった比較に、関わるモデルの改善した仕事の割合（g ≥ 1 %）を添える（6 節）。"""
    hit = rows[(rows.meaning == START_EFFECT) & rows.category.isin(DEPENDENT)].copy()
    hit["fraction_improved"] = [" ".join(f"{m}:{fractions[r.panel][m]:.3f}" for m in involved_models(r)) for r in hit.itertuples()]
    return hit[["panel", "kind", "hypothesis", "quantity", "group", "null", "old_label", "new_label", "category", "old_over_delta_p", "new_over_delta_p", "fraction_improved"]]


def panel_note(table: pd.DataFrame, saturation: pd.DataFrame, check: pd.DataFrame) -> str:
    """データごとの機械的な読みの 1 行（偏り・未飽和・先頭 4 終点の不一致）。"""
    fractions = dict(zip(table.model, table.fraction_improved))
    return (f"- 偏りの読み（main・g5・direct の割合が oneway・kq_zero より全部高いか）：{bias_reading(fractions)}。未飽和（32 → 64 の g ≥ 1 % が 5 % 超）：{saturation[saturation.unsaturated].model.tolist()}。"
            f"先頭 4 終点が元と合わない仕事：{int((check.max_relative_difference > scc.TOLERANCE).sum())} / {len(check)}。")


def report_text(args: argparse.Namespace, out: str, per_panel: dict, notes: dict, shared: dict) -> str:
    lines = ["# 探し方の十分性の集計", "",
             "- 計画：docs/current/search_coverage_check_plan.md 第 3 版。読みは計画に固定した基準で機械的に出した。解釈は書かない。",
             f"- 入力：Fig1D {args.fig1d}、案 A {args.fig5_a}、案 B {args.fig5_b}、参照 {args.reference}。結果：{out}。コードの sha256 は config.json。",
             "- 4 開始点の指標は 64 開始点の実行の先頭 4 終点から作った。判定の 4 通りの ①② は既存の結果（元の判定、115346）、③④ は既存の判定のスクリプトを 64 開始点の本評価に当てた。",
             "- 読みの閾値：改善した仕事の割合 5 %・25 %、32 → 64 の g ≥ 1 % が 5 % 超で未飽和、k ≥ 3 が 75 % 以上、入れ子の破れ・参照の負けは相対 1 % 以上。"
             "k = 1 の仕事の割合の閾値は計画に無いので、割合だけを並べた。",
             f"- 10⁻⁹ の関門（③④）：元の基準は {N_ORIGINAL_FOLDS} fold 中 18 以上（90 %）。64 開始点の実行は判定の {N_JUDGMENT_FOLDS} fold だけなので、90 % 以上を満たす最小の整数 15 以上で合格とした（逸脱の修正、2026-12-10。"
             "120221 は 18 のままで全モデルが不合格になり、最終の判定の表の ③④ が使えなかった）。①② は元の 20 fold・18 以上のまま。", ""]
    for panel, tables in per_panel.items():
        lines += [f"# {panel}", ""] + [line for name, table in tables.items() for line in (f"## {TITLES[name]}", "", markdown_table(table, 4), "")] + [notes[panel], ""]
    lines += ["# 参照・感度分析・判定", ""] + [line for name, table in shared.items() for line in (f"## {TITLES[name]}", "", markdown_table(table, 4), "")]
    lines += [notes["judgment"], "", "## 書かないこと（計画 6 節・11 節）", "",
              "- 64 開始点の解が大域的な最適だとは書かない。判定が変わらなかったことを、構造の差が無い・有るの証拠にしない。64 開始点で判定が変わっても、変わった方が正しいとは書かない。",
              "- 結論の文には「選んだ係数の範囲と損失の中では」「抽出した 40 問題で見た差の大きさの範囲では」を付ける。案 A は (a)・(c) の対象外で、(b) だけで読む。",
              "- 12-08 の確認で 64 開始点が負けた 1 件（案 B、2.8 %）は、評価側の J を保存していないので X の差は出せない。参照の数にも入れていない。", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace, out: str) -> None:
    folders = dict(fig1d=args.fig1d, fig5_a=args.fig5_a, fig5_b=args.fig5_b)
    eps = {p: read_endpoints(folders[p]) for p in PANELS}
    metrics = {p: coverage_metrics(eps[p]) for p in PANELS}
    margins = {p: margin_table(read_judgments(judgment_folders(FOUR_START_ROOT), p)["pairs"]) for p in PANELS}
    per_panel = coverage_tables(eps, metrics, margins)
    check = pd.concat([scc.first_start_check(eps[p], pd.read_csv(os.path.join(scc.DATASETS[p]["original"], "jobs.csv"))).assign(panel=p) for p in PANELS], ignore_index=True)
    check.to_csv(os.path.join(out, "first_starts_all.csv"), index=False)
    notes = {p: panel_note(per_panel[p]["loss_gain"], per_panel[p]["saturation"], check[check.panel == p]) for p in PANELS}
    for p in PANELS:
        for name, table in per_panel[p].items():
            table.to_csv(os.path.join(out, f"{p}_{name}.csv"), index=False)
    reference = pd.concat([pd.read_csv(os.path.join(folder, "endpoints.csv")) for folder in args.reference], ignore_index=True)
    shared = reference_tables(eps, reference, per_panel)
    judged = judgment_runs(out, folders, write_judgment_config(out))
    rows, counts, verdicts = judgment_tables(judged)
    fractions = {p: dict(zip(per_panel[p]["loss_gain"].model, per_panel[p]["loss_gain"].fraction_improved)) for p in PANELS}
    dependence = dependence_rows(rows, fractions)
    for p in REFERENCE_PANELS:
        for rule in scc.RULES:
            check_baseline(shared["sensitivity"], judged[f"{rule}_64"][p]["pairs"], rule, p)
    shared.update(judgments_counts=counts, judgments_verdicts=verdicts, judgments_dependence=dependence)
    for name, table in dict(shared, judgments_all=rows).items():
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    notes["judgment"] = ("- 開始点の効果（②→③、best_loss）：" + ("「分類の変化」「向きの反転」は無い。この範囲では、判定は開始点の数に依存しない。判定が強くなったとは書かない。" if dependence.empty
                         else f"「分類の変化」「向きの反転」が {len(dependence)} 行ある。その比較は開始点の数に依存する（関わるモデルの改善した仕事の割合を添えた）。"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(args=vars(args), thresholds=dict(almost=ALMOST, not_enough=NOT_ENOUGH, unsaturated=UNSATURATED, k_min=K_MIN, k_share=K_SHARE, improved=IMPROVED, valley=VALLEY),
                       sha256={path: data.file_sha256(path) for path in scc.code_files() + ["analyses/search_checks/reference.py", "analyses/search_checks/sufficiency_summary.py"]}), f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(args, out, per_panel, notes, shared))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fig1d", help="analyses/search_checks/coverage.py fig1d の結果フォルダ")
    parser.add_argument("fig5_a", help="analyses/search_checks/coverage.py fig5_a の結果フォルダ")
    parser.add_argument("fig5_b", help="analyses/search_checks/coverage.py fig5_b の結果フォルダ")
    parser.add_argument("--reference", nargs="+", required=True, help="analyses/search_checks/reference.py の結果フォルダ（縮小して分けた場合は複数）")
    args = parser.parse_args(argv[1:])
    with run_folder(RUN_NAME, f"探し方の十分性の集計（{args.fig1d}、{args.fig5_a}、{args.fig5_b}、参照 {args.reference}）") as out:
        print(out, flush=True)
        run(args, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
