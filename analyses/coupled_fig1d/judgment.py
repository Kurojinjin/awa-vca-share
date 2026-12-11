"""結合モデルの本評価（第 2 段）の判定の集計（docs/coupled/coupled_evaluation_plan.md 3・4・8 節、docs/coupled/coupled_implementation_spec.md 13 節の 1・14 節）。

新しい当てはめはしない。入力は本評価の結果フォルダ（analyses/coupled_fig1d/evaluation.py の jobs.csv・predictions.npz・folds.csv・folds.npz・config.json）。
データ・分割表から計算し直すもの：学習平均の J、10⁻⁹ の関門の σ_9²・m_9、5 濃度の分母、1 本抜きの評価平均。直接の項の大きさは、保存した係数で順方向の計算をし直す。
記号：F = fold（20）、S = seed（5）、C = 5 濃度（10⁻⁹〜10⁻⁵、予測）、4 濃度 = 10⁻⁸〜10⁻⁵（採点）、W = フレーム 200〜599。配列は (F, S) か (F, S, 5, 600)、V・Ca は %ΔF/F0。

量（fold f・seed s。すべて「小さいほど良い」。主 = main_r{r}、相手 = 組ごと）
    ΔX[f, s] = X_主[f, s] − X_相手[f, s]、ΔX̄[f] = mean_s ΔX[f, s]、ΔX_med = median_{f∈判定の 16 fold} ΔX̄[f]
    J = J_V + J_Ca（4 濃度、coupled_search.j_score）
    P[f, s] = |max_{k∈200..239} V̂_{10⁻⁶} − max_{k∈200..239} V̄_{eval,10⁻⁶}| / d_{10⁻⁶}（H2）
    E_post[f, s] = Σ_{V,Ca} (1/4) Σ_c mean_{k∈400..599} (ŷ_c − ȳ_c)²/d_c²（H5、案 B）
δ_P = max_{(s, s′)} |median_{f∈16 fold} (ΔX[f, s] − ΔX[f, s′])|、感度 δ_P/√S と δ_Q（全 fold × 全 seed の組の |d| の中央値と 75 % 点）。
共通の基準：① ΔX_med < −δ ② 勝ち（ΔX̄[f] < 0）が min_wins 以上 ③ split_set ごとの ΔX̄ の中央値が負の組が min_sets 以上。すべて満たせば「支持」。
    逆の向きですべて満たせば「悪い」。「支持」でも「悪い」でもなく ①〜③ のどれかを（支持の向きで）満たせば「保留」、どれも満たさなければ「区別できない」。
関門（10⁻⁹）：fold ごとに、主の予測の 10⁻⁹ の窓 W の RMS（5 seed の平均）≤ √(σ_9²/m_9) を V・Ca の両方で満たす fold が 18 以上。
    σ_9² = 学習側の 10⁻⁹ の記録の窓の各フレームの分散（ddof = 1）の平均（Ca は褪色を除いた目標）、m_9 = その fold の評価側の 10⁻⁹ の記録数
    （docs/coupled/coupled_update_spec.md A.7、awa_vca/base/timebase.spread と同じ）。満たさなければ「支持」は「保留（10⁻⁹ の関門）」にする。

案 A〜C（2026-12-04 利用者が承認。それぞれ独立の関数）
    案 A（h1_component_bad）：H1 の V・Ca 別の「悪い」の δ を、ΔJ_V・ΔJ_Ca それぞれから δ_P と同じ作り方で作る。
    案 B（post_stimulus_error）：H5 の刺激後の区間（400〜599）の誤差を、主の J と同じ分母 d²（窓 200〜599 で作ったもの）・同じ 4 濃度の重みで合わせる。δ は同じ区間の差から作る。
    案 C（direct_term_rms）：直接の項の大きさを、窓 W で (1 − a_z)·w_zᵀξ の RMS と (1 − a_z)·τ_z·q の RMS の比で測る（濃度ごと。fold・seed の中央値と範囲）。

結果：results/<日付>/coupled_judgment/<時刻>/（CSV 一式、config.json、REPORT.md）。

使い方（リポジトリの直下で）：
    source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate RC
    python -m analyses.coupled_fig1d.judgment configs/coupled_judgment.json results/<日付>/coupled_evaluation/<時刻>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import itertools
import json
import sys

import numpy as np
import pandas as pd

from analyses.coupled_fig1d import search as cs
from awa_vca.coupled import direct as cd
from awa_vca.coupled import update as cu
from awa_vca.base import data
from awa_vca.record_cv import objective as ro
from awa_vca.record_cv import scoring as rs
from awa_vca.base import record_load
from awa_vca.calcium.prior_sensitivity import WINDOW
from awa_vca.base.markdown import markdown_table
from awa_vca.check_folder import run_folder
from awa_vca.record_cv.data import load_splits, select_split
from awa_vca.base.timebase import ALL_C, FOUR_INDEX, T, T_PRE, spread

RUN_NAME = "coupled_judgment"
CODE_FILES = ["analyses/coupled_fig1d/judgment.py", "analyses/coupled_fig1d/search.py", "awa_vca/coupled/direct.py", "awa_vca/coupled/update.py", "awa_vca/base/timebase.py"]
ALL_ROWS = list(range(len(ALL_C)))
JUDGED = dict(H1="J", H2="peak", H5="post", H6="J", upstream="J")        # 仮説ごとに判定する量（計画書 4 節）
GATE_BLOCKED = "保留（10⁻⁹ の関門）"
GATE_BLOCKED_OPPONENT = "保留（相手の 10⁻⁹ の関門）"
COMPONENT_BAD = "保留（V または Ca が悪い）"


# ---------------------------------------------------------------- 入力（境界の検査はここ）
def read_run(folder: str) -> dict:
    """本評価の結果フォルダ → dict（jobs、v_hat・ca_hat (仕事, 5, 600)、keys = [(split_set, outer_fold)]、seeds、eval_mean_v・eval_mean_ca (F, 5, 600)、d_v・d_ca (F, 4)、rho (F,)、config）。
    jobs.csv と predictions.npz の行の対応、fold の並び（昇順）、folds.csv と folds.npz の対応が違えば止める。"""
    jobs = pd.read_csv(os.path.join(folder, "jobs.csv"))
    with np.load(os.path.join(folder, "predictions.npz")) as p:
        job, v_hat, ca_hat = p["job"], p["v_hat"], p["ca_hat"]
    with np.load(os.path.join(folder, "folds.npz")) as f:
        arrays = {name: f[name] for name in f.files}
    folds = pd.read_csv(os.path.join(folder, "folds.csv"))
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)["config"]
    keys = list(zip(arrays["split_set"].tolist(), arrays["outer_fold"].tolist()))
    if not np.array_equal(job, jobs.job.to_numpy()) or keys != sorted(keys):
        raise ValueError("predictions.npz の job が jobs.csv の行と違うか、folds.npz の fold が昇順でない")
    if keys != list(zip(folds.split_set.tolist(), folds.outer_fold.tolist())):
        raise ValueError("folds.csv と folds.npz の fold が違う")
    seeds = sorted(jobs.seed.unique().tolist())
    if len(seeds) < 2:
        raise ValueError(f"seed が 2 個以上要る（δ_P は seed の組で作る）: {seeds}")
    return dict(folder=folder, jobs=jobs, v_hat=v_hat, ca_hat=ca_hat, keys=keys, seeds=seeds, rho=folds.rho.to_numpy(), config=config,
                **{name: arrays[name] for name in ("eval_mean_v", "eval_mean_ca", "d_v", "d_ca")})


def group_cells(run: dict, group: str) -> np.ndarray:
    """group の仕事の行番号 (F, S)（fold は run["keys"] の順、seed は昇順）。仕事が欠ける・重なるなら止める。"""
    fold_pos = {key: i for i, key in enumerate(run["keys"])}
    seed_pos = {seed: i for i, seed in enumerate(run["seeds"])}
    rows = run["jobs"][run["jobs"].group == group]
    cells = np.full((len(fold_pos), len(seed_pos)), -1)
    for row in rows.itertuples():
        cells[fold_pos[(row.split_set, row.outer_fold)], seed_pos[row.seed]] = row.Index
    if len(rows) != cells.size or (cells < 0).any():
        raise ValueError(f"group {group} の仕事が fold × seed {cells.shape} に過不足なく並ばない（{len(rows)} 個）")
    return cells


def raw_records(split: pd.DataFrame, loaded: tuple, rho: float) -> dict:
    """1 fold の外側学習・外側評価の記録 (n, 600)（Ca は ρ(t − t̄_pre) を除いた目標）、濃度、評価側の recording_id。fold_data が持たない記録を読み直す。"""
    v, ca, log10_c, ids = loaded
    index = {rid: i for i, rid in enumerate(ids)}
    ti = [index[p] for p in split[split.role == "outer_train"].pair_id]
    ei = [index[p] for p in split[split.role == "outer_eval"].pair_id]
    fade = rho * (T - T_PRE)
    return dict(train_v=v[ti], train_ca=ca[ti] - fade, train_c=log10_c[ti], eval_v=v[ei], eval_ca=ca[ei] - fade, eval_c=log10_c[ei], eval_ids=[ids[i] for i in ei])


def read_inputs(run: dict) -> dict:
    """データと分割表から、fold ごとの学習平均の J（train_j_v・train_j_ca）、10⁻⁹ の関門の σ_9²・m_9、5 濃度の分母 d5、1 本抜き用の記録を作る。
    再計算した評価平均・分母・ρ が保存した値と違えば止める（保存した本評価と同じデータ・分割を読んでいることの確認）。"""
    config = run["config"]
    folds = cs.read_folds(config, run["keys"])
    loaded, splits = record_load.load(), load_splits(config["splits"])
    w2, w3 = config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"]
    out = dict(train_j_v=[], train_j_ca=[], sigma2_9_v=[], sigma2_9_ca=[], m9=[], d5_v=[], d5_ca=[], records=[])
    for f, key in enumerate(run["keys"]):
        fold, rec = folds[key], raw_records(select_split(splits, *key), loaded, folds[key]["rho"])
        saved = dict(rho=run["rho"][f], eval_mean_v=run["eval_mean_v"][f], eval_mean_ca=run["eval_mean_ca"][f], d_v=run["d_v"][f], d_ca=run["d_ca"][f])
        again = dict(rho=fold["rho"], eval_mean_v=fold["eval_mean"]["v"], eval_mean_ca=fold["eval_mean"]["ca"], d_v=fold["scales"]["v"]["d"], d_ca=fold["scales"]["ca"]["d"])
        for name in saved:
            if not np.allclose(saved[name], again[name], rtol=1e-9, atol=1e-12):
                raise ValueError(f"fold {key} の {name} が保存した値と違う（読んだデータ・分割が本評価と違う）")
        for name in ("v", "ca"):
            out[f"train_j_{name}"].append(cs.j_score(fold["scales"][name]["mean"], fold["eval_mean"][name][FOUR_INDEX], fold["scales"][name]["d"]))
            out[f"sigma2_9_{name}"].append(spread(rec[f"train_{name}"][rec["train_c"] == -9]))
            out[f"d5_{name}"].append(ro.denominators(rec[f"train_{name}"], rec["train_c"], ALL_C, w2, w3)["d"])
        out["m9"].append(int(np.sum(rec["eval_c"] == -9)))
        out["records"].append(rec)
    return {name: (np.array(value) if name != "records" else value) for name, value in out.items()}


# ---------------------------------------------------------------- 量（保存した予測から）
def group_predictions(run: dict, group: str) -> tuple:
    """group の予測 V̂・Ĉa (F, S, 5, 600)。"""
    cells = group_cells(run, group)
    return run["v_hat"][cells], run["ca_hat"][cells]


def j_cells(v_hat: np.ndarray, ca_hat: np.ndarray, mean_v: np.ndarray, mean_ca: np.ndarray, d_v: np.ndarray, d_ca: np.ndarray) -> tuple:
    """予測 (F, S, 5, 600)、評価平均 (F, 5, 600)、d (F, 4) → J_V・J_Ca (F, S)（4 濃度、coupled_search.j_score）。"""
    def one(prediction, mean, d):
        return np.array([[cs.j_score(prediction[f, s][FOUR_INDEX], mean[f][FOUR_INDEX], d[f]) for s in range(prediction.shape[1])] for f in range(prediction.shape[0])])
    return one(v_hat, mean_v, d_v), one(ca_hat, mean_ca, d_ca)


def frame_error(prediction: np.ndarray, mean: np.ndarray, d: np.ndarray, frames: slice) -> float:
    """(1/C) Σ_c mean_{k∈frames} (ŷ_c − ȳ_c)² / d_c²。prediction・mean (C, 600)、d (C,)。frames = W なら j_score と同じ。"""
    return float(np.mean(np.mean((prediction[:, frames] - mean[:, frames]) ** 2, axis=1) / d ** 2))


def error_cells(prediction: np.ndarray, mean: np.ndarray, d: np.ndarray, frames: slice, rows: list) -> np.ndarray:
    """予測 (F, S, 5, 600)、評価平均 (F, 5, 600)、d (F, len(rows)) → frame_error (F, S)（濃度は rows の添字）。"""
    return np.array([[frame_error(prediction[f, s][rows], mean[f][rows], d[f], frames) for s in range(prediction.shape[1])] for f in range(prediction.shape[0])])


def post_stimulus_error(v_hat: np.ndarray, ca_hat: np.ndarray, run: dict, config: dict) -> np.ndarray:
    """案 B（2026-12-04 承認）：刺激後の区間（フレーム 400〜599）の誤差 (F, S) = V と Ca の frame_error の和。分母は J と同じ d²（窓 200〜599 で作った学習側の 4 濃度の d）、4 濃度の重みも J と同じ。"""
    frames = slice(config["post"]["start"], config["post"]["stop"])
    return (error_cells(v_hat, run["eval_mean_v"], run["d_v"], frames, FOUR_INDEX) + error_cells(ca_hat, run["eval_mean_ca"], run["d_ca"], frames, FOUR_INDEX))


def peak_error(v_hat: np.ndarray, run: dict, config: dict) -> np.ndarray:
    """H2 の山の誤差 P[f, s] = |max V̂ − max V̄_eval| / d（指定の濃度、フレーム start〜stop−1）。V̂ (F, S, 5, 600) → (F, S)。"""
    p = config["peak"]
    frames, c, d_index = slice(p["start"], p["stop"]), ALL_C.index(p["log10_c"]), [ALL_C[i] for i in FOUR_INDEX].index(p["log10_c"])
    predicted = v_hat[:, :, c, frames].max(axis=-1)
    observed = run["eval_mean_v"][:, c, frames].max(axis=-1)
    return np.abs(predicted - observed[:, None]) / run["d_v"][:, d_index][:, None]


def window_rms_at(prediction: np.ndarray, config: dict) -> np.ndarray:
    """予測 (F, S, 5, 600) → 10⁻⁹ の窓 W の RMS (F, S)。"""
    c = ALL_C.index(config["gate"]["log10_c"])
    return np.sqrt(np.mean(prediction[:, :, c, WINDOW] ** 2, axis=-1))


def group_measures(run: dict, inputs: dict, group: str, config: dict) -> dict:
    """group の (F, S) の量：j_v・j_ca（4 濃度。jobs.csv と合わなければ止める）、j5（5 濃度、V + Ca）、peak、post、rms9_v・rms9_ca。"""
    v_hat, ca_hat = group_predictions(run, group)
    j_v, j_ca = j_cells(v_hat, ca_hat, run["eval_mean_v"], run["eval_mean_ca"], run["d_v"], run["d_ca"])
    saved = run["jobs"].loc[group_cells(run, group).ravel()]
    if not (np.allclose(saved.j_v.to_numpy(), j_v.ravel(), rtol=1e-9) and np.allclose(saved.j_ca.to_numpy(), j_ca.ravel(), rtol=1e-9)):
        raise ValueError(f"group {group}: 保存した予測から計算した J が jobs.csv の j_v・j_ca と合わない")
    j5 = (error_cells(v_hat, run["eval_mean_v"], inputs["d5_v"], WINDOW, ALL_ROWS) + error_cells(ca_hat, run["eval_mean_ca"], inputs["d5_ca"], WINDOW, ALL_ROWS))
    return dict(j_v=j_v, j_ca=j_ca, j5=j5, peak=peak_error(v_hat, run, config), post=post_stimulus_error(v_hat, ca_hat, run, config),
                rms9_v=window_rms_at(v_hat, config), rms9_ca=window_rms_at(ca_hat, config))


# ---------------------------------------------------------------- 判定（共通の基準）
def seed_pair_diffs(delta: np.ndarray) -> np.ndarray:
    """ΔX[f, s] (F, S) → d[(s, s′), f] = ΔX[f, s] − ΔX[f, s′]（組の数 S(S−1)/2、(P, F)）。"""
    return np.array([delta[:, a] - delta[:, b] for a, b in itertools.combinations(range(delta.shape[1]), 2)])


def delta_p(pairs: np.ndarray, mask: np.ndarray) -> float:
    """δ_P = max_(s, s′) |median_{f∈mask} d[f]|。pairs (P, F)、mask (F,) bool。"""
    return float(np.abs(np.median(pairs[:, mask], axis=1)).max())


def delta_q(pairs: np.ndarray, quantile: float) -> tuple:
    """δ_Q：全 fold × 全 seed の組の |d| の中央値と quantile 点。"""
    magnitude = np.abs(pairs)
    return float(np.median(magnitude)), float(np.quantile(magnitude, quantile))


def criteria(x: np.ndarray, sets: np.ndarray, delta: float, min_wins: int, min_sets: int) -> dict:
    """x = ΔX̄[f]（負が主に有利）、sets = fold の split_set。① median(x) < −δ、② x < 0 の fold が min_wins 以上、③ x の組の中央値が負の組が min_sets 以上。"""
    wins = int(np.sum(x < 0))
    groups = np.unique(sets)
    set_neg = int(sum(np.median(x[sets == s]) < 0 for s in groups))
    return dict(c1=bool(np.median(x) < -delta), wins=wins, c2=wins >= min_wins, set_neg=set_neg, n_sets=len(groups), c3=set_neg >= min_sets)


def judge_scope(d_bar: np.ndarray, sets: np.ndarray, delta: float, min_wins: int, min_sets: int) -> dict:
    """共通の基準での判定。返り値：label（支持・悪い・保留・区別できない）と、支持の向きの c1〜c3・wins・set_neg、逆の向きの losses・set_pos。"""
    up = criteria(d_bar, sets, delta, min_wins, min_sets)
    down = criteria(-d_bar, sets, delta, min_wins, min_sets)
    met = lambda c: c["c1"] and c["c2"] and c["c3"]
    label = "支持" if met(up) else "悪い" if met(down) else "保留" if (up["c1"] or up["c2"] or up["c3"]) else "区別できない"
    return dict(label=label, c1=up["c1"], c2=up["c2"], c3=up["c3"], wins=up["wins"], set_neg=up["set_neg"], losses=down["wins"], set_pos=down["set_neg"])


def tagged(values: dict, tag: str) -> dict:
    return {f"{name}_{tag}": value for name, value in values.items()}


def evaluate_pair(delta: np.ndarray, sets: np.ndarray, config: dict) -> dict:
    """ΔX[f, s] (F, S) → 判定の 16 fold（_judge）と 20 fold（_all）の結果、δ（P・P/√S・Q の中央値と 75 % 点）、感度（δ・勝ち数を変えたときの判定）。"""
    rules, judge = config["criteria"], np.isin(sets, config["judge_split_sets"])
    if not judge.any():
        raise ValueError(f"判定の split_set {config['judge_split_sets']} の fold が無い")
    d_bar, pairs = delta.mean(axis=1), seed_pair_diffs(delta)
    dp, dp_all = delta_p(pairs, judge), delta_p(pairs, np.ones(len(sets), bool))
    q_median, q_75 = delta_q(pairs, config["delta"]["q_quantile"])
    x, s, j = d_bar[judge], sets[judge], rules["judge"]
    main = judge_scope(x, s, dp, j["min_wins"], j["min_sets"])
    row = dict(**tagged(main, "judge"), delta_med_judge=float(np.median(x)), delta_min_judge=float(x.min()), delta_max_judge=float(x.max()),
               delta_p_judge=dp, delta_q_median=q_median, delta_q_75=q_75, delta_p_over_q75=float(np.float64(dp) / q_75),
               **tagged(judge_scope(d_bar, sets, dp_all, rules["all"]["min_wins"], rules["all"]["min_sets"]), "all"), delta_med_all=float(np.median(d_bar)), delta_p_all=dp_all)
    row["label_dp_over_sqrt_seeds"] = judge_scope(x, s, dp / np.sqrt(delta.shape[1]), j["min_wins"], j["min_sets"])["label"]
    row["label_dq_median"] = judge_scope(x, s, q_median, j["min_wins"], j["min_sets"])["label"]
    row["label_dq_75"] = judge_scope(x, s, q_75, j["min_wins"], j["min_sets"])["label"]
    for wins in j["sensitivity_wins"]:
        row[f"label_wins_{wins}"] = judge_scope(x, s, dp, wins, j["min_sets"])["label"]
    return row


def gated(label: str, main_ok: bool, opponent_ok: bool) -> str:
    """支持される側に 10⁻⁹ の関門をかける（対称、2026-12-04 利用者の判断）。「支持」は主が、「悪い」は相手が関門を満たさなければ保留にする。"""
    if label == "支持" and not main_ok:
        return GATE_BLOCKED
    if label == "悪い" and not opponent_ok:
        return GATE_BLOCKED_OPPONENT
    return label


# ---------------------------------------------------------------- 10⁻⁹ の関門
def gate_row(group: str, measures: dict, inputs: dict, config: dict) -> dict:
    """予測の 10⁻⁹ の窓の RMS ≤ √(σ_9²/m_9)（V・Ca の両方）を満たす fold の数。fold の RMS は 5 seed の平均（主）。感度として seed の中央値・5 seed すべてで数えた fold の数も出す。"""
    limit = {name: np.sqrt(inputs[f"sigma2_9_{name}"] / inputs["m9"]) for name in ("v", "ca")}
    rms = {name: measures[f"rms9_{name}"] for name in ("v", "ca")}
    by = lambda reduce: np.logical_and(reduce(rms["v"]) <= limit["v"], reduce(rms["ca"]) <= limit["ca"])
    mean_ok = by(lambda a: a.mean(axis=1))
    n_pass = int(mean_ok.sum())
    return dict(group=group, n_folds=len(mean_ok), n_pass=n_pass, n_pass_v=int((rms["v"].mean(axis=1) <= limit["v"]).sum()), n_pass_ca=int((rms["ca"].mean(axis=1) <= limit["ca"]).sum()),
                n_pass_seed_median=int(by(lambda a: np.median(a, axis=1)).sum()), n_pass_all_seeds=int(by(lambda a: a.max(axis=1)).sum()),
                ratio_v_median=float(np.median(rms["v"].mean(axis=1) / limit["v"])), ratio_ca_median=float(np.median(rms["ca"].mean(axis=1) / limit["ca"])),
                gate_ok=n_pass >= config["gate"]["min_folds"])


# ---------------------------------------------------------------- 仮説ごと
def h1_component_bad(delta_v: np.ndarray, delta_ca: np.ndarray, sets: np.ndarray, config: dict) -> dict:
    """案 A（2026-12-04 承認）：H1 の V・Ca 別の「悪い」。ΔJ_V・ΔJ_Ca それぞれから δ_P,V・δ_P,Ca を、δ_P と同じ作り方で作り、共通の基準で判定する。"""
    rows = {"v": evaluate_pair(delta_v, sets, config), "ca": evaluate_pair(delta_ca, sets, config)}
    return dict(delta_p_v=rows["v"]["delta_p_judge"], delta_p_ca=rows["ca"]["delta_p_judge"], label_v=rows["v"]["label_judge"], label_ca=rows["ca"]["label_judge"],
                bad_v=rows["v"]["label_judge"] == "悪い", bad_ca=rows["ca"]["label_judge"] == "悪い")


def h1_judgement(delta: np.ndarray, delta_v: np.ndarray, delta_ca: np.ndarray, sets: np.ndarray, config: dict, gate_ok: tuple) -> dict:
    """H1：合成の ΔJ の共通の基準 + 関門 + ΔJ_V・ΔJ_Ca のどちらも「悪い」でないこと（案 A）。返り値：common（合成の evaluate_pair）、component（案 A）、label。"""
    common, component = evaluate_pair(delta, sets, config), h1_component_bad(delta_v, delta_ca, sets, config)
    label = gated(common["label_judge"], *gate_ok)
    if label == "支持" and (component["bad_v"] or component["bad_ca"]):
        label = COMPONENT_BAD
    return dict(common=common, component=component, label=label)


def pair_quantities(main: dict, opponent: dict, hypothesis: str) -> dict:
    """主 − 相手の ΔX[f, s]：J（V + Ca）・J_V・J_Ca は全組、H2 は peak、H5 は post（刺激後の区間）。"""
    delta = {name: main[name] - opponent[name] for name in ("j_v", "j_ca", "j5", "peak", "post")}
    out = {"J": delta["j_v"] + delta["j_ca"], "J_V": delta["j_v"], "J_Ca": delta["j_ca"]}
    if hypothesis == "H2":
        out["peak"] = delta["peak"]
    if hypothesis == "H5":
        out["post"] = delta["post"]
    return out


def trainmean_gap(j_bar: np.ndarray, j_reference: np.ndarray, judge: np.ndarray) -> float:
    """妥当性の確認 ②：判定の fold での |主の J̄[f] − 学習平均の J[f]| の中央値（学習平均を予測にしたときの J との差の大きさ）。"""
    return float(np.median(np.abs(j_bar[judge] - j_reference[judge])))


def hypothesis_verdict(name: str, quantities: dict, pair_rows: dict, gate_ok: tuple, sets: np.ndarray, config: dict) -> dict:
    """仮説の最終の判定。H1 は h1_judgement（案 A）、H2 は山の誤差、H5 は刺激後の誤差（案 B）、上流だけの Ca は「直接の項を足しても良くならない」（= 主が「悪い」でない）、
    H6 は非劣性（ΔJ_med ≤ δ_P。関門では止めない）。"""
    row = pair_rows[JUDGED[name]]
    out = dict(judged=JUDGED[name], delta_med=row["delta_med_judge"], delta_p=row["delta_p_judge"], label_common=row["label_judge"], label_all=row["label_all"], gate_ok_main=gate_ok[0], gate_ok_opponent=gate_ok[1])
    if name == "H1":
        h1 = h1_judgement(quantities["J"], quantities["J_V"], quantities["J_Ca"], sets, config, gate_ok)
        return dict(out, label=h1["label"], **h1["component"])
    if name == "H6":
        return dict(out, label="非劣性を満たす" if row["delta_med_judge"] <= row["delta_p_judge"] else "非劣性を満たさない")
    out["label"] = gated(row["label_judge"], *gate_ok)
    if name == "upstream":
        out["direct_not_better"] = row["label_judge"] != "悪い"
    return out


# ---------------------------------------------------------------- 1 本抜き（H1）
def means_without(records: np.ndarray, log10_c: np.ndarray, drop: int) -> np.ndarray:
    """評価側の記録 (n, 600) から drop 番目を除いて作り直した濃度平均 (5, 600)。記録の無い濃度ができれば止める。"""
    return rs.concentration_means(np.delete(records, drop, axis=0), np.delete(log10_c, drop), ALL_C)


def leave_one_out(run: dict, inputs: dict, main_group: str, opponent_group: str, sets: np.ndarray, config: dict, gate_ok: tuple) -> pd.DataFrame:
    """H1（主 対 一方向）。評価側の記録を 1 本ずつ抜いて、その記録を評価側にもつ fold の評価平均を作り直し、保存した予測で ΔJ・ΔJ_V・ΔJ_Ca を計算し直して判定する（当てはめ直しなし）。
    δ_P も作り直す。関門は変えない。返り値：記録ごとの行（判定が変わったか）。"""
    predictions = {g: group_predictions(run, g) for g in (main_group, opponent_group)}

    def deltas(mean_v, mean_ca):
        j = {g: j_cells(*predictions[g], mean_v, mean_ca, run["d_v"], run["d_ca"]) for g in predictions}
        v, ca = j[main_group][0] - j[opponent_group][0], j[main_group][1] - j[opponent_group][1]
        return v + ca, v, ca

    full = h1_judgement(*deltas(run["eval_mean_v"], run["eval_mean_ca"]), sets, config, gate_ok)["label"]
    rows = []
    for rid in sorted({rid for rec in inputs["records"] for rid in rec["eval_ids"]}):
        mean_v, mean_ca = run["eval_mean_v"].copy(), run["eval_mean_ca"].copy()
        for f, rec in enumerate(inputs["records"]):
            if rid in rec["eval_ids"]:
                i = rec["eval_ids"].index(rid)
                mean_v[f], mean_ca[f] = means_without(rec["eval_v"], rec["eval_c"], i), means_without(rec["eval_ca"], rec["eval_c"], i)
                c = rec["eval_c"][i]
        h1 = h1_judgement(*deltas(mean_v, mean_ca), sets, config, gate_ok)
        rows.append(dict(record_id=rid, log10_c=int(c), delta_med=h1["common"]["delta_med_judge"], delta_p=h1["common"]["delta_p_judge"], wins=h1["common"]["wins_judge"],
                         set_neg=h1["common"]["set_neg_judge"], label_common=h1["common"]["label_judge"], bad_v=h1["component"]["bad_v"], bad_ca=h1["component"]["bad_ca"],
                         label=h1["label"], label_full=full, changed=h1["label"] != full))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 直接の項の大きさ（案 C）
def rms_over_window(trace: np.ndarray) -> np.ndarray:
    """trace (C, 600) → 窓 W の RMS (C,)。"""
    return np.sqrt(np.mean(trace[:, WINDOW] ** 2, axis=1))


def direct_term_rms(xi: np.ndarray, x: np.ndarray, e: float, tau_k: float, q: np.ndarray) -> tuple:
    """案 C（2026-12-04 承認）：直接の経路の係数 x (9 + 2r,)・ξ (C, 600, r)・順方向の q (C, 600) → 窓 W の RMS（C,）2 本：
    (1 − a_z)·w_zᵀξ（直接の項）と (1 − a_z)·τ_z·q（Ca 流入の項）。"""
    x_main, w_z = cd.split_coefficients(x)
    p = cu.coefficients(x_main, e, tau_k)
    return rms_over_window((1.0 - p["a_z"]) * (xi @ w_z)), rms_over_window((1.0 - p["a_z"]) * p["tau_z"] * q)


def coefficient_array(coefficients: str, r: int) -> np.ndarray:
    """jobs.csv の coefficients（JSON、名前 → 物理の値）→ 直接の経路の x (9 + 2r,)。名前が cd.make_region の座標と違えば止める。"""
    values = json.loads(coefficients)
    names = cd.make_region(1.0, r, 1.0).names
    if list(values) != list(names):
        raise ValueError(f"係数の名前が直接の経路の座標と違う: {list(values)}")
    return np.array([values[name] for name in names])


def direct_term_table(run: dict) -> pd.DataFrame:
    """直接の経路の group ごと・濃度ごとに、(直接の項の RMS)/(流入の項の RMS) の fold・seed の中央値と範囲（案 C）。
    保存した係数・同じ seed と点で作った ξ で順方向をやり直し、保存した Ĉa と合わなければ止める。"""
    cs.init_worker(dict(config=run["config"]))                    # single_states が CONTEXT["config"]["reservoir"] を読む
    tau_k, rows = run["config"]["tau_k"], []
    for group in sorted(g for g in run["jobs"].group.unique() if g.startswith("direct_r")):
        direct, inflow = [], []
        for job in run["jobs"][run["jobs"].group == group].itertuples():
            point = json.loads(job.point)
            xi, x = cs.rms_components(cs.single_states(job.seed, point), point["r"]), coefficient_array(job.coefficients, point["r"])
            trace = cd.simulate(xi, x, job.e, tau_k)
            if not np.allclose(trace["ca"], run["ca_hat"][job.Index], rtol=1e-6, atol=1e-6 * np.abs(trace["ca"]).max()):
                raise ValueError(f"job {job.job}: 係数から計算し直した Ĉa が保存した予測と合わない")
            d, q = direct_term_rms(xi, x, job.e, tau_k, trace["q"])
            if (q <= 0).any():
                raise ValueError(f"job {job.job}: 流入の項の RMS が 0 の濃度がある")
            direct.append(d)
            inflow.append(q)
        direct, inflow = np.array(direct), np.array(inflow)
        for c, log10_c in enumerate(ALL_C):
            ratio = direct[:, c] / inflow[:, c]
            rows.append(dict(group=group, log10_c=log10_c, n_jobs=len(ratio), ratio_median=np.median(ratio), ratio_min=ratio.min(), ratio_max=ratio.max(),
                             rms_direct_median=np.median(direct[:, c]), rms_inflow_median=np.median(inflow[:, c])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 集計
def analyze(run: dict, inputs: dict, config: dict) -> dict:
    """全表を作る（ファイルは書かない）。返り値：{名前: DataFrame}。"""
    sets = np.array([key[0] for key in run["keys"]])
    judge = np.isin(sets, config["judge_split_sets"])
    groups = sorted(run["jobs"].group.unique())
    measures = {g: group_measures(run, inputs, g, config) for g in groups}
    gates = pd.DataFrame([gate_row(g, measures[g], inputs, config) for g in groups])
    gate_ok = dict(zip(gates.group, gates.gate_ok))
    reference = dict(J=inputs["train_j_v"] + inputs["train_j_ca"], J_V=inputs["train_j_v"], J_Ca=inputs["train_j_ca"])
    pairs, folds, verdicts = [], [], []
    for name, template in config["opponents"].items():
        for r in [config["r_primary"]] + config["r_sensitivity"]:
            main_g, opp_g = config["main_group"].format(r=r), template.format(r=r)
            quantities = pair_quantities(measures[main_g], measures[opp_g], name)
            rows = {q: evaluate_pair(delta, sets, config) for q, delta in quantities.items()}
            five = (measures[main_g]["j5"] - measures[opp_g]["j5"]).mean(axis=1)                  # 5 濃度の ΔJ̄[f]（報告だけ）
            rows["J"].update(delta_med_5conc_judge=float(np.median(five[judge])), delta_med_5conc_all=float(np.median(five)))
            main_j = dict(J=measures[main_g]["j_v"] + measures[main_g]["j_ca"], J_V=measures[main_g]["j_v"], J_Ca=measures[main_g]["j_ca"])
            for q, row in rows.items():
                if q in reference:
                    gap = trainmean_gap(main_j[q].mean(axis=1), reference[q], judge)
                    row.update(trainmean_gap=gap, delta_p_over_gap=float(np.float64(row["delta_p_judge"]) / gap))
                pairs.append(dict(hypothesis=name, r=r, main=main_g, opponent=opp_g, quantity=q, **row))
                folds += [dict(hypothesis=name, r=r, quantity=q, split_set=key[0], outer_fold=key[1], delta_bar=d) for key, d in zip(run["keys"], quantities[q].mean(axis=1))]
            verdicts.append(dict(hypothesis=name, r=r, primary=r == config["r_primary"], main=main_g, opponent=opp_g,
                                 **hypothesis_verdict(name, quantities, rows, (gate_ok[main_g], gate_ok[opp_g]), sets, config)))
    summary = group_summary(run, measures, inputs, gates, judge)
    r0 = config["r_primary"]
    loo = leave_one_out(run, inputs, config["main_group"].format(r=r0), config["opponents"]["H1"].format(r=r0), sets, config,
                       (gate_ok[config["main_group"].format(r=r0)], gate_ok[config["opponents"]["H1"].format(r=r0)]))
    return dict(hypothesis_verdicts=pd.DataFrame(verdicts), pair_judgments=pd.DataFrame(pairs), delta_by_fold=pd.DataFrame(folds), group_summary=summary, gate=gates,
                direct_term=direct_term_table(run), leave_one_out=loo)


def group_summary(run: dict, measures: dict, inputs: dict, gates: pd.DataFrame, judge: np.ndarray) -> pd.DataFrame:
    """group ごとの J の中央値（seed 平均の fold 中央値。判定の 16 fold と 20 fold）、5 濃度の J、学習平均の J、関門の数。J は小さいほど良い。"""
    models = run["jobs"].groupby("group").model.first()
    rows = []
    for g, m in measures.items():
        bars = {"J_V": m["j_v"].mean(axis=1), "J_Ca": m["j_ca"].mean(axis=1), "J5": m["j5"].mean(axis=1)}
        bars["J"] = bars["J_V"] + bars["J_Ca"]
        rows.append(dict(group=g, model=models[g], **{f"{k}_judge": float(np.median(v[judge])) for k, v in bars.items()}, **{f"{k}_all": float(np.median(v)) for k, v in bars.items()}))
    train = dict(group="train_mean", model="train_mean", J_V_judge=float(np.median(inputs["train_j_v"][judge])), J_Ca_judge=float(np.median(inputs["train_j_ca"][judge])),
                 J_judge=float(np.median((inputs["train_j_v"] + inputs["train_j_ca"])[judge])), J_V_all=float(np.median(inputs["train_j_v"])),
                 J_Ca_all=float(np.median(inputs["train_j_ca"])), J_all=float(np.median(inputs["train_j_v"] + inputs["train_j_ca"])))
    return pd.concat([pd.DataFrame(rows).merge(gates[["group", "n_pass", "gate_ok"]], on="group"), pd.DataFrame([train])], ignore_index=True)


# ---------------------------------------------------------------- REPORT
def report_text(config: dict, args: argparse.Namespace, out: str, run: dict, sha256: dict, tables: dict) -> str:
    """REPORT.md：条件・定義・数値・判定の内訳・何を支持して何を支持しないか。数値の表は CSV と同じ。"""
    v, p, g = tables["hypothesis_verdicts"], tables["pair_judgments"], tables["gate"]
    r0 = config["r_primary"]
    prim = v[v.primary][["hypothesis", "main", "opponent", "judged", "delta_med", "delta_p", "label_common", "gate_ok_main", "gate_ok_opponent", "label", "label_all"]]
    sens = v[~v.primary].pivot(index="hypothesis", columns="r", values="label").reset_index()
    p0 = p[(p.r == r0) & p.quantity.isin(["J", "J_V", "J_Ca", "peak", "post"])]
    count = p0[["hypothesis", "quantity", "delta_med_judge", "delta_min_judge", "delta_max_judge", "delta_p_judge", "wins_judge", "losses_judge", "set_neg_judge", "set_pos_judge",
                "label_judge", "delta_med_all", "wins_all", "set_neg_all", "label_all"]]
    sensitivity = p0[["hypothesis", "quantity", "label_judge", "label_dp_over_sqrt_seeds", "label_dq_median", "label_dq_75", *[c for c in p0.columns if c.startswith("label_wins_")]]]
    validity = p[(p.r == r0) & (p.quantity == "J")][["hypothesis", "delta_p_judge", "delta_q_median", "delta_q_75", "delta_p_over_q75", "trainmean_gap", "delta_p_over_gap", "delta_med_5conc_judge", "delta_med_5conc_all"]]
    loo, d = tables["leave_one_out"], tables["direct_term"]
    changed = loo[loo.changed][["record_id", "log10_c", "delta_med", "wins", "label"]]
    return "\n".join([
        "# 結合モデルの本評価の判定の集計", "",
        f"- 位置づけ：{config['design']}",
        f"- 入力：本評価の結果フォルダ {args.eval_folder}（jobs.csv の sha256 `{sha256['jobs.csv']}`、predictions.npz `{sha256['predictions.npz']}`）。設定：{args.config}。結果フォルダ：{out}。コードの sha256 は config.json。",
        f"- fold {len(run['keys'])}、seed {run['seeds']}。判定の fold は split_set {config['judge_split_sets']} の {int(np.isin([k[0] for k in run['keys']], config['judge_split_sets']).sum())} fold。主は r = {r0}、r = {config['r_sensitivity']} は感度。",
        "- 新しい当てはめはしていない。J は保存した予測から計算し直し、jobs.csv の j_v・j_ca と一致を確かめた。データと分割表から読み直した評価平均・分母・ρ が保存した値と一致することも確かめた（違えば止まる）。", "",
        "## 定義（文書から一意に決まらず、集計で置いた点を含む）", "",
        f"- 共通の基準・δ_P・勝ち数の感度・組ごとの向き・20 fold の併記は計画書 3・4 節のとおり。ΔX̄[f] = ΔX[f, s] の seed 平均、ΔX_med = 判定の fold の中央値。δ_Q は全 fold × 全 seed の組（{len(run['keys'])} fold × {len(run['seeds']) * (len(run['seeds']) - 1) // 2} 組）の |d| で作る（計画書の「全 200 個」）。20 fold の併記の δ_P は 20 fold の d から同じ作り方で作る。",
        "- 判定のラベル：「支持」= ①〜③ すべて。「悪い」= 逆の向きで ①〜③ すべて。「保留」= 上のどちらでもなく、①〜③ のどれかを支持の向きで満たす。「区別できない」= それ以外（逆の向きの一部だけ満たす場合を含む。losses・set_pos 列で確かめられる）。保留と区別できないの境は計画書に明記がなく、この集計で置いた。",
        "- 関門：fold の判定には 5 seed の平均 RMS を使い、V と Ca の両方が √(σ_9²/m_9) 以下の fold を数える（18 以上で合格）。計画書は「予測の窓の RMS」としか書いておらず、seed の束ね方・V と Ca の両方か片方かは文書から決まらない。seed の中央値・5 seed すべてで数えた fold の数と、V 単独・Ca 単独の数も gate.csv に並べた。"
        "σ_9² = 学習側の 10⁻⁹ の記録の窓（フレーム 200〜599）の各フレームの分散（ddof = 1）の平均（Ca は褪色を除いた目標）、m_9 = その fold の評価側の 10⁻⁹ の記録数（docs/coupled/coupled_update_spec.md A.7 の案 a、awa_vca/base/timebase.spread と同じ）。"
        "関門は支持される側のモデルに当てる（対称、2026-12-04 利用者の判断）：共通の基準が「支持」なら主、「悪い」なら相手が関門を満たさないとき、それぞれ「保留（10⁻⁹ の関門）」「保留（相手の 10⁻⁹ の関門）」にする。H6 の非劣性の判定は関門で止めず、関門の結果を並べる（H6 に関門を当てるかは文書に明記がない）。",
        "- 学習平均の J：外側学習の記録の 4 濃度の濃度平均を予測として、評価平均に対して計算した J（V + Ca、d は学習側）。妥当性の確認 ②：δ_P と、判定の fold での |主の J̄[f] − 学習平均の J[f]| の中央値（trainmean_gap）の比。「学習平均との差」の作り方は文書に書かれておらず、この集計で置いた。",
        "- 5 濃度の J：10⁻⁹ を含む 5 濃度の濃度平均への MSE を、学習側の 5 濃度から作り直した d（a_floor が効く）で割って平均。ΔJ_med は報告だけ（判定に使わない）。",
        "- 上流だけの Ca：判定は主 − 直接の経路の ΔJ に共通の基準を当て、「直接の項を足しても良くならない」= 判定が「悪い」でないこと（direct_not_better）。",
        "- **案 A〜C（文書に無く集計で置いたもの。2026-12-04 利用者が承認）**",
        "  - 案 A（H1 の V・Ca 別の基準）：ΔJ_V・ΔJ_Ca それぞれから δ_P,V・δ_P,Ca を作り、それぞれの「悪い」を共通の基準の逆向きで判定する。H1 は合成の「支持」かつどちらも「悪い」でないとき「支持」。",
        "  - 案 B（H5 の刺激後の区間）：フレーム 400〜599 の二乗誤差の平均を、主の J と同じ d²（窓 200〜599）・同じ 4 濃度の重みで合わせ（V + Ca）、δ は同じ区間の差から δ_P と同じ作り方で作る。",
        "  - 案 C（直接の項の大きさ）：濃度ごとに、窓 200〜599 で (1 − a_z)·w_zᵀξ の RMS と (1 − a_z)·τ_z·q の RMS の比を、fold・seed の中央値と範囲で出す。", "",
        "## 仮説ごとの判定（主 r = 3）", "", markdown_table(prim, 4), "",
        "- label_common：共通の基準だけでの判定（関門・H1 の V・Ca の条件の前）。label：最終（H1 は案 A を含む。H6 は非劣性 ΔJ_med ≤ δ_P）。label_all：20 fold での共通の基準（15/20 勝・5 組のうち 4 組）。",
        "- 上流だけの Ca は label が共通の基準の判定。direct_not_better は hypothesis_verdicts.csv。H1 の V・Ca 別の判定は label_v・label_ca。", "",
        "## 感度：r = 5・10・20 の最終の判定", "", markdown_table(sens, 4), "",
        "## 内訳（主 r = 3、判定の 16 fold と 20 fold）", "", markdown_table(count, 4), "",
        "- delta_med・min・max：ΔX̄[f] の中央値と範囲（判定の fold）。wins・losses：ΔX̄ < 0・> 0 の fold の数。set_neg・set_pos：組の中央値が負・正の組の数。J は V + Ca、peak は H2 の山の誤差、post は H5（案 B）。", "",
        "## 感度の判定（δ・勝ち数を変えたとき、主 r = 3）", "", markdown_table(sensitivity, 4), "",
        "## δ の妥当性の確認と 5 濃度の ΔJ（主 r = 3、J）", "", markdown_table(validity, 4), "",
        "- ① delta_p_over_q75 = δ_P/δ_Q の 75 % 点。② delta_p_over_gap = δ_P/trainmean_gap（1 より小さいほど、δ_P は学習平均との差より小さい）。数の目安は置かない（計画書 3 節）。満たさないときは「判定の感度が足りない」と書く。",
        "- delta_med_5conc_*：10⁻⁹ を含む 5 濃度の ΔJ_med（報告だけ）。", "",
        "## 10⁻⁹ の関門", "", markdown_table(g, 4), "",
        "## H1 の 1 本抜き（主 r = 3 対 一方向 r = 3。当てはめ直しなし）", "",
        f"- 評価側の記録 {len(loo)} 本を 1 本ずつ抜いたとき、最終の判定が全記録での判定（{loo.label_full.iloc[0]}）から変わった記録：{len(changed)} 本。",
        "", markdown_table(changed, 4) if len(changed) else "（なし）", "",
        "## 直接の経路の直接の項の大きさ（案 C）", "", markdown_table(d, 4), "",
        "- ratio = (1 − a_z)·w_zᵀξ の RMS / (1 − a_z)·τ_z·q の RMS（窓 200〜599）。保存した係数と、同じ seed・点で作った ξ で順方向をやり直した（Ĉa が保存した予測と一致することを確かめた）。", "",
        "## 何を支持して何を支持しないか", "",
        f"- 各判定は、この本評価の設定（β・E の倍率・第 1 段で選んだ点・共有のリザバー）と、判定の fold（split_set {config['judge_split_sets']}）での、事前に置いた共通の基準を満たしたかどうかを述べる。選択に使った split_set 1 は判定に入れず、20 fold は併記する。",
        "- 「支持」は事前の基準を満たしたことで、機構の同定ではない。「保留」「区別できない」は効果が無いという主張ではない。「悪い」は主が相手より劣るという基準の充足。H6 の非劣性は同等の主張ではない。",
        "- 評価平均は 1 fold あたり濃度ごとに 2〜4 記録で、J には記録の揺れが入る。δ_P は seed の揺れだけから作るので、fold・記録の揺れは勝ち数と組ごとの向きが受け持つ（計画書 3 節）。1 本抜きは記録の揺れへの頑健さの記述で、独立な票としては数えない。",
        "- H3・H4・H7 はこの集計の対象外。判定の数値の出所は pair_judgments.csv、hypothesis_verdicts.csv、delta_by_fold.csv。", ""])


def run_judgment(config: dict, args: argparse.Namespace) -> None:
    run = read_run(args.eval_folder)
    purpose = f"結合モデルの本評価の判定の集計（{args.eval_folder}、fold {len(run['keys'])}、seed {len(run['seeds'])}）"
    with run_folder(RUN_NAME, purpose) as out:
        print(out, flush=True)
        inputs = read_inputs(run)
        tables = analyze(run, inputs, config)
        for name, frame in tables.items():
            frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        sha256 = {name: data.file_sha256(os.path.join(args.eval_folder, name)) for name in ("jobs.csv", "predictions.npz", "folds.npz")}
        sha256.update({path: data.file_sha256(path) for path in [args.config] + CODE_FILES})
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(config=config, args=vars(args), sha256=sha256, versions=dict(numpy=np.__version__, pandas=pd.__version__)), f, indent=1, ensure_ascii=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(report_text(config, args, out, run, sha256, tables))
        print(markdown_table(tables["hypothesis_verdicts"][tables["hypothesis_verdicts"].primary][["hypothesis", "judged", "delta_med", "delta_p", "label"]], 4))


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("eval_folder", help="本評価（analyses/coupled_fig1d/evaluation.py）の結果フォルダ")
    args = parser.parse_args(argv[1:])
    with open(args.config) as f:
        run_judgment(json.load(f), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
