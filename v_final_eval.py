"""V の探索の代表候補の 10⁻⁷ での追加評価（docs/v_final_eval_plan.md 第 3 版）。

段：
  check     10⁻⁷ を読まない。事前の確認（plan・hash・最終評価用 seed・代表候補の再導出・探索得点の再現・a_floor）だけを行い、保存する。
  evaluate  凍結の後、別の承認を受けて実行する。事前の確認 → 予測（モデル・対照）を保存して sha256 を記録 → 10⁻⁷ を読み込んで採点。
読み出し（探索と同じ総和型）：min_w Σ_c Σ_{i∈c} ‖v′_i − X_c w‖² ＋ β‖w‖²。train 4 濃度 48 記録、train.design_matrix・train.ridge_svd（切り捨てなし）。
β の腕：main = β*、sensitivity = β* × 4/3（学習記録数の増加に伴う正則化尺度の違いを確認する事前固定の感度条件。最適 β の推定ではない）。
得点（凍結した N0）：NRMSE_s = sqrt(mean_{t∈200..599} (ŷ_s − y′₋₇)²) ÷ d₋₇、d₋₇ = max(RMS_W(y′₋₇), a_floor)（a_floor は凍結値）。J₋₇ = mean_s。
対照：zero（ŷ = 0）、train4_mean（4 濃度の個体平均を等しい重みで平均）、adjacent_mean（(ȳ′₋₈ ＋ ȳ′₋₆) ÷ 2）。
波形は (600,)、束ねたものは (arms, seeds, 600)。単位は %ΔF/F0。

使い方（リポジトリの根から、複製環境 /data/opt/conda_envs/awa_vca_tpe/bin/python）:
  python v_final_eval.py check <探索の結果フォルダ>
  python v_final_eval.py evaluate <探索の結果フォルダ> --rescore <再採点の結果フォルダ> --manifest <manifest.csv> --manifest-sha256 <sha256>
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import sys
import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import structure_search_128 as ss
import v_metrics as vm
import v_search as vs
from awa_vca import data, train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import EVALUATION_SEEDS, STRUCTURES, readout_states
from awa_vca.output import JST, run_folder
from run import check_source_hashes

TRAIN_C = [-9.0, -8.0, -6.0, -5.0]
TEST_C = -7.0
ALL_C = [-9.0, -8.0, -7.0, -6.0, -5.0]
SERIES_ORDER = ["current", "wide"]
STRUCTURE_ORDER = ["S128", "S256", "T128-tied", "T128", "T128-both"]
ARMS = {"main": 1.0, "sensitivity": 4.0 / 3.0}
REFERENCES = ["zero", "train4_mean", "adjacent_mean"]
COMPARISONS = [("S256", "S128"), ("T128-tied", "S128"), ("T128", "S128"), ("T128-both", "S128"), ("T128-both", "T128")]
REPRO_RTOL = 1e-12
N_TEST_RECORDS = 16
CODE_FILES = ["v_final_eval.py", "v_search.py", "v_metrics.py", "structure_search_128.py", "awa_vca/nested_selection.py", "awa_vca/train.py",
              "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/data.py", "run.py"]


# ---------------------------------------------------------------- 事前の確認（10⁻⁷ を読まない）
def check_seeds(plan: dict) -> list:
    seeds = list(plan["final_evaluation_seeds"])
    if seeds != list(EVALUATION_SEEDS) or seeds != list(range(20261114, 20261119)):
        raise ValueError(f"最終評価用 seed が計画と違う: {seeds}")
    return seeds


def pick_representative(rows: list) -> dict:
    """代表候補の規則：J_N → 反復 → Sobol を先 → 論理評価番号。"""
    return min(rows, key=lambda r: (r["j"], r["rep"], 0 if r["method"] == "sobol" else 1, r["trial"]))


def representative_candidates(folder: str) -> list:
    """探索の全記録から代表候補を選び直し、representatives.csv と照合する。返り値は 1 節の順（範囲 × 構造）の記録。"""
    table = pd.read_csv(os.path.join(folder, "representatives.csv"), float_precision="round_trip")   # 既定の C パーサは β を 1 ULP ずらして読むことがある
    out = []
    for series in SERIES_ORDER:
        for structure in STRUCTURE_ORDER:
            rows = []
            for rep in vs.REPS:
                for method in vs.METHODS:
                    rows += ss.read_records(os.path.join(vs.stream_dir(folder, series, structure, rep, method), "evaluations.jsonl"))
            best = pick_representative(rows)
            saved = table[(table.series == series) & (table.structure == structure)]
            if len(saved) != 1:
                raise ValueError(f"representatives.csv に {series} {structure} が 1 行でない")
            s = saved.iloc[0]
            if (int(s.rep), s.method, int(s.trial), float(s.j), float(s.beta)) != (best["rep"], best["method"], best["trial"], best["j"], best["beta"]):
                raise ValueError(f"代表候補が記録から再現しない: {series} {structure}")
            out.append(best)
    return out


def loco_j(candidate: dict, voltage: np.ndarray, log10_c: np.ndarray, a_floor: float, seeds: list) -> float:
    """train 4 濃度 LOCO の J_N（β* 1 点、集約 A）。探索と同じ v_search.n0_scores。"""
    kind, n_nodes = STRUCTURES[candidate["structure"]]
    states = [readout_states(kind, n_nodes, candidate["params"], seed, TRAIN_C) for seed in seeds]
    return float(vs.n0_scores(states, voltage, log10_c, a_floor, [candidate["beta"]])["nrmse"][:, :, 0].mean())


def check_reproduction(candidates: list, voltage: np.ndarray, log10_c: np.ndarray, plan: dict) -> pd.DataFrame:
    """|J_再計算 − J_記録| ÷ J_記録 ≤ 1e-12。J_記録 ≤ 0 なら比を作らずに止まる。"""
    rows = []
    for c in candidates:
        if not c["j"] > 0:
            raise ValueError(f"記録の J_N が正でない（相対差を作れない）: {c['series']} {c['structure']} {c['j']}")
        j = loco_j(c, voltage, log10_c, plan["a_floor"], plan["selection_seeds"])
        rows.append(dict(series=c["series"], structure=c["structure"], rep=c["rep"], method=c["method"], trial=c["trial"], beta=c["beta"],
                         j_recorded=c["j"], j_recomputed=j, rel_diff=abs(j - c["j"]) / c["j"]))
    table = pd.DataFrame(rows)
    bad = table[~(table.rel_diff <= REPRO_RTOL)]
    if len(bad):
        raise ValueError(f"探索得点が再現しない（相対差 > {REPRO_RTOL}）:\n{bad.to_string()}")
    return table


def precheck(search_folder: str) -> tuple:
    plan = vs.load_plan(search_folder)
    seeds = check_seeds(plan)
    voltage, log10_c = vs.load_train()
    vs.check_a_floor(plan["a_floor"], voltage, log10_c)
    candidates = representative_candidates(search_folder)
    reproduction = check_reproduction(candidates, voltage, log10_c, plan)
    return plan, seeds, voltage, log10_c, candidates, reproduction


def check_manifest(manifest: str, expected_sha256: str) -> None:
    if file_sha256(manifest) != expected_sha256:
        raise ValueError(f"manifest の sha256 が指定と違う: {manifest}")
    table = pd.read_csv(manifest)
    changed = [f for f, h in zip(table.file, table.sha256) if not os.path.exists(f) or file_sha256(f) != h]
    if changed:
        raise ValueError(f"凍結の後に変わったファイルがある: {changed}")


# ---------------------------------------------------------------- 予測（train だけ）
def readout_predictions(states: dict, voltage: np.ndarray, log10_c: np.ndarray, betas: list) -> np.ndarray:
    """train 4 濃度の基準補正した記録で読み出しを解き、10⁻⁷ の状態に掛ける。返り値 (len(betas), 600)。"""
    z, y = train.design_matrix(states, vm.baseline_correct(voltage), log10_c, TRAIN_C)
    return np.stack([states[TEST_C] @ w for w in train.ridge_svd(z, y, betas)])


def arm_betas(beta_star: float) -> list:
    return [beta_star * factor for factor in ARMS.values()]


def candidate_predictions(candidate: dict, voltage: np.ndarray, log10_c: np.ndarray, seeds: list) -> np.ndarray:
    """(arms, seeds, 600)。状態は h・seed・刺激だけで決まる。"""
    kind, n_nodes = STRUCTURES[candidate["structure"]]
    out = []
    for seed in seeds:
        states = readout_states(kind, n_nodes, candidate["params"], seed, ALL_C)
        out.append(readout_predictions(states, voltage, log10_c, arm_betas(candidate["beta"])))
    return np.stack(out, axis=1)


def reference_predictions(voltage: np.ndarray, log10_c: np.ndarray) -> dict:
    """対照の予測 (600,)。平均波形は、各濃度の基準補正した個体平均を作ってから等しい重みで平均する。"""
    means = vm.concentration_means(voltage, log10_c)
    return dict(zero=np.zeros(600), train4_mean=np.mean([means[c] for c in TRAIN_C], axis=0),
                adjacent_mean=(means[-8.0] + means[-6.0]) / 2)


def prediction_similarity(candidates: list, predictions: np.ndarray, references: dict) -> pd.DataFrame:
    """補助の記述：seed 平均の予測と平均波形との窓 W での RMS の差と相関（10⁻⁷ を使わない。判定には使わない）。"""
    rows = []
    for k, c in enumerate(candidates):
        for a, arm in enumerate(ARMS):
            mean = predictions[k, a].mean(0)
            row = dict(series=c["series"], structure=c["structure"], arm=arm)
            for name in ("train4_mean", "adjacent_mean"):
                ref = references[name]
                row[f"rms_diff_{name}"] = float(np.sqrt(vm.squared_error(mean, ref, 0.0)))
                row[f"corr_{name}"] = float(np.corrcoef(mean[vm.WINDOW], ref[vm.WINDOW])[0, 1])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 10⁻⁷ の読み込みと採点
def load_test() -> np.ndarray:
    """10⁻⁷ の 16 記録 (16, 600)。hash を照合してから読む。"""
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "test"].reset_index(drop=True)
    check_source_hashes(recordings)
    voltage, _, log10_c = data.load_traces(recordings)
    if len(log10_c) != N_TEST_RECORDS or not (log10_c == TEST_C).all():
        raise ValueError(f"test が 10⁻⁷ の {N_TEST_RECORDS} 記録でない: {sorted(set(log10_c.tolist()))}、{len(log10_c)}")
    return voltage


def test_target(test_voltage: np.ndarray, a_floor: float) -> tuple:
    """y′₋₇ (600,) と d₋₇ = max(RMS_W(y′₋₇), a_floor)（a_floor は凍結値。10⁻⁷ から計算し直さない）。"""
    target = vm.baseline_correct(test_voltage).mean(0)
    return target, float(vm.denominator(target, a_floor))


def score(prediction: np.ndarray, target: np.ndarray, d: float) -> dict:
    e = float(vm.squared_error(prediction, target, 0.0))
    return dict(nrmse=float(np.sqrt(e) / d), m0=e, e_stim=float(vm.squared_error(prediction, target, 0.0, vm.STIM)),
                e_post=float(vm.squared_error(prediction, target, 0.0, vm.POST)), e_pre=float(vm.squared_error(prediction, target, 0.0, vm.PRE)))


def seed_scores(candidates: list, predictions: np.ndarray, seeds: list, target: np.ndarray, d: float) -> pd.DataFrame:
    rows = []
    for k, c in enumerate(candidates):
        for a, (arm, factor) in enumerate(ARMS.items()):
            for i, seed in enumerate(seeds):
                rows.append(dict(series=c["series"], structure=c["structure"], arm=arm, beta=c["beta"] * factor, seed=seed,
                                 **score(predictions[k, a, i], target, d)))
    return pd.DataFrame(rows)


def reference_scores(references: dict, target: np.ndarray, d: float) -> pd.DataFrame:
    return pd.DataFrame([dict(reference=name, **score(references[name], target, d)) for name in REFERENCES])


def candidate_scores(per_seed: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """候補 × 腕：J₋₇（seed 平均）、seed の最小〜最大、M0・区間の誤差の平均、対照との差 J₋₇ − 対照の N0。"""
    g = per_seed.groupby(["series", "structure", "arm"], sort=False)
    table = g.agg(beta=("beta", "first"), j=("nrmse", "mean"), nrmse_min=("nrmse", "min"), nrmse_max=("nrmse", "max"), m0=("m0", "mean"),
                  e_stim=("e_stim", "mean"), e_post=("e_post", "mean"), e_pre=("e_pre", "mean"), n_seeds=("seed", "size")).reset_index()
    for name, value in zip(refs.reference, refs.nrmse):
        table[f"j_minus_{name}"] = table.j - value
    return table


def control_cases(scores: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """軸 1：対照ごと・腕ごとに、J₋₇ が対照より小さい・大きい・同値の候補の数と場合の名前。"""
    rows = []
    for name, value in zip(refs.reference, refs.nrmse):
        for arm, g in scores.groupby("arm", sort=False):
            n_smaller, n_larger, n_equal = int((g.j < value).sum()), int((g.j > value).sum()), int((g.j == value).sum())
            if n_equal:
                case = "同値を含む"
            elif n_smaller == len(g):
                case = "全候補で小さい"
            elif n_larger == len(g):
                case = "全候補で大きい"
            else:
                case = "候補によって分かれる"
            rows.append(dict(reference=name, arm=arm, reference_nrmse=value, n_smaller=n_smaller, n_larger=n_larger, n_equal=n_equal, case=case))
    return pd.DataFrame(rows)


def structure_diffs(per_seed: pd.DataFrame) -> pd.DataFrame:
    """同じ範囲の a − b（腕ごと）。J₋₇ の差、両候補の seed の最小〜最大、seed ごとの差の符号の数（記述だけ）。"""
    rows = []
    for (series, arm), g in per_seed.groupby(["series", "arm"], sort=False):
        for a, b in COMPARISONS:
            va = g[g.structure == a].sort_values("seed").nrmse.to_numpy()
            vb = g[g.structure == b].sort_values("seed").nrmse.to_numpy()
            diff = va - vb
            rows.append(dict(series=series, arm=arm, comparison=f"{a} − {b}", j_diff=va.mean() - vb.mean(), a_min=va.min(), a_max=va.max(),
                             b_min=vb.min(), b_max=vb.max(), n_seed_negative=int((diff < 0).sum()), n_seed_positive=int((diff > 0).sum()),
                             n_seed_equal=int((diff == 0).sum())))
    return pd.DataFrame(rows)


def sign_agreement(scores: pd.DataFrame, candidates: list, rescore: pd.DataFrame) -> pd.DataFrame:
    """J₋₇ の差（β 主）の符号と、4 濃度 LOCO の差（選択用・診断用 seed）の符号を並べる（解釈は付けない）。"""
    main = scores[scores.arm == "main"].set_index(["series", "structure"]).j
    select = {(c["series"], c["structure"]): c["j"] for c in candidates}
    rep = rescore[rescore.rank_select == 1].set_index(["series", "structure"])
    for c in candidates:
        r = rep.loc[(c["series"], c["structure"])]
        if (int(r.rep), r.method, int(r.trial)) != (c["rep"], c["method"], c["trial"]):
            raise ValueError(f"再採点の代表候補が探索の代表候補と違う: {c['series']} {c['structure']}")
    rows = []
    for series in SERIES_ORDER:
        for a, b in COMPARISONS:
            rows.append(dict(series=series, comparison=f"{a} − {b}",
                             sign_minus7=int(np.sign(main[(series, a)] - main[(series, b)])),
                             sign_loco_select=int(np.sign(select[(series, a)] - select[(series, b)])),
                             sign_loco_rescore=int(np.sign(rep.j_rescore[(series, a)] - rep.j_rescore[(series, b)]))))
    return pd.DataFrame(rows)


def target_summary(target: np.ndarray, d: float, a_floor: float, voltage: np.ndarray, log10_c: np.ndarray, n_records: int) -> pd.DataFrame:
    means = vm.concentration_means(voltage, log10_c)
    rms = float(vm.response_rms(target))
    return pd.DataFrame([dict(n_records=n_records, rms_minus7=rms, d_minus7=d, a_floor=a_floor, floor_applied=rms < a_floor,
                              **{f"rms_train_c{int(c)}": float(vm.response_rms(means[c])) for c in TRAIN_C})])


# ---------------------------------------------------------------- 図・報告
def figure(path: str, candidates: list, predictions: np.ndarray, references: dict, test_voltage: np.ndarray) -> None:
    """観測（個体の薄い線と平均）、各候補の予測（β 主、seed 5 本の薄い線と平均）、対照。並びは範囲 × 構造で固定。"""
    t = np.arange(600) / vm.FS
    observed = vm.baseline_correct(test_voltage)
    fig, axes = plt.subplots(len(SERIES_ORDER), len(STRUCTURE_ORDER), figsize=(18, 6.5), sharex=True, sharey=True)
    for k, c in enumerate(candidates):
        ax = axes[SERIES_ORDER.index(c["series"]), STRUCTURE_ORDER.index(c["structure"])]
        ax.plot(t, observed.T, color="0.75", lw=0.5)
        ax.plot(t, observed.mean(0), color="k", lw=1.5, label="observed mean")
        ax.plot(t, predictions[k, 0].T, color="C0", lw=0.6, alpha=0.4)
        ax.plot(t, predictions[k, 0].mean(0), color="C0", lw=1.5, label="model (β*)")
        ax.plot(t, references["train4_mean"], color="C2", lw=1, ls="--", label="train4 mean")
        ax.plot(t, references["adjacent_mean"], color="C3", lw=1, ls=":", label="adjacent mean")
        ax.axhline(0, color="0.5", lw=0.5)
        ax.axvspan(10, 20, color="0.92", zorder=0)
        ax.set_title(f"{c['series']} {c['structure']}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("V change (%ΔF/F0)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(r"$10^{-7}$: observed vs. predictions (baseline-corrected)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(out: str, search_folder: str, tables: dict) -> None:
    lines = ["# V の探索の代表候補の 10⁻⁷ での追加評価（表だけ）", "",
             f"- 探索：{search_folder}。計画：docs/v_final_eval_plan.md 第 3 版。行列 seed：最終評価用 20261114〜20261118。",
             "- 10⁻⁷ は今回の探索・指標の設計・再採点に使っていないが、旧研究で評価済みの既知のデータ。既知データでの整合確認で、独立なテストではない。",
             "- β の腕：main = β*、sensitivity = β* × 4/3（学習記録数の増加に伴う正則化尺度の違いを確認する事前固定の感度条件。train4 での最適な β の推定・保証ではない）。",
             "- seed の最小〜最大は 5 つの行列による変動の記述で、差の有無の判定には使わない。",
             "- この評価から、リザバーの必要性は判断できない（リザバーを使わないモデルは評価していない）。", ""]
    for name, t in tables.items():
        lines += [f"## {name}", "", "```", t.to_string(), "```", ""]
    lines += ["## 過去の診断の記録（判定・誤差棒には使わない）", "",
              "- 再採点（000239_v_search_rescore）：選択用 → 診断用の行列 seed で、4 濃度 LOCO の J_N は 100 候補の平均 +0.031（範囲 0.008〜0.076）変わった。",
              "  別の候補群・4 濃度 LOCO の記述値。", ""]
    open(os.path.join(out, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def code_hashes() -> dict:
    return {f: file_sha256(f) for f in CODE_FILES}


# ---------------------------------------------------------------- 実行
def predict_then_score(out: str, candidates: list, voltage: np.ndarray, log10_c: np.ndarray, seeds: list, a_floor: float,
                       rescore: pd.DataFrame, load_test_fn) -> dict:
    """予測を保存して sha256 を記録してから、load_test_fn() で 10⁻⁷ を読み込んで採点する。返り値は表の dict。"""
    predictions = np.stack([candidate_predictions(c, voltage, log10_c, seeds) for c in candidates])
    references = reference_predictions(voltage, log10_c)
    path = os.path.join(out, "predictions.npz")
    np.savez_compressed(path, predictions=predictions, seeds=np.array(seeds), arms=np.array(list(ARMS)),
                        candidates=np.array([f"{c['series']} {c['structure']}" for c in candidates]),
                        **{f"reference_{k}": v for k, v in references.items()})
    config_path = os.path.join(out, "config.json")
    config = json.load(open(config_path))
    config.update(predictions_sha256=file_sha256(path), predictions_saved=datetime.now(JST).isoformat(timespec="seconds"))
    json.dump(config, open(config_path, "w"), indent=1, ensure_ascii=False)

    test_voltage = load_test_fn()
    config.update(test_loaded=datetime.now(JST).isoformat(timespec="seconds"))
    json.dump(config, open(config_path, "w"), indent=1, ensure_ascii=False)
    target, d = test_target(test_voltage, a_floor)
    per_seed = seed_scores(candidates, predictions, seeds, target, d)
    refs = reference_scores(references, target, d)
    scores = candidate_scores(per_seed, refs)
    tables = dict(target=target_summary(target, d, a_floor, voltage, log10_c, len(test_voltage)), scores=scores, references=refs,
                  control_cases=control_cases(scores, refs), structure_diffs=structure_diffs(per_seed),
                  sign_agreement=sign_agreement(scores, candidates, rescore),
                  prediction_similarity=prediction_similarity(candidates, predictions, references))
    per_seed.to_csv(os.path.join(out, "scores_seed.csv"), index=False)
    for name, t in tables.items():
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    figure(os.path.join(out, "predictions_minus7.png"), candidates, predictions, references, test_voltage)
    return tables


def candidate_table(candidates: list) -> pd.DataFrame:
    return pd.DataFrame([dict(series=c["series"], structure=c["structure"], rep=c["rep"], method=c["method"], trial=c["trial"], j=c["j"],
                              beta=c["beta"], beta_sensitivity=c["beta"] * ARMS["sensitivity"], params=json.dumps(c["params"])) for c in candidates])


def watch_source_opens() -> list:
    """data/source の下で開かれたファイルの一覧（Python の open の監査イベント）。check で 10⁻⁷ を読んでいないことの記録に使う。"""
    opened = []

    def hook(event, args):
        if event == "open" and isinstance(args[0], str) and "data/source" in args[0]:
            opened.append(os.path.normpath(args[0]))
    sys.addaudithook(hook)
    return opened


def test_files() -> set:
    table = pd.read_csv("data/recordings.csv")
    test = table[table.role == "test"]
    return {os.path.normpath(p) for p in set(test.v_file) | set(test.ca_file)}


def check_not_opened(opened: list, forbidden: set) -> list:
    """監査で記録したパスに禁止対象（10⁻⁷ のファイル）があれば止まる。返り値は開かれた禁止対象（空）。"""
    hit = sorted(set(opened) & {os.path.normpath(p) for p in forbidden})
    if hit:
        raise ValueError(f"check で 10⁻⁷ のファイルが開かれた: {hit}")
    return hit


def search_hash_table(search_folder: str, plan: dict) -> pd.DataFrame:
    """探索フォルダの code_sha256.csv の各ファイルと、primary_metric.json の写しの照合（load_plan と同じ照合を表にする）。"""
    saved = pd.read_csv(os.path.join(search_folder, "code_sha256.csv"))
    rows = [dict(file=f, recorded=h, current=file_sha256(f)) for f, h in zip(saved.file, saved.sha256)]
    metric = os.path.join(search_folder, "primary_metric.json")
    rows.append(dict(file=metric, recorded=plan["primary_metric_sha256"], current=file_sha256(metric)))
    table = pd.DataFrame(rows)
    table["match"] = table.recorded == table.current
    return table


def main_check(search_folder: str) -> None:
    opened = watch_source_opens()
    started = datetime.now(JST).isoformat(timespec="seconds")
    plan, seeds, voltage, log10_c, candidates, reproduction = precheck(search_folder)
    a_floor_recomputed = vm.a_floor_from(voltage, log10_c)
    hashes = search_hash_table(search_folder, plan)
    read_test = check_not_opened(opened, test_files())
    with run_folder("v_final_eval_check", f"10⁻⁷ の追加評価の事前の確認（10⁻⁷ は読まない。{search_folder}）") as out:
        reproduction.to_csv(os.path.join(out, "reproduction.csv"), index=False)
        candidate_table(candidates).to_csv(os.path.join(out, "candidates.csv"), index=False)
        hashes.to_csv(os.path.join(out, "search_hashes.csv"), index=False)
        pd.DataFrame(dict(file=sorted(set(opened)))).to_csv(os.path.join(out, "source_files_opened.csv"), index=False)
        json.dump(dict(search_folder=search_folder, started=started, final_evaluation_seeds=seeds,
                       beta_grid_sha256=plan["beta_grid_sha256"], n_hash_files=len(hashes), n_hash_mismatch=int((~hashes.match).sum()),
                       a_floor_frozen=plan["a_floor"], a_floor_recomputed=a_floor_recomputed, a_floor_equal=a_floor_recomputed == plan["a_floor"],
                       arms=ARMS, repro_rtol=REPRO_RTOL, max_rel_diff=float(reproduction.rel_diff.max()),
                       n_source_files_opened=len(set(opened)), n_test_files_opened=len(read_test), n_test_files=len(test_files()),
                       code_sha256=code_hashes()),
                  open(os.path.join(out, "checks.json"), "w"), indent=1, ensure_ascii=False)
        print(out)


def main_evaluate(search_folder: str, rescore_folder: str, manifest: str, manifest_sha256: str) -> None:
    check_manifest(manifest, manifest_sha256)
    plan, seeds, voltage, log10_c, candidates, reproduction = precheck(search_folder)
    rescore = pd.read_csv(os.path.join(rescore_folder, "rescore.csv"), float_precision="round_trip")
    with run_folder("v_final_eval", f"V の探索の代表候補の 10⁻⁷ での追加評価（{search_folder}）") as out:
        reproduction.to_csv(os.path.join(out, "reproduction.csv"), index=False)
        candidate_table(candidates).to_csv(os.path.join(out, "candidates.csv"), index=False)
        json.dump(dict(search_folder=search_folder, rescore_folder=rescore_folder, manifest=manifest, manifest_sha256=manifest_sha256,
                       final_evaluation_seeds=seeds, a_floor=plan["a_floor"], arms=ARMS, references=REFERENCES, repro_rtol=REPRO_RTOL,
                       max_rel_diff=float(reproduction.rel_diff.max()), code_sha256=code_hashes()),
                  open(os.path.join(out, "config.json"), "w"), indent=1, ensure_ascii=False)
        tables = predict_then_score(out, candidates, voltage, log10_c, seeds, plan["a_floor"], rescore, load_test)
        write_report(out, search_folder, tables)
        print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    p_check = sub.add_parser("check")
    p_check.add_argument("search_folder")
    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("search_folder")
    p_eval.add_argument("--rescore", required=True)
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    if args.stage == "check":
        main_check(args.search_folder)
    else:
        main_evaluate(args.search_folder, args.rescore, args.manifest, args.manifest_sha256)
