"""Fig5AB の N2 の当てはめ直し（docs/fig5_coupled_plan.md）の入力：記録の読み込み・分割の選び方・fold のデータ・判定の入力。

違いはデータだけで、モデル・当てはめ・採点は Fig1D のもの（coupled_search.py・coupled_judgment.py）をそのまま使う。
- load：data/fig5_refit_recordings.csv（role = refit の 117 記録）。読む前に、元ファイルの sha256 を data/source_manifest.csv と照合する。
  V′・Ca′ (117, 600) %ΔF/F0 = 記録ごとに刺激前（フレーム 0〜199）の平均を引いたもの（v_ca_record_covariation.load と同じ）。
- select_split：Fig1D の record_cv_data.select_split は 48・16 を決め打ちで検査するので使えない。外側学習 + 外側評価 = 117（濃度ごとの数が計画と同じ）、重複なし、
  評価側の inner_fold は空、学習側は 1〜3 を確かめる。fold ごとに外側学習 85〜90・外側評価 27〜32 と大きさが違う。
- read_folds：{(split_set, outer_fold): coupled_search.fold_data}。
- read_inputs：coupled_judgment.read_inputs と同じ計算（データだけ Fig5AB）。保存した評価平均・分母・ρ と合わなければ止める。
"""
import numpy as np
import pandas as pd

import coupled_judgment as cj
import coupled_search as cs
import v_ca_record_covariation as covariation
from awa_vca import data
from awa_vca import record_cv_objective as ro
from awa_vca.record_cv_data import N_INNER, OUTER_EVAL, OUTER_TRAIN, load_splits
from beta_scale_check import ALL_C, FOUR_INDEX
from concentration_weight_check import FOUR, spread
from fig5_record_cv_splits import EXPECTED_COUNTS

SOURCE_MANIFEST = "data/source_manifest.csv"
DIFFERENCES = [
    "- データ：プロモーター（Fig1D は odr-10p、Fig5AB は gpa-4p）、記録数（64 と 117）、振幅（Fig5AB は V が 0.3〜0.6 倍、Ca が 0.5〜0.6 倍）、分割の seed。",
    "- 分割の余り：Fig1D は記録数が 4・3 で割り切れて余りが出ない。Fig5AB は割り切れず、余りを先頭の fold から 1 本ずつ配る。fold の大きさ（外側学習 85〜90・外側評価 27〜32）と濃度の内訳が fold で少し違う。",
    "- β：1e-4 は Fig1D の split_set 1 で決めた値で、Fig5AB では選び直さずに流用する（E の倍率 2.0、τ_K なども同じ）。",
    "- 10⁻⁹ の関門：閾値 √(σ_9²/m_9) の m_9（評価側の 10⁻⁹ の記録数）が Fig1D は 2、Fig5AB は 4〜5。同じ規則でも Fig5AB の閾値は小さく（σ_9 が同じなら約 0.65 倍）、関門が厳しい。",
    "- 評価平均の記録数：Fig5AB は 1 fold あたり約 29 本で、Fig1D の 16 本より揺れが小さい。",
    "- 対象：r = 3 の 5 モデル（main・oneway・kq_zero・g5・direct）だけ。tandem・filter（H6）と r の感度は無い。",
    "- Fig5AB の役割：補助評価として手つかずに残すのをやめ、当てはめに使った（docs/ca_record_cv_plan.md）。結果の読みは「Fig1D と同じ向きに出た／出なかった」にとどめる。",
]


# ---------------------------------------------------------------- 記録（境界の検査はここ）
def check_source_hashes(recordings: pd.DataFrame) -> dict:
    """読む CSV の sha256 が保管台帳と一致するか。違う・台帳に無いなら止める。返り値：{path: sha256}。"""
    ledger = pd.read_csv(SOURCE_MANIFEST).set_index("path").sha256
    digests = {path: data.file_sha256(path) for path in sorted(set(recordings.v_file) | set(recordings.ca_file))}
    for path, digest in digests.items():
        if ledger.get(path) != digest:
            raise ValueError(f"{path}: sha256 が {SOURCE_MANIFEST} と一致しない")
    return digests


def load(path: str) -> tuple:
    """返り値：V′ (117, 600)、Ca′ (117, 600)、log10_c (117,)、recording_id のリスト（昇順）。covariation.load と同じ形。"""
    table = data.load_recordings(path, roles=("refit",)).sort_values("recording_id")
    counts = {int(c): int(n) for c, n in table.log10_concentration.value_counts().items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"{path}: 濃度ごとの記録数が計画と違う: {sorted(counts.items())}")
    check_source_hashes(table)
    voltage, calcium, log10_c = data.load_traces(table)
    v = voltage - voltage[:, covariation.PRE].mean(axis=1, keepdims=True)
    ca = calcium - calcium[:, covariation.PRE].mean(axis=1, keepdims=True)
    return v, ca, log10_c, table.recording_id.tolist()


# ---------------------------------------------------------------- 分割
def select_split(splits: pd.DataFrame, split_set: int, outer_fold: int) -> pd.DataFrame:
    """(split_set, outer_fold) の 117 行（pair_id の昇順）。外側学習 + 外側評価 = 117（濃度ごとの数が EXPECTED_COUNTS）、重複なし、
    評価側の inner_fold は空、学習側は 1〜3 を確かめる。"""
    rows = splits[(splits.split_set == split_set) & (splits.outer_fold == outer_fold)].sort_values("pair_id").reset_index(drop=True)
    train, evaluation = rows[rows.role == OUTER_TRAIN], rows[rows.role == OUTER_EVAL]
    counts = {int(c): int(n) for c, n in rows.log10_concentration.value_counts().items()}
    if len(train) + len(evaluation) != len(rows) or not rows.pair_id.is_unique or counts != EXPECTED_COUNTS:
        raise ValueError(f"split_set {split_set}・outer_fold {outer_fold}：外側学習 {len(train)} + 外側評価 {len(evaluation)} が {len(rows)} 行の重複なしの全記録でない: {counts}")
    if evaluation.inner_fold.notna().any() or sorted(train.inner_fold.dropna().unique()) != list(range(1, N_INNER + 1)) or train.inner_fold.isna().any():
        raise ValueError("inner_fold は外側学習の行だけにあり、1〜3 でなければならない")
    return rows


def fold_split(splits: pd.DataFrame, loaded: tuple, key: tuple) -> pd.DataFrame:
    """select_split + 分割表の濃度が読み込んだ記録の濃度と一致することの確認。"""
    rows = select_split(splits, *key)
    _, _, log10_c, ids = loaded
    index = {rid: i for i, rid in enumerate(ids)}
    if not np.array_equal(log10_c[[index[p] for p in rows.pair_id]], rows.log10_concentration.to_numpy(float)):
        raise ValueError(f"fold {key}：分割表の濃度が読み込んだ記録の濃度と違う")
    return rows


def check_config(config: dict) -> None:
    if config["stimulus_concentrations"] != ALL_C or config["train_concentrations"] != FOUR:
        raise ValueError("設定の濃度が beta_scale_check・concentration_weight_check と違う")


def read_folds(config: dict, keys: list) -> dict:
    """{(split_set, outer_fold): coupled_search.fold_data}。"""
    check_config(config)
    loaded, splits = load(config["recordings"]), load_splits(config["splits"])
    return {key: cs.fold_data(fold_split(splits, loaded, key), loaded, config) for key in keys}


# ---------------------------------------------------------------- 判定の入力
def read_inputs(run: dict) -> dict:
    """coupled_judgment.read_inputs と同じ計算（データ・分割表だけ Fig5AB）。fold ごとの学習平均の J（train_j_v・train_j_ca）、10⁻⁹ の関門の σ_9²・m_9、
    5 濃度の分母 d5、1 本抜き用の記録、fold のデータ（folds）。再計算した評価平均・分母・ρ が保存した値と違えば止める。"""
    config = run["config"]
    check_config(config)
    loaded, splits = load(config["recordings"]), load_splits(config["splits"])
    w2, w3 = config["denominators"]["w2_coefficient"], config["denominators"]["w3_ratio"]
    out = dict(train_j_v=[], train_j_ca=[], sigma2_9_v=[], sigma2_9_ca=[], m9=[], d5_v=[], d5_ca=[], records=[])
    folds = {}
    for f, key in enumerate(run["keys"]):
        split = fold_split(splits, loaded, key)
        fold = folds[key] = cs.fold_data(split, loaded, config)
        rec = cj.raw_records(split, loaded, fold["rho"])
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
    arrays = {name: np.array(value) for name, value in out.items() if name != "records"}
    return dict(arrays, records=out["records"], folds=folds)
