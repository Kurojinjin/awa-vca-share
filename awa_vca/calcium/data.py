"""段階 0.5（事前感度解析）の入力：外側学習の Ca の列と、凍結した V̂（docs/ca_record_cv_plan.md 6.2.1 節）。

- Ca を読むのは read_outer_train_calcium だけ。外側学習 48 ペアの Ca の列だけを usecols で読み、外側評価のペアの ID・列は、読む前に止める。
  外側評価側の記録数 n_c^E（分割表から決まる件数）は evaluation_counts が分割表だけから数える（Ca は読まない）。
- 読んだ全記録で、フレーム 180〜199 の平均が 1（許容 1e-3、計画 第 3.4 版）でなければ止める。止める条件はこれだけ。
  前後に 1・2 フレームずらした窓（178〜197・179〜198・181〜200・182〜201）のずれも計算して記録する（止めない）。
  1 フレームのずらしは 19/20 フレームを共有するので、許容 1e-3 でも確実には止まらない（計画 2 節の限界）。F/F0 → %ΔF/F0 = (y − 1)·100 に直すだけで、基線の再補正はしない。
- 凍結 V̂（frozen/predictions.npz の腕 A、(5 濃度, 600) %ΔF/F0）は、freeze_manifest.json の sha256 と照合してから読む。違えば止める。
配列：Ca records (records, 600) %ΔF/F0、log10_c (records,)、V̂ (5, 600)。
"""
import json
import os

import numpy as np
import pandas as pd

from awa_vca.base import data
from awa_vca.record_cv import data as rd

BASELINE_WINDOWS = {"180_199": slice(180, 200), "178_197": slice(178, 198), "179_198": slice(179, 199), "181_200": slice(181, 201),
                    "182_201": slice(182, 202)}
BASELINE_MAIN = "180_199"
BASELINE_TOLERANCE = 1e-3
N_CONCENTRATIONS = 5


# ---------------------------------------------------------------- Ca（外側学習の列だけ）
def baseline_deviations(raw: np.ndarray) -> dict:
    """raw (records, 600) F/F0 → {窓の名前: |窓の平均 − 1| (records,)}（F/F0 の単位）。"""
    return {name: np.abs(raw[:, window].mean(axis=1) - 1.0) for name, window in BASELINE_WINDOWS.items()}


def baseline_status(deviations: dict) -> dict:
    """baseline_deviations の返り値 → 検査の結果（止めない）。within_tolerance：180〜199 の全記録が許容以内（止める条件はこれだけ）。
    closest_window：180〜199 のずれの最大が、ずらした窓のずれの最大以下（記録だけ）。max_<窓>：各窓のずれの最大。"""
    main = deviations[BASELINE_MAIN]
    return dict(within_tolerance=bool((main <= BASELINE_TOLERANCE).all()),
                closest_window=bool(all(main.max() <= shifted.max() for shifted in deviations.values())),
                **{f"max_{name}": float(values.max()) for name, values in deviations.items()}, median_180_199=float(np.median(main)))


def check_baseline(raw: np.ndarray, ids: list) -> dict:
    """raw (records, 600) F/F0：フレーム 180〜199 の平均が 1 から BASELINE_TOLERANCE 以内でなければ止める（止める条件はこれだけ）。
    ずらした窓のずれは記録として返すだけで、止めない。返り値：baseline_deviations。"""
    deviations = baseline_deviations(raw)
    deviation = deviations[BASELINE_MAIN]
    if (deviation > BASELINE_TOLERANCE).any():
        worst = int(np.argmax(deviation))
        raise ValueError(f"フレーム 180〜199 の平均が 1 でない記録がある: {ids[worst]}（差 {deviation[worst]:.3e}）ほか {int((deviation > BASELINE_TOLERANCE).sum())} 件")
    return deviations


def read_calcium_raw(pairs: pd.DataFrame, ids: list, allowed: list, forbidden: list) -> tuple:
    """ids の Ca の列だけを usecols で読む（F/F0 のまま、正規化の検査はしない）。ids が allowed の部分集合でなければ、読む前に止まる。
    forbidden の Ca の列を 1 つでも含めば止まる。返り値：raw (len(ids), 600) F/F0、log10_c (len(ids),)、読んだ列 {file: [列]}。"""
    outside = sorted(set(ids) - set(allowed))
    if outside:
        raise ValueError(f"外側学習でないペアの Ca は読まない: {outside[:3]} ほか {len(outside)} 件")
    rows = pairs.set_index("recording_id")
    wanted = rows.loc[ids]
    columns = {path: sorted({int(c) for c in group.ca_column}) for path, group in wanted.groupby("ca_file")}
    banned = {(row.ca_file, int(row.ca_column)) for row in rows.loc[forbidden].itertuples()}
    if any((path, c) in banned for path, cols in columns.items() for c in cols):
        raise ValueError("外側評価のペアの Ca の列を読もうとした")
    frames = {}
    for path, cols in columns.items():
        frame = pd.read_csv(path, header=None, usecols=cols)
        if frame.shape[0] != data.N_FRAMES or not np.isfinite(frame.values).all():
            raise ValueError(f"{path} の列 {cols}：フレーム数 {frame.shape[0]} か非有限値")
        frames[path] = frame
    raw = np.array([frames[path][int(col)].to_numpy(float) for path, col in zip(wanted.ca_file, wanted.ca_column)])
    return raw, wanted.log10_concentration.to_numpy(float), columns


def outer_train_baseline_status(pairs: pd.DataFrame, split: pd.DataFrame) -> dict:
    """外側学習 48 ペアの Ca の正規化の検査の結果（止めない。全 fold の事前検査用）。"""
    ids = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    forbidden = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    raw, _, _ = read_calcium_raw(pairs, ids, ids, forbidden)
    return baseline_status(baseline_deviations(raw))


def read_calcium(pairs: pd.DataFrame, ids: list, allowed: list, forbidden: list) -> tuple:
    """ids の Ca の列だけを usecols で読む。ids が allowed の部分集合でなければ、読む前に止まる。forbidden の Ca の列を 1 つでも含めば止まる。

    返り値：y (len(ids), 600) %ΔF/F0 = (F/F0 − 1)·100（ids の順）、log10_c (len(ids),)、読んだ列 {file: [列]}、
    基線のずれ {窓の名前: (len(ids),)}（F/F0 の単位）。
    """
    raw, log10_c, columns = read_calcium_raw(pairs, ids, allowed, forbidden)
    baseline = check_baseline(raw, list(ids))
    return data.to_percent(raw), log10_c, columns, baseline


def read_outer_train_calcium(pairs: pd.DataFrame, split: pd.DataFrame) -> dict:
    """外側学習 48 ペアの Ca を読む（select_split の返り値 split を使う）。返り値：ids（昇順）、records (48, 600)、log10_c (48,)、columns。"""
    ids = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    forbidden = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    records, log10_c, columns, baseline = read_calcium(pairs, ids, ids, forbidden)
    return dict(ids=ids, records=records, log10_c=log10_c, columns=columns, baseline=baseline)


def evaluation_counts(pairs: pd.DataFrame, split: pd.DataFrame, concentrations: list) -> np.ndarray:
    """n_c^E (C,)：外側評価ペアの濃度ごとの数。分割表と対応表の濃度だけから数える（Ca は読まない）。"""
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    log10_c = pairs.set_index("recording_id").loc[evaluation].log10_concentration.to_numpy(float)
    return np.array([int(np.sum(log10_c == c)) for c in concentrations])


# ---------------------------------------------------------------- 凍結 V̂
def score_folders(fold_1_1: str, score_index: str, folds: list) -> dict:
    """{(split_set, outer_fold): 採点フォルダ}。fold 1-1 は fold_1_1、他は score_index.json から。folds の全部が揃わなければ止める。"""
    with open(score_index) as f:
        index = json.load(f)
    folders = {(1, 1): fold_1_1}
    for key, row in index["folds"].items():
        if row["returncode"] != 0:
            raise ValueError(f"採点が正常に終わっていない fold: {key}")
        s, f = (int(x) for x in key.split("-"))
        folders[(s, f)] = row["score_folder"]
    if sorted(folders) != sorted(folds):
        raise ValueError(f"fold の一覧が違う: {sorted(folders)}")
    return folders


def checked_frozen(refit_folder: str, name: str) -> str:
    """frozen/<name> の sha256 を freeze_manifest.json と照合して、パスを返す。違えば止める。"""
    with open(os.path.join(refit_folder, "freeze_manifest.json")) as f:
        manifest = json.load(f)
    path = os.path.join(refit_folder, "frozen", name)
    if data.file_sha256(path) != manifest["files"][f"frozen/{name}"]:
        raise ValueError(f"凍結のファイルが manifest と違う: {path}")
    return path


def frozen_voltage(score_folder: str, split_set: int, outer_fold: int, arm: str, concentrations: list) -> dict:
    """採点フォルダ → meta.json の refit_folder・config_path → 凍結の予測（sha256 照合済み）の腕 arm。

    config の分割・濃度が (split_set, outer_fold)・concentrations と違えば止める。返り値：v_hat (5, 600) %ΔF/F0、path、sha256、refit_folder。
    """
    with open(os.path.join(score_folder, "meta.json")) as f:
        meta = json.load(f)
    with open(meta["config_path"]) as f:
        cfg = json.load(f)
    if (cfg["split"]["split_set"], cfg["split"]["outer_fold"]) != (split_set, outer_fold):
        raise ValueError(f"{score_folder}: config の分割が ({split_set}, {outer_fold}) と違う")
    if cfg["log10_concentrations"] != concentrations:
        raise ValueError(f"{score_folder}: 濃度の並びが違う {cfg['log10_concentrations']}")
    path = checked_frozen(meta["refit_folder"], "predictions.npz")
    with np.load(path) as z:
        v_hat = z[arm]
    if v_hat.shape != (N_CONCENTRATIONS, data.N_FRAMES) or not np.isfinite(v_hat).all():
        raise ValueError(f"{path}: 腕 {arm} の形が (5, 600) でないか非有限値がある: {v_hat.shape}")
    return dict(v_hat=v_hat, path=path, sha256=data.file_sha256(path), refit_folder=meta["refit_folder"])
