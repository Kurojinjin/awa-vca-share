"""記録単位 CV のテスト用の合成データ（実データは読まない）。tmp_path の中に、64 ペアの対応表・V の波形 CSV・分割表・候補集合・config を作る。

波形：F/F0 = 1 + 振幅(c) × 刺激中に立ち上がり刺激後に減衰する形 + 小さい雑音。V の列は濃度ごとに別ファイル（実データと同じ作り）。
Ca の CSV は作らない（読もうとすると止まる）。外側評価の列は、garbage_eval = True のとき数値でない文字列にする（読めば止まる）。
config：小さい上流（n = 8）、U = 4 点、U_D = 2 点、β 3 点、B_D 1 点、G_v 3 点、当てはめの max_nfev = 3。
"""
import json
import os

import numpy as np
import pandas as pd

from analyses.splits import fig1d as splits_script
from awa_vca.base import data
from awa_vca.record_cv import data as rd

SMALL_CANDIDATES = dict(
    beta_main=[1e-4, 1e-2, 1.0], beta_d=[1e-2], g_v=[0.05, 0.5, 5.0],
    two_stage=dict(n_upstream=8, n_voltage=8, n_total=16, density=0.5, spectral_radius=0.9, readout="xV のみ", n_features=8),
    delay=dict(max_lag=399, n_features=400))


def response(c: int, rng: np.random.Generator) -> np.ndarray:
    """F/F0 の波形 (600,)：刺激（200〜399）で立ち上がり、後で減衰する。"""
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, np.where(t < 400, 1 - np.exp(-(t - 200) / 40.0), np.exp(-(t - 400) / 60.0) * (1 - np.exp(-5.0))))
    return 1.0 + 0.004 * (c + 10) * shape + 0.0004 * rng.normal(size=600)


def write_recordings(folder: str, with_ca_columns: bool = True) -> str:
    """data/recordings.csv と同じ列の対応表を作る（波形は作らない）。V の列 = Ca の列。返り値：recordings.csv のパス。"""
    rows = []
    for c, n in rd.EXPECTED_COUNTS.items():
        for col in range(n):
            rows.append(dict(recording_id=f"Fig1D_N2_c{c}_col{col:02d}", panel="Fig1D", genotype="N2", promoter="odr-10p", animal_id="unknown",
                             log10_concentration=c, role="test" if c == -7 else "train", v_file=os.path.join(folder, f"v_{c}.csv"), v_column=col,
                             ca_file=os.path.join(folder, f"ca_{c}.csv"), ca_column=col, n_frames=600, dt_s=0.05))
    path = os.path.join(folder, "recordings.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_waveforms(folder: str, recordings_path: str, garbage: set) -> None:
    """V の波形 CSV（濃度ごと、行 = フレーム、列 = 個体）。garbage の recording_id の列は文字列にする。"""
    table = pd.read_csv(recordings_path)
    rng = np.random.default_rng(0)
    for c, group in table.groupby("log10_concentration"):
        columns = {}
        for row in group.itertuples():
            columns[row.v_column] = ["garbage"] * 600 if row.recording_id in garbage else response(int(c), rng)
        pd.DataFrame(columns).to_csv(os.path.join(folder, f"v_{int(c)}.csv"), header=False, index=False)


def small_config(folder: str, manifest_path: str) -> dict:
    return {
        "recordings": os.path.join(folder, "recordings.csv"),
        "validated_code": "results/2026-11-22/formal_numeric_checks/200843/code_sha256.csv",
        "record_cv": {"folder": os.path.join(folder, "record_cv"), "manifest_sha256": data.file_sha256(manifest_path)},
        "split": {"split_set": 1, "outer_fold": 1, "split_seed": splits_script.SPLIT_SEED_BASE + 1},
        "n_inner": 3,
        "log10_concentrations": [-9, -8, -7, -6, -5],
        "sobol": {"m": 2, "n_points": 4, "bounds": [0.01, 1.0], "upstream_seed": splits_script.UPSTREAM_SEED, "two_stage_seed": splits_script.TWO_STAGE_SEED,
                  "n_d_points": 2},
        "upstream": {"matrix_seed": 20261201, "n": 8, "density": 0.5, "spectral_radius": 0.9},
        "candidates": SMALL_CANDIDATES,
        "objective": {"w2_coefficient": 0.5, "w3_ratio": 100.0, "eps_abs": 1e-12, "eps_rel": 1e-9},
        "fit": {"ftol": 1e-8, "xtol": 1e-8, "gtol": 1e-6, "tol_opt": 1e-6, "max_nfev": 3,
                "continuation": {"ftol": None, "xtol": None, "gtol": 1e-6, "max_nfev": 3}},
        "d1_starts": ["D1-a", "D1-b", "D1-c"],
        "d2_starts": ["D2-a", "D2-b", "D2-c"],
        "processes": 1,
        "limit_seconds": 3600,
    }


def make_world(folder: str, garbage_eval: bool = True) -> str:
    """folder に合成データ一式と config を作り、config のパスを返す。分割表は split_set 1・外側 fold 1 の評価ペアを garbage にできる。"""
    os.makedirs(folder, exist_ok=True)
    recordings = write_recordings(folder)
    splits_script.create(os.path.join(folder, "record_cv"), recordings, 2, SMALL_CANDIDATES)
    splits = rd.load_splits(os.path.join(folder, "record_cv", "splits.csv"))
    garbage = set(rd.select_split(splits, 1, 1).query("role == 'outer_eval'").pair_id) if garbage_eval else set()
    write_waveforms(folder, recordings, garbage)
    cfg = small_config(folder, os.path.join(folder, "record_cv", "manifest.json"))
    path = os.path.join(folder, "config.json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    return path
