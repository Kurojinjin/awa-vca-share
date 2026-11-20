"""記録の読み込みと刺激。読むのは data/recordings.csv に載った行だけ（フォルダにある他のデータは読まない）。

公開 CSV は取得時の生蛍光ではなく、著者が前処理した F/F0 の個体別時系列（V は SSA 褪色補正済み、Ca は補正なし）。
CSV の形：行 = フレーム（600 行、20 Hz）、列 = 個体。V と Ca は同じ列番号で対応する（data/build_recordings.py）。
この版では観測を %ΔF/F0 = (F/F0 − 1)·100 に直すだけで、他の前処理はしない。
"""
import hashlib

import numpy as np
import pandas as pd

FS = 20.0                  # フレーム / s
N_FRAMES = 600             # 0〜30 s
STIM_FIRST, STIM_LAST = 200, 399   # 刺激のフレーム（両端を含む）。名目の 10.00〜19.95 s

RECORDING_COLUMNS = ["recording_id", "log10_concentration", "role", "v_file", "v_column", "ca_file", "ca_column", "n_frames", "dt_s"]


def time_axis() -> np.ndarray:
    """時刻 (N_FRAMES,) [s]。フレーム k ↔ t = k / FS。"""
    return np.arange(N_FRAMES) / FS


def stimulus(log10_c: float) -> np.ndarray:
    """刺激 u (N_FRAMES,)：u[k] = (log10 c + 10) · 1[STIM_FIRST ≤ k ≤ STIM_LAST]。

    濃度の符号化 log10 c + 10 は旧版と同じ（10⁻⁹ → 1、10⁻⁵ → 5）。
    """
    if not np.isfinite(log10_c):
        raise ValueError(f"刺激は有限の濃度だけ: {log10_c}")
    u = np.zeros(N_FRAMES)
    u[STIM_FIRST:STIM_LAST + 1] = float(log10_c) + 10.0
    return u


def load_recordings(path: str, roles: tuple = ("train", "test")) -> pd.DataFrame:
    """記録の対応表を読み、列・割当・系列長を確かめる。roles は許す role（既定は学習・評価の train と test だけ）。"""
    table = pd.read_csv(path)
    missing = [c for c in RECORDING_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: 必須の列が無い {missing}")
    if not table.recording_id.is_unique:
        raise ValueError(f"{path}: recording_id が重複している")
    if not table.role.isin(roles).all():
        raise ValueError(f"{path}: role は {list(roles)} だけ: {sorted(set(table.role))}")
    if not ((table.n_frames == N_FRAMES) & np.isclose(table.dt_s, 1 / FS)).all():
        raise ValueError(f"{path}: 系列長 {N_FRAMES}・dt {1 / FS} s でない行がある")
    return table


def load_fig5_recordings(path: str, role: str) -> pd.DataFrame:
    """Fig5AB の対応表（data/fig5_recordings.csv か fig5_no_stimulus.csv）を読む。role は transfer か no_stimulus。

    log10_concentration：transfer は有限、no_stimulus（濃度 0）は空欄（NaN）。
    濃度 0 に刺激 u = log10 c + 10 は定義されないので、数値を入れず、stimulus に渡すと止まる。
    """
    if role not in ("transfer", "no_stimulus"):
        raise ValueError(f"role は transfer か no_stimulus: {role!r}")
    table = load_recordings(path, roles=(role,))
    n_finite = int(np.isfinite(table.log10_concentration).sum())
    if n_finite != (len(table) if role == "transfer" else 0):
        raise ValueError(f"{path}: log10_concentration は transfer で有限、no_stimulus で空欄")
    return table


def to_percent(f_over_f0: np.ndarray) -> np.ndarray:
    """F/F0 → %ΔF/F0。"""
    return (f_over_f0 - 1.0) * 100.0


def _read_csv_file(path: str) -> np.ndarray:
    """CSV (frames, individuals) → (individuals, frames)。"""
    values = pd.read_csv(path, header=None).values.T.astype(float)
    if values.shape[1] != N_FRAMES:
        raise ValueError(f"{path}: フレーム数 {values.shape[1]} ≠ {N_FRAMES}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: 有限でない値がある")
    return values


def load_traces(recordings: pd.DataFrame) -> tuple:
    """対応表の行の順に、観測を返す。

    返り値：voltage (recordings, N_FRAMES) %ΔF/F0、calcium (recordings, N_FRAMES) %ΔF/F0、log10_c (recordings,)
    """
    files = {}
    for path in set(recordings.v_file) | set(recordings.ca_file):
        files[path] = _read_csv_file(path)
    for v_file, ca_file in set(zip(recordings.v_file, recordings.ca_file)):
        if files[v_file].shape != files[ca_file].shape:
            raise ValueError(f"V と Ca の個体数が違う: {v_file} {files[v_file].shape}, {ca_file} {files[ca_file].shape}")

    voltage = np.array([files[f][j] for f, j in zip(recordings.v_file, recordings.v_column)])
    calcium = np.array([files[f][j] for f, j in zip(recordings.ca_file, recordings.ca_column)])
    log10_c = recordings.log10_concentration.to_numpy(float)
    return to_percent(voltage), to_percent(calcium), log10_c


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
