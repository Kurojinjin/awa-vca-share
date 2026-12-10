"""主成分の読み出しの部品：リザバーの状態、上位の主成分、内側 3 fold の J の曲線。

状態 X (5, 600, N)：5 濃度（ALL_C）の刺激で走らせた single_reservoir の状態。
主成分 F = X P_r：X (5·600, N) を中心化せずに特異値分解した上位 r 本。raw = F のまま、rms = 各成分を刺激だけの RMS で割る。観測は使わない。
inner_curve：外側学習 48 の内側 3 fold の J（4 濃度の 1/d²）の平均を、β の格子の点ごとに返す。
betas：β の格子（configs/record_cv_outer.json の beta_main）。import の時には読まない。
"""
import json

import numpy as np

from awa_vca.record_cv import objective as ro
from awa_vca.record_cv import scoring as rs
from awa_vca.reservoir import single_reservoir
from awa_vca.base.data import stimulus
from awa_vca.base.timebase import ALL_C, FOUR, FOUR_INDEX

DENSITY = 0.2
SPECTRAL_RADIUS = 0.9
BETA_CONFIG = "configs/record_cv_outer.json"


def betas() -> list:
    """β の格子（半桁刻みの 35 点）。"""
    with open(BETA_CONFIG) as f:
        return json.load(f)["candidates"]["beta_main"]


def reservoir_states(n: int, seed: int, alpha: float, input_scale: float) -> np.ndarray:
    """状態 X (5, 600, n)。"""
    m = single_reservoir.make_matrices(seed, n, DENSITY, SPECTRAL_RADIUS, input_scale)
    return np.array([single_reservoir.run(m, stimulus(c), alpha) for c in ALL_C])


def features(x: np.ndarray, r: int) -> dict:
    """X (5, 600, N) → {raw, rms: F (4, 600, r)}。P_r は中心化しない特異値分解の上位 r 本。"""
    _, _, vt = np.linalg.svd(x.reshape(-1, x.shape[2]), full_matrices=False)
    f = x @ vt[:r].T
    scale = np.sqrt(np.mean(f.reshape(-1, r) ** 2, axis=0))
    if (scale <= 0).any():
        raise ValueError(f"主成分の RMS が 0: {scale}")
    return dict(raw=f[FOUR_INDEX], rms=(f / scale)[FOUR_INDEX])


def inner_curve(f: np.ndarray, records: np.ndarray, log10_c: np.ndarray, inner: np.ndarray, grid: list) -> np.ndarray:
    """内側 3 fold の J の平均 (len(grid),)。f (4, 600, r)、records (48, 600)、grid = β の格子。"""
    j = np.zeros(len(grid))
    for k in (1, 2, 3):
        train, val = inner != k, inner == k
        scales = ro.denominators(records[train], log10_c[train], FOUR, 1.0, 100.0)
        mean = rs.concentration_means(records[val], log10_c[val], FOUR)
        for i, w in enumerate(ro.ridge_weights(f, scales, grid)):
            j[i] += rs.fold_score(rs.normalized_mse(rs.window_mse(f @ w, mean), scales["d"])) / 3
    return j
