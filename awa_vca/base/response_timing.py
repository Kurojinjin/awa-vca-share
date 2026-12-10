"""応答の時刻の読み取り（t50・山）の部品。記述のスクリプト（analyses/data_description/properties.py）と、予測の時刻の確認（analyses/readout_stage3/prediction_timing.py・analyses/search_checks/optimization_budget.py）が共有する。

波形は (600,)（または最後の軸が時間）、20 Hz、0〜30 s、単位は %ΔF/F0。窓は半開区間 [a, b) s。平滑化の sigma はフレーム数。
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from awa_vca.base.data import FS

SIGMAS = {"none": 0, "sigma0.1": 2, "sigma0.25": 5}   # フレーム
PEAK_SIGMA = 5
PEAK_WINDOW = (10.0, 15.0)


def frames(window: tuple) -> slice:
    """半開区間 [a, b) s → フレームの slice（a ≤ 0.05 k < b）。"""
    return slice(int(round(window[0] * FS)), int(round(window[1] * FS)))


def smooth(x: np.ndarray, sigma: int) -> np.ndarray:
    """時間の軸（最後の軸）にガウス平滑化。sigma はフレーム、0 なら元のまま。"""
    if sigma == 0:
        return x.copy()
    return gaussian_filter1d(x, sigma, axis=-1, mode="nearest", truncate=4.0)


def t50(y: np.ndarray, peak: float) -> tuple:
    """(t50 [s、刺激の開始から], 状態)。y (600,) は読み取る版の波形、peak は σ 0.25 s の波形の 10〜15 s の最大。

    状態：ok、no_peak（peak ≤ 0）、boundary（フレーム 200 ですでに 0.5 peak 以上。補間しない）、no_cross（299 までに届かない）。
    """
    if peak <= 0:
        return np.nan, "no_peak"
    level = 0.5 * peak
    if y[200] >= level:
        return np.nan, "boundary"
    above = np.nonzero(y[201:300] >= level)[0]
    if len(above) == 0:
        return np.nan, "no_cross"
    k = 201 + above[0]
    frame = (k - 1) + (level - y[k - 1]) / (y[k] - y[k - 1])
    return float(frame / FS - 10.0), "ok"


def peak_of(trace: np.ndarray) -> float:
    """σ 0.25 s で平滑化した波形の、10〜15 s の最大。"""
    return float(smooth(trace, PEAK_SIGMA)[frames(PEAK_WINDOW)].max())
