"""時間と濃度の定数と、褪色の傾きなどの小さな計算。結合モデルの段と記述のスクリプトが共有する。

波形は (recordings, time)（600 フレーム、20 Hz、0〜30 s）、単位は %ΔF/F0。窓は PRE = 刺激前（フレーム 0〜199）、WINDOW = 刺激後（200〜599）。
濃度は log10。ALL_C = 5 濃度（リザバーの状態の濃度の順）、FOUR = 4 濃度（10⁻⁸〜10⁻⁵）、FOUR_INDEX = ALL_C の中での FOUR の位置。
"""
import numpy as np

from awa_vca.base.data import FS

PRE = slice(0, 200)
WINDOW = slice(200, 600)
FOUR = [-8, -7, -6, -5]
SPLITS = "data/record_cv/splits.csv"
T = np.arange(600) / FS
T_PRE = T[PRE].mean()          # 4.975 s
ALL_C = [-9, -8, -7, -6, -5]
FOUR_INDEX = [ALL_C.index(c) for c in FOUR]


def pre_slope(trace: np.ndarray) -> float:
    """trace (600,) の刺激前の直線の傾き [1/s]。"""
    return float(np.polyfit(T[PRE], trace[PRE], 1)[0])


def rms(trace: np.ndarray) -> float:
    return float(np.sqrt(np.mean(trace[WINDOW] ** 2)))


def spread(records: np.ndarray) -> float:
    """records (n, 600) → σ²（窓の各フレームの分散の平均）。"""
    if len(records) < 2:
        raise ValueError(f"分散に記録が 2 本以上要る: {len(records)}")
    return float(records[:, WINDOW].var(axis=0, ddof=1).mean())
