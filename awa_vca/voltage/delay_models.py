"""リザバーを使わない刺激履歴モデルの特徴（docs/v_structure_extension_plan.md 2.2・2.3 節）。読み出しはリザバーと同じ記録和のリッジ。

DL：z(t) = [u(t), u(t−1), …, u(t−L)]                        （L + 1 特徴）
NL：z(t) = [u(t−k)]_{k=0..L} ＋ [u(t−k)²]_{k=0..L}           （2(L + 1) 特徴。遅延どうしの交差項は無い）
系列の開始より前の入力は 0。L = 399 は、刺激の開始（フレーム 200）から評価窓の終わり（599）までの差で、事前に固定した（調整しない）。
刺激は高さ a_c の矩形なので、DL の予測は a_c · h(t)、NL の予測は a_c · h1(t) + a_c² · h2(t) になる。
"""
import numpy as np

from awa_vca.base import data

MAX_LAG = 399


def delay_features(u: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """u (T,) → (T, max_lag + 1)。列 k は u を k フレーム遅らせたもの（先頭の k フレームは 0）。"""
    out = np.zeros((len(u), max_lag + 1))
    for k in range(max_lag + 1):
        out[k:, k] = u[:len(u) - k]
    return out


def quadratic_delay_features(u: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """u (T,) → (T, 2(max_lag + 1))：[遅延した u, 遅延した u の 2 乗]。"""
    lagged = delay_features(u, max_lag)
    return np.hstack([lagged, lagged ** 2])


def readout_states(model: str, concentrations: list) -> dict:
    """{c: (600, d)}。model は "DL" か "NL"。刺激だけで決まり、行列 seed は無い。"""
    if model not in ("DL", "NL"):
        raise ValueError(f"遅延入力モデルは DL か NL: {model}")
    features = delay_features if model == "DL" else quadratic_delay_features
    return {c: features(data.stimulus(c)) for c in concentrations}
