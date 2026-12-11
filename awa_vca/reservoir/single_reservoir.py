"""単一のリザバー（構造比較の対照。docs/voltage/structure_comparison_design.md）。行列は学習しない。

    x[k] = (1 − α) x[k−1] + α tanh(W x[k−1] + Win u[k])

バイアスが無いので u = 0 なら x = 0 が固定点。x[−1] = 0 から始める。
W は一様 (−1, 1) の重みを確率 density で残し、最大固有値の絶対値を spectral_radius にそろえる（reservoir.py と同じ作り方）。
"""
import numpy as np

from awa_vca.reservoir.reservoir import _recurrent_matrix


def make_matrices(seed: int, n: int, density: float, spectral_radius: float, input_scale: float) -> dict:
    """SeedSequence(seed).spawn(2) を W・Win に 1 つずつ使う。返り値：W (n, n)、Win (n,)。"""
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    return dict(W=_recurrent_matrix(rngs[0], n, density, spectral_radius),
                Win=rngs[1].uniform(-input_scale, input_scale, n))


def run(matrices: dict, u: np.ndarray, alpha: float) -> np.ndarray:
    """刺激 u (T,) → 状態 x (T, n)。"""
    w, win = matrices["W"], matrices["Win"]
    x = np.zeros(w.shape[0])
    out = np.empty((len(u), len(x)))
    for k in range(len(u)):
        x = (1 - alpha) * x + alpha * np.tanh(w @ x + win * u[k])
        out[k] = x
    return out
