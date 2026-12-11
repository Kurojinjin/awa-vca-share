"""二段のリザバー（docs/coupled/coupled_evaluation_plan.md 1 節・6 節）の行列と状態。純粋関数。読み出し（リッジ）は含まない。

    xS[k] = (1 − αS) xS[k−1] + αS tanh(W xS[k−1] + Win u[k])             （1 段目。single_reservoir.run と同じ式。W・Win は single_reservoir.make_matrices のもの）
    xV[k] = (1 − αV) xV[k−1] + αV tanh(WV xV[k−1] + WVS xS[k])           （2 段目。reservoir.run の xV と同じ式。同じフレームの xS[k] を受け取る）
1 段目の行列は、結合モデルの主成分の特徴と共有する（同じ seed・N・density・spectral_radius・input_scale なら同じ W・Win）。
2 段目の WV・WVS は SeedSequence(seed).spawn(4) の 3 番目と 4 番目の子から作る（single_reservoir が使う spawn(2) の 2 つ（0 番目・1 番目）と重ならない）。
    WV：reservoir._recurrent_matrix（一様 (−1, 1) を確率 density で残し、最大固有値の絶対値を spectral_radius にそろえる）、WVS (n_v, n_s)：一様 (−inter_scale, inter_scale)。
バイアスが無いので u = 0 なら xS = xV = 0 が固定点。x[−1] = 0 から始める。配列：u (T,)、xS (T, n_s)、xV (T, n_v)。
"""
import numpy as np

from awa_vca.reservoir import single_reservoir
from awa_vca.reservoir.reservoir import _recurrent_matrix


def make_matrices(seed: int, n: int, density: float, spectral_radius: float, input_scale: float, inter_scale: float) -> dict:
    """返り値：W (n, n)・Win (n,)（1 段目、single_reservoir と同じ）、WV (n, n)・WVS (n, n)（2 段目）。2 段とも n ノード。"""
    first = single_reservoir.make_matrices(seed, n, density, spectral_radius, input_scale)
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)[2:]]
    return dict(first, WV=_recurrent_matrix(rngs[0], n, density, spectral_radius), WVS=rngs[1].uniform(-inter_scale, inter_scale, (n, n)))


def run(matrices: dict, u: np.ndarray, alpha_s: float, alpha_v: float) -> tuple:
    """刺激 u (T,) → 1 段目の状態 xS (T, n)、2 段目の状態 xV (T, n)。"""
    xs = single_reservoir.run(matrices, u, alpha_s)
    wv, wvs = matrices["WV"], matrices["WVS"]
    xv = np.zeros(wv.shape[0])
    out = np.empty((len(u), len(xv)))
    for k in range(len(u)):
        xv = (1 - alpha_v) * xv + alpha_v * np.tanh(wv @ xv + wvs @ xs[k])
        out[k] = xv
    return xs, out
