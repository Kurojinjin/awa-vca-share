"""固定リザバー RS（上流）→ RV（V 側）。行列は学習しない。

    xS[k] = (1 − αS) xS[k−1] + αS tanh(WS xS[k−1] + Win u[k])
    xV[k] = (1 − αV) xV[k−1] + αV tanh(WV xV[k−1] + WVS xS[k])

バイアスが無いので u = 0 なら x = 0 が固定点。xS[−1] = xV[−1] = 0（基礎状態）から始める。
RV は同じフレームの xS[k] を受け取る（RS を先に更新する）。
"""
import numpy as np


def _recurrent_matrix(rng: np.random.Generator, n: int, density: float, spectral_radius: float) -> np.ndarray:
    """一様 (−1, 1) の重みを確率 density で残し、最大固有値の絶対値が spectral_radius になるよう縮める。(n, n)"""
    w = rng.uniform(-1.0, 1.0, (n, n)) * (rng.random((n, n)) < density)
    rho = np.max(np.abs(np.linalg.eigvals(w)))
    return w * (spectral_radius / rho)


def make_matrices(seed: int, n_upstream: int, n_voltage: int, density: float, spectral_radius: float,
                  input_scale: float, inter_scale: float) -> dict:
    """固定行列を作る。SeedSequence(seed).spawn(4) を WS・WV・Win・WVS に 1 つずつ使う（旧版と同じ順）。

    返り値：WS (NS, NS)、WV (NV, NV)、Win (NS,)、WVS (NV, NS)
    """
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    return dict(
        WS=_recurrent_matrix(rngs[0], n_upstream, density, spectral_radius),
        WV=_recurrent_matrix(rngs[1], n_voltage, density, spectral_radius),
        Win=rngs[2].uniform(-input_scale, input_scale, n_upstream),
        WVS=rngs[3].uniform(-inter_scale, inter_scale, (n_voltage, n_upstream)),
    )


def run(matrices: dict, u: np.ndarray, alpha_s: float, alpha_v: float) -> tuple:
    """刺激 u (T,) → 状態 xS (T, NS)、xV (T, NV)。"""
    ws, wv, win, wvs = matrices["WS"], matrices["WV"], matrices["Win"], matrices["WVS"]
    xs = np.zeros(ws.shape[0])
    xv = np.zeros(wv.shape[0])
    xs_all = np.empty((len(u), len(xs)))
    xv_all = np.empty((len(u), len(xv)))
    for k in range(len(u)):
        xs = (1 - alpha_s) * xs + alpha_s * np.tanh(ws @ xs + win * u[k])
        xv = (1 - alpha_v) * xv + alpha_v * np.tanh(wv @ xv + wvs @ xs)
        xs_all[k] = xs
        xv_all[k] = xv
    return xs_all, xv_all
