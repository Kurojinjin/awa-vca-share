"""固定リザバー RS（上流）→ RV（V 側）。フレームの約束は REPORT_A §4.1。

  xS[k] = (1−αS) xS[k−1] + αS tanh(WS xS[k−1] + Win u[k])
  xV[k] = (1−αV) xV[k−1] + αV tanh(WV xV[k−1] + WVS xS[k])

バイアスは無いので、u = 0 なら x = 0 が固定点。行列は config から作り、作った行列そのものを保存する。
"""
import hashlib
import numpy as np

MATRIX_KEYS = ("WS", "WV", "Win", "WVS")


def _recurrent(rng, n, density, radius):
    W = rng.uniform(-1.0, 1.0, (n, n)) * (rng.random((n, n)) < density)
    rho = np.max(np.abs(np.linalg.eigvals(W)))
    return W * (radius / rho)


def make_matrices(cfg):
    """cfg = config の reservoir 節。SeedSequence(seed).spawn(4) を WS・WV・Win・WVS に 1 つずつ使う。"""
    rs = [np.random.default_rng(s) for s in np.random.SeedSequence(cfg["seed"]).spawn(4)]
    NS, NV = cfg["NS"], cfg["NV"]
    return dict(WS=_recurrent(rs[0], NS, cfg["density"], cfg["spectral_radius"]),
                WV=_recurrent(rs[1], NV, cfg["density"], cfg["spectral_radius"]),
                Win=rs[2].uniform(-cfg["input_scale"], cfg["input_scale"], (NS, 1)),
                WVS=rs[3].uniform(-cfg["inter_scale"], cfg["inter_scale"], (NV, NS)))


def matrices_sha256(M):
    h = hashlib.sha256()
    for k in MATRIX_KEYS:
        h.update(k.encode()); h.update(np.ascontiguousarray(M[k], dtype=np.float64).tobytes())
    return h.hexdigest()


def run(M, u, alphaS, alphaV, xS0=None, xV0=None):
    """u (T,) → 状態 xS (T, NS)、xV (T, NV)。xS0・xV0 は k = −1 の状態（既定は 0 ＝ 基礎状態）。"""
    NS, NV = M["WS"].shape[0], M["WV"].shape[0]
    xS = np.zeros(NS) if xS0 is None else np.array(xS0, float)
    xV = np.zeros(NV) if xV0 is None else np.array(xV0, float)
    win = M["Win"][:, 0]; T = len(u)
    XS, XV = np.empty((T, NS)), np.empty((T, NV))
    for k in range(T):
        xS = (1 - alphaS) * xS + alphaS * np.tanh(M["WS"] @ xS + win * u[k])
        xV = (1 - alphaV) * xV + alphaV * np.tanh(M["WV"] @ xV + M["WVS"] @ xS)
        XS[k], XV[k] = xS, xV
    return XS, XV
