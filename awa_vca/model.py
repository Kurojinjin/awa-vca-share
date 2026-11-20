"""B1（gated_ca_v1）：刺激 → RS → RV → 線形の読み出し V̂ → ゲート → 一定ゲインの流入 → Ca の蓄積・除去 → K → F̂Ca。

予測は刺激 u だけから作る（実測の V・Ca を受け取らない）。切片と skip（RS → V の直接結合）は無い。
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from awa_vca import calcium, reservoir
from awa_vca.data import FS

MATRIX_NAMES = ("WS", "WV", "Win", "WVS")


@dataclass
class CalciumParams:
    """Ca の段の係数。theta・sigma は V と同じ尺度（%ΔF/F0）、tau_c [s]、g0 は任意単位。"""
    theta: float
    sigma: float
    g0: float
    tau_c: float

    def __post_init__(self):
        if not (self.sigma > 0 and self.g0 >= 0 and self.tau_c > 0):
            raise ValueError(f"定義域の外：{self}")


@dataclass
class Model:
    matrices: dict          # 固定行列（reservoir.make_matrices）
    alpha_s: float
    alpha_v: float
    w_v: np.ndarray         # V の読み出し (NV,)
    ca: CalciumParams
    tau_k: float            # 観測フィルタ K の時定数 [s]


def predict_calcium(voltage: np.ndarray, ca: CalciumParams, tau_k: float) -> dict:
    """Ca の段だけ：V (T,) → φ、J、C、y、F̂Ca（いずれも (T,)）。C・y は基礎状態から始める。"""
    dt = 1 / FS
    c_rest = calcium.rest_level(ca.theta, ca.sigma, ca.g0, ca.tau_c)
    phi = calcium.gate(voltage, ca.theta, ca.sigma)
    influx = ca.g0 * phi
    latent = calcium.accumulate(influx, ca.tau_c, dt, c_rest)
    filtered = calcium.observe(latent, tau_k, dt, c_rest)
    return dict(phi=phi, influx=influx, latent_calcium=latent, filtered=filtered, calcium=filtered - c_rest)


def predict(model: Model, u: np.ndarray) -> dict:
    """刺激 u (T,) → xS (T, NS)、xV (T, NV)、voltage (T,)、Ca の段の出力（predict_calcium）。"""
    if u.ndim != 1 or not np.isfinite(u).all():
        raise ValueError("u は有限値の 1 次元配列")
    xs, xv = reservoir.run(model.matrices, u, model.alpha_s, model.alpha_v)
    voltage = xv @ model.w_v
    return dict(xs=xs, xv=xv, voltage=voltage, **predict_calcium(voltage, model.ca, model.tau_k))


def save(model: Model, folder: str) -> None:
    """行列と V の読み出しを model.npz、スカラーの係数を model.json に保存する。"""
    os.makedirs(folder)
    np.savez(os.path.join(folder, "model.npz"), w_v=model.w_v, **model.matrices)
    meta = dict(alpha_s=model.alpha_s, alpha_v=model.alpha_v, tau_k=model.tau_k, ca=asdict(model.ca))
    with open(os.path.join(folder, "model.json"), "w") as f:
        json.dump(meta, f, indent=1)


def load(folder: str) -> Model:
    arrays = np.load(os.path.join(folder, "model.npz"))
    with open(os.path.join(folder, "model.json")) as f:
        meta = json.load(f)
    return Model(matrices={k: arrays[k] for k in MATRIX_NAMES}, alpha_s=meta["alpha_s"], alpha_v=meta["alpha_v"],
                 w_v=arrays["w_v"], ca=CalciumParams(**meta["ca"]), tau_k=meta["tau_k"])
