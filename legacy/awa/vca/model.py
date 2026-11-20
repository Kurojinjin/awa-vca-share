"""B1：刺激 → RS → RV → 線形の読み出し V → ゲート → 一定ゲインの流入 J → Ca の蓄積・除去 → 観測フィルタ K → Ca 蛍光。

生成：forward(stimulus, time, initial_state)。実測の V・Ca を受け取らない。
診断：ca_from_v(V, time, initial_state) は Ca の段だけを動かす（観測 V を入れる診断は experiments 側で別の run にする）。
基礎状態：リザバー 0（u = 0 の固定点）、V_rest = 0、C_rest = y_rest = τC·G0·φ(0)（REPORT_A §4.3）。
保存：save(dir) は行列・読み出し・Ca の係数・K・config を npz と json に書く。load(dir) で同じ予測に戻る。
"""
import json, os
import numpy as np
from awa.vca import reservoir as R, ca_dynamics as CD, observation as OB

CA_KEYS = ("theta", "sigma", "G0", "tauC")


class B1:
    def __init__(self, cfg, matrices=None, wV=None, ca=None):
        self.cfg = cfg
        self.M = R.make_matrices(cfg["reservoir"]) if matrices is None else matrices
        self.wV = None if wV is None else np.asarray(wV, float)
        self.ca = None if ca is None else {k: float(ca[k]) for k in CA_KEYS}

    @property
    def tauK(self):
        return float(self.cfg["obs"]["tauK"])

    # --- 部品 ---
    def states(self, u, xS0=None, xV0=None):
        r = self.cfg["reservoir"]
        return R.run(self.M, u, r["alphaS"], r["alphaV"], xS0, xV0)

    def rest(self, ca=None):
        ca = self.ca if ca is None else ca
        C = CD.steady_state(CD.influx(0.0, ca["theta"], ca["sigma"], ca["G0"]), ca["tauC"])
        return dict(xS=np.zeros(self.M["WS"].shape[0]), xV=np.zeros(self.M["WV"].shape[0]), C=float(C), y=float(C))

    def ca_from_v(self, V, time, initial_state=None, ca=None, tauK=None):
        """V (T,) → φ, J, C, y, F_Ca（= y − y_rest）。Ca の段だけ。"""
        ca = self.ca if ca is None else ca; tauK = self.tauK if tauK is None else tauK
        dt = _dt(time); s0 = self.rest(ca) if initial_state is None else initial_state; y_rest = self.rest(ca)["y"]
        phi = CD.gate(V, ca["theta"], ca["sigma"]); J = ca["G0"] * phi
        C = CD.accumulate(J, ca["tauC"], dt, s0["C"]); y = OB.first_order(C, tauK, dt, s0["y"])
        return dict(phi=phi, J=J, C=C, y=y, F_Ca=y - y_rest)

    # --- 生成 ---
    def forward(self, stimulus, time, initial_state=None):
        """刺激 u (T,) と時刻 (T,) → V, φ, J, C, y, F_Ca, xS, xV。initial_state は k = −1 の状態（既定は基礎状態）。"""
        if self.wV is None or self.ca is None:
            raise RuntimeError("学習していない（wV と Ca の係数が要る）")
        u = np.asarray(stimulus, float); assert len(u) == len(time)
        s0 = self.rest() if initial_state is None else initial_state
        XS, XV = self.states(u, s0["xS"], s0["xV"])
        V = XV @ self.wV
        out = self.ca_from_v(V, time, s0)
        return dict(V=V, xS=XS, xV=XV, **out)

    # --- 保存 ---
    def save(self, d):
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "checkpoint.npz"), wV=self.wV, **self.M)
        meta = dict(cfg=self.cfg, ca=self.ca, matrices_sha256=R.matrices_sha256(self.M), version="b1")
        with open(os.path.join(d, "checkpoint.json"), "w") as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, d):
        z = np.load(os.path.join(d, "checkpoint.npz")); meta = json.load(open(os.path.join(d, "checkpoint.json")))
        M = {k: z[k] for k in R.MATRIX_KEYS}
        assert R.matrices_sha256(M) == meta["matrices_sha256"], "保存した行列の hash が合わない"
        return cls(meta["cfg"], matrices=M, wV=z["wV"], ca=meta["ca"])


def _dt(time):
    d = np.diff(np.asarray(time, float))
    if not np.allclose(d, d[0], rtol=0, atol=1e-12):
        raise ValueError("時刻の刻みが一定でない")
    return float(d[0])
