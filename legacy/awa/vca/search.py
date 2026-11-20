"""B1 のハイパラ探索の部品（REPORT_A_SEARCH）。凍結した B1 pilot のファイルは変えず、この追加だけで探索する。

- 読み出しの特徴量：'xV'（B1）、'xV+xS'（skip RS→V、感度）、'xV+u'（u-direct-V、対照。skip とは別の名前）
- リッジは濃度ごとのグラム行列で解く。同じ濃度の個体は同じ状態を持つので、全個体・全フレームを等しい重みで並べた系
  （train.ridge の stack）と同じ解になる（tests/vca/test_search.py）
- 参照（train のデータだけで作る）：内側の濃度は log 濃度で両隣の train の平均を直線で内挿、全 fold で最も近い train の濃度の平均
"""
import copy
import numpy as np
from scipy import linalg

from awa.vca import data as D
from awa.vca.model import B1


def config_for(base, seed, h=None, n_nodes=None):
    cfg = copy.deepcopy(base); r = cfg["reservoir"]; r["seed"] = int(seed)
    for k, v in (h or {}).items():
        r[k] = float(v)
    if n_nodes is not None:
        r["NS"] = r["NV"] = int(n_nodes)
    return cfg


def stimulus(c, delay_s=0.0):
    u = D.stimulus(c); k = int(round(delay_s * D.FS))
    return np.r_[np.zeros(k), u[:len(u) - k]] if k else u


def features(model, u, mode="xV"):
    XS, XV = model.states(u)
    if mode == "xV":
        return XV
    if mode == "xV+xS":
        return np.hstack([XV, XS])
    if mode == "xV+u":
        return np.hstack([XV, u[:, None]])
    raise ValueError(mode)


def grams(F, Ysum):
    """F：{濃度: (T, P)}、Ysum：{濃度: 個体の V の和 (T,)} → {濃度: (FᵀF, Fᵀ Ysum)}。"""
    return {c: (F[c].T @ F[c], F[c].T @ Ysum[c]) for c in F}


def solve(G, n, concs, beta):
    """concs の濃度で、各濃度の個体数 n[c] の重みでグラム行列を足し、(Σ n G + βI) w = Σ b を解く。"""
    A = sum(n[c] * G[c][0] for c in concs); b = sum(G[c][1] for c in concs)
    return linalg.solve(A + beta * np.eye(A.shape[0]), b, assume_a="pos")


def references(means, held, train_concs):
    """train の平均波形だけから作る参照。返り値：{'nearest': (T,), 'interp': (T,) または None}。"""
    tr = sorted(c for c in train_concs if c != held)
    nearest = min(tr, key=lambda c: (abs(c - held), c))
    lower = [c for c in tr if c < held]; upper = [c for c in tr if c > held]
    interp = None
    if lower and upper:
        a, b = max(lower), min(upper); w = (held - a) / (b - a)
        interp = (1 - w) * means[a] + w * means[b]
    return {"nearest": means[nearest], "interp": interp}


def model_for(cfg):
    return B1(cfg)
