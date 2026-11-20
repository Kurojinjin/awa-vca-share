"""段階 A（V の読み出し）と段階 B（Ca の係数）。重みと開始点は REPORT_A §10.3 で実行前に固定。

段階 A：train の各個体の全フレームを等しい重みで並べ、リッジ (XᵀX + βI) w = Xᵀy を scipy.linalg.solve（pos）で解く。
        同じ目的関数を拡大系 [X; √β I] w ≈ [y; 0] として lstsq でも解き、相対差と条件数を記録する。
        β は train の濃度を 1 つずつ外す内側の検証（外した濃度の個体 RMSE の、回の平均）で選ぶ。同値なら大きい β。
段階 B：段階 A の予測 V̂（train の中の予測）から Ca を作り、θ・σ・G0・τC を有界の非線形最小二乗で推定する。
        空間は (θ, log σ, log G0, log τC)。Sobol 16 点（scramble、seed 0）から least_squares（trf）。train の損失が最小の解を採用。
        Ca の段の推定はリッジでは解けない（φ が θ・σ に非線形）。
"""
import numpy as np
from scipy import linalg
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa.vca.model import CA_KEYS


def ridge(X, y, beta):
    A = X.T @ X + beta * np.eye(X.shape[1]); b = X.T @ y
    w = linalg.solve(A, b, assume_a="pos")
    Xa = np.vstack([X, np.sqrt(beta) * np.eye(X.shape[1])]); ya = np.concatenate([y, np.zeros(X.shape[1])])
    w2 = linalg.lstsq(Xa, ya)[0]
    info = dict(beta=beta, solver="scipy.linalg.solve(assume_a='pos')", check="scipy.linalg.lstsq on augmented system",
                rel_diff_solve_vs_lstsq=float(np.linalg.norm(w - w2) / np.linalg.norm(w2)), cond_A=float(np.linalg.cond(A)))
    return w, info


def concentration_states(model, concs, u_of, n):
    """濃度ごとの xV (T, NV)。決定論モデルなので、同じ濃度の個体は同じ状態。"""
    return {c: model.states(u_of(c, n))[1] for c in concs}


def stack(XV, V_obs, conc):
    X = np.vstack([XV[c] for c in conc]); y = np.concatenate(list(V_obs)); return X, y


def select_beta(XV, V_obs, conc, grid):
    """内側の検証：train の濃度を 1 つずつ外す。返り値：選んだ β と、β × 外した濃度の RMSE の表（list of dict）。"""
    rows = []; cs = sorted(set(conc))
    for beta in grid:
        for c_out in cs:
            tr, va = conc != c_out, conc == c_out
            w, _ = ridge(*stack(XV, V_obs[tr], conc[tr]), beta)
            pred = XV[c_out] @ w
            rows.append(dict(beta=beta, held_out=c_out, rmse=float(np.sqrt(np.mean((V_obs[va] - pred) ** 2)))))
    score = {b: np.mean([r["rmse"] for r in rows if r["beta"] == b]) for b in grid}
    best = min(score.values()); chosen = max(b for b in grid if score[b] == best)
    return chosen, rows, score


def _to_params(p):
    return dict(theta=p[0], sigma=np.exp(p[1]), G0=np.exp(p[2]), tauC=np.exp(p[3]))


def _bounds(b):
    lo = [b["theta"][0], np.log(b["sigma"][0]), np.log(b["G0"][0]), np.log(b["tauC"][0])]
    hi = [b["theta"][1], np.log(b["sigma"][1]), np.log(b["G0"][1]), np.log(b["tauC"][1])]
    return np.array(lo), np.array(hi)


def fit_ca(model, Vhat, Ca_obs, conc, time, bounds, n_starts=16, seed=0, tauK=None):
    """Vhat：{濃度: V̂ (T,)}、Ca_obs (N, T)、conc (N,)。返り値：採用した係数、全開始点の結果（list of dict）。"""
    cs = sorted(set(conc)); idx = {c: np.flatnonzero(conc == c) for c in cs}

    def resid(p):
        ca = _to_params(p)
        return np.concatenate([(model.ca_from_v(Vhat[c], time, ca=ca, tauK=tauK)["F_Ca"][None] - Ca_obs[idx[c]]).ravel() for c in cs])

    lo, hi = _bounds(bounds)
    starts = lo + qmc.Sobol(4, scramble=True, seed=seed).random(n_starts) * (hi - lo)
    runs = []
    for i, s in enumerate(starts):
        r = least_squares(resid, s, bounds=(lo, hi), method="trf")
        z = (r.x - lo) / (hi - lo)
        runs.append(dict(start=i, loss=float(np.mean(r.fun ** 2)), status=int(r.status), nfev=int(r.nfev),
                         at_bound=[k for k, zz in zip(CA_KEYS, z) if zz < 0.01 or zz > 0.99],
                         **{f"start_{k}": v for k, v in _to_params(s).items()}, **_to_params(r.x)))
    best = min(runs, key=lambda r: r["loss"])
    return {k: best[k] for k in CA_KEYS}, runs
