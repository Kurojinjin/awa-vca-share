"""直接 Ca の β の内側選択と、外側学習での学び直し（docs/ca_record_cv_plan_v4.md 4.3 節、付録 A2-6）。ファイルは読まない・書かない。

段階 0.5 の検出力の確認（合成の記録）と段階 A（実際の記録）が、同じ関数 select_beta・fit_direct を import して使う。
式は awa_vca/direct_ca.py と同じ：F̂Ca = K[x w] = Z w（Z = K[x]、0〜599 の全区間、切片なし）、リッジ
    (Σ_c n_c Z_cᵀZ_c + βI) w = Σ_c Z_cᵀ Σ_{i∈c} ca_i
ただし解は train.design_matrix と train.ridge_svd（SVD、V の A と同じ解き方）で求める。direct_ca.solve（コレスキー）は、実際の状態で
β = 10⁻¹²・3.2×10⁻¹² のとき LinAlgError になる（Ca を読まずに確かめた、2026-11-29）ので使わない。
β の選び方：内側 fold ごとに内側学習 32 で解き、内側検証 16 の濃度別平均に対する J_Ca（d は内側学習 32 から）を求め、
3 内側 fold の平均が最小の β。同値（厳密に等しい）なら大きい β。
配列：Z_c (600, P) の辞書 z_states {濃度: Z_c}、records (records, 600) %ΔF/F0、log10_c (records,)、inner = [dict(train=添字, val=添字)]（records の行の添字）。
"""
import numpy as np

from awa_vca import ca_prior_sensitivity as cps
from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_scoring as rs
from awa_vca import train


def readout_weights(z_states: dict, records: np.ndarray, log10_c: np.ndarray, concentrations: list, betas: list) -> list:
    """β ごとの読み出し w (P,) のリスト。records は解く側の記録だけ（濃度ごとの n_c は log10_c から数える）。"""
    z, y = train.design_matrix(z_states, records, log10_c, concentrations)
    return train.ridge_svd(z, y, betas)


def predict(z_states: dict, w: np.ndarray, concentrations: list) -> np.ndarray:
    """F̂ = Z_c w → (C, 600)。"""
    return np.array([z_states[c] @ w for c in concentrations])


def inner_scores(z_states: dict, records: np.ndarray, log10_c: np.ndarray, inner: list, concentrations: list, betas: list, objective: dict) -> np.ndarray:
    """内側 fold × β の J_Ca → (n_inner, n_beta)。d は内側学習の記録から ro.denominators、相手は内側検証の濃度別平均。"""
    scores = []
    for fold in inner:
        train_rows, val_rows = np.asarray(fold["train"]), np.asarray(fold["val"])
        if set(train_rows.tolist()) & set(val_rows.tolist()):
            raise ValueError("内側の学習と検証に同じ記録がある")
        d = ro.denominators(records[train_rows], log10_c[train_rows], concentrations, objective["w2_coefficient"], objective["w3_ratio"])["d"]
        val_mean = rs.concentration_means(records[val_rows], log10_c[val_rows], concentrations)
        weights = readout_weights(z_states, records[train_rows], log10_c[train_rows], concentrations, betas)
        scores.append([cps.window_loss(predict(z_states, w, concentrations), val_mean, d) for w in weights])
    return np.array(scores)


def choose_beta(betas: list, mean_scores: np.ndarray) -> int:
    """平均の J_Ca が最小の β の添字。厳密に等しいものが複数あれば、大きい β。"""
    best = np.flatnonzero(mean_scores == mean_scores.min())
    return int(best[np.argmax(np.asarray(betas)[best])])


def select_beta(z_states: dict, records: np.ndarray, log10_c: np.ndarray, inner: list, concentrations: list, betas: list, objective: dict) -> dict:
    """内側 3 fold の平均 J_Ca で β を選ぶ。返り値：index、beta、scores (n_beta,)（内側の平均）、inner_scores (n_inner, n_beta)。"""
    per_fold = inner_scores(z_states, records, log10_c, inner, concentrations, betas, objective)
    mean = per_fold.mean(axis=0)
    index = choose_beta(betas, mean)
    return dict(index=index, beta=float(betas[index]), scores=mean, inner_scores=per_fold)


def fit_direct(z_states: dict, records: np.ndarray, log10_c: np.ndarray, inner: list, concentrations: list, betas: list, objective: dict) -> dict:
    """内側で β を選び、records 全体（外側学習 48）で学び直す。返り値：select_beta の内容に w (P,)、prediction (C, 600) を足したもの。"""
    selected = select_beta(z_states, records, log10_c, inner, concentrations, betas, objective)
    w = readout_weights(z_states, records, log10_c, concentrations, [selected["beta"]])[0]
    return dict(selected, w=w, prediction=predict(z_states, w, concentrations))
