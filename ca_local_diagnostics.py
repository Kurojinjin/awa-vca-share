"""保存済みの採用解（pilot・search_selected）の Ca の係数について、train の中だけで局所の数値診断をする。

監査時の再評価であって、保存時の optimality の復元ではない。最適化はしない（least_squares を呼ばない）。test は読まない。

使い方（リポジトリの根から）:
    python ca_local_diagnostics.py

対象の関数（awa_vca/train.py の fit_calcium の residual と同じ式。ここで書き直し、保存 loss との一致で確かめる）:
    p = (θ, log σ, log G0, log τC)           変換後の空間。bounds もこの空間の箱
    r(p) = concat_c ( ŷ_c(p)[None] − ca_obs[c] ).ravel()     (28 800,)  c = train の 4 濃度、ŷ_c は保存 V̂_c から作る
    cost(p) = ½ Σ r²                         scipy の least_squares が最小にする量
    g = Jᵀ r                                 cost の勾配
差分ヤコビアン（j 列目、刻み h は変換後の空間での絶対値）:
    central   (r(p + h e_j) − r(p − h e_j)) / 2h     bounds の外の点も評価する（参考）
    feasible  上限まで h 未満の座標は後退差分、下限まで h 未満は前進差分、他は中心差分（主）
    scipy     scipy.optimize._numdiff.approx_derivative(method="2-point", bounds)（least_squares の既定と同じ規則）
実行前に決めた主の設定: feasible、h = 1e-5。h を 1e-2〜1e-8 で振って感度を表にする。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative

from awa_vca import data, model, output, train
from run import check_source_hashes

RUNS = {"pilot": "results/2026-11-09/175603_pilot",
        "search_selected": "results/2026-11-09/175614_search_selected"}
NAMES = ["theta", "log_sigma", "log_g0", "log_tau_c"]
STEPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
PRIMARY_STEP = 1e-5
ACTIVE_TOLERANCE = 1e-6        # 変換後の空間で、境界からこの距離未満なら「境界にある」とする
FTOL = 1e-8                    # least_squares の既定（scipy 1.13.1）


# ---------------------------------------------------------------- 読み込み
def load_train_data() -> tuple:
    """train の記録だけを読む。返り値：calcium (48, 600)、log10_c (48,)。"""
    recordings = data.load_recordings("data/recordings.csv")
    recordings = recordings[recordings.role == "train"].reset_index(drop=True)
    check_source_hashes(recordings)
    _, calcium, log10_c = data.load_traces(recordings)
    return calcium, log10_c


def load_solution(folder: str) -> dict:
    """保存した Ca の係数（変換後の点）、bounds、train の V̂、保存 loss。"""
    m = model.load(os.path.join(folder, "model"))
    config = json.load(open(os.path.join(folder, "config.json")))
    lower, upper = train._search_bounds(config["calcium"]["bounds"])
    saved = np.load(os.path.join(folder, "predictions.npz"))
    starts = pd.read_csv(os.path.join(folder, "calcium_starts.csv"))
    p = np.array([m.ca.theta, np.log(m.ca.sigma), np.log(m.ca.g0), np.log(m.ca.tau_c)])
    return dict(p=p, lower=lower, upper=upper, tau_k=m.tau_k, saved_loss=float(starts.loss.min()),
                voltage={float(k.rsplit("_c", 1)[1]): saved[k] for k in saved.files if k.startswith("voltage_")})


# ---------------------------------------------------------------- 残差と目的関数
def make_residual(solution: dict, calcium: np.ndarray, log10_c: np.ndarray):
    concentrations = sorted(set(log10_c))
    rows = {c: np.flatnonzero(log10_c == c) for c in concentrations}

    def residual(p: np.ndarray) -> np.ndarray:
        ca = train._to_params(p)
        parts = [(model.predict_calcium(solution["voltage"][c], ca, solution["tau_k"])["calcium"][None]
                  - calcium[rows[c]]).ravel() for c in concentrations]
        return np.concatenate(parts)
    return residual


def cost_decomposition(r: np.ndarray, calcium: np.ndarray, log10_c: np.ndarray) -> dict:
    """cost = ½Σr² を、係数に依らない部分（within、刺激前の between）と残りに分ける。"""
    within = sum(float(((calcium[log10_c == c] - calcium[log10_c == c].mean(0)) ** 2).sum()) for c in set(log10_c))
    residual_by_row = r.reshape(len(calcium), data.N_FRAMES)       # 行の順は濃度ごとに並べた順
    order = np.concatenate([np.flatnonzero(log10_c == c) for c in sorted(set(log10_c))])
    observed = calcium[order]
    prediction = residual_by_row + observed
    pre = slice(0, data.STIM_FIRST)
    pre_between = 0.0
    for c in sorted(set(log10_c)):
        block = log10_c[order] == c
        mean = observed[block].mean(0)
        pre_between += float(block.sum() * ((mean[pre] - prediction[block][0, pre]) ** 2).sum())
    cost = 0.5 * float(r @ r)
    return dict(cost=cost, constant_within=0.5 * within, constant_before_stimulus=0.5 * pre_between,
                parameter_dependent=cost - 0.5 * within - 0.5 * pre_between,
                max_abs_prediction_before_stimulus=float(np.abs(prediction[:, pre]).max()))


# ---------------------------------------------------------------- ヤコビアン
def jacobian(residual, p, lower, upper, h, method) -> np.ndarray:
    r0 = residual(p)
    columns = []
    for j in range(len(p)):
        e = np.zeros_like(p)
        e[j] = h
        if method == "central":
            col = (residual(p + e) - residual(p - e)) / (2 * h)
        elif upper[j] - p[j] < h:
            col = (r0 - residual(p - e)) / h
        elif p[j] - lower[j] < h:
            col = (residual(p + e) - r0) / h
        else:
            col = (residual(p + e) - residual(p - e)) / (2 * h)
        columns.append(col)
    return np.column_stack(columns)


def cost_difference_gradient(residual, p, h) -> np.ndarray:
    """cost そのものの中心差分（参考。cost が大きいので桁落ちの大きさを示す）。"""
    out = []
    for j in range(len(p)):
        e = np.zeros_like(p)
        e[j] = h
        rp, rm = residual(p + e), residual(p - e)
        out.append((0.5 * rp @ rp - 0.5 * rm @ rm) / (2 * h))
    return np.array(out)


# ---------------------------------------------------------------- 最適性
def optimality(p, g, J, r, lower, upper) -> dict:
    """bounds を考慮した 1 次の最適性と、局所の線形化での予測減少量（関数は評価しない）。"""
    at_upper = upper - p < ACTIVE_TOLERANCE
    at_lower = p - lower < ACTIVE_TOLERANCE
    blocked = (at_upper & (g < 0)) | (at_lower & (g > 0))      # 下る向きが境界の外を向く座標
    projected = np.where(blocked, 0.0, g)

    v = np.ones_like(p)                                          # scipy 1.13.1 の CL_scaling_vector と同じ定義
    v[(g < 0) & np.isfinite(upper)] = (upper - p)[(g < 0) & np.isfinite(upper)]
    v[(g > 0) & np.isfinite(lower)] = (p - lower)[(g > 0) & np.isfinite(lower)]

    free = ~blocked
    step_free = -np.linalg.lstsq(J[:, free], r, rcond=None)[0]   # 境界で止められた座標を固定したガウス・ニュートン方向
    step = np.zeros_like(p)
    step[free] = step_free
    linear_r = r + J @ step
    predicted = 0.5 * float(r @ r) - 0.5 * float(linear_r @ linear_r)
    return dict(at_upper=at_upper, at_lower=at_lower, blocked=blocked, g=g, projected=projected,
                coleman_li=g * v, step=step, predicted_reduction=predicted,
                step_stays_inside=bool(np.all((p + step >= lower) & (p + step <= upper))))


def main():
    with output.run_folder("ca_local_diagnostics", "採用解の Ca 係数の局所数値診断（train のみ、最適化なし）") as folder:
        build(folder)


def build(folder: str) -> None:
    calcium, log10_c = load_train_data()
    check_rows, step_rows, opt_rows, sv_rows, vec_rows = [], [], [], [], []
    for name, run_path in RUNS.items():
        s = load_solution(run_path)
        residual = make_residual(s, calcium, log10_c)
        p, lower, upper = s["p"], s["lower"], s["upper"]
        r = residual(p)
        mse = float(np.mean(r ** 2))
        decomposition = cost_decomposition(r, calcium, log10_c)
        check_rows.append(dict(model=name, n_residuals=r.size, saved_loss=s["saved_loss"], recomputed_mse=mse,
                               diff=mse - s["saved_loss"], ftol_times_cost=FTOL * decomposition["cost"],
                               **decomposition, **{f"p_{k}": v for k, v in zip(NAMES, p)},
                               **{f"distance_to_upper_{k}": v for k, v in zip(NAMES, upper - p)},
                               **{f"distance_to_lower_{k}": v for k, v in zip(NAMES, p - lower)}))

        jacobians = {}
        for method in ("central", "feasible"):
            for h in STEPS:
                J = jacobian(residual, p, lower, upper, h, method)
                jacobians[(method, h)] = J
                g = J.T @ r
                cost_g = cost_difference_gradient(residual, p, h) if method == "central" else np.full(4, np.nan)
                for j, k in enumerate(NAMES):
                    step_rows.append(dict(model=name, method=method, h=h, parameter=k, column_norm=float(np.linalg.norm(J[:, j])),
                                          grad_JTr=float(g[j]), grad_cost_difference=float(cost_g[j])))
        J_scipy = approx_derivative(residual, p, method="2-point", f0=r, bounds=(lower, upper))
        jacobians[("scipy_2point", np.nan)] = J_scipy
        for j, k in enumerate(NAMES):
            step_rows.append(dict(model=name, method="scipy_2point", h=np.nan, parameter=k,
                                  column_norm=float(np.linalg.norm(J_scipy[:, j])), grad_JTr=float((J_scipy.T @ r)[j]),
                                  grad_cost_difference=np.nan))

        for key, J in jacobians.items():
            method, h = key
            if method == "central" and h != PRIMARY_STEP:
                continue
            g = J.T @ r
            o = optimality(p, g, J, r, lower, upper)
            for j, k in enumerate(NAMES):
                opt_rows.append(dict(model=name, method=method, h=h, parameter=k, at_upper=bool(o["at_upper"][j]),
                                     at_lower=bool(o["at_lower"][j]), blocked=bool(o["blocked"][j]), grad=float(o["g"][j]),
                                     projected_grad=float(o["projected"][j]), coleman_li_scaled=float(o["coleman_li"][j]),
                                     gauss_newton_step=float(o["step"][j])))
            opt_rows.append(dict(model=name, method=method, h=h, parameter="(summary)",
                                 grad=float(np.abs(o["g"]).max()), projected_grad=float(np.abs(o["projected"]).max()),
                                 coleman_li_scaled=float(np.abs(o["coleman_li"]).max()),
                                 predicted_reduction=o["predicted_reduction"], step_stays_inside=o["step_stays_inside"]))

            singular_values = np.linalg.svd(J, compute_uv=False)
            Jn = J / np.linalg.norm(J, axis=0)
            _, sn, vt = np.linalg.svd(Jn, full_matrices=False)
            _, _, vt_raw = np.linalg.svd(J, full_matrices=False)
            for i in range(4):
                sv_rows.append(dict(model=name, method=method, h=h, index=i, singular_value=float(singular_values[i]),
                                    singular_value_column_normalized=float(sn[i])))
                vec_rows.append(dict(model=name, method=method, h=h, index=i,
                                     **{f"raw_{k}": float(vt_raw[i, j]) for j, k in enumerate(NAMES)},
                                     **{f"normalized_{k}": float(vt[i, j]) for j, k in enumerate(NAMES)}))

    pd.DataFrame(check_rows).to_csv(os.path.join(folder, "residual_check.csv"), index=False)
    pd.DataFrame(step_rows).to_csv(os.path.join(folder, "jacobian_step_sensitivity.csv"), index=False)
    pd.DataFrame(opt_rows).to_csv(os.path.join(folder, "optimality.csv"), index=False)
    pd.DataFrame(sv_rows).to_csv(os.path.join(folder, "singular_values.csv"), index=False)
    pd.DataFrame(vec_rows).to_csv(os.path.join(folder, "singular_vectors.csv"), index=False)
    print(folder)


if __name__ == "__main__":
    main()
