"""最適化手順の仕様監査（docs/optimization_spec_audit.md）のための小さな検算。学習・探索・係数の変更はしない。

使い方（リポジトリの根から）:
    python audit_checks.py

検算すること:
  1. 保存された Ca の loss の定義（SSE・MSE・RMSE・scipy の cost・平均波形の損失）を、保存済みの予測と実測から計算し直す
  2. search_selected の別解（開始点 9）の損失を、保存された係数から計算し直す
  3. 最終の wV の正規方程式の条件数と、拡大系 lstsq との差（保存した行列から状態を作り直す）
  4. 旧 S1 の保存スコア（legacy/old_output/search_v/scores.npz）から、選択と近最適集合を計算し直す
  5. 旧 S1 の 1 点（候補 1、seed 20261109、全 β）と、凍結 pilot のハイパラ（seed 20261109、β 1）の fold の MSE を、現行コードで計算し直す
  6. 旧 S1 の候補点と Ca の開始点を、記録された生成法（Sobol）から作り直して照合する
  7. 刺激前の予測が係数に依らず 0 であることと、損失のうち係数に依らない部分の割合
結果は results/YYYY-MM-DD/HHMMSS_optimization_audit_checks/ に CSV で保存する。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import qmc

from awa_vca import data, model, output, reservoir, train
from run import check_source_hashes

RUNS = {"pilot": "results/2026-11-09/175603_pilot",
        "search_selected": "results/2026-11-09/175614_search_selected"}
LEGACY = "legacy/old_output"
SELECTED_CANDIDATE = 1


def saved_predictions(folder: str) -> dict:
    saved = np.load(os.path.join(folder, "predictions.npz"))
    out = {}
    for name in saved.files:
        key, c = name.rsplit("_c", 1)
        out.setdefault(float(c), {})[key] = saved[name]
    return out


# ---------------------------------------------------------------- 1・2・7
def calcium_loss_definitions(name, folder, calcium_obs, log10_c, train_cs) -> list:
    """保存された予測から、損失の各定義の値を出す。"""
    pred = saved_predictions(folder)
    starts = pd.read_csv(os.path.join(folder, "calcium_starts.csv"))
    saved_best = float(starts.loss.min())
    residual = np.concatenate([(pred[c]["calcium"][None] - calcium_obs[log10_c == c]).ravel() for c in train_cs])
    sse = float((residual ** 2).sum())
    between = float(sum((log10_c == c).sum() * ((calcium_obs[log10_c == c].mean(0) - pred[c]["calcium"]) ** 2).sum()
                        for c in train_cs))
    n_res = residual.size
    rows = [dict(model=name, saved_name="calcium_starts.csv: loss（最小）", saved_value=saved_best, definition=d, n_residuals=n_res,
                 recomputed=v, diff=v - saved_best)
            for d, v in [("SSE = Σ r²", sse), ("MSE = Σ r² / 残差数", sse / n_res), ("RMSE = √MSE", np.sqrt(sse / n_res)),
                         ("scipy cost = ½ Σ r²", 0.5 * sse), ("平均波形の損失 Σ_c n_c‖ȳ_c − ŷ_c‖² / 残差数", between / n_res)]]
    return rows


def alternative_solution(folder, calcium_obs, log10_c, train_cs, tau_k) -> dict:
    """開始点ごとの係数から損失を計算し直す（全開始点）。"""
    pred = saved_predictions(folder)
    starts = pd.read_csv(os.path.join(folder, "calcium_starts.csv"))
    rows = []
    for _, s in starts.iterrows():
        ca = model.CalciumParams(theta=s.theta, sigma=s.sigma, g0=s.g0, tau_c=s.tau_c)
        r = np.concatenate([(model.predict_calcium(pred[c]["voltage"], ca, tau_k)["calcium"][None]
                             - calcium_obs[log10_c == c]).ravel() for c in train_cs])
        mse = float(np.mean(r ** 2))
        rows.append(dict(start=int(s.start), saved_loss=float(s.loss), recomputed_mse=mse, diff=mse - float(s.loss),
                         at_bound=s.at_bound, status=int(s.status), nfev=int(s.nfev)))
    return rows


def parameter_independent_share(name, folder, voltage, calcium_obs, log10_c, train_cs) -> list:
    """within と、刺激前（予測が 0 に固定）の between を、係数に依らない部分として数える。"""
    pred = saved_predictions(folder)
    pre = slice(0, data.STIM_FIRST)
    rows = []
    for channel, obs in (("voltage", voltage), ("calcium", calcium_obs)):
        max_pre = max(float(np.abs(pred[c][channel][pre]).max()) for c in pred)
        sse = within = between_pre = 0.0
        for c in train_cs:
            o = obs[log10_c == c]
            m = o.mean(0)
            sse += float(((o - pred[c][channel][None]) ** 2).sum())
            within += float(((o - m) ** 2).sum())
            between_pre += float(len(o) * ((m[pre] - pred[c][channel][pre]) ** 2).sum())
        rows.append(dict(model=name, channel=channel, max_abs_prediction_before_stimulus=max_pre, sse=sse,
                         within=within, between_before_stimulus=between_pre,
                         share_within=within / sse, share_between_before_stimulus=between_pre / sse,
                         share_parameter_dependent=(sse - within - between_pre) / sse))
    return rows


# ---------------------------------------------------------------- 3
def readout_conditioning(name, folder, voltage, log10_c, train_cs) -> dict:
    """最終の wV の (Σ n_c X_cᵀX_c + βI) の条件数、ランク、拡大系 lstsq との相対差。"""
    m = model.load(os.path.join(folder, "model"))
    beta_grid = json.load(open(os.path.join(folder, "config.json")))["readout"]["beta_grid"]
    beta_table = pd.read_csv(os.path.join(folder, "beta_selection.csv"))
    score = beta_table.groupby("beta").rmse.mean()
    beta = float(score[score == score.min()].index.max())
    states = {c: reservoir.run(m.matrices, data.stimulus(c), m.alpha_s, m.alpha_v)[1] for c in train_cs}
    gram = sum(int((log10_c == c).sum()) * states[c].T @ states[c] for c in train_cs)
    x_stack = np.vstack([states[c] for c in train_cs for _ in range(int((log10_c == c).sum()))])
    y_stack = np.concatenate([voltage[log10_c == c].ravel() for c in train_cs])
    xa = np.vstack([x_stack, np.sqrt(beta) * np.eye(x_stack.shape[1])])
    ya = np.concatenate([y_stack, np.zeros(x_stack.shape[1])])
    w_lstsq = linalg.lstsq(xa, ya)[0]
    return dict(model=name, beta=beta, beta_grid_size=len(beta_grid), n_rows_stacked=x_stack.shape[0],
                cond_gram=float(np.linalg.cond(gram)), rank_gram=int(np.linalg.matrix_rank(gram)),
                cond_gram_plus_beta=float(np.linalg.cond(gram + beta * np.eye(gram.shape[0]))),
                rel_diff_saved_wV_vs_lstsq=float(np.linalg.norm(m.w_v - w_lstsq) / np.linalg.norm(w_lstsq)),
                dtype=str(x_stack.dtype))


# ---------------------------------------------------------------- 4・5・6
def s1_from_saved_scores() -> tuple:
    d = np.load(os.path.join(LEGACY, "search_v/scores.npz"))
    mse, betas = d["mse"], d["betas"]                        # (candidate, seed, fold, beta)
    per_seed = mse.mean(2)                                     # fold を等しい重みで平均
    s1 = per_seed.mean(1)                                      # seed を等しい重みで平均 → (candidate, beta)
    se = per_seed.std(1, ddof=1) / np.sqrt(mse.shape[1])
    flat = sorted((s1[i, b], -betas[b], i, b) for i in range(s1.shape[0]) for b in range(s1.shape[1]))
    _, _, ib, bb = flat[0]
    second = flat[1]
    near = [(i, b) for i in range(s1.shape[0]) for b in range(s1.shape[1]) if s1[i, b] <= s1[ib, bb] + se[ib, bb]]
    selection = json.load(open(os.path.join(LEGACY, "search_v/selection.json")))
    best_beta_index = s1.argmin(1)
    summary = dict(candidate=int(ib), beta=float(betas[bb]), S1=float(s1[ib, bb]), S1_seed_se=float(se[ib, bb]),
                   saved_candidate=selection["candidate"], saved_beta=selection["beta"], saved_S1=selection["S1"],
                   second_best_S1=float(second[0]), second_best_candidate=int(second[2]), second_best_beta=float(betas[second[3]]),
                   n_near_optimal=len(near), n_pairs=int(s1.size), n_nan=int(np.isnan(mse).sum()),
                   n_candidates_best_beta_at_grid_edge=int(np.isin(best_beta_index, [0, len(betas) - 1]).sum()))
    return summary, mse, betas


def fold_mse_current_code(h: dict, seed: int, betas: list, voltage, log10_c, train_cs) -> np.ndarray:
    """現行コードで、1 つのハイパラ・seed について fold × β の「外した濃度の平均 V 波形との MSE」を出す。(fold, beta)"""
    matrices = reservoir.make_matrices(seed, 100, 100, 0.2, 0.9, h["input_scale"], h["inter_scale"])
    states = {c: reservoir.run(matrices, data.stimulus(c), h["alpha_s"], h["alpha_v"])[1] for c in train_cs}
    is_train = np.isin(log10_c, train_cs)
    terms = train.gram_terms(states, voltage[is_train], log10_c[is_train])
    out = np.empty((len(train_cs), len(betas)))
    for f, held in enumerate(train_cs):
        for b, beta in enumerate(betas):
            w = train.solve_readout(terms, [c for c in train_cs if c != held], beta)
            out[f, b] = np.mean((states[held] @ w - voltage[log10_c == held].mean(0)) ** 2)
    return out


def regenerate_candidates() -> dict:
    """search.json の候補を、記録された生成法 Sobol(d=4, scramble, seed 0).random(256) の対数写像で作り直して照合する。"""
    sp = json.load(open("legacy/experiments/reservoir_ca_b1/configs/search.json"))["search"]
    keys = list(sp["space"])
    lo = np.log([sp["space"][k][0] for k in keys])
    hi = np.log([sp["space"][k][1] for k in keys])
    z = qmc.Sobol(4, scramble=True, seed=0).random(256)
    regenerated = np.exp(lo + z * (hi - lo))
    stored = np.array([[c[k] for k in keys] for c in sp["candidates"]])
    pilot = np.log([0.05, 0.2, 0.1, 0.3])
    dist = np.sqrt((((np.log(stored) - pilot) / (hi - lo)) ** 2).sum(1))
    return dict(keys=";".join(keys), max_rel_diff_regenerated_vs_stored=float(np.max(np.abs(regenerated / stored - 1))),
                pilot_in_candidates=bool((dist < 1e-9).any()), nearest_candidate_to_pilot=int(dist.argmin()),
                nearest_normalized_log_distance=float(dist.min()))


def regenerate_calcium_starts() -> list:
    """現行コードの開始点の作り方で 16 点を作り、旧 pilot・旧 final の ca_starts.csv の開始点と照合する。"""
    bounds = json.load(open("configs/pilot.json"))["calcium"]["bounds"]
    lower, upper = train._search_bounds(bounds)
    starts = lower + qmc.Sobol(4, scramble=True, seed=0).random(16) * (upper - lower)
    regenerated = np.column_stack([starts[:, 0], np.exp(starts[:, 1:])])
    rows = []
    for label, path in [("旧 generative_pilot", "generative_pilot/ca_starts.csv"),
                        ("旧 final_seed20261109", "search_after/final_seed20261109/ca_starts.csv")]:
        old = pd.read_csv(os.path.join(LEGACY, path)).sort_values("start")
        stored = old[["start_theta", "start_sigma", "start_G0", "start_tauC"]].to_numpy()
        rows.append(dict(compared_with=label, max_abs_diff=float(np.max(np.abs(regenerated - stored))),
                         theta_range=f"{regenerated[:, 0].min():.3g}〜{regenerated[:, 0].max():.3g}",
                         sigma_range=f"{regenerated[:, 1].min():.3g}〜{regenerated[:, 1].max():.3g}",
                         g0_range=f"{regenerated[:, 2].min():.3g}〜{regenerated[:, 2].max():.3g}",
                         tau_c_range=f"{regenerated[:, 3].min():.3g}〜{regenerated[:, 3].max():.3g}"))
    return rows


def main():
    with output.run_folder("optimization_audit_checks", "最適化手順の仕様監査のための検算（学習・探索しない）") as folder:
        build(folder)


def build(folder: str) -> None:
    recordings = data.load_recordings("data/recordings.csv")
    check_source_hashes(recordings)
    voltage, calcium_obs, log10_c = data.load_traces(recordings)
    train_cs = sorted(set(log10_c[(recordings.role == "train").to_numpy()]))
    tau_k = 0.4


    loss_rows, alt_rows, share_rows, cond_rows = [], [], [], []
    for name, run_folder in RUNS.items():
        loss_rows += calcium_loss_definitions(name, run_folder, calcium_obs, log10_c, train_cs)
        alt_rows += [dict(model=name, **r) for r in alternative_solution(run_folder, calcium_obs, log10_c, train_cs, tau_k)]
        share_rows += parameter_independent_share(name, run_folder, voltage, calcium_obs, log10_c, train_cs)
        cond_rows.append(readout_conditioning(name, run_folder, voltage, log10_c, train_cs))
    pd.DataFrame(loss_rows).to_csv(os.path.join(folder, "loss_definitions.csv"), index=False)
    pd.DataFrame(alt_rows).to_csv(os.path.join(folder, "calcium_starts_recomputed.csv"), index=False)
    pd.DataFrame(share_rows).to_csv(os.path.join(folder, "parameter_independent_share.csv"), index=False)
    pd.DataFrame(cond_rows).to_csv(os.path.join(folder, "readout_conditioning.csv"), index=False)

    summary, mse, betas = s1_from_saved_scores()
    pd.DataFrame([summary]).to_csv(os.path.join(folder, "s1_selection_recomputed.csv"), index=False)

    sp = json.load(open("legacy/experiments/reservoir_ca_b1/configs/search.json"))["search"]
    cand = sp["candidates"][SELECTED_CANDIDATE]
    h = dict(alpha_s=cand["alphaS"], alpha_v=cand["alphaV"], input_scale=cand["input_scale"], inter_scale=cand["inter_scale"])
    current = fold_mse_current_code(h, 20261109, list(betas), voltage, log10_c, train_cs)
    stored = mse[SELECTED_CANDIDATE, 0]
    pilot_h = dict(alpha_s=0.05, alpha_v=0.2, input_scale=0.1, inter_scale=0.3)
    pilot_current = fold_mse_current_code(pilot_h, 20261109, [1.0], voltage, log10_c, train_cs)[:, 0]
    pilot_stored = pd.read_csv(os.path.join(LEGACY, "search_after/pilot_under_s1.csv")).query("seed == 20261109").V_mse.to_numpy()
    pd.DataFrame([dict(check="候補 1・seed 20261109・全 β・全 fold（scores.npz）", max_abs_diff=float(np.abs(current - stored).max()),
                       max_rel_diff=float(np.max(np.abs(current / stored - 1)))),
                  dict(check="凍結 pilot ハイパラ・seed 20261109・β 1（pilot_under_s1.csv）",
                       max_abs_diff=float(np.abs(pilot_current - pilot_stored).max()),
                       max_rel_diff=float(np.max(np.abs(pilot_current / pilot_stored - 1))))]
                 ).to_csv(os.path.join(folder, "s1_point_recomputed.csv"), index=False)

    pd.DataFrame([regenerate_candidates()]).to_csv(os.path.join(folder, "s1_candidates_regenerated.csv"), index=False)
    pd.DataFrame(regenerate_calcium_starts()).to_csv(os.path.join(folder, "calcium_starts_regenerated.csv"), index=False)

    print(folder)
    for f in sorted(os.listdir(folder)):
        print("==", f)
        print(pd.read_csv(os.path.join(folder, f)).to_string())


if __name__ == "__main__":
    main()
