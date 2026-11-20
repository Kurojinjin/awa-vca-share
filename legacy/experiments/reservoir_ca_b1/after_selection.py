"""選択を固定した後の処理（REPORT_A_SEARCH §10）。output/reservoir_ca_b1/search_v/selection.json を読む（選択はここで変えない）。

1 Ca の fold 内推定：選んだ (h, β) で、各 seed・各 fold の fold-train の V̂ と Ca から θ・σ・G0・τC を推定し、外した濃度の Ca を評価
  （Sobol 16 点、least_squares trf の既定の停止条件、範囲は凍結 pilot と同じで G0 の上限 1e3 も変えない）
2 感度（validation の fold だけ。記述。選択に使わない。test は評価しない）：τK 0.2・0.6、入力の遅れ 0.6・1.2 s、容量 50・200、
  skip RS→V（読み出し [xV, xS]）、対照 u-direct-V（読み出し [xV, u]。skip とは別名）。
  どの条件も各 fold で wV を推定し直し、β は選んだ値に固定。β の全格子での V の MSE の曲線は記述として記録。Ca も各 fold で推定し直す
3 参考：凍結 pilot のハイパラ（αS 0.05、αV 0.2、入力 0.1、層間 0.3、β 1）を同じ手順（S1）で評価（記述のみ）
4 最終：選んだ (h, β) で、5 seed それぞれ train 全体で wV と Ca を推定し、test 10⁻⁷ を 1 回評価
実行:  python -m experiments.reservoir_ca_b1.after_selection
出力:  output/reservoir_ca_b1/search_after/{ca_folds.csv, sensitivity.csv, sensitivity_beta_curve.csv, pilot_under_s1.csv,
       final_test.csv, final_phase_residuals.csv, final_seed*/checkpoint, meta.json}
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json, time
from multiprocessing import Pool
import numpy as np, pandas as pd

from awa.vca import data as D, search as SR, train as TR, evaluate as EV
from awa.vca.model import CA_KEYS

CFG = "experiments/reservoir_ca_b1/configs/search.json"
SEL = "output/reservoir_ca_b1/search_v/selection.json"
OUT = "output/reservoir_ca_b1/search_after"
S = json.load(open(CFG)); BASE = S["base"]; SEEDS = S["search"]["seeds"]; BETAS = S["search"]["beta_grid"]; SELECTED = json.load(open(SEL))
T = D.time_axis()


def train_data():
    man = D.manifest(); man = man[man.log10_concentration.isin(BASE["split"]["train"])].reset_index(drop=True)
    V, C, conc = D.load_traces(man); return V, C, conc


def fold_eval(job):
    """1 つの (条件, seed) について 4 fold。返り値：fold ごとの行のリスト、β 曲線の行のリスト。"""
    cond, seed = job; V, C, conc = train_data(); cs = sorted(set(conc)); n = {c: int((conc == c).sum()) for c in cs}
    h = dict(cond.get("h", SELECTED["params"])); beta = cond.get("beta", SELECTED["beta"])
    cfg = SR.config_for(BASE, seed, h, cond.get("n_nodes"))
    if "tauK" in cond:
        cfg["obs"]["tauK"] = cond["tauK"]
    m = SR.model_for(cfg); F = {c: SR.features(m, SR.stimulus(c, cond.get("delay", 0.0)), cond.get("features", "xV")) for c in cs}
    G = SR.grams(F, {c: V[conc == c].sum(0) for c in cs}); means = {c: V[conc == c].mean(0) for c in cs}
    Cmeans = {c: C[conc == c].mean(0) for c in cs}; rows, curve = [], []
    for held in cs:
        tr = [c for c in cs if c != held]
        for b in BETAS:
            curve.append(dict(condition=cond["name"], seed=seed, held_out=held, beta=b,
                              V_mse=float(np.mean((F[held] @ SR.solve(G, n, tr, b) - means[held]) ** 2))))
        w = SR.solve(G, n, tr, beta); Vhat = {c: F[c] @ w for c in cs}; trm = np.isin(conc, tr)
        row = dict(condition=cond["name"], seed=seed, held_out=held, beta=beta, V_mse=float(np.mean((Vhat[held] - means[held]) ** 2)),
                   V_ind_rmse_median=float(np.median(np.sqrt(np.mean((V[conc == held] - Vhat[held]) ** 2, 1)))))
        if cond.get("ca", True):
            m.wV = w
            ca, starts = TR.fit_ca(m, {c: Vhat[c] for c in tr}, C[trm], conc[trm], T, BASE["ca"]["bounds"], 16, 0)
            St = pd.DataFrame(starts); best = St.loc[St.loss.idxmin()]
            Fc = m.ca_from_v(Vhat[held], T, ca=ca)["F_Ca"]
            row.update(Ca_mse=float(np.mean((Fc - Cmeans[held]) ** 2)), Ca_ind_rmse_median=float(np.median(np.sqrt(np.mean((C[conc == held] - Fc) ** 2, 1)))),
                       Ca_train_loss=float(best.loss), Ca_at_bound=str(best.at_bound), Ca_all_converged=bool((St.status > 0).all()),
                       Ca_n_near_best=int((St.loss <= 1.01 * St.loss.min()).sum()), **ca,
                       logA=float(np.log(ca["G0"]) - ca["theta"] / ca["sigma"]))
        rows.append(row)
    return rows, curve


def final_eval(seed):
    man = D.manifest(); V, C, conc = D.load_traces(man); trm = np.isin(conc, BASE["split"]["train"]); cs = sorted(set(conc[trm]))
    cfg = SR.config_for(BASE, seed, SELECTED["params"]); m = SR.model_for(cfg); n = {c: int((conc == c).sum()) for c in cs}
    F = {c: SR.features(m, D.stimulus(c)) for c in cs}; G = SR.grams(F, {c: V[conc == c].sum(0) for c in cs})
    m.wV = SR.solve(G, n, cs, SELECTED["beta"])
    Vhat = {c: F[c] @ m.wV for c in cs}
    m.ca, starts = TR.fit_ca(m, Vhat, C[trm], conc[trm], T, BASE["ca"]["bounds"], 16, 0)
    m.cfg["readout"]["beta_selected"] = SELECTED["beta"]; m.save(f"{OUT}/final_seed{seed}/checkpoint")
    pd.DataFrame(starts).to_csv(f"{OUT}/final_seed{seed}/ca_starts.csv", index=False)
    rows, ph = [], []
    for c in sorted(set(conc)):
        out = m.forward(D.stimulus(c), T); idx = conc == c; sp = "test" if c in BASE["split"]["test"] else "train"
        for ch, obs, pred in (("V", V[idx], out["V"]), ("Ca", C[idx], out["F_Ca"])):
            f_o, f_p = EV.features(obs.mean(0), ch), EV.features(pred, ch)
            rows.append(dict(seed=seed, log10_c=c, split=sp, channel=ch, n=int(idx.sum()), mse_to_mean=float(np.mean((pred - obs.mean(0)) ** 2)),
                             ind_rmse_median=float(np.median(EV.rmse_individual(pred, obs))),
                             **{f"{k}_obs_mean": float(f_o[k][0]) for k in f_o}, **{f"{k}_pred": float(f_p[k][0]) for k in f_p}, **m.ca))
            for p, d in EV.phase_residuals(pred, obs).items():
                ph.append(dict(seed=seed, log10_c=c, split=sp, channel=ch, phase=p, resid_mean=d["mean"], resid_rmse=d["rmse"],
                               baseline_extension_mean=EV.baseline_extension(obs)[p] if ch == "Ca" else np.nan))
    return rows, ph


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    pilot_h = {k: BASE["reservoir"][k] for k in ("alphaS", "alphaV", "input_scale", "inter_scale")}
    conds = [dict(name="selected"),
             dict(name="tauK_0.2", tauK=0.2), dict(name="tauK_0.6", tauK=0.6),
             dict(name="delay_0.6s", delay=0.6), dict(name="delay_1.2s", delay=1.2),
             dict(name="nodes_50", n_nodes=50), dict(name="nodes_200", n_nodes=200),
             dict(name="skip_RS_to_V", features="xV+xS"), dict(name="control_u_direct_V", features="xV+u"),
             dict(name="frozen_pilot_hparams", h=pilot_h, beta=1.0)]
    jobs = [(c, s) for c in conds for s in SEEDS]
    with Pool(8) as pool:
        res = pool.map(fold_eval, jobs)
        fin = pool.map(final_eval, SEEDS)
    R = pd.DataFrame([r for rows, _ in res for r in rows]); B = pd.DataFrame([r for _, cur in res for r in cur])
    R[R.condition == "selected"].to_csv(f"{OUT}/ca_folds.csv", index=False)
    R[~R.condition.isin(["selected", "frozen_pilot_hparams"])].to_csv(f"{OUT}/sensitivity.csv", index=False)
    R[R.condition == "frozen_pilot_hparams"].to_csv(f"{OUT}/pilot_under_s1.csv", index=False)
    B.to_csv(f"{OUT}/sensitivity_beta_curve.csv", index=False)
    Fm = pd.DataFrame([r for rows, _ in fin for r in rows]); Fp = pd.DataFrame([r for _, ph in fin for r in ph])
    Fm.to_csv(f"{OUT}/final_test.csv", index=False); Fp.to_csv(f"{OUT}/final_phase_residuals.csv", index=False)
    # 報告用の参照（train の平均だけで作った波形を、test の個体平均・個体と比べる。選択には使わない）と、凍結 pilot の test の値
    man = D.manifest(); Va, Ca, ca_c = D.load_traces(man); tr = BASE["split"]["train"]; te = BASE["split"]["test"][0]; ref = []
    pz = np.load("output/reservoir_ca_b1/generative_pilot/predictions.npz")
    for ch, X, key in (("V", Va, "V"), ("Ca", Ca, "F_Ca")):
        M = {k: X[ca_c == k].mean(0) for k in sorted(set(ca_c))}; Xt = X[ca_c == te]
        for nm, w in list(SR.references({k: M[k] for k in tr}, te, tr).items()) + [("frozen_pilot_prediction", pz[f"{key}_c{float(te)}"])]:
            ref.append(dict(channel=ch, reference=nm, mse_to_test_mean=float(np.mean((w - M[te]) ** 2)),
                            ind_rmse_median=float(np.median(np.sqrt(np.mean((Xt - w) ** 2, 1))))))
    pd.DataFrame(ref).to_csv(f"{OUT}/test_references.csv", index=False)
    json.dump(dict(selection=SEL, selected=SELECTED, conditions=conds, seeds=SEEDS, pool=8,
                   threads={k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                   ca_fit="Sobol 16 (scramble, seed 0), least_squares trf default tolerances, bounds as frozen pilot",
                   seconds=round(time.time() - t0, 1)), open(f"{OUT}/meta.json", "w"), indent=1, default=str)
    lp = "output/reservoir_ca_b1/runs.csv"
    pd.DataFrame([dict(run_id="search_after", purpose="Ca fold estimation, sensitivity (validation), final test (5 seeds)", config=CFG, seed=str(SEEDS),
                       split=json.dumps(BASE["split"]), status="completed", seconds=round(time.time() - t0, 1), output=OUT,
                       finished=time.strftime("%Y-%m-%d %H:%M:%S"))]).to_csv(lp, mode="a", header=False, index=False)
    pd.set_option("display.width", 250); f = lambda x: f"{x:.4g}"
    agg = R.groupby("condition", sort=False)[["V_mse", "V_ind_rmse_median", "Ca_mse", "Ca_ind_rmse_median"]].mean()
    print(agg.to_string(float_format=f))
    print(R[R.condition == "selected"][["seed", "held_out", "theta", "sigma", "G0", "tauC", "logA", "Ca_at_bound", "Ca_all_converged"]].to_string(index=False, float_format=f))
    print(Fm[Fm.split == "test"][["seed", "channel", "mse_to_mean", "ind_rmse_median", "peak_obs_mean", "peak_pred", "sustained_obs_mean", "sustained_pred",
                                  "auc_obs_mean", "auc_pred", "post_obs_mean", "post_pred", "G0", "tauC"]].to_string(index=False, float_format=f))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
