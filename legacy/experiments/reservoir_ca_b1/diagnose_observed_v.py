"""診断（diagnostic_observed_V_to_Ca）：観測 V から Ca の段だけを動かし、Ca 変換の側だけで当てはまるかを見る。

これは「刺激だけから V と Ca を共同生成した結果」ではない。原因の切り分け用。
データと split は pilot と同じ。train の各個体の観測 V（%ΔF/F0）で、その個体の Ca を作り、θ・σ・G0・τC を推定する
（範囲・開始点・最適化は pilot と同じ）。test の各個体は、その個体の観測 V から Ca を作って比べる。
観測 V の基礎状態：個体ごとに V_rest = 0（公開データの F0 は刺激直前）として、Ca は C_rest から始める。
実行:  python -m experiments.reservoir_ca_b1.diagnose_observed_v --config experiments/reservoir_ca_b1/configs/pilot.json
出力:  output/reservoir_ca_b1/diagnostic_observed_V_to_Ca/{ca_starts.csv, parameters.json, metrics.csv, phase_residuals.csv, figures/diag_Ca.png}
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa.vca import data as D, train as TR, evaluate as EV
from awa.vca.model import B1, CA_KEYS
from experiments.reservoir_ca_b1.run import select_data, OUT


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    cfg = json.load(open(a.config)); out = f"{OUT}/diagnostic_observed_V_to_Ca"; os.makedirs(f"{out}/figures", exist_ok=True)
    use = select_data(cfg); use = use[use.inclusion_status == "included"].reset_index(drop=True)
    V, C, conc = D.load_traces(use); tr = (use.split == "train").to_numpy(); T = D.time_axis(); m = B1(cfg)

    def resid(p, idx):
        ca = TR._to_params(p)
        return np.concatenate([m.ca_from_v(V[i], T, ca=ca)["F_Ca"] - C[i] for i in idx])

    lo, hi = TR._bounds(cfg["ca"]["bounds"]); st = cfg["ca"]["starts"]
    starts = lo + qmc.Sobol(4, scramble=True, seed=st["seed"]).random(st["n"]) * (hi - lo); runs = []
    for i, s in enumerate(starts):
        r = least_squares(resid, s, bounds=(lo, hi), args=(np.flatnonzero(tr),), method="trf"); z = (r.x - lo) / (hi - lo)
        runs.append(dict(start=i, loss=float(np.mean(r.fun ** 2)), status=int(r.status),
                         at_bound=[k for k, zz in zip(CA_KEYS, z) if zz < .01 or zz > .99], **TR._to_params(r.x)))
    S = pd.DataFrame(runs); S.to_csv(f"{out}/ca_starts.csv", index=False); best = S.loc[S.loss.idxmin()]
    ca = {k: float(best[k]) for k in CA_KEYS}; good = S[S.loss <= 1.01 * S.loss.min()]
    json.dump(dict(**ca, tauK=m.tauK, at_bound=best.at_bound, n_good=int(len(good)),
                   good_range={k: [float(good[k].min()), float(good[k].max())] for k in CA_KEYS},
                   note="観測 V を入力にした診断。共同生成の結果ではない"), open(f"{out}/parameters.json", "w"), indent=1, default=str)
    rows, ph_rows = [], []; plt = None
    from awa.vca.plotting import setup_plot
    plt = setup_plot(); cs = sorted(set(conc)); fig, ax = plt.subplots(1, len(cs), figsize=(4.2 * len(cs), 3.6), sharey=True)
    for j, c in enumerate(cs):
        idx = np.flatnonzero(conc == c); sp = use.split[idx[0]]
        P = np.array([m.ca_from_v(V[i], T, ca=ca)["F_Ca"] for i in idx]); O = C[idx]
        r = np.sqrt(np.mean((P - O) ** 2, 1))
        rows.append(dict(log10_c=c, split=sp, n=len(idx), rmse_median=float(np.median(r)), rmse_min=float(r.min()), rmse_max=float(r.max()),
                         rmse_mean_vs_mean=float(np.sqrt(np.mean((P.mean(0) - O.mean(0)) ** 2)))))
        for ph, (a0, b0) in EV.PHASES.items():
            s = EV._sl(a0, b0); d = O[:, s] - P[:, s]
            ph_rows.append(dict(log10_c=c, split=sp, phase=ph, resid_mean=float(d.mean()), resid_rmse=float(np.sqrt(np.mean(d ** 2)))))
        ax[j].plot(T, O.mean(0), color="#eb6834" if sp == "test" else "#2a78d6", label="実測 Ca の平均")
        ax[j].plot(T, P.mean(0), "k--", label="観測 V から作った Ca の平均"); ax[j].set_title(f"10^{c}（{sp}、{len(idx)} 個体）", fontsize=9)
        ax[j].axvspan(10, 20, color="y", alpha=.1); ax[j].set_xlabel("時刻 [s]")
    ax[0].legend(fontsize=7); ax[0].set_ylabel("Ca [%ΔF/F0]")
    fig.suptitle("診断：観測 V（個体ごと）→ Ca。共同生成ではない。Fig1D N2、K 1 次 τK = 0.4 s（近似）", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/figures/diag_Ca.png", dpi=100); plt.close(fig)
    M = pd.DataFrame(rows); M.to_csv(f"{out}/metrics.csv", index=False); pd.DataFrame(ph_rows).to_csv(f"{out}/phase_residuals.csv", index=False)
    lp = f"{OUT}/runs.csv"
    pd.DataFrame([dict(run_id="diagnostic_observed_V_to_Ca", purpose="diagnostic_observed_V_to_Ca", config=a.config, seed="n/a (no reservoir)",
                       split=json.dumps(cfg["split"]), status="completed", seconds=np.nan, output=out,
                       finished=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))]).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
    print(json.dumps(ca, indent=1)); print(M.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
