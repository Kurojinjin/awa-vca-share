"""段階 0（記述的なプロファイル診断。train の中だけ）：凍結した B1 pilot で、ゲートの使用範囲と θ–G0 の補償を見る。

REPORT_A_SEARCH §5・§10。test（10⁻⁷）は読み込まない。G0 の上限は変えない。判定は付けず、記述する。
1 ゲートの使用範囲：凍結した checkpoint の wV（train で推定）による train 4 濃度の V̂ について、
  z = (V̂ − θ)/σ と φ の分布。φ < 0.1（指数の裾）・0.1〜0.9・> 0.9 のフレームの割合（全フレーム・刺激中 200〜399、濃度ごと）
2 プロファイル：G0 を 10, 30, 100, 300, 1000, 3000, 1e4, 1e5 に固定し、θ・σ・τC を train で推定し直す
  （範囲は凍結版と同じ θ [−2, 6]、σ [0.05, 5]、τC [0.1, 30]。開始点は Sobol 16 点、seed 0、least_squares trf、既定の停止条件）
  各 G0 で、train の損失（最小）、θ・σ・τC、θ − σ·ln G0、境界への張り付き、収束の状態、16 開始点の損失の広がりを記録する
  境界に張り付いた・非収束・開始点で解が割れた G0 は「判定保留」と印を付ける
実行:  python -m experiments.reservoir_ca_b1.stage0_gate_profile
出力:  output/reservoir_ca_b1/search_stage0/{gate_usage.csv, profile.csv, profile_starts.csv, meta.json}、figures/profile.png
"""
import json, os
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import qmc

from awa.vca import data as D, train as TR
from awa.vca.model import B1

FROZEN = "output/reservoir_ca_b1/generative_pilot"
OUT = "output/reservoir_ca_b1/search_stage0"
G0_GRID = [10, 30, 100, 300, 1000, 3000, 1e4, 1e5]


def main():
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    cfg = json.load(open(f"{FROZEN}/config.json")); m = B1.load(f"{FROZEN}/checkpoint"); T = D.time_axis()
    man = D.manifest(); man = man[man.log10_concentration.isin(cfg["split"]["train"])].reset_index(drop=True)
    assert -7 not in set(man.log10_concentration)
    V, C, conc = D.load_traces(man); cs = sorted(set(conc))
    Vhat = {c: m.forward(D.stimulus(c), T)["V"] for c in cs}

    rows = []; th, sg = m.ca["theta"], m.ca["sigma"]
    for c in cs + ["all"]:
        v = np.concatenate([Vhat[k] for k in cs]) if c == "all" else Vhat[c]
        st = np.concatenate([Vhat[k][200:400] for k in cs]) if c == "all" else Vhat[c][200:400]
        for win, x in (("all_frames", v), ("stimulus_200_399", st)):
            z = (x - th) / sg; phi = 1 / (1 + np.exp(-z))
            rows.append(dict(log10_c=c, window=win, n_frames=len(x), z_min=z.min(), z_median=np.median(z), z_max=z.max(),
                             phi_max=phi.max(), frac_phi_lt_0p1=np.mean(phi < .1), frac_phi_0p1_0p9=np.mean((phi >= .1) & (phi <= .9)),
                             frac_phi_gt_0p9=np.mean(phi > .9)))
    G = pd.DataFrame(rows); G.to_csv(f"{OUT}/gate_usage.csv", index=False)

    b = cfg["ca"]["bounds"]; idx = {c: np.flatnonzero(conc == c) for c in cs}
    lo = np.array([b["theta"][0], np.log(b["sigma"][0]), np.log(b["tauC"][0])]); hi = np.array([b["theta"][1], np.log(b["sigma"][1]), np.log(b["tauC"][1])])
    starts = lo + qmc.Sobol(3, scramble=True, seed=0).random(16) * (hi - lo); prof, allst = [], []
    for g0 in G0_GRID:
        def resid(p):
            ca = dict(theta=p[0], sigma=np.exp(p[1]), G0=g0, tauC=np.exp(p[2]))
            return np.concatenate([(m.ca_from_v(Vhat[c], T, ca=ca)["F_Ca"][None] - C[idx[c]]).ravel() for c in cs])
        res = []
        for i, s in enumerate(starts):
            r = least_squares(resid, s, bounds=(lo, hi), method="trf"); z = (r.x - lo) / (hi - lo)
            d = dict(G0=g0, start=i, loss=float(np.mean(r.fun ** 2)), status=int(r.status), success=bool(r.success),
                     theta=r.x[0], sigma=np.exp(r.x[1]), tauC=np.exp(r.x[2]),
                     at_bound=[k for k, zz in zip(("theta", "sigma", "tauC"), z) if zz < .01 or zz > .99])
            res.append(d); allst.append(d)
        R = pd.DataFrame(res); best = R.loc[R.loss.idxmin()]; near = R[R.loss <= 1.01 * R.loss.min()]
        split = any((near[k].max() - near[k].min()) > 0.01 * abs(best[k]) for k in ("theta", "sigma", "tauC"))
        flags = (["boundary"] if best.at_bound else []) + (["not_converged"] if not best.success else []) + (["starts_disagree"] if split else [])
        prof.append(dict(G0=g0, loss=best.loss, theta=best.theta, sigma=best.sigma, tauC=best.tauC,
                         theta_minus_sigma_lnG0=best.theta - best.sigma * np.log(g0), at_bound=best.at_bound, success=bool(best.success),
                         n_near_best=int(len(near)), loss_spread_all_starts=float(R.loss.max() / R.loss.min() - 1),
                         status="判定保留（" + "・".join(flags) + "）" if flags else "記述のみ"))
    P = pd.DataFrame(prof); P["loss_rel_to_min"] = P.loss / P.loss.min() - 1
    P.to_csv(f"{OUT}/profile.csv", index=False); pd.DataFrame(allst).to_csv(f"{OUT}/profile_starts.csv", index=False)
    json.dump(dict(frozen=FROZEN, data="train only (10^-9, -8, -6, -5); test 10^-7 not loaded", G0_grid=G0_GRID,
                   bounds=dict(theta=b["theta"], sigma=b["sigma"], tauC=b["tauC"]), starts="Sobol 16 (scramble, seed 0) in (theta, log sigma, log tauC)",
                   optimizer="scipy.optimize.least_squares(method='trf'), default ftol/xtol/gtol 1e-8",
                   frozen_ca=m.ca, note="記述的な診断。判定は付けない。G0 の上限は変更しない"),
              open(f"{OUT}/meta.json", "w"), indent=1, ensure_ascii=False)

    from awa.vca.plotting import setup_plot
    plt = setup_plot(); fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogx(P.G0, P.loss_rel_to_min * 100, "o-"); ax[0].set_ylabel("train の損失（最小からの増分 %）")
    ax[1].semilogx(P.G0, P.theta, "o-", label="θ"); ax[1].semilogx(P.G0, P.theta_minus_sigma_lnG0, "s--", label="θ − σ·ln G0"); ax[1].axhline(6, color="r", lw=.6, ls=":", label="θ の上限")
    ax[1].legend(fontsize=8)
    ax[2].semilogx(P.G0, P.sigma, "o-", label="σ"); ax[2].semilogx(P.G0, P.tauC, "s-", label="τC [s]"); ax[2].legend(fontsize=8)
    for a in ax: a.set_xlabel("固定した G0")
    fig.suptitle("段階 0：G0 を固定したプロファイル（凍結 B1 pilot、train の 4 濃度だけ。記述的な診断）", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/figures/profile.png", dpi=100); plt.close(fig)
    pd.set_option("display.width", 250)
    print(G.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(P.drop(columns=["at_bound"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
