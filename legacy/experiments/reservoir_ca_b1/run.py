"""B1 の smoke test と pilot evaluation（results/reservoir_ca_b1/REPORT_A.md。仕様は §4・§10 で実行前に固定）。

問い:     刺激だけから V と Ca 蛍光を生成し、学習に使わなかった濃度と比べる処理が、再現可能に動くか（生理機構の妥当性は問わない）
データ:   Fig1D の N2（odr-10p）。split は config（pilot：test 10⁻⁷、train 10⁻⁹・10⁻⁸・10⁻⁶・10⁻⁵）
手順:     段階 A  train の個体の V → wV（リッジ。β は train 内の濃度の取り置き）
          段階 B  train の予測 V̂ → θ・σ・G0・τC（有界の非線形最小二乗、Sobol 16 点）
          評価    全濃度の生成、test を含む区分ごとの誤差・特徴量・局面別の残差、基線の延長
          感度    τK 0.2・0.6 s（Ca の段だけ学習し直す）、リザバーの seed 4 つ（全体を学習し直す）。どれも選択には使わない
          参照    各濃度の個体 RMSE の下限の目安＝その濃度の個体を、その濃度の個体平均で予測した RMSE（区分の中だけで作る。比較モデルではない）
実行:     python -m experiments.reservoir_ca_b1.run --config experiments/reservoir_ca_b1/configs/pilot.json
出力:     output/reservoir_ca_b1/<run_mode>/（manifest、config、checkpoint、予測、指標、図、環境、コマンド）
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time
import numpy as np, pandas as pd, scipy

from awa.vca import data as D, train as TR, evaluate as EV
from awa.vca.model import B1, CA_KEYS

OUT = "output/reservoir_ca_b1"


def split_of(c, cfg):
    return "test" if c in cfg["split"]["test"] else ("train" if c in cfg["split"]["train"] else "unused")


def select_data(cfg):
    man = D.manifest(); keep = man.log10_concentration.isin(cfg["data"]["use_concentrations"])
    n = cfg["data"]["individuals_per_concentration"]
    if n is not None:
        keep &= man.groupby("log10_concentration").cumcount() < n
    man = man.copy(); man.loc[~keep, "inclusion_status"] = "excluded"
    man.loc[~keep, "exclusion_reason"] = f"not in run config ({cfg['run_mode']})"
    man["split"] = [split_of(c, cfg) if k else "unused" for c, k in zip(man.log10_concentration, keep)]
    return man


def fit(cfg, V, C, conc, tauK=None, seed=None):
    """段階 A・B。V・C・conc は train の個体だけ。返り値：モデル、記録。"""
    cfg = json.loads(json.dumps(cfg))
    if seed is not None:
        cfg["reservoir"]["seed"] = seed
    if tauK is not None:
        cfg["obs"]["tauK"] = tauK
    m = B1(cfg); T = D.time_axis(); cs = sorted(set(conc))
    XV = TR.concentration_states(m, cs, D.stimulus, len(T))
    beta, beta_rows, score = TR.select_beta(XV, V, conc, cfg["readout"]["beta_grid"])
    m.wV, ridge_info = TR.ridge(*TR.stack(XV, V, conc), beta)
    grid = cfg["readout"]["beta_grid"]; ridge_info["beta_at_grid_edge"] = beta in (grid[0], grid[-1])
    Vhat = {c: XV[c] @ m.wV for c in cs}
    m.ca, starts = TR.fit_ca(m, Vhat, C, conc, T, cfg["ca"]["bounds"], cfg["ca"]["starts"]["n"], cfg["ca"]["starts"]["seed"])
    return m, dict(beta_rows=beta_rows, beta_score=score, ridge=ridge_info, starts=starts)


def evaluate(m, man, V, C, conc, tag=""):
    """全濃度を刺激だけから生成し、区分ごとに比べる。"""
    T = D.time_axis(); rows, ph_rows, preds = [], [], {}
    for c in sorted(set(conc)):
        sp = man.split[conc == c].iloc[0]; out = m.forward(D.stimulus(c), T); preds[c] = out
        idx = conc == c
        for ch, obs, pred in (("V", V[idx], out["V"]), ("Ca", C[idx], out["F_Ca"])):
            r = EV.rmse_individual(pred, obs); floor = EV.rmse_individual(obs.mean(0), obs)
            fo, fp = EV.features(obs, ch), EV.features(pred, ch); fm = EV.features(obs.mean(0), ch)
            rows.append(dict(tag=tag, log10_c=c, split=sp, channel=ch, n=int(idx.sum()), rmse_median=float(np.median(r)),
                             rmse_min=float(r.min()), rmse_max=float(r.max()), rmse_to_mean=float(np.sqrt(np.mean((obs.mean(0) - pred) ** 2))),
                             floor_rmse_median=float(np.median(floor)),
                             **{f"{k}_obs_mean": float(fm[k][0]) for k in fo}, **{f"{k}_pred": float(fp[k][0]) for k in fp},
                             **{f"{k}_obs_ind_sd": float(fo[k].std(ddof=1)) for k in fo}))
            ph = EV.phase_residuals(pred, obs); be = EV.baseline_extension(obs) if ch == "Ca" else {}
            for p, d in ph.items():
                ph_rows.append(dict(tag=tag, log10_c=c, split=sp, channel=ch, phase=p, resid_mean=d["mean"], resid_rmse=d["rmse"],
                                    baseline_extension_mean=be.get(p, np.nan)))
    return pd.DataFrame(rows), pd.DataFrame(ph_rows), preds


def environment():
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    files = ["awa/vca/" + f for f in sorted(os.listdir("awa/vca")) if f.endswith(".py")] + ["experiments/reservoir_ca_b1/run.py"]
    return dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                dtype="float64", device="CPU", base_commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                tracked_changes=git("status", "--porcelain", "--untracked-files=no"),
                code_sha256={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    cfg = json.load(open(a.config)); out = f"{OUT}/{cfg['run_mode']}"; os.makedirs(f"{out}/figures", exist_ok=True); t0 = time.time()
    man = select_data(cfg); man.to_csv(f"{out}/data_manifest.csv", index=False)
    use = man[man.inclusion_status == "included"].reset_index(drop=True)
    use[["recording_id", "log10_concentration", "split", "V_source_file", "V_source_column"]].to_csv(f"{out}/split_manifest.csv", index=False)
    json.dump({f: D.sha256(f) for f in sorted(set(use.V_source_file) | set(use.Ca_source_file))}, open(f"{out}/data_sha256.json", "w"), indent=1)
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    V, C, conc = D.load_traces(use); tr = (use.split == "train").to_numpy()

    m, rec = fit(cfg, V[tr], C[tr], conc[tr])
    m.save(f"{out}/checkpoint")
    pd.DataFrame(rec["beta_rows"]).to_csv(f"{out}/beta_selection.csv", index=False)
    json.dump(rec["ridge"], open(f"{out}/readout_info.json", "w"), indent=1)
    S = pd.DataFrame(rec["starts"]); S.to_csv(f"{out}/ca_starts.csv", index=False)
    met, ph, preds = evaluate(m, use, V, C, conc, tag="main")
    # 再読込した checkpoint から同じ予測になるか（T10 を実データの学習結果で）
    m2 = B1.load(f"{out}/checkpoint"); reload_ok = all(np.array_equal(m2.forward(D.stimulus(c), D.time_axis())[k], preds[c][k])
                                                    for c in preds for k in ("V", "F_Ca"))
    np.savez(f"{out}/predictions.npz", **{f"{k}_c{c}": preds[c][k] for c in preds for k in ("V", "phi", "J", "C", "y", "F_Ca")})

    # 同程度に良い Ca 解（最小の 1.01 倍以内）ごとの test の RMSE（記述だけ、選択に使わない）
    good = S[S.loss <= 1.01 * S.loss.min()]; alt = []
    for _, r in good.iterrows():
        mm = B1(m.cfg, matrices=m.M, wV=m.wV, ca={k: r[k] for k in CA_KEYS}); mt, _, _ = evaluate(mm, use, V, C, conc, tag=f"start{int(r.start)}")
        alt.append(mt)
    sens = [met]
    for tk in cfg["sensitivity"]["tauK"]:
        mm, _ = fit(cfg, V[tr], C[tr], conc[tr], tauK=tk); mt, _, _ = evaluate(mm, use, V, C, conc, tag=f"tauK{tk}")
        mt["tauC"] = mm.ca["tauC"]; mt["G0"] = mm.ca["G0"]; mt["theta"] = mm.ca["theta"]; mt["sigma"] = mm.ca["sigma"]; sens.append(mt)
    for sd in cfg["sensitivity"]["reservoir_seeds"]:
        mm, rr = fit(cfg, V[tr], C[tr], conc[tr], seed=sd); mt, _, _ = evaluate(mm, use, V, C, conc, tag=f"seed{sd}")
        mt["beta"] = rr["ridge"]["beta"]; mt["tauC"] = mm.ca["tauC"]; sens.append(mt)
    met.to_csv(f"{out}/metrics.csv", index=False); ph.to_csv(f"{out}/phase_residuals.csv", index=False)
    if alt: pd.concat(alt).to_csv(f"{out}/metrics_alternative_ca_solutions.csv", index=False)
    pd.concat(sens).to_csv(f"{out}/metrics_sensitivity.csv", index=False)
    params = dict(beta=rec["ridge"]["beta"], **m.ca, tauK=m.tauK, n_good_ca_solutions=int(len(good)),
                  good_ca_range={k: [float(good[k].min()), float(good[k].max())] for k in CA_KEYS},
                  best_at_bound=S.loc[S.loss.idxmin(), "at_bound"], C_rest=m.rest()["C"], phi_rest=float(m.rest()["C"] / (m.ca["tauC"] * m.ca["G0"])),
                  reload_identical=bool(reload_ok))
    json.dump(params, open(f"{out}/parameters.json", "w"), indent=1, default=str)
    json.dump(environment(), open(f"{out}/environment.json", "w"), indent=1)
    with open(f"{out}/command.txt", "w") as f:
        f.write(" ".join(["python", "-m", "experiments.reservoir_ca_b1.run"] + sys.argv[1:]) + "\n")
    elapsed = time.time() - t0
    log = dict(run_id=cfg["run_mode"], purpose=cfg["run_mode"], config=a.config, seed=cfg["reservoir"]["seed"], split=json.dumps(cfg["split"]),
               status="completed", seconds=round(elapsed, 1), output=out, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    lp = f"{OUT}/runs.csv"; pd.DataFrame([log]).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
    from experiments.reservoir_ca_b1.figures import make_all
    make_all(out, use, V, C, conc, preds, m, cfg)
    pd.set_option("display.width", 250)
    print(json.dumps(params, indent=1, default=str)); print(json.dumps(rec["ridge"], indent=1))
    print(met[["log10_c", "split", "channel", "n", "rmse_median", "rmse_to_mean", "floor_rmse_median", "peak_obs_mean", "peak_pred",
               "sustained_obs_mean", "sustained_pred", "auc_obs_mean", "auc_pred", "post_obs_mean", "post_pred"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"{elapsed:.1f} s")


if __name__ == "__main__":
    main()
