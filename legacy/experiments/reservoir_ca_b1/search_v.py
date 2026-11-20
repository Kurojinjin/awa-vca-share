"""主探索（S1：V だけで選ぶ）。REPORT_A_SEARCH §2〜4・§10、config は configs/search.json（候補・β・seed・同点の規則を含む）。

各候補 h（Sobol 256 点）× seed 5 × fold 4（train の濃度を 1 つ外す）× β 10 点で、fold の train の全個体・全フレームを
等しい重みにしたリッジで wV を解き、外した濃度の個体平均の V 波形との MSE を出す。
S1(h, β) = fold の等しい重みの平均を、seed の等しい重みで平均したもの。β は全 seed・全 fold で共通の 1 値。
(h, β) の組を S1 の最小で選ぶ（同点は大きい β、次に小さい候補番号）。fold ごとに β を選び直すことはしない。
Ca はここでは推定しない（選択の固定後に after_selection.py）。test（10⁻⁷）は読み込まない。
実行:  python -m experiments.reservoir_ca_b1.search_v
出力:  output/reservoir_ca_b1/search_v/{scores.npz, s1_table.csv, references.csv, selection.json, landscape.json, meta.json}
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json, time
import numpy as np, pandas as pd

from awa.vca import data as D, search as SR

CFG = "experiments/reservoir_ca_b1/configs/search.json"
OUT = "output/reservoir_ca_b1/search_v"


def load_train(base):
    man = D.manifest(); man = man[man.log10_concentration.isin(base["split"]["train"])].reset_index(drop=True)
    assert -7 not in set(man.log10_concentration)
    V, _, conc = D.load_traces(man)
    return man, V, conc


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    S = json.load(open(CFG)); base = S["base"]; sp = S["search"]
    man, V, conc = load_train(base); cs = sorted(set(conc)); n = {c: int((conc == c).sum()) for c in cs}
    means = {c: V[conc == c].mean(0) for c in cs}; Ysum = {c: V[conc == c].sum(0) for c in cs}
    cands, betas, seeds = sp["candidates"], sp["beta_grid"], sp["seeds"]
    mse = np.full((len(cands), len(seeds), len(cs), len(betas)), np.nan); ind = np.full_like(mse, np.nan)
    for i, h in enumerate(cands):
        for s, sd in enumerate(seeds):
            m = SR.model_for(SR.config_for(base, sd, h))
            F = {c: SR.features(m, D.stimulus(c)) for c in cs}; G = SR.grams(F, Ysum)
            for f, held in enumerate(cs):
                tr = [c for c in cs if c != held]
                for b, beta in enumerate(betas):
                    pred = F[held] @ SR.solve(G, n, tr, beta)
                    mse[i, s, f, b] = np.mean((pred - means[held]) ** 2)
                    ind[i, s, f, b] = np.median(np.sqrt(np.mean((V[conc == held] - pred) ** 2, 1)))
        if i % 32 == 31:
            print(f"{i + 1}/{len(cands)}  {time.time() - t0:.0f} s", flush=True)
    np.savez(f"{OUT}/scores.npz", mse=mse, ind_rmse_median=ind, folds=np.array(cs), betas=np.array(betas), seeds=np.array(seeds))

    per_seed = mse.mean(2)                       # (cand, seed, beta)：fold の等しい重み
    s1 = per_seed.mean(1)                        # (cand, beta)：seed の等しい重み
    se = per_seed.std(1, ddof=1) / np.sqrt(len(seeds))
    order = sorted(((s1[i, b], -betas[b], i, b) for i in range(len(cands)) for b in range(len(betas))))
    _, _, ib, bb = order[0]
    near = [(i, b) for i in range(len(cands)) for b in range(len(betas)) if s1[i, b] <= s1[ib, bb] + se[ib, bb]]
    interior = [cs.index(c) for c in cs if min(cs) < c < max(cs)]; edge = [cs.index(c) for c in (min(cs), max(cs))]
    rows = []
    for i in range(len(cands)):
        for b in range(len(betas)):
            rows.append(dict(candidate=i, beta=betas[b], **cands[i], S1=s1[i, b], S1_seed_se=se[i, b],
                             S1_interior_folds=mse[i, :, interior, b].mean(), S1_edge_folds=mse[i, :, edge, b].mean(),
                             ind_rmse_median_mean=ind[i, :, :, b].mean(),
                             **{f"S1_fold{c}": mse[i, :, k, b].mean() for k, c in enumerate(cs)}))
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/s1_table.csv", index=False)

    ref = []
    for held in cs:
        r = SR.references(means, held, cs); Vi = V[conc == held]
        for nm, w in r.items():
            if w is not None:
                ref.append(dict(held_out=held, reference=nm, mse_to_mean=float(np.mean((w - means[held]) ** 2)),
                                ind_rmse_median=float(np.median(np.sqrt(np.mean((Vi - w) ** 2, 1))))))
        own = np.median(np.sqrt(np.mean((Vi - means[held]) ** 2, 1)))
        ref.append(dict(held_out=held, reference="held-out concentration's own individual mean (aux only)", mse_to_mean=0.0, ind_rmse_median=float(own)))
    R = pd.DataFrame(ref); R.to_csv(f"{OUT}/references.csv", index=False)

    best_per_cand = s1.min(1)
    sel = dict(candidate=int(ib), beta=betas[bb], params=cands[ib], S1=float(s1[ib, bb]), S1_seed_se=float(se[ib, bb]),
               S1_per_seed=per_seed[ib, :, bb].tolist(), S1_per_fold={str(c): float(mse[ib, :, k, bb].mean()) for k, c in enumerate(cs)},
               beta_at_grid_edge=bb in (0, len(betas) - 1),
               params_at_range_edge=[k for k, (a, b) in sp["space"].items() if not (a * 1.05 < cands[ib][k] < b / 1.05)],
               best_beta_per_seed_for_selected_candidate=[betas[int(np.argmin(per_seed[ib, s]))] for s in range(len(seeds))])
    land = dict(n_near_optimal=len(near), near_optimal_candidates=sorted({int(i) for i, _ in near}),
                near_optimal_betas=sorted({betas[b] for _, b in near}),
                near_optimal_param_ranges={k: [min(cands[i][k] for i, _ in near), max(cands[i][k] for i, _ in near)] for k in sp["space"]},
                S1_best=float(s1[ib, bb]), S1_seed_se_at_best=float(se[ib, bb]),
                S1_best_per_candidate_quantiles={q: float(np.quantile(best_per_cand, q)) for q in (0, .1, .5, .9, 1)},
                median_seed_se_over_pairs=float(np.median(se)))
    json.dump(sel, open(f"{OUT}/selection.json", "w"), indent=1); json.dump(land, open(f"{OUT}/landscape.json", "w"), indent=1)
    json.dump(dict(config=CFG, n_train_individuals=len(man), folds=cs, seconds=round(time.time() - t0, 1),
                   threads={k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}, process="single"),
              open(f"{OUT}/meta.json", "w"), indent=1)
    lp = "output/reservoir_ca_b1/runs.csv"
    pd.DataFrame([dict(run_id="search_v", purpose="hyperparameter search (S1, V only)", config=CFG, seed=str(seeds), split=json.dumps(base["split"]),
                       status="completed", seconds=round(time.time() - t0, 1), output=OUT, finished=time.strftime("%Y-%m-%d %H:%M:%S"))]
                 ).to_csv(lp, mode="a", header=False, index=False)
    print(json.dumps(sel, indent=1)); print(json.dumps(land, indent=1)); print(R.to_string(index=False))


if __name__ == "__main__":
    main()
