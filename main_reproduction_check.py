"""段階 3 の実装の確認（docs/ca_readout_state_plan.md 3 節・9 節）：保存した main_r3 の予測を、今のコードで (1) 保存した係数から順伝播、(2) 当てはめ直し、で再現できるかを数セルで確かめる。"""
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import coupled_search as cs, fig5_data
from awa_vca import coupled_update as cu

PANELS = dict(Fig1D=("results/2026-12-03/coupled_evaluation/231132", cs.read_folds), Fig5AB_case_b=("results/2026-12-04/fig5_coupled_evaluation/153303", fig5_data.read_folds))
for name, (folder, read_folds) in PANELS.items():
    saved = json.load(open(f"{folder}/config.json"))
    config, run = saved["config"], saved["run"]
    jobs = pd.read_csv(f"{folder}/jobs.csv")
    with np.load(f"{folder}/predictions.npz") as p:
        v_all, ca_all = p["v_hat"], p["ca_hat"]
    pick = jobs[jobs.group == "main_r3"]
    pick = pd.concat([pick[(pick.split_set == 1) & (pick.outer_fold == 1)].head(1), pick[(pick.split_set == 3) & (pick.outer_fold == 2)].iloc[[2]]])
    keys = sorted({(int(r.split_set), int(r.outer_fold)) for r in pick.itertuples()})
    folds = read_folds(config, keys)
    context = cs.make_context(config, folds, run["e_factor"] if "e_factor" in run else config["e_factor"], run["beta"] if "beta" in run else config["beta"], run["n_starts"], run["max_nfev"])
    cs.init_worker(context)
    for row in pick.itertuples():
        point = json.loads(row.point)
        xi = cs.rms_components(cs.single_states(row.seed, point), point["r"])
        x = np.array(list(json.loads(row.coefficients).values()))
        forward = cu.simulate(xi, x, row.e, config["tau_k"])
        d_fwd = max(np.abs(forward["v"] - v_all[row.Index]).max(), np.abs(forward["ca"] - ca_all[row.Index]).max())
        job = dict(job=row.job, model="main", group="main_r3", point=point, split_set=row.split_set, outer_fold=row.outer_fold, seed=row.seed)
        refit = cs.run_job(job)
        d_fit = max(np.abs(refit["v_hat"] - v_all[row.Index]).max(), np.abs(refit["ca_hat"] - ca_all[row.Index]).max())
        print(f"{name} fold {row.split_set}-{row.outer_fold} seed {row.seed}: 係数からの順伝播の最大差 {d_fwd:.3g}、当てはめ直しの最大差 {d_fit:.3g}、"
              f"J_V {refit['row']['j_v']:.10g}/{row.j_v:.10g}、J_Ca {refit['row']['j_ca']:.10g}/{row.j_ca:.10g}、fit_loss {refit['row']['fit_loss']:.10g}/{row.fit_loss:.10g}")
