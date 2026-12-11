"""awa_vca/coupled/readout_state.py のテスト（docs/coupled/ca_readout_state_plan.md 3 節の再現の条件。合成の例だけ、実データは読まない）。

1. τ_c = τ_z の予測が main（cu.simulate）と一致する（複数の係数の組、許容 1e-12）。
2. τ_c を τ_z に拘束して当てはめると、main の当てはめ（cu.fit_model、同じ開始点・予算）と同じ終点になる（座標・予測の許容 1e-10）。
3. numba 版と numpy 版が一致する（許容 1e-12）。
4. 合成データ（τ_c ≠ τ_z で作った予測）から τ_c を回収する：代表解が met、|ln(τ̂_c/τ_c)| ≤ 0.1。実装の確認であり、実データでの識別性の証明ではない。
最大差・推定値は -s で表示する。
"""
import json

import numpy as np

from awa_vca.coupled import readout_state as cr
from awa_vca.coupled import update as cu

TAU_K, E, R, SEED, N_STARTS = 0.4, 6.0, 3, 20261221, 4
with open("configs/coupled_search.json") as f:
    SETTINGS = json.load(f)["fit"]
CHI_ZM_HIGH = 100.0


def main_vector(**changes) -> np.ndarray:
    values = dict(tau_v=0.5, tau_m=0.8, s=0.4, m_rest=0.3, kappa_q=0.5, tau_z=2.0, gamma_z=1.0, chi_zm=4.0, b_c=5.0, w=np.array([0.8, -0.3, 0.5]))
    values.update(changes)
    return np.concatenate([[values[name] for name in cu.DYNAMIC], values["w"]])


def with_tau_c(x_main: np.ndarray, tau_c: float) -> np.ndarray:
    return np.concatenate([x_main[:cu.N_DYNAMIC], [tau_c], x_main[cu.N_DYNAMIC:]])


def features(n_c: int = 4) -> np.ndarray:
    t = np.arange(600)
    shape = np.where(t < 200, 0.0, np.where(t < 400, 1.0 - np.exp(-(t - 200) / 20.0), np.exp(-(t - 400) / 40.0)))
    return np.array([(0.5 + i) * shape[:, None] * np.array([1.0, 0.5, -0.7]) for i in range(n_c)])


def synthetic_problem(v: np.ndarray, ca: np.ndarray) -> dict:
    """目標 V・Ca (4, 600) → problem（分母は 1、ω は 1）。"""
    ones = np.ones(len(v))
    scales_v = dict(mean=v, d=ones, omega=ones)
    return dict(xi=features(), e=E, tau_k=TAU_K, beta=1e-4, scales_v=scales_v, mean_v=v, d_v=ones, mean_ca=ca, d_ca=ones,
                a_t=float(np.abs(v[:, 200:]).max()))


def max_diff(a: dict, b: dict) -> float:
    return max(float(np.abs(a[name] - b[name]).max()) for name in ("v", "ca"))


def test_tau_c_equal_tau_z_reproduces_main_prediction():
    cases = [main_vector(), main_vector(gamma_z=0.0, chi_zm=0.0), main_vector(tau_z=0.3, kappa_q=3.0), main_vector(tau_z=20.0, chi_zm=50.0, gamma_z=5.0)]
    worst = 0.0
    for x in cases:
        new = cr.simulate(features(), with_tau_c(x, x[cr.TAU_Z]), E, TAU_K)
        worst = max(worst, max_diff(new, cu.simulate(features(), x, E, TAU_K)))
    print(f"\n予測の再現（τ_c = τ_z、{len(cases)} 組）の最大差 {worst:.3g}")
    assert worst <= 1e-12


def test_numba_matches_numpy():
    worst = 0.0
    for tau_c in (0.1, 0.8, 2.0, 30.0):
        x = with_tau_c(main_vector(), tau_c)
        a, b = cr.simulate(features(), x, E, TAU_K), cr.simulate_reference(features(), x, E, TAU_K)
        worst = max(worst, max(float(np.abs(a[name] - b[name]).max()) for name in ("v", "m", "q", "z", "c", "ca")))
    print(f"\nnumba と numpy の最大差 {worst:.3g}")
    assert worst <= 1e-12


def tied_fit(problem: dict) -> dict:
    """τ_c を τ_z に拘束した当てはめ：τ_c を自由な座標から外し、τ_c の座標を τ_z の座標で埋める。開始点・予算は main と同じ。"""
    region = cr.make_region(problem["a_t"], R, CHI_ZM_HIGH)
    n = len(region.names)

    def tied(free):
        return free[free != cr.TAU_C]

    def residual_for(free, tally):
        inner = cr.make_residual(problem, region, np.append(free, cr.TAU_C), tally)
        position = int(np.flatnonzero(free == cr.TAU_Z)[0])
        return lambda u_free: inner(np.append(u_free, u_free[position]))
    sobol = cr.cps.sobol_unit(7, SEED, N_STARTS)
    w_unit = cu.ridge_start(problem["xi"], problem["scales_v"], problem["beta"], cu.make_region(problem["a_t"], R, CHI_ZM_HIGH))
    starts1 = np.hstack([sobol, np.tile(w_unit, (N_STARTS, 1))])
    fitted = cu.fit_stages(residual_for, tied(cr.free_indices(R, False)), tied(cr.free_indices(R, True)), n, starts1, SETTINGS)
    best = cu.representative_endpoint(fitted)
    u = best["u"].copy()
    u[cr.TAU_C] = u[cr.TAU_Z]
    return dict(best=best, u=u, x=cr.cps.unit_to_x(region, u))


def test_tied_fit_reproduces_main_endpoint():
    target = cr.simulate(features(), with_tau_c(main_vector(), 0.8), E, TAU_K)          # main で表しきれない目標
    problem = synthetic_problem(target["v"], target["ca"])
    main = cu.fit_model(problem, problem["a_t"], R, SEED, N_STARTS, SETTINGS, CHI_ZM_HIGH)
    tied = tied_fit(problem)
    u_main_part = np.delete(tied["u"], cr.TAU_C)
    du = float(np.abs(u_main_part - main["best"]["u"]).max())
    dp = max_diff(cr.simulate(problem["xi"], tied["x"], E, TAU_K), cu.simulate(problem["xi"], main["x"], E, TAU_K))
    print(f"\n拘束した当てはめと main：座標の最大差 {du:.3g}、予測の最大差 {dp:.3g}、損失 {tied['best']['loss']:.6g} / {main['best']['loss']:.6g}、"
          f"met {tied['best']['met']} / {main['best']['met']}")
    assert du <= 1e-10 and dp <= 1e-10


def test_synthetic_tau_c_recovery():
    truth = with_tau_c(main_vector(tau_z=5.0), 0.8)
    target = cr.simulate(features(), truth, E, TAU_K)
    problem = synthetic_problem(target["v"], target["ca"])
    fit = cr.fit_model(problem, problem["a_t"], R, SEED, N_STARTS, SETTINGS, CHI_ZM_HIGH)
    best = fit["best"]
    estimate = dict(zip(fit["region"].names, fit["x"]))
    print(f"\n合成の回収：生成 τ_c {truth[cr.TAU_C]:.4g}・τ_z {truth[cr.TAU_Z]:.4g}、推定 τ_c {estimate['tau_c']:.4g}・τ_z {estimate['tau_z']:.4g}、"
          f"損失 {best['loss']:.3g}、met {best['met']}（{best['n_met']}/{best['n_starts']}）、status {best['status']}")
    assert best["met"] and abs(np.log(estimate["tau_c"] / truth[cr.TAU_C])) <= 0.1
