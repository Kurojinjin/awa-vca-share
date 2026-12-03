"""採用判定と継続の規則（設計草案 第 5 版 6.5・7.1 節、awa_vca/voltage_fit.py）の回帰テスト。合成入力だけ。

前半は least_squares の呼び出しを模擬して、判定表の各行と継続の回数を確かめる。後半は実際の least_squares で、停止と継続のフローを確かめる。
"""
import types
import warnings

import numpy as np
import pytest
from scipy.optimize import least_squares

import voltage_numeric_checks as vnc
from awa_vca import record_cv_objective as ro
from awa_vca import voltage_amplification as va
from awa_vca import voltage_fit as vf
from tests.test_voltage_models import small_config

TOL = 1e-6
SETTINGS = dict(ftol=1e-8, xtol=1e-8, gtol=1e-6, max_nfev=200, tol_opt=TOL, continuation=dict(ftol=None, xtol=None, gtol=1e-6, max_nfev=200))


@pytest.fixture(scope="module")
def setup():
    base = small_config()
    syn = vnc.build_synthetic(base)
    dataset, n = syn["d1"], syn["x"].shape[2]
    init = ro.passive_initial(syn["x"], dataset["scales"], vnc.tau_grid(base), 1e-2, 1e-12, 1e-9)
    p0 = vf.d1_start_points(init["w"], 0.2, dataset["a_t"])["D1-b"]
    lower, upper = vf.d1_bounds(n, dataset["a_t"])
    return dict(syn=syn, dataset=dataset, p0=p0, lower=lower, upper=upper)


def fake_solver(outcomes: list, calls: list):
    """least_squares の代わり：呼ばれるたびに outcomes の次の (status, optimality, cost) を返す。x は入力の x0 に 1e-3 足したもの。"""
    def solver(fun, x0, **kwargs):
        status, optimality, cost = outcomes[len(calls)]
        calls.append(kwargs)
        return types.SimpleNamespace(x=x0 + 1e-3, status=status, message=f"fake {status}", nfev=5, njev=4, optimality=optimality, cost=cost)
    return solver


def always_valid(p, x, scales, a_t, start):
    return dict(valid=True, max_abs_v=1.0, v_limit=10.0, radius=0.5)


def run_series(setup, monkeypatch, outcomes, validity_of=always_valid):
    calls = []
    monkeypatch.setattr(vf, "least_squares", fake_solver(outcomes, calls))
    s = setup
    points = vf.fit_series(va.d1_forward, va.d1_jacobian, validity_of, s["p0"], s["lower"], s["upper"], s["syn"]["x"], s["dataset"]["scales"],
                           s["dataset"]["a_t"], 1e-2, "D1-b", SETTINGS)
    return points, calls


# ---------------------------------------------------------------- 判定表（模擬）
def test_status_zero_with_first_order_met_is_adopted_without_continuation(setup, monkeypatch):
    points, calls = run_series(setup, monkeypatch, [(0, 0.5 * TOL, 0.1)])
    assert len(calls) == 1 and len(points) == 1
    p = points[0]
    assert p["adopted"] and p["met_first_order"] and not p["solver_success"] and p["status"] == 0 and not p["old_rule_converged"]


def test_success_status_with_first_order_unmet_continues_once(setup, monkeypatch):
    points, calls = run_series(setup, monkeypatch, [(2, 10 * TOL, 0.1), (1, 0.5 * TOL, 0.1)])
    assert len(calls) == 2 and [p["stage"] for p in points] == ["first", "continued"]
    assert points[0]["solver_success"] and not points[0]["met_first_order"] and not points[0]["adopted"]
    assert points[1]["adopted"]
    assert calls[0]["ftol"] == 1e-8 and calls[0]["xtol"] == 1e-8 and calls[0]["gtol"] == 1e-6 and calls[0]["max_nfev"] == 200
    assert calls[1]["ftol"] is None and calls[1]["xtol"] is None and calls[1]["gtol"] == 1e-6 and calls[1]["max_nfev"] == 200


def test_continuation_happens_at_most_once(setup, monkeypatch):
    """継続の後も未達なら未達で、3 回目の呼び出しは無い（outcomes を 3 つ用意しても 2 回だけ）。"""
    points, calls = run_series(setup, monkeypatch, [(2, 10 * TOL, 0.1), (0, 5 * TOL, 0.1), (1, 0.1 * TOL, 0.1)])
    assert len(calls) == 2 and len(points) == 2
    assert not points[1]["adopted"] and points[1]["valid"] and not points[1]["met_first_order"]


def test_continuation_starts_from_first_stage_end_and_does_not_overwrite_it(setup, monkeypatch):
    points, calls = run_series(setup, monkeypatch, [(2, 10 * TOL, 0.1), (1, 0.5 * TOL, 0.05)])
    first, continued = points
    np.testing.assert_allclose(first["params"], setup["p0"] + 1e-3)
    np.testing.assert_allclose(continued["start_params"], first["params"])
    np.testing.assert_allclose(continued["params"], first["params"] + 1e-3)
    assert first["cost"] == 0.1 and continued["cost"] == 0.05 and first["status"] == 2 and continued["status"] == 1


def test_invalid_continuation_keeps_valid_first_stage_point(setup, monkeypatch):
    def invalid_after_continuation(p, x, scales, a_t, start):
        return dict(valid=not start.endswith("+cont"), max_abs_v=1.0, v_limit=10.0, radius=0.5)
    points, _ = run_series(setup, monkeypatch, [(2, 10 * TOL, 0.1), (1, 0.5 * TOL, 0.05)], invalid_after_continuation)
    assert points[0]["valid"] and not points[0]["adopted"]
    assert not points[1]["valid"] and not points[1]["adopted"]
    candidates = [vf.special_candidate("S_C", 10.0, False)] + [vf.end_candidate(p, 0.0) for p in points]
    selection = vf.select_representative(candidates, 1e-12, 1e-9)
    assert (selection["label"], selection["name"]) == ("unmet_only", "D1-b")                      # 感度の確認用に第 1 段の点が残る


def test_invalid_first_stage_is_not_continued(setup, monkeypatch):
    def invalid(p, x, scales, a_t, start):
        return dict(valid=False, max_abs_v=100.0, v_limit=10.0, radius=0.5)
    points, calls = run_series(setup, monkeypatch, [(2, 10 * TOL, 0.1), (1, 0.5 * TOL, 0.1)], invalid)
    assert len(calls) == 1 and not points[0]["valid"] and not points[0]["adopted"]


def test_solver_warnings_are_saved_with_location(setup, monkeypatch):
    def warning_solver(fun, x0, **kwargs):
        warnings.warn("overflow encountered in power", RuntimeWarning)
        warnings.warn("divide by zero encountered in scalar divide", RuntimeWarning)
        return types.SimpleNamespace(x=x0, status=0, message="fake", nfev=1, njev=1, optimality=0.5 * TOL, cost=0.1)
    monkeypatch.setattr(vf, "least_squares", warning_solver)
    s = setup
    record = vf.fit_from_start(va.d1_forward, va.d1_jacobian, s["p0"], s["lower"], s["upper"], s["syn"]["x"], s["dataset"]["scales"], 1e-2, "D1-b", SETTINGS)
    assert record["solver_warning_count"] == 2
    w = record["solver_warnings"][0]
    assert w["category"] == "RuntimeWarning" and "overflow" in w["message"] and w["filename"].endswith("test_acceptance_rule.py") and w["lineno"] > 0
    assert record["met_first_order"]                                                              # 警告があっても判定は変わらない


def test_nonfinite_still_stops(setup, monkeypatch):
    monkeypatch.setattr(vf, "least_squares", lambda fun, x0, **kwargs: (_ for _ in ()).throw(vf.NonFiniteError("D1-b", 3, x0, -9.0, 10, "v")))
    s = setup
    with pytest.raises(vf.NonFiniteError):
        vf.fit_series(va.d1_forward, va.d1_jacobian, always_valid, s["p0"], s["lower"], s["upper"], s["syn"]["x"], s["dataset"]["scales"],
                      s["dataset"]["a_t"], 1e-2, "D1-b", SETTINGS)


def test_special_record_marks_first_order_as_not_applicable():
    special = dict(p=np.zeros(3), standard=("tau_m", "s", "m_rest"))
    record = vf.special_record("S_C", special, 0.3, dict(valid=True, max_abs_v=1.0, radius=0.5), dict(origin="C の初期解", tau_v_init=0.2))
    assert record["met_first_order"] is None and record["solver_success"] is None and record["first_order_judgement"].startswith("判定対象外")
    assert record["source"]["origin"] == "C の初期解" and record["standard"] == ("tau_m", "s", "m_rest")
    assert vf.special_candidate("S_C", 0.6, True)["met"] is None


def test_d2_representative_input_only_for_special_or_optimized(setup, monkeypatch):
    points, _ = run_series(setup, monkeypatch, [(2, 10 * TOL, 0.1), (1, 0.5 * TOL, 0.05)])
    specials = dict(S_C=dict(p=np.ones(3), standard=("tau_m",)))
    candidates = [vf.special_candidate("S_C", 10.0, True)] + [vf.end_candidate(p, 0.0) for p in points]
    optimized = vf.select_representative(candidates, 1e-12, 1e-9)
    rep = vf.d2_representative_input(optimized, candidates, specials, points)
    assert optimized["name"] == "D1-b+cont" and rep["standard"] == () and np.array_equal(rep["p"], points[1]["params"])
    special = vf.select_representative(candidates[:1], 1e-12, 1e-9)
    assert vf.d2_representative_input(special, candidates[:1], specials, points)["standard"] == ("tau_m",)
    unmet = vf.select_representative([vf.end_candidate(points[0], 0.0)], 1e-12, 1e-9)
    assert unmet["label"] == "unmet_only" and vf.d2_representative_input(unmet, [vf.end_candidate(points[0], 0.0)], specials, points) is None


# ---------------------------------------------------------------- gtol と採用の基準の対応（実際の least_squares）
@pytest.mark.parametrize("scale", [0.1, 30.0])
def test_gtol_stop_implies_first_order_criterion(scale):
    """ftol = xtol = None、gtol = 1e-6 で止まれば q_opt < 1e-6（cost < 1 と cost > 1 の両方）。"""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(40, 6))
    b = scale * rng.normal(size=40)
    result = least_squares(lambda p: a @ p + 0.1 * p ** 3 @ np.ones((6, 40)) - b, np.zeros(6), jac=lambda p: a + 0.3 * (p ** 2)[None, :] * np.ones((40, 6)),
                           method="trf", x_scale="jac", ftol=None, xtol=None, gtol=1e-6, max_nfev=500)
    assert result.status == 1
    assert (result.cost > 1) == (scale > 1)
    assert vf.first_order_ratio(result.optimality, result.cost) < 1e-6 and vf.meets_first_order(result.optimality, result.cost, 1e-6)


def test_first_order_and_gtol_are_not_equivalent_when_cost_exceeds_one():
    assert vf.meets_first_order(optimality=5e-5, cost=100.0, tol_opt=1e-6)                     # optimality ≥ 1e-6 でも採用の基準を満たす
    assert not vf.meets_first_order(optimality=5e-6, cost=0.5, tol_opt=1e-6)


# ---------------------------------------------------------------- 停止と継続のフロー（実際の least_squares、合成入力）
def test_real_flow_continues_once_from_unmet_first_stage(setup):
    """第 1 段を max_nfev = 3 で止めて未達にし、継続（ftol = xtol = None、gtol = 1e-6）が 1 回だけ起き、第 1 段の点が残ることを確かめる。"""
    s = setup
    settings = dict(SETTINGS, max_nfev=3)
    points = vf.fit_series(va.d1_forward, va.d1_jacobian, vf.d1_validity, s["p0"], s["lower"], s["upper"], s["syn"]["x"], s["dataset"]["scales"],
                           s["dataset"]["a_t"], 1e-2, "D1-b", settings)
    first = points[0]
    assert first["stage"] == "first" and first["settings"]["max_nfev"] == 3 and first["settings"]["gtol"] == 1e-6
    assert first["valid"] and not first["met_first_order"]
    assert len(points) == 2
    continued = points[1]
    assert continued["settings"]["ftol"] is None and continued["settings"]["xtol"] is None and continued["settings"]["max_nfev"] == 200
    np.testing.assert_array_equal(continued["start_params"], first["params"])
    assert continued["cost"] <= first["cost"]
    assert continued["q_opt"] == pytest.approx(continued["optimality"] / max(1.0, continued["cost"]))
    if continued["status"] == 1:
        assert continued["met_first_order"]                                                     # gtol 停止は基準の十分条件


def test_real_flow_does_not_continue_when_first_stage_meets_criterion(setup):
    """第 1 段が基準を満たした場合（継続の点から始め直すと既に停留点）は継続しない。"""
    s = setup
    settings = dict(SETTINGS, max_nfev=3)
    points = vf.fit_series(va.d1_forward, va.d1_jacobian, vf.d1_validity, s["p0"], s["lower"], s["upper"], s["syn"]["x"], s["dataset"]["scales"],
                           s["dataset"]["a_t"], 1e-2, "D1-b", settings)
    if not points[-1]["met_first_order"]:
        pytest.skip("この合成入力では継続の後も未達（前のテストで記録される）")
    again = vf.fit_series(va.d1_forward, va.d1_jacobian, vf.d1_validity, points[-1]["params"], s["lower"], s["upper"], s["syn"]["x"],
                          s["dataset"]["scales"], s["dataset"]["a_t"], 1e-2, "D1-b", SETTINGS)
    assert len(again) == 1 and again[0]["met_first_order"]
