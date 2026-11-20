"""BO の部品の単体検証（docs/search_comparison_plan.md 3 節）。"""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from awa_vca import bo


def test_ei_matches_numerical_integration():
    """EI = E[max(y* − Y, 0)] = ∫_{−∞}^{y*} (y* − y) N(y; μ, s²) dy を、数値積分（quad）と照合する。"""
    for mean, std, best in [(0.0, 1.0, 0.5), (1.0, 0.3, 0.2), (-2.0, 2.0, -1.5), (0.4, 1e-3, 0.4)]:
        numeric, _ = quad(lambda y: (best - y) * norm.pdf(y, mean, std), mean - 12 * std, best,
                          epsabs=1e-13, epsrel=1e-11, limit=200)
        closed = bo.expected_improvement(np.array([mean]), np.array([std]), best)[0]
        assert abs(closed - numeric) < 1e-9 * max(1.0, std)


def test_ei_nonnegative_and_zero_std():
    mean = np.array([0.0, 1.0, -1.0, 0.5])
    std = np.array([0.0, 0.0, 0.0, 0.2])
    ei = bo.expected_improvement(mean, std, best=0.0)
    assert (ei >= 0).all()
    assert ei[0] == 0.0 and ei[1] == 0.0 and ei[2] == 1.0
    assert np.isclose(ei[3], -0.5 * norm.cdf(-2.5) + 0.2 * norm.pdf(-2.5))


def test_gp_interpolates_training_points():
    rng = np.random.default_rng(0)
    z = rng.random((30, 4))
    y = np.sin(z @ np.array([3.0, 1.0, 2.0, 0.5]))
    gp, _ = bo.fit_gp(z, y, random_state=0)
    mean, std = gp.predict(z, return_std=True)
    assert np.max(np.abs(mean - y)) < 1e-3
    assert np.max(std) < 1e-2


def test_log_path_keeps_minimizer():
    """y = log f を学習しても、評価済みの最小点は f の最小点と同じで、提案は [0, 1]^4 に入る。"""
    rng = np.random.default_rng(1)
    z = rng.random((20, 4))
    f = 0.5 + np.sum((z - 0.3) ** 2, axis=1)
    y = np.log(f)
    assert np.argmin(y) == np.argmin(f)
    z_next, record = bo.propose(z, y, random_state=0, pool_seed=0)
    assert z_next.shape == (4,) and ((z_next >= 0) & (z_next <= 1)).all()
    assert record["ei_max"] >= 0
    assert np.min(np.linalg.norm(z - z_next, axis=1)) >= bo.DUPLICATE_DISTANCE


def test_choose_candidate_rules():
    pool = np.array([[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2], [0.3, 0.3, 0.3, 0.3]])
    z = np.array([[0.9, 0.9, 0.9, 0.9]])
    # 同値：番号の小さい点
    assert bo.choose_candidate(pool, np.array([0.5, 0.5, 0.1]), np.ones(3), z)[:2] == (0, "max_ei")
    # EI がすべて 0：標準偏差が最大の点
    assert bo.choose_candidate(pool, np.zeros(3), np.array([0.1, 0.3, 0.3]), z)[:2] == (1, "max_std_because_ei_all_zero")
    # 重複は飛ばす
    index, _, skipped = bo.choose_candidate(pool, np.array([0.9, 0.5, 0.1]), np.ones(3), pool[:1])
    assert (index, skipped) == (1, 1)


def test_choose_candidate_stops():
    pool = np.array([[0.1, 0.1, 0.1, 0.1]])
    with pytest.raises(RuntimeError):
        bo.choose_candidate(pool, np.zeros(1), np.zeros(1), np.array([[0.5, 0.5, 0.5, 0.5]]))
    with pytest.raises(RuntimeError):
        bo.choose_candidate(pool, np.ones(1), np.ones(1), pool.copy())
