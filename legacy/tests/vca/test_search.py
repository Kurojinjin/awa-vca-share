"""探索の部品のテスト。実行: python -m pytest tests/vca -q"""
import json
import numpy as np

from awa.vca import data as D, train as TR, search as SR

BASE = json.load(open("experiments/reservoir_ca_b1/configs/pilot.json"))


def test_gram_ridge_equals_stacked():
    m = SR.model_for(BASE); man = D.manifest(); man = man[man.log10_concentration.isin([-9, -8, -6])]
    V, C, conc = D.load_traces(man); cs = sorted(set(conc))
    F = {c: SR.features(m, D.stimulus(c)) for c in cs}
    w_stack, _ = TR.ridge(*TR.stack(F, V, conc), 1.0)
    G = SR.grams(F, {c: V[conc == c].sum(0) for c in cs}); n = {c: int((conc == c).sum()) for c in cs}
    w = SR.solve(G, n, cs, 1.0)
    assert np.max(np.abs(w - w_stack)) / np.max(np.abs(w_stack)) < 1e-8


def test_delay_and_features():
    u = SR.stimulus(-6, 1.2); assert np.flatnonzero(u)[0] == 224 and np.flatnonzero(u)[-1] == 423
    m = SR.model_for(BASE)
    assert SR.features(m, u, "xV+xS").shape == (600, 200) and SR.features(m, u, "xV+u").shape == (600, 101)


def test_references():
    means = {c: np.full(3, float(c)) for c in (-9, -8, -6, -5)}
    r = SR.references(means, -8, means); assert np.allclose(r["interp"], -8) and np.allclose(r["nearest"], -9)
    r = SR.references(means, -5, means); assert r["interp"] is None and np.allclose(r["nearest"], -6)


def test_config_for_does_not_touch_base():
    cfg = SR.config_for(BASE, 7, dict(alphaS=0.3), n_nodes=50)
    assert cfg["reservoir"]["alphaS"] == 0.3 and cfg["reservoir"]["NS"] == 50 and BASE["reservoir"]["alphaS"] == 0.05
