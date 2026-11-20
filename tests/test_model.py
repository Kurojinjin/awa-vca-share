"""基本テスト（旧 tests/vca/test_b1.py の T01〜T13 のうち合否のあるもの）。実行: python -m pytest tests -q"""
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from awa_vca import calcium, data, model, reservoir, train
from run import load_config

CONFIG = load_config("configs/pilot.json")
DT = 1 / data.FS


@pytest.fixture(scope="module")
def recordings():
    return data.load_recordings(CONFIG["recordings"])


@pytest.fixture(scope="module")
def toy_model():
    """学習していない、乱数の読み出しを持つモデル（仕組みの検査用）。"""
    r = CONFIG["reservoir"]
    matrices = reservoir.make_matrices(r["seed"], r["n_upstream"], r["n_voltage"], r["density"], r["spectral_radius"],
                                       r["input_scale"], r["inter_scale"])
    w_v = np.random.default_rng(0).normal(0, 1, r["n_voltage"])
    ca = model.CalciumParams(theta=1.0, sigma=0.5, g0=2.0, tau_c=3.0)
    return model.Model(matrices=matrices, alpha_s=r["alpha_s"], alpha_v=r["alpha_v"], w_v=w_v, ca=ca, tau_k=0.4)


# T01 V と Ca の列対応と、読み込んだ値
def test_pairing(recordings):
    assert recordings.groupby("log10_concentration").size().to_dict() == {-9: 8, -8: 16, -7: 16, -6: 8, -5: 16}
    assert (recordings.v_column == recordings.ca_column).all()
    voltage, calcium_obs, _ = data.load_traces(recordings)
    r = recordings.iloc[5]
    raw = pd.read_csv(r.ca_file, header=None).values[:, r.ca_column]
    assert np.array_equal(calcium_obs[5], (raw - 1) * 100)


# T02 train と test が重ならない
def test_split(recordings):
    train_c = set(recordings.log10_concentration[recordings.role == "train"])
    test_c = set(recordings.log10_concentration[recordings.role == "test"])
    assert train_c == {-9, -8, -6, -5} and test_c == {-7}


# T03 系列長と刺激の位置（前任者の刺激パターン p2 と同じ）
def test_stimulus_timing():
    p2 = np.asarray(json.load(open("data/source/input/input_pattern.json"))["p2"]["data"], float)
    assert np.array_equal(data.stimulus(-6) > 0, p2 > 0)
    assert np.flatnonzero(p2)[[0, -1]].tolist() == [200, 399]
    assert data.stimulus(-9).max() == 1.0 and data.stimulus(-5).max() == 5.0


# T04 同じ入力で同じ出力
def test_deterministic(toy_model):
    a = model.predict(toy_model, data.stimulus(-6))
    b = model.predict(toy_model, data.stimulus(-6))
    assert np.array_equal(a["calcium"], b["calcium"])


# T05 J = 0 での指数減衰
def test_decay():
    n = np.arange(400)
    c = calcium.accumulate(np.zeros(400), 3.0, DT, 5.0)
    assert np.max(np.abs(c / (5.0 * np.exp(-(n + 1) * DT / 3.0)) - 1)) < 1e-12


# T06 一定の J で C → τC J
def test_steady_state():
    c = calcium.accumulate(np.full(1300, 0.7), 3.0, DT, 0.0)
    assert abs(c[-1] / (3.0 * 0.7) - 1) < 1e-4


# T07 観測フィルタのインパルス応答と DC 利得
def test_observation_filter():
    x = np.zeros(300)
    x[0] = 1.0
    a = np.exp(-DT / 0.4)
    assert np.max(np.abs(calcium.observe(x, 0.4, DT, 0.0) - (1 - a) * a ** np.arange(300))) < 1e-12
    assert abs(calcium.observe(np.ones(2000), 0.4, DT, 0.0)[-1] - 1) < 1e-12


# T08 非負性と係数の定義域
def test_nonnegative_and_domain(toy_model):
    out = model.predict(toy_model, data.stimulus(-5))
    assert (out["influx"] >= 0).all() and (out["latent_calcium"] >= 0).all()
    for bad in (dict(sigma=0.0), dict(g0=-1.0), dict(tau_c=0.0)):
        with pytest.raises(ValueError):
            model.CalciumParams(**{**dict(theta=0.0, sigma=1.0, g0=1.0, tau_c=1.0), **bad})


# T10 保存・再読込で同じ予測
def test_save_load(toy_model, tmp_path):
    model.save(toy_model, str(tmp_path / "m"))
    again = model.load(str(tmp_path / "m"))
    a, b = model.predict(toy_model, data.stimulus(-7)), model.predict(again, data.stimulus(-7))
    assert np.array_equal(a["voltage"], b["voltage"]) and np.array_equal(a["calcium"], b["calcium"])


# T11 予測は刺激だけを受け取る
def test_predict_uses_stimulus_only():
    assert list(inspect.signature(model.predict).parameters) == ["model", "u"]


# T12 刺激前は基礎状態のまま
def test_flat_before_stimulus(toy_model):
    out = model.predict(toy_model, data.stimulus(-5))
    assert np.max(np.abs(out["voltage"][:200])) < 1e-12 and np.max(np.abs(out["calcium"][:200])) < 1e-12
    assert abs(out["voltage"][200]) > 0


# T13 フレームの対応：入力の最初のフレーム = 出力が動き始めるフレーム、1 フレーム遅らせた入力 → 1 フレーム遅れた出力
def test_frame_alignment(toy_model):
    u = data.stimulus(-6)
    out = model.predict(toy_model, u)
    assert np.flatnonzero(u)[0] == 200 and data.time_axis()[200] == 10.0
    for key in ("voltage", "influx", "latent_calcium", "calcium"):
        assert np.flatnonzero(np.abs(out[key] - out[key][0]) > 0)[0] == 200, key
    delayed = model.predict(toy_model, np.r_[0.0, u[:-1]])
    for key in ("voltage", "calcium"):
        assert np.max(np.abs(delayed[key][1:] - out[key][:-1])) < 1e-12


# 濃度ごとのグラム行列で解いたリッジ = 個体を縦に並べたリッジ
def test_gram_ridge_equals_stacked(toy_model, recordings):
    voltage, _, log10_c = data.load_traces(recordings)
    keep = np.isin(log10_c, [-9, -8, -6])
    states = {c: model.predict(toy_model, data.stimulus(c))["xv"] for c in (-9, -8, -6)}
    w = train.solve_readout(train.gram_terms(states, voltage[keep], log10_c[keep]), [-9, -8, -6], 1.0)
    x = np.vstack([states[c] for c in log10_c[keep]])
    y = voltage[keep].ravel()
    w_stacked = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    assert np.max(np.abs(w - w_stacked)) / np.max(np.abs(w_stacked)) < 1e-8
