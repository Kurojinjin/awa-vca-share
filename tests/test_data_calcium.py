"""data と calcium の基本テスト（旧 tests/test_model.py のうち、残る部品を試すもの。旧 tests/vca/test_b1.py の T01〜T07）。実行: python -m pytest tests -q"""
import json

import numpy as np
import pandas as pd
import pytest

from awa_vca.calcium import kinetics as calcium
from awa_vca.base import data

DT = 1 / data.FS


@pytest.fixture(scope="module")
def recordings():
    return data.load_recordings("data/recordings.csv")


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
