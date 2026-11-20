"""B1 の単体テスト（REPORT_A §7、T01〜T13）。許容誤差は実行前に固定した値。

実行:  python -m pytest tests/vca -q     （リポジトリの根から）
"""
import json, inspect
import numpy as np, pandas as pd
import pytest

from awa.vca import data as D, ca_dynamics as CD, observation as OB, train as TR
from awa.vca.model import B1

CFG = json.load(open("experiments/reservoir_ca_b1/configs/pilot.json"))
DT = 0.05
TIME = D.time_axis()
CA = dict(theta=1.0, sigma=0.5, G0=2.0, tauC=3.0)


@pytest.fixture(scope="module")
def man():
    return D.manifest()


@pytest.fixture(scope="module")
def model():
    m = B1(CFG); m.wV = np.random.default_rng(0).normal(0, 1, CFG["reservoir"]["NV"]); m.ca = dict(CA); return m


# T01 V と Ca の列対応
def test_T01_pairing(man):
    assert len(man) == 64
    assert man.groupby("log10_concentration").size().to_dict() == {-9: 8, -8: 16, -7: 16, -6: 8, -5: 16}
    assert (man.V_source_column == man.Ca_source_column).all()
    for vf, g in man.groupby("V_source_file"):
        V = pd.read_csv(vf, header=None).values.T; C = pd.read_csv(g.Ca_source_file.iloc[0], header=None).values.T
        assert V.shape == C.shape and len(g) == V.shape[0]
    V, C, c = D.load_traces(man)
    r = man.iloc[5]
    raw = pd.read_csv(r.Ca_source_file, header=None).values[:, r.Ca_source_column]
    assert np.array_equal(C[5], (raw - 1) * 100)


# T02 split の重複なし
def test_T02_split_disjoint(man):
    tr = set(man.recording_id[man.log10_concentration.isin(CFG["split"]["train"])])
    te = set(man.recording_id[man.log10_concentration.isin(CFG["split"]["test"])])
    assert tr.isdisjoint(te) and len(tr) + len(te) == 64 and man.recording_id.is_unique


# T03 dt と系列長、入力パターンとの一致
def test_T03_dt_length(man):
    assert (man.n_frames == 600).all() and np.allclose(np.diff(TIME), DT)
    p2 = D.pattern_p2(); assert np.array_equal(D.stimulus(-6) > 0, p2 > 0)
    assert np.flatnonzero(p2)[[0, -1]].tolist() == [200, 399]


# T04 同じ設定で再実行
def test_T04_deterministic(model):
    a = model.forward(D.stimulus(-6), TIME); b = B1(CFG, wV=model.wV, ca=model.ca).forward(D.stimulus(-6), TIME)
    for k in ("V", "C", "F_Ca"):
        assert np.array_equal(a[k], b[k])


# T05 J = 0 での減衰
def test_T05_decay():
    n = np.arange(400); C = CD.accumulate(np.zeros(400), 3.0, DT, 5.0)
    assert np.max(np.abs(C / (5.0 * np.exp(-(n + 1) * DT / 3.0)) - 1)) < 1e-12


# T06 一定の J での定常値
def test_T06_steady():
    tau = 3.0; n = int(10 * tau / DT) + 1; C = CD.accumulate(np.full(n * 2, 0.7), tau, DT, 0.0)
    assert abs(C[-1] / CD.steady_state(0.7, tau) - 1) < 1e-4


# T07 観測フィルタのインパルス応答と DC 利得
def test_T07_filter():
    x = np.zeros(300); x[0] = 1.0; y = OB.first_order(x, 0.4, DT, 0.0); a = np.exp(-DT / 0.4)
    assert np.max(np.abs(y - (1 - a) * a ** np.arange(300))) < 1e-12
    assert abs(OB.first_order(np.ones(2000), 0.4, DT, 0.0)[-1] - 1) < 1e-12


# T08 非負性と正の制約
def test_T08_nonneg(model):
    out = model.forward(D.stimulus(-5), TIME)
    assert (out["J"] >= 0).all() and (out["C"] >= 0).all()
    with pytest.raises(ValueError): CD.gate([0.0], 0, 0.0)
    with pytest.raises(ValueError): CD.accumulate([1.0], -1.0, DT, 0.0)
    with pytest.raises(ValueError): CD.influx([0.0], 0, 1, -1.0)


# T09 時間刻みの感度（記録だけ。合否なし）：Ca と K の段を dt/2・dt/4 で計算し、元の時刻で比べる
def test_T09_dt_sensitivity(model, record_property):
    V = model.forward(D.stimulus(-6), TIME)["V"]; base = model.ca_from_v(V, TIME)["F_Ca"]
    for m in (2, 4):
        Vf = np.repeat(V, m); tf = np.arange(len(Vf)) * DT / m
        fine = model.ca_from_v(Vf, tf)["F_Ca"][m - 1::m]
        record_property(f"max_abs_diff_dt_over_{m}", float(np.max(np.abs(fine - base))))
        record_property(f"rel_diff_dt_over_{m}", float(np.max(np.abs(fine - base)) / np.max(np.abs(base))))


# T10 保存・再読込
def test_T10_save_load(model, tmp_path):
    model.save(tmp_path); m2 = B1.load(tmp_path)
    a, b = model.forward(D.stimulus(-7), TIME), m2.forward(D.stimulus(-7), TIME)
    assert np.array_equal(a["V"], b["V"]) and np.array_equal(a["F_Ca"], b["F_Ca"])


# T11 生成時に教師を参照しない
def test_T11_no_teacher(model, man):
    assert list(inspect.signature(B1.forward).parameters) == ["self", "stimulus", "time", "initial_state"]
    a = model.forward(D.stimulus(-8), TIME)
    V, C, c = D.load_traces(man); V[:] = 0; C[:] = 0          # 教師を壊しても出力は変わらない
    b = model.forward(D.stimulus(-8), TIME)
    assert np.array_equal(a["V"], b["V"]) and np.array_equal(a["F_Ca"], b["F_Ca"])


# T12 刺激前の人工的な傾向が無い
def test_T12_flat_prestim(model):
    out = model.forward(D.stimulus(-5), TIME)
    assert np.max(np.abs(out["V"][:200])) < 1e-12 and np.max(np.abs(out["F_Ca"][:200])) < 1e-12
    assert np.max(np.abs(out["V"][200])) > 0


# T13 1 フレームのずれ（2026-11-09 改訂。初版は合成教師の回帰での復元を合否にしていたが、状態行列が悪条件（ランク 72/100）で
#     1e-10 の基準を満たさず不合格。さらに、1 フレームずらした教師も相対誤差 1.5e-4 で表せてしまい、回帰ではずれを検出できない
#     ことが分かった。初版の記録は output/reservoir_ca_b1/unit_tests/junit_run1_T13_failed.xml。改訂版は構成と時間不変性を合否にし、
#     回帰の復元誤差は記録だけにする）
def test_T13_frame_alignment(model, man, record_property):
    u = D.stimulus(-6); out = model.forward(u, TIME)
    # (a) 入力が最初に入るフレーム = 出力が最初に動くフレーム = 200（データの第 200 行、t = 10.00 s）
    assert np.flatnonzero(u)[0] == 200 and TIME[200] == 10.0
    for k in ("V", "J", "C", "F_Ca"):
        assert np.flatnonzero(np.abs(out[k] - out[k][0]) > 0)[0] == 200, k
    # (b) CSV の第 k 行 = 時刻 k·dt（行の数 = 600、manifest の列 = 元の列）
    r = man.iloc[0]; raw = pd.read_csv(r.V_source_file, header=None).values
    V, _, _ = D.load_traces(man.iloc[:1]); assert raw.shape[0] == 600 and np.array_equal(V[0], (raw[:, r.V_source_column] - 1) * 100)
    # (c) 時間不変性：入力を 1 フレーム遅らせると、出力も正確に 1 フレーム遅れる
    u1 = np.r_[0.0, u[:-1]]; b = model.forward(u1, TIME)
    for k in ("V", "F_Ca"):
        assert np.max(np.abs(b[k][1:] - out[k][:-1])) < 1e-12
    # (d) 記録だけ：合成教師の回帰での復元誤差（同じフレーム、1 フレームずらし）
    XV = out["xV"]; target = XV @ np.random.default_rng(1).normal(0, 1, XV.shape[1]); shifted = np.r_[0.0, target[:-1]]
    for nm, tg in (("aligned", target), ("shifted", shifted)):
        w, info = TR.ridge(XV, tg, 1e-12)
        record_property(f"recovery_err_{nm}", float(np.max(np.abs(XV @ w - tg)) / np.max(np.abs(target))))
    record_property("rank_XV", int(np.linalg.matrix_rank(XV)))
