"""awa_vca/record_cv/data.py・record_cv_objective.py などの固定の状態・前処理のテスト。合成データだけ（tmp_path。小さい上流 n = 8、U = 4 点、U_D = 2 点、β 3 点、B_D 1 点）。

実データの学習・採点はしない。
- fold ごとの前処理（検証の記録が学習の尺度を変えないこと）と、固定の状態がハイパーパラメータだけで決まること
- 状態の sha256 が shape・dtype・順序を固定すること
- 感度の再選択が、満たさない点を含む候補から行われること
"""
import contextlib
import inspect
from concurrent.futures import Future

import numpy as np
import pytest

from awa_vca import check_folder
from awa_vca.record_cv import tasks as rct
from awa_vca.record_cv import voltage_fit as vf
from tests import record_cv_fixtures as fx


# ---------------------------------------------------------------- 準備
@contextlib.contextmanager
def results_in(path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check_folder, "RESULTS", str(path))
        yield








def read(path):
    with open(path) as f:
        return f.read()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return fx.make_world(str(tmp_path_factory.mktemp("world")))
























def test_validation_records_do_not_change_training_scales():
    rng = np.random.default_rng(1)
    concentrations = [-9, -5]
    log10_c = np.repeat(concentrations, 6).astype(float)
    ids = [f"r{i}" for i in range(12)]
    records = rng.normal(size=(12, 600))
    objective = dict(w2_coefficient=0.5, w3_ratio=100.0)
    train, val = ids[:4] + ids[6:10], ids[4:6] + ids[10:]
    fold = rct.prepare_fold(records, log10_c, ids, train, val, concentrations, objective)
    perturbed = records.copy()
    perturbed[[4, 5, 10, 11]] += 7.0                                                 # 検証の記録だけを変える
    other = rct.prepare_fold(perturbed, log10_c, ids, train, val, concentrations, objective)
    for key in ("mean", "d", "omega", "n"):
        assert np.array_equal(fold["scales"][key], other["scales"][key])
    assert fold["a_t"] == other["a_t"] and fold["k_t"] == other["k_t"]
    assert not np.array_equal(fold["val_mean"], other["val_mean"])                   # 変わるのは検証側の採点の相手だけ
    with pytest.raises(ValueError, match="同じ記録"):
        rct.prepare_fold(records, log10_c, ids, train, train[:2], concentrations, objective)


def test_fixed_states_depend_only_on_hyperparameters_not_on_data_or_folds():
    """固定の状態の関数は、記録も fold も受け取らない。同じ入力なら同一（sha256）、学習の尺度が違っても状態は同じ。"""
    for function in (rct.single_states, rct.two_stage_states, rct.delay_states):
        assert not {"records", "fold", "folds", "scales", "log10_c"} & set(inspect.signature(function).parameters)
    a = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, [-9, -5])
    b = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, [-9, -5])
    assert rct.state_sha256(a) == rct.state_sha256(b) and a.shape == (2, 600, 8)
    assert np.all(a[:, :200] == 0.0)                                                 # u = 0 のとき x = 0（x₋₁ = 0 から始まり、刺激の前は 0）
    single = rct.single_states(20261201, 8, 0.5, 0.9, 0.3, 0.2, [-5])
    assert np.array_equal(single[0], a[1])                                           # 濃度ごとに独立（他の濃度の終状態を持ち越さない）
    two = rct.two_stage_states(20261201, fx.SMALL_CANDIDATES["two_stage"], 0.3, 0.2, 0.2, 0.1, [-9, -5])
    assert two.shape == (2, 600, 8) and np.array_equal(two[1], rct.two_stage_states(20261201, fx.SMALL_CANDIDATES["two_stage"], 0.3, 0.2, 0.2, 0.1, [-5])[0])
    assert rct.delay_states([-9, -5]).shape == (2, 600, 400)
































# ---------------------------------------------------------------- スケジューラ（同期の実行器と偽の作業の本体）
class SyncExecutor:
    """submit したその場で実行する（プロセスを作らない）。スケジューラの規則だけを確かめる。"""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    def shutdown(self, *args, **kwargs):
        pass






























# ---------------------------------------------------------------- 起動前の修正（2026-11-23）：共有状態の整合性
def test_state_hash_fixes_shape_dtype_and_order():
    x = np.arange(2 * 600 * 3, dtype=float).reshape(2, 600, 3)
    assert rct.state_sha256(x) == rct.state_sha256(x.copy())
    same_bytes_other_shape = x.reshape(3, 600, 2)
    assert rct.state_sha256(x) != rct.state_sha256(same_bytes_other_shape)                    # 同じ bytes でも形が違えば別
    assert rct.state_sha256(np.asfortranarray(x)) == rct.state_sha256(x)                      # 比べるのは C の順の値
    with pytest.raises(ValueError, match="dtype"):
        rct.state_sha256(x.astype(np.float32))
    with pytest.raises(ValueError, match="形"):
        rct.state_sha256(x[:, :10])


















# ---------------------------------------------------------------- 感度の版（各 fold で R ∪ 有効・未達の終点から選び直す）
def test_sensitivity_reselects_from_candidates_including_unmet_points():
    special = vf.special_candidate("S_C", 2.0, True)
    unmet = dict(name="D1-a:first", kind="end", loss=1.0, valid=True, met=False, series="D1-a", stage="first")
    invalid = dict(name="D1-b:first", kind="end", loss=0.5, valid=False, met=True, series="D1-b", stage="first")
    main = vf.select_representative([special, unmet, invalid], 1e-12, 1e-9)
    sens = vf.sensitivity_representative([special, unmet, invalid], 1e-12, 1e-9)
    assert main["name"] == "S_C" and main["label"] == "special"                               # 主：未達の点は R に入らない
    assert sens["name"] == "D1-a:first"                                                       # 感度：有効・未達の点も加えて選び直す（無効は入らない）


