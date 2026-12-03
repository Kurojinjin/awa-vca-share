"""record_cv_timing.py・record_cv_timing_worker.py のテスト。打ち切りの制御は実データを使わないダミーのワーカーで確かめる。
作業の関数は合成入力（小さい大きさ）で呼ぶ。読み込みの関数は一時ファイルで確かめる。対応表は読むが、波形の CSV は読まない。"""
import json
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import record_cv_timing as rt
import record_cv_timing_worker as rw
import voltage_numeric_checks as vnc
from awa_vca import data
from awa_vca import record_cv_objective as ro
from tests.test_voltage_models import small_config


def load_cfg():
    """再測定用の config（第 5 版の停止と継続）。191127 の旧 config は変えずに残す。"""
    with open("configs/record_cv_timing_continuation.json") as f:
        return json.load(f)


# ---------------------------------------------------------------- 作業の一覧と記録の選び方
def test_plan_starts_with_full_chain_of_representative_setting():
    cfg = load_cfg()
    plan = rt.build_plan(cfg)
    assert len(plan) == 1 + 2 * len(cfg["upstream"]["points"]) + len(cfg["combo_order"]) * 11
    kinds = [t["kind"] for t in plan[:15]]
    assert kinds == ["load_data", "upstream", "c_grid", "c_init", "d1_special", "d1_fit", "d1_fit", "d1_fit", "d1_select",
                     "d2_special", "d2_fit", "d2_fit", "d2_fit", "d2_select", "c_init"]
    assert plan[3]["point"] == 0 and plan[3]["beta"] == 1e-2
    assert sum(t["kind"] == "upstream" for t in plan) == len(cfg["upstream"]["points"])     # 上流の状態は点ごとに 1 回
    ids = {t["id"]: i for i, t in enumerate(plan)}
    assert all(ids[d] < ids[t["id"]] for t in plan for d in t["depends_on"])               # 前提は先に実行される
    d2 = {t["start"]: t["depends_on"] for t in plan[:15] if t["kind"] == "d2_fit"}
    assert d2["D2-a"] == d2["D2-b"] == ["d1_select:h0:b0.01"] and d2["D2-c"] == ["c_init:h0:b0.01"]


def test_pair_selection_matches_config():
    cfg = load_cfg()
    table = data.load_recordings(cfg["recordings"])
    ids = rw.select_pairs(table, cfg["pairs"])
    assert ids == cfg["pairs"]["pair_ids"]
    counts = table.set_index("recording_id").loc[ids].log10_concentration.value_counts().sort_index()
    assert counts.tolist() == cfg["pairs"]["counts"]


def test_read_voltage_reads_only_selected_columns(tmp_path):
    """他の列に数値でない値があっても、選んだ列だけを読むので止まらない。"""
    frames = 600
    table = pd.DataFrame({0: np.full(frames, 1.1), 1: np.linspace(1.0, 1.2, frames), 2: ["x"] * frames})
    path = tmp_path / "v.csv"
    table.to_csv(path, header=False, index=False)
    recordings = pd.DataFrame(dict(recording_id=["a", "b", "c"], v_file=str(path), v_column=[1, 0, 2], log10_concentration=[-9.0, -5.0, -5.0]))
    y, log10_c, columns = rw.read_voltage(recordings, ["a", "b"])
    assert columns == {str(path): [0, 1]}
    expected = data.to_percent(np.vstack([table[1].to_numpy(float), table[0].to_numpy(float)]))
    np.testing.assert_allclose(y, expected - expected[:, :200].mean(axis=1, keepdims=True))
    assert log10_c.tolist() == [-9.0, -5.0]


# ---------------------------------------------------------------- 打ち切りの制御（ダミーのワーカー）
DUMMY = textwrap.dedent('''
    import json, sys, time
    events, mode, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3])
    def emit(r):
        with open(events, "a") as f:
            f.write(json.dumps(r) + "\\n")
    emit(dict(event="worker_ready", since_t0=time.time() - t0))
    for name, seconds in (("a", 0.1), ("b", 30.0), ("c", 0.1)):
        emit(dict(event="start", task=name, since_t0=time.time() - t0))
        if mode == "crash" and name == "b":
            sys.exit(3)
        if mode == "nonfinite" and name == "b":
            emit(dict(event="nonfinite", task=name, since_t0=time.time() - t0)); sys.exit(1)
        time.sleep(seconds if mode != "fast" else 0.01)
        emit(dict(event="end", task=name, seconds=seconds, since_t0=time.time() - t0, result={}, vm_rss_kb=1, vm_hwm_kb=2, ru_maxrss_kb=2))
''')
PLAN = [dict(id=name, kind="dummy", point=None, beta=None, start=None, depends_on=[]) for name in ("a", "b", "c")]


def run_dummy(tmp_path, mode: str, limit: float) -> tuple:
    script, events = tmp_path / "dummy.py", tmp_path / f"events_{mode}.jsonl"
    script.write_text(DUMMY)
    events.write_text("")
    outcome = rt.supervise([sys.executable, str(script), str(events), mode], limit, str(tmp_path / "stderr.txt"))
    parsed, truncated = rt.read_events(str(events))
    return outcome, rt.task_statuses(PLAN, parsed, outcome).set_index("id")["state"].to_dict(), truncated


def test_supervise_stops_running_task_at_limit(tmp_path):
    outcome, states, truncated = run_dummy(tmp_path, "slow", 2.0)
    assert outcome["timed_out"] and 2.0 <= outcome["elapsed"] < 5.0
    assert states == {"a": rt.DONE, "b": rt.TIMED_OUT, "c": rt.NOT_STARTED}
    assert not truncated


def test_supervise_lets_quick_worker_finish(tmp_path):
    outcome, states, _ = run_dummy(tmp_path, "fast", 10.0)
    assert not outcome["timed_out"] and outcome["returncode"] == 0
    assert set(states.values()) == {rt.DONE}


def test_crash_and_nonfinite_are_not_counted_as_timeout(tmp_path):
    outcome, states, _ = run_dummy(tmp_path, "crash", 10.0)
    assert not outcome["timed_out"] and outcome["returncode"] == 3
    assert states == {"a": rt.DONE, "b": rt.CRASHED, "c": rt.NOT_STARTED}
    _, states, _ = run_dummy(tmp_path, "nonfinite", 10.0)
    assert states["b"] == rt.NONFINITE


def test_truncated_last_line_is_dropped_and_reported(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text('{"event": "start", "task": "a", "since_t0": 0.1}\n{"event": "end", "ta')
    events, truncated = rt.read_events(str(path))
    assert truncated and len(events) == 1


# ---------------------------------------------------------------- 作業の関数（合成入力、小さい大きさ）
def test_worker_tasks_run_on_synthetic_inputs():
    base = small_config()
    syn = vnc.build_synthetic(base)
    dataset = syn["d1"]
    cfg = load_cfg()
    cfg["fit"]["max_nfev"] = 3                                                              # 第 1 段を未達で止め、継続を起こす
    cfg["fit"]["continuation"]["max_nfev"] = 3
    cfg["pairs"]["log10_concentrations"] = base["upstream"]["log10_concentrations"]
    state = dict(x={0: syn["x"]}, scales=dataset["scales"], a_t=dataset["a_t"],
                 k_t=ro.record_variance_term(dataset["records"], dataset["log10_c"], dataset["scales"]))
    results = {}
    for t in rt.build_plan(dict(cfg, combo_order=[[0, 1e-2]])):
        if t["kind"] in ("load_data", "upstream"):
            continue
        results[t["id"]] = rw.RUNNERS[t["kind"]](t, cfg, state)
        json.dumps(results[t["id"]])                                                        # events.jsonl に書ける
    fit = results["d1_fit:h0:b0.01:D1-a"]
    assert fit["nfev_first"] <= 3 + 1 and set(fit) >= {"status_first", "njev_first", "seconds_first", "q_opt_first", "met_first_order_first",
                                                         "solver_success_first", "valid_first", "continued", "points"}
    if fit["continued"]:
        assert fit["points"][1]["settings"]["ftol"] is None and fit["points"][1]["settings"]["gtol"] == 1e-6
    assert results["d1_select:h0:b0.01"]["label"] in ("special", "optimized", "unmet_only", "invalid")
    special = results["d1_special:h0:b0.01"]
    assert special["met_first_order"] is None and special["solver_success"] is None and special["source"]["origin"] == "C の初期解"
    assert "specials" in results["d2_special:h0:b0.01"]


def test_summary_and_report_from_dummy_states(tmp_path):
    outcome, _, truncated = run_dummy(tmp_path, "slow", 2.0)
    events, _ = rt.read_events(str(tmp_path / "events_slow.jsonl"))
    tasks = rt.task_statuses(PLAN, events, outcome)
    table = rt.summary(tasks)
    assert table.loc[0, rt.DONE] == 1 and table.loc[0, rt.TIMED_OUT] == 1 and table.loc[0, rt.NOT_STARTED] == 1
    text = rt.report_text(load_cfg(), outcome, tasks, table, truncated, events[0])
    assert "時間上限で止めた：True" in text and "| kind |" in text


def test_validated_code_matches_current_model_files(tmp_path):
    cfg = load_cfg()
    assert len(rt.check_validated_code(cfg["validated_code"])) == 5
    bad = pd.read_csv(cfg["validated_code"])
    bad.loc[bad["file"] == "awa_vca/voltage_fit.py", "sha256"] = "0" * 64
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        rt.check_validated_code(str(tmp_path / "bad.csv"))
