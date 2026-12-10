"""analyses/readout_stage3/prediction_timing.py の時間差の向きと、窓の端の印のテスト（合成の波形だけ）。"""
import numpy as np

from analyses.readout_stage3 import prediction_timing as pt


def ramp(start_frame: int) -> np.ndarray:
    y = np.zeros(600)
    y[start_frame:] = np.minimum(np.arange(600 - start_frame) / 40.0, 1.0)
    return y


def test_lag_and_dt_signs():
    obs_v, obs_ca = ramp(200), ramp(210)              # 観測：Ca が 10 フレーム（0.5 s）遅い
    pred_v, pred_ca = ramp(202), ramp(230)            # 予測：V は 0.1 s、Ca は 1.0 s 観測より遅い
    v_hat = np.tile(pred_v, (1, 2, 5, 1))
    ca_hat = np.tile(pred_ca, (1, 2, 5, 1))
    rows = pt.cell_rows(v_hat, ca_hat, np.tile(obs_v, (1, 5, 1)), np.tile(obs_ca, (1, 5, 1)), [(2, 1)], [1, 2], "none")
    r = rows[0]
    assert abs(r["obs_dt"] - 0.5) < 1e-9 and abs(r["pred_dt"] - 1.4) < 1e-9
    assert abs(r["lag_v"] - 0.1) < 1e-9 and abs(r["lag_ca"] - 1.0) < 1e-9
    assert r["pred_status_ca"] == "ok" and not r["pred_end_ca"]


def test_peak_at_end_marks_rising_waveform():
    slow = np.zeros(600)
    slow[200:] = np.arange(400) / 400.0               # 窓の外まで上がり続ける
    out = pt.read_t50(slow, "none")
    assert out["peak_at_end"] and out["status"] == "ok"
