"""移行の照合：旧リポジトリで保存した checkpoint（legacy/old_output/）を新しいコードで動かし、旧版の予測・指標と比べる。

  pilot           : legacy/old_output/generative_pilot/checkpoint と predictions.npz、metrics.csv
  search_selected : legacy/old_output/search_after/final_seed20261109/checkpoint と final_test.csv
旧版の checkpoint の形（Win (NS, 1)、Ca の係数のキー G0・tauC）はこのファイルの中だけで新しい形へ直す。
同じ環境・同じ演算の順なので、予測・指標は完全一致を求める（CSV の数値は float_precision="round_trip" で読み、桁を落とさない）。
"""
import json

import numpy as np
import pandas as pd
import pytest

from awa_vca import data, evaluate, model, reservoir
from run import load_config

OLD = "legacy/old_output"
CONCENTRATIONS = (-9, -8, -7, -6, -5)


def load_legacy_checkpoint(folder: str) -> model.Model:
    arrays = np.load(f"{folder}/checkpoint.npz")
    meta = json.load(open(f"{folder}/checkpoint.json"))
    r, ca = meta["cfg"]["reservoir"], meta["ca"]
    matrices = dict(WS=arrays["WS"], WV=arrays["WV"], Win=arrays["Win"][:, 0], WVS=arrays["WVS"])
    return model.Model(matrices=matrices, alpha_s=r["alphaS"], alpha_v=r["alphaV"], w_v=arrays["wV"],
                       ca=model.CalciumParams(theta=ca["theta"], sigma=ca["sigma"], g0=ca["G0"], tau_c=ca["tauC"]),
                       tau_k=meta["cfg"]["obs"]["tauK"])


def regenerated_matrices(config_path: str) -> dict:
    r = load_config(config_path)["reservoir"]
    return reservoir.make_matrices(r["seed"], r["n_upstream"], r["n_voltage"], r["density"], r["spectral_radius"],
                                   r["input_scale"], r["inter_scale"])


@pytest.fixture(scope="module")
def observed():
    recordings = data.load_recordings("data/recordings.csv")
    return data.load_traces(recordings)


@pytest.mark.parametrize("config_path, checkpoint", [
    ("configs/pilot.json", f"{OLD}/generative_pilot/checkpoint"),
    ("configs/search_selected.json", f"{OLD}/search_after/final_seed20261109/checkpoint"),
])
def test_matrices_regenerate_exactly(config_path, checkpoint):
    old = load_legacy_checkpoint(checkpoint)
    new = regenerated_matrices(config_path)
    for name in model.MATRIX_NAMES:
        assert np.array_equal(old.matrices[name], new[name]), name


def test_pilot_predictions_identical():
    m = load_legacy_checkpoint(f"{OLD}/generative_pilot/checkpoint")
    old = np.load(f"{OLD}/generative_pilot/predictions.npz")
    names = dict(V="voltage", phi="phi", J="influx", C="latent_calcium", y="filtered", F_Ca="calcium")
    for c in CONCENTRATIONS:
        new = model.predict(m, data.stimulus(c))
        for old_name, new_name in names.items():
            assert np.array_equal(old[f"{old_name}_c{float(c)}"], new[new_name]), (c, old_name)


def test_pilot_metrics_identical(observed):
    voltage, calcium_obs, log10_c = observed
    m = load_legacy_checkpoint(f"{OLD}/generative_pilot/checkpoint")
    old = pd.read_csv(f"{OLD}/generative_pilot/metrics.csv", float_precision="round_trip")
    for _, row in old.iterrows():
        obs = (voltage if row.channel == "V" else calcium_obs)[log10_c == row.log10_c]
        pred = model.predict(m, data.stimulus(row.log10_c))["voltage" if row.channel == "V" else "calcium"]
        new = evaluate.compare(pred, obs, "voltage" if row.channel == "V" else "calcium")
        assert new["individual_rmse_median"] == row.rmse_median
        assert new["peak_observed_mean"] == row.peak_obs_mean and new["peak_predicted"] == row.peak_pred
        assert new["auc_observed_mean"] == row.auc_obs_mean and new["post_predicted"] == row.post_pred


def test_search_selected_metrics_identical(observed):
    voltage, calcium_obs, log10_c = observed
    m = load_legacy_checkpoint(f"{OLD}/search_after/final_seed20261109/checkpoint")
    old = pd.read_csv(f"{OLD}/search_after/final_test.csv", float_precision="round_trip")
    old = old[old.seed == 20261109]
    for _, row in old.iterrows():
        channel = "voltage" if row.channel == "V" else "calcium"
        obs = (voltage if row.channel == "V" else calcium_obs)[log10_c == row.log10_c]
        new = evaluate.compare(model.predict(m, data.stimulus(row.log10_c))[channel], obs, channel)
        assert new["mse_to_mean"] == row.mse_to_mean and new["individual_rmse_median"] == row.ind_rmse_median
