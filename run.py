"""B1 を 1 回学習して評価し、results/<日時>_<config 名>/ に保存する。

使い方（リポジトリの根から）:
    python run.py configs/pilot.json

流れ:
  1. config と記録の対応表を読む（train / test の割当は data/recordings.csv の role 列）
  2. 読む CSV の SHA-256 を data/source_manifest.csv と照合する
  3. 固定行列 → 濃度ごとの RV 状態 → V の読み出し（β は train 内の検証で選ぶ）→ Ca の係数（train だけ）
  4. 全濃度を刺激だけから予測し、train・test の実測と比べる。test には train の平均から作った参照も並べる
  5. 設定・行列・係数・予測・指標・図・REPORT.md を results/YYYY-MM-DD/HHMMSS_<config 名>/ に保存する（既存のフォルダには書かない）
"""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy

from awa_vca import data, evaluate, model, output, plot, reservoir, train

SOURCE_MANIFEST = "data/source_manifest.csv"


# ---------------------------------------------------------------- 入力
def load_config(path: str) -> dict:
    with open(path) as f:
        config = json.load(f)
    r, ca = config["reservoir"], config["calcium"]
    checks = {
        "0 < alpha ≤ 1": 0 < r["alpha_s"] <= 1 and 0 < r["alpha_v"] <= 1,
        "0 < density ≤ 1": 0 < r["density"] <= 1,
        "scales > 0": r["spectral_radius"] > 0 and r["input_scale"] > 0 and r["inter_scale"] > 0,
        "beta > 0": all(b > 0 for b in config["readout"]["beta_grid"]),
        "tau_k > 0": config["observation"]["tau_k"] > 0,
        "bounds lower < upper": all(lo < hi for lo, hi in ca["bounds"].values()),
        "log-scaled bounds > 0": all(ca["bounds"][k][0] > 0 for k in ("sigma", "g0", "tau_c")),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"{path}: config の値が定義域の外 {failed}")
    return config


def check_source_hashes(recordings: pd.DataFrame) -> pd.DataFrame:
    """読む CSV の SHA-256 が保管台帳と一致するか。返り値：照合の表。"""
    ledger = pd.read_csv(SOURCE_MANIFEST).set_index("path").sha256
    rows = []
    for path in sorted(set(recordings.v_file) | set(recordings.ca_file)):
        digest = data.file_sha256(path)
        if ledger.get(path) != digest:
            raise ValueError(f"{path}: SHA-256 が {SOURCE_MANIFEST} と一致しない")
        rows.append(dict(file=path, sha256=digest))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 学習
def fit(config: dict, voltage: np.ndarray, calcium: np.ndarray, log10_c: np.ndarray, is_train: np.ndarray) -> tuple:
    """train の記録だけで wV と Ca の係数を推定する。返り値：モデル、記録（β の表、Ca の開始点の表）。"""
    r = config["reservoir"]
    matrices = reservoir.make_matrices(r["seed"], r["n_upstream"], r["n_voltage"], r["density"], r["spectral_radius"],
                                       r["input_scale"], r["inter_scale"])
    train_concentrations = sorted(set(log10_c[is_train]))
    states = {c: reservoir.run(matrices, data.stimulus(c), r["alpha_s"], r["alpha_v"])[1] for c in train_concentrations}

    terms = train.gram_terms(states, voltage[is_train], log10_c[is_train])
    beta, beta_table = train.select_beta(states, terms, voltage[is_train], log10_c[is_train], config["readout"]["beta_grid"])
    w_v = train.solve_readout(terms, train_concentrations, beta)

    voltage_hat = {c: states[c] @ w_v for c in train_concentrations}
    ca_config = config["calcium"]
    ca, start_table = train.fit_calcium(voltage_hat, calcium[is_train], log10_c[is_train], config["observation"]["tau_k"],
                                        ca_config["bounds"], ca_config["n_starts"], ca_config["start_seed"])
    fitted = model.Model(matrices=matrices, alpha_s=r["alpha_s"], alpha_v=r["alpha_v"], w_v=w_v, ca=ca,
                         tau_k=config["observation"]["tau_k"])
    return fitted, dict(beta=beta, beta_table=beta_table, start_table=start_table)


# ---------------------------------------------------------------- 評価
def evaluate_all(predictions: dict, voltage: np.ndarray, calcium: np.ndarray, log10_c: np.ndarray, roles: dict) -> tuple:
    """返り値：指標の表（濃度 × チャネル）、局面別の残差の表。"""
    metric_rows, phase_rows = [], []
    for c, p in predictions.items():
        for channel, observed, key in (("voltage", voltage, "voltage"), ("calcium", calcium, "calcium")):
            obs = observed[log10_c == c]
            metric_rows.append(dict(log10_c=c, role=roles[c], channel=channel, **evaluate.compare(p[key], obs, channel)))
            for phase, values in evaluate.phase_residuals(p[key], obs).items():
                phase_rows.append(dict(log10_c=c, role=roles[c], channel=channel, phase=phase,
                                       residual_mean=values["mean"], residual_rmse=values["rmse"]))
    return pd.DataFrame(metric_rows), pd.DataFrame(phase_rows)


def reference_rows(voltage: np.ndarray, calcium: np.ndarray, log10_c: np.ndarray, roles: dict) -> pd.DataFrame:
    """test の各濃度について、train の平均だけから作った参照の指標。"""
    rows = []
    train_concentrations = [c for c in roles if roles[c] == "train"]
    for c in [c for c in roles if roles[c] == "test"]:
        for channel, observed in (("voltage", voltage), ("calcium", calcium)):
            means = {k: observed[log10_c == k].mean(0) for k in train_concentrations}
            for name, trace in evaluate.train_references(means, c).items():
                rows.append(dict(log10_c=c, channel=channel, reference=name,
                                 **evaluate.compare(trace, observed[log10_c == c], channel)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 保存
def environment() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, git_commit=git("rev-parse", "HEAD"), git_status=git("status", "--porcelain"),
                command=" ".join(["python"] + sys.argv))


def write_report(folder: str, config_path: str, config: dict, fitted: model.Model, record: dict,
                 metrics: pd.DataFrame, references: pd.DataFrame, reload_identical: bool, seconds: float) -> None:
    starts = record["start_table"]
    best = starts.loc[starts.loss.idxmin()]
    test_metrics = metrics[metrics.role == "test"][["log10_c", "channel", "mse_to_mean", "individual_rmse_median",
                                                    "peak_observed_mean", "peak_predicted"]]
    lines = [
        f"# {config['name']}",
        "",
        config["description"],
        "",
        f"- config: `{config_path}`（全文は config.json）",
        f"- 実行: {time.strftime('%Y-%m-%d %H:%M:%S')}、{seconds:.0f} s",
        f"- β = {record['beta']:g}（候補 {config['readout']['beta_grid']}）",
        f"- Ca: θ = {fitted.ca.theta:.4g}, σ = {fitted.ca.sigma:.4g}, G0 = {fitted.ca.g0:.4g}, τC = {fitted.ca.tau_c:.4g} s, τK = {fitted.tau_k} s",
        f"- 採用した解の境界: {best.at_bound or 'なし'}、全開始点の終了状態 > 0: {bool((starts.status > 0).all())}",
        f"- 保存したモデルを読み直した予測が一致: {reload_identical}",
        "- 注意: test（10⁻⁷）は旧リポジトリの pilot・探索で既に評価済み。この結果を見て設定を変えたら、test は独立な評価ではなくなる",
        "",
        "## test",
        "",
        "```",
        test_metrics.to_string(index=False, float_format=lambda x: f"{x:.4g}"),
        "```",
        "",
        "## train の平均だけから作った参照（test）",
        "",
        "```",
        references[["log10_c", "channel", "reference", "mse_to_mean", "individual_rmse_median"]].to_string(
            index=False, float_format=lambda x: f"{x:.4g}"),
        "```",
        "",
        "全濃度の指標は metrics.csv、局面別の残差は phase_residuals.csv、図は figures/。",
    ]
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main(config_path: str) -> None:
    config = load_config(config_path)
    with output.run_folder(config["name"], f"B1 の学習・評価（{config_path}）") as folder:
        execute(config_path, config, folder)


def execute(config_path: str, config: dict, folder: str) -> None:
    started = time.time()
    os.makedirs(os.path.join(folder, "figures"))
    recordings = data.load_recordings(config["recordings"])
    hashes = check_source_hashes(recordings)
    voltage, calcium, log10_c = data.load_traces(recordings)
    is_train = (recordings.role == "train").to_numpy()
    roles = dict(zip(log10_c, recordings.role))

    fitted, record = fit(config, voltage, calcium, log10_c, is_train)
    predictions = {c: model.predict(fitted, data.stimulus(c)) for c in sorted(roles)}
    metrics, phases = evaluate_all(predictions, voltage, calcium, log10_c, roles)
    references = reference_rows(voltage, calcium, log10_c, roles)

    model.save(fitted, os.path.join(folder, "model"))
    reloaded = model.load(os.path.join(folder, "model"))
    reload_identical = all(np.array_equal(model.predict(reloaded, data.stimulus(c))[k], predictions[c][k])
                           for c in predictions for k in ("voltage", "calcium"))

    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False)
    with open(os.path.join(folder, "environment.json"), "w") as f:
        json.dump(environment(), f, indent=1)
    recordings.to_csv(os.path.join(folder, "recordings.csv"), index=False)
    hashes.to_csv(os.path.join(folder, "data_sha256.csv"), index=False)
    np.savez(os.path.join(folder, "predictions.npz"),
             **{f"{k}_c{c:g}": predictions[c][k] for c in predictions
                for k in ("voltage", "phi", "influx", "latent_calcium", "filtered", "calcium")})
    metrics.to_csv(os.path.join(folder, "metrics.csv"), index=False)
    phases.to_csv(os.path.join(folder, "phase_residuals.csv"), index=False)
    references.to_csv(os.path.join(folder, "references.csv"), index=False)
    record["beta_table"].to_csv(os.path.join(folder, "beta_selection.csv"), index=False)
    record["start_table"].to_csv(os.path.join(folder, "calcium_starts.csv"), index=False)

    plot.observed_vs_predicted(os.path.join(folder, "figures", "voltage.png"), voltage, log10_c, roles, predictions,
                               "voltage", "V [%ΔF/F0]")
    plot.observed_vs_predicted(os.path.join(folder, "figures", "calcium.png"), calcium, log10_c, roles, predictions,
                               "calcium", "Ca [%ΔF/F0]")
    plot.calcium_stage(os.path.join(folder, "figures", "calcium_stage.png"), roles, predictions)
    write_report(folder, config_path, config, fitted, record, metrics, references, reload_identical, time.time() - started)
    print(f"saved {folder}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python run.py <config.json>")
    main(sys.argv[1])
