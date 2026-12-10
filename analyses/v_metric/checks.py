"""V の評価指標の確認（docs/v_metric_plan.md 第 3 版の 7・8 節）。モデルの予測は使わない。10⁻⁷ は読み込まない（load_train）。

7.1 合成波形：型（configs/v_metric_checks.json）＋変動（濃度ごとの中心化残差を個体単位で復元抽出して平均）。
  各ケースで、同じ観測・同じ描画に対して、基準の予測（正しい型）と欠陥の予測の誤差を比べる。
  検出：基準の誤差の 95 パーセンタイルを、欠陥の誤差が描画の 95% 以上で超える。最小検出差：それ以上の格子点がすべて検出される最小の値。
7.2 train の 48 記録：平滑化による個体平均の形の変化、ピークの適用条件、弱まる成分の再現性、分母、基準の推定、予測 0 の値。
8 採用の規則：M と N のそれぞれで、条件 1（合成）と条件 2（実データ）を満たす最も弱い σ。主指標は自動で確定しない。
出力（新しい結果フォルダ）：表（CSV）、図、config.json（コード・設定の sha256、版）、REPORT.md。
使い方：python -m analyses.v_metric.checks configs/v_metric_checks.json
"""
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
import scipy

from awa_vca.voltage import metrics as vm
from awa_vca.base.data import file_sha256
from awa_vca.output import run_folder
from awa_vca.base.record_load import load_train
from awa_vca.figures.waveforms import pyplot

N_FRAMES = 600
CODE_FILES = ["analyses/v_metric/checks.py", "awa_vca/voltage/metrics.py", "awa_vca/base/record_load.py", "awa_vca/base/data.py"]


# ---------------------------------------------------------------- 合成の型
def time_axis() -> np.ndarray:
    return np.arange(N_FRAMES) / vm.FS


def undershoot_shape(dt: np.ndarray, fall: float, recovery: float) -> np.ndarray:
    """g(dt) = exp(−dt/recovery) − exp(−dt/fall)（dt ≥ 0）を最大 1 に正規化。沈みは −u·g。"""
    peak_t = np.log(recovery / fall) * fall * recovery / (recovery - fall)
    scale = np.exp(-peak_t / recovery) - np.exp(-peak_t / fall)
    g = np.where(dt >= 0, np.exp(-np.clip(dt, 0, None) / recovery) - np.exp(-np.clip(dt, 0, None) / fall), 0.0)
    return g / scale


def template(params: dict, cfg: dict, t_on: float, t_off: float, with_peak: bool = True) -> np.ndarray:
    """型の波形 (600,)：持続 ＋ 山 ＋ 刺激後の沈み。刺激前は 0。"""
    t = time_axis()
    rise = np.where(t >= t_on, 1 - np.exp(-np.clip(t - t_on, 0, None) / cfg["rise_tau_s"]), 0.0)
    level_at_off = 1 - np.exp(-(t_off - t_on) / cfg["rise_tau_s"])
    plateau = np.where(t < t_off, rise, level_at_off * np.exp(-np.clip(t - t_off, 0, None) / cfg["offset_tau_s"]))
    s = params["peak_fwhm_s"] / 2.3548
    peak = np.where(t >= t_on, np.exp(-(t - t_on - cfg["peak_delay_s"]) ** 2 / (2 * s ** 2)), 0.0)
    under = undershoot_shape(t - t_off, cfg["undershoot_fall_tau_s"], cfg["undershoot_recovery_tau_s"])
    wave = params["plateau"] * plateau - params["undershoot"] * under
    if with_peak:
        wave = wave + params["peak"] * peak
    return wave


def base_template(params: dict, cfg: dict) -> np.ndarray:
    return template(params, cfg, cfg["t_on_s"], cfg["t_off_s"])


# ---------------------------------------------------------------- 変動
def residuals(voltage: np.ndarray, log10_c: np.ndarray, c: float) -> np.ndarray:
    """濃度 c の中心化残差 e_i = v′_i − v̄′_c (n_c, 600)。"""
    corrected = vm.baseline_correct(voltage[log10_c == c])
    return corrected - corrected.mean(0)


def draw_fluctuations(e: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """n_c 本を個体単位で復元抽出して平均 (n_draws, 600)。波形全体を 1 つの単位にする。"""
    n = len(e)
    index = rng.integers(0, n, size=(n_draws, n))
    return e[index].mean(axis=1)


# ---------------------------------------------------------------- 検出
def errors(prediction: np.ndarray, observed: np.ndarray, sigma: float, family: str, a_floor: float) -> np.ndarray:
    """描画ごとの誤差 (n_draws,)。M：E、N：NRMSE。"""
    if family == "M":
        return vm.squared_error(prediction, observed, sigma)
    return vm.nrmse(prediction, observed, sigma, a_floor)


def detection(reference_err: np.ndarray, defect_err: np.ndarray, q: float, need: float) -> tuple:
    """閾値 = 基準の誤差の q パーセンタイル。検出 = 欠陥の誤差が閾値を超える描画の割合 ≥ need。"""
    threshold = np.percentile(reference_err, q)
    fraction = float(np.mean(defect_err > threshold))
    return fraction, fraction >= need


def minimum_detectable(grid: np.ndarray, detected: np.ndarray) -> float:
    """それ以上の格子点がすべて検出される最小の格子値。最大の格子点で検出されなければ inf。"""
    if not detected[-1]:
        return float("inf")
    i = len(detected) - 1
    while i > 0 and detected[i - 1]:
        i -= 1
    return float(grid[i])


def defect_predictions(case: str, params: dict, cfg: dict, grid: np.ndarray) -> np.ndarray:
    """ケース 4〜6 の欠陥の予測 (len(grid), 600)。"""
    base = base_template(params, cfg)
    if case == "amplitude":
        return np.stack([base * (1 + g) for g in grid])
    if case == "delay":
        return np.stack([template(params, cfg, cfg["t_on_s"] + g, cfg["t_off_s"]) for g in grid])
    if case == "duration":
        return np.stack([template(params, cfg, cfg["t_on_s"], cfg["t_off_s"] + g) for g in grid])
    raise ValueError(case)


def synthetic_checks(cfg: dict, fluct: dict, a_floor: float) -> tuple:
    """返り値：curves（格子ごとの検出の割合）、single（ケース 2・7）、mdd（最小検出差）、flat（ケース 1 の分布）。"""
    q, need = cfg["quantile"], cfg["detect_fraction"]
    ag = cfg["amplitude_grid"]
    amp_grid = np.round(np.arange(ag["start"], ag["stop"] + 1e-9, ag["step"]), 6)
    tg = cfg["time_grid_frames"]
    time_grid = np.arange(tg["start"], tg["stop"] + 1) / vm.FS
    targets = {"amplitude": cfg["target_amplitude_fraction"], "delay": cfg["target_delay_s"], "duration": cfg["target_duration_s"],
               "fake_peak": cfg["target_amplitude_fraction"]}
    curves, single, mdd, flat = [], [], [], []
    for family in ["M", "N"]:
        for sigma in cfg["sigmas_s"]:
            flat_obs = fluct[cfg["flat_concentration"]]
            flat_ref = errors(np.zeros(N_FRAMES), flat_obs, sigma, family, a_floor)
            flat.append(dict(family=family, sigma=sigma, median=float(np.median(flat_ref)), p95=float(np.percentile(flat_ref, 95))))
            small = cfg["templates"][cfg["fake_peak_template"]]
            small_wave = base_template(small, cfg)
            fake = [errors(small_wave * g, flat_obs, sigma, family, a_floor) for g in amp_grid]     # 架空の山の高さ = g × 小の型のピーク振幅
            rows = [detection(flat_ref, f, q, need) for f in fake]
            for g, (fr, ok) in zip(amp_grid, rows):
                curves.append(dict(family=family, sigma=sigma, template="flat", case="fake_peak", delta=g, fraction=fr, detected=ok))
            mdd.append(dict(family=family, sigma=sigma, template="flat", case="fake_peak", mdd=minimum_detectable(amp_grid, np.array([r[1] for r in rows])),
                            target=targets["fake_peak"], unit="小の型のピーク振幅に対する比"))
            for name, params in cfg["templates"].items():
                base = base_template(params, cfg)
                obs = base[None] + fluct[params["concentration"]]
                ref = errors(base, obs, sigma, family, a_floor)
                for case, pred in [("zero", np.zeros(N_FRAMES)), ("peak_missing", template(params, cfg, cfg["t_on_s"], cfg["t_off_s"], with_peak=False))]:
                    fr, ok = detection(ref, errors(pred, obs, sigma, family, a_floor), q, need)
                    single.append(dict(family=family, sigma=sigma, template=name, case=case, fraction=fr, detected=ok))
                for case, grid in [("amplitude", amp_grid), ("delay", time_grid), ("duration", time_grid)]:
                    preds = defect_predictions(case, params, cfg, grid)
                    rows = [detection(ref, errors(p, obs, sigma, family, a_floor), q, need) for p in preds]
                    for g, (fr, ok) in zip(grid, rows):
                        curves.append(dict(family=family, sigma=sigma, template=name, case=case, delta=g, fraction=fr, detected=ok))
                    mdd.append(dict(family=family, sigma=sigma, template=name, case=case, mdd=minimum_detectable(grid, np.array([r[1] for r in rows])),
                                    target=targets[case], unit="ピーク振幅に対する比" if case == "amplitude" else "s"))
    return pd.DataFrame(curves), pd.DataFrame(single), pd.DataFrame(mdd), pd.DataFrame(flat)


def template_shapes(cfg: dict) -> pd.DataFrame:
    """合成の型のピーク振幅の、平滑化による減衰（ケース 7 に併記）。"""
    rows = []
    for name, params in cfg["templates"].items():
        base = base_template(params, cfg)
        for sigma in cfg["sigmas_s"]:
            sm = vm.smooth(base, sigma)
            rows.append(dict(template=name, sigma=sigma, peak=float(base.max()), peak_smoothed=float(sm.max()),
                             attenuation=float(1 - sm.max() / base.max())))
    return pd.DataFrame(rows)


def edge_shares(cfg: dict, fluct: dict) -> pd.DataFrame:
    """基準の予測の平滑化した二乗誤差のうち、フレーム 200 から半径の分と 599 から半径の分が占める割合（描画の平均）。"""
    rows = []
    for name, params in cfg["templates"].items():
        base = base_template(params, cfg)
        obs = base[None] + fluct[params["concentration"]]
        for sigma in cfg["sigmas_s"][1:]:
            r = vm.kernel_radius(sigma)
            sq = ((vm.smooth(base, sigma) - vm.smooth(obs, sigma))[:, vm.WINDOW]) ** 2
            total = sq.sum(1)
            rows.append(dict(template=name, sigma=sigma, radius=r, onset_share=float(np.mean(sq[:, :r].sum(1) / total)),
                             end_share=float(np.mean(sq[:, -r:].sum(1) / total)), frames_share=r / 400))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 実データ（train 48）
def shape_stats(y: np.ndarray) -> dict:
    """ピークの高さ（200〜399 の最大）・時刻、立ち上がり（200 以降でピークの 50% を初めて超える時刻）、沈み（400〜599 の最小）。"""
    stim = y[vm.STIM]
    peak = float(stim.max())
    onset = 200 + int(np.argmax(stim >= 0.5 * peak))
    return dict(peak=peak, peak_time=(200 + int(np.argmax(stim))) / vm.FS, onset_time=onset / vm.FS, undershoot=float(y[vm.POST].min()))


def real_shapes(cfg: dict, means: dict, fluct: dict) -> pd.DataFrame:
    rows = []
    for c, y in means.items():
        raw = shape_stats(y)
        threshold = float(np.percentile(fluct[c][:, vm.STIM].max(1), cfg["quantile"]))
        applicable = raw["peak"] > threshold
        for sigma in cfg["sigmas_s"]:
            sm = shape_stats(vm.smooth(y, sigma))
            loss = 1 - sm["peak"] / raw["peak"]
            shift = sm["onset_time"] - raw["onset_time"]
            ok = (loss < cfg["target_amplitude_fraction"]) and (abs(shift) < cfg["target_delay_s"])
            rows.append(dict(concentration=c, sigma=sigma, peak=sm["peak"], peak_time=sm["peak_time"], onset_time=sm["onset_time"],
                             undershoot=sm["undershoot"], peak_loss=loss, onset_shift=shift, applicability_threshold=threshold,
                             applicable=applicable, condition2=ok if applicable else None))
    return pd.DataFrame(rows)


def reproducibility(cfg: dict, voltage: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    """弱まる成分 r = y′ − S y′ の個体間の再現性（記述だけ）。"""
    rows = []
    for c in sorted(set(log10_c.tolist())):
        v = vm.baseline_correct(voltage[log10_c == c])
        n = len(v)
        for sigma in cfg["sigmas_s"][1:]:
            r = (v - vm.smooth(v, sigma))[:, vm.WINDOW]
            corr = np.corrcoef(r)
            mean_corr = float(corr[np.triu_indices(n, 1)].mean())
            power_ratio = float(np.mean(r.mean(0) ** 2) / (np.mean(r ** 2) / n))
            rows.append(dict(concentration=c, sigma=sigma, n=n, mean_pair_corr=mean_corr, power_ratio=power_ratio))
    return pd.DataFrame(rows)


def baseline_checks(voltage: np.ndarray, log10_c: np.ndarray, means_raw: dict) -> pd.DataFrame:
    rows = []
    t = np.arange(200) / vm.FS
    for c in sorted(set(log10_c.tolist())):
        v = voltage[log10_c == c]
        halves = v[:, 0:100].mean(1) - v[:, 100:200].mean(1)
        slope = np.polyfit(t, means_raw[c][vm.PRE], 1)[0]
        rows.append(dict(concentration=c, n=len(v), half_diff_mean=float(halves.mean()), half_diff_sd=float(halves.std(ddof=1)),
                         mean_pre_slope_per_s=float(slope), mean_pre_slope_over_10s=float(slope * 10)))
    return pd.DataFrame(rows)


def denominators(means: dict, a_floor: float) -> pd.DataFrame:
    rows = []
    for c, y in means.items():
        a = float(vm.response_rms(y))
        rows.append(dict(concentration=c, response_rms=a, pre_rms=float(np.sqrt(np.mean(y[vm.PRE] ** 2))), a_floor=a_floor,
                         d=max(a, a_floor), floor_applied=a < a_floor))
    return pd.DataFrame(rows)


def zero_prediction(cfg: dict, means: dict, a_floor: float) -> pd.DataFrame:
    rows = []
    for c, y in means.items():
        for sigma in cfg["sigmas_s"]:
            e = float(vm.squared_error(np.zeros(N_FRAMES), y, sigma))
            rows.append(dict(concentration=c, sigma=sigma, M=e, N=float(vm.nrmse(np.zeros(N_FRAMES), y, sigma, a_floor)),
                             E_stim=float(vm.squared_error(np.zeros(N_FRAMES), y, sigma, vm.STIM)),
                             E_post=float(vm.squared_error(np.zeros(N_FRAMES), y, sigma, vm.POST))))
    return pd.DataFrame(rows)


def fluctuation_summary(fluct: dict) -> pd.DataFrame:
    rows = []
    for c, f in fluct.items():
        rms = np.sqrt(np.mean(f[:, vm.WINDOW] ** 2, axis=1))
        pre = np.sqrt(np.mean(f[:, vm.PRE] ** 2, axis=1))
        rows.append(dict(concentration=c, n_draws=len(f), rms_window_min=float(rms.min()), rms_window_median=float(np.median(rms)),
                         rms_window_max=float(rms.max()), rms_pre_median=float(np.median(pre)), degenerate=bool(rms.min() == 0)))
    return pd.DataFrame(rows)


def frequency_response(cfg: dict) -> pd.DataFrame:
    rows = []
    for sigma in cfg["sigmas_s"][1:]:
        impulse = np.zeros(401)
        impulse[200] = 1
        k = vm.smooth(impulse, sigma)
        lag = np.arange(401) - 200
        discrete = lambda f: float(abs(np.sum(k * np.exp(-2j * np.pi * f * lag / vm.FS))))
        continuous = lambda f: float(np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2))
        rows.append(dict(sigma=sigma, radius=vm.kernel_radius(sigma), amp_half_hz=float(np.sqrt(np.log(2) / (2 * np.pi ** 2)) / sigma),
                         power_half_hz=float(np.sqrt(np.log(2) / 2 / (2 * np.pi ** 2)) / sigma),
                         h45_continuous=continuous(4.5), h45_discrete=discrete(4.5)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 採用の規則
def adoption(cfg: dict, single: pd.DataFrame, mdd: pd.DataFrame, shapes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for family in ["M", "N"]:
        for sigma in cfg["sigmas_s"]:
            s = single[(single.family == family) & (single.sigma == sigma)]
            m = mdd[(mdd.family == family) & (mdd.sigma == sigma)]
            cond1 = bool(s.detected.all() and (m.mdd <= m.target + 1e-9).all())
            real = shapes[(shapes.sigma == sigma) & shapes.applicable]
            cond2 = bool(real.condition2.astype(bool).all())
            rows.append(dict(family=family, sigma=sigma, zero_and_peak_missing_detected=bool(s.detected.all()),
                             mdd_within_target=bool((m.mdd <= m.target + 1e-9).all()), condition1=cond1, condition2=cond2, passes=cond1 and cond2))
    table = pd.DataFrame(rows)
    chosen = {f: next((r.sigma for r in table[table.family == f].itertuples() if r.passes), None) for f in ["M", "N"]}
    table["chosen_sigma_for_family"] = table.family.map(lambda f: chosen[f])
    return table


# ---------------------------------------------------------------- 図
def plot_curves(path: str, curves: pd.DataFrame, cfg: dict) -> None:
    plt = pyplot()
    cases = [("flat", "fake_peak")] + [(t, c) for t in cfg["templates"] for c in ["amplitude", "delay", "duration"]]
    fig, axes = plt.subplots(2, len(cases), figsize=(2.6 * len(cases), 5.4), sharey=True)
    colors = {0.0: "#0b0b0b", 0.05: "#2a78d6", 0.1: "#eb6834", 0.25: "#1baf7a"}
    for row, family in enumerate(["M", "N"]):
        for col, (tname, case) in enumerate(cases):
            ax = axes[row, col]
            for sigma in cfg["sigmas_s"]:
                d = curves[(curves.family == family) & (curves.sigma == sigma) & (curves.template == tname) & (curves.case == case)]
                ax.plot(d.delta, d.fraction, color=colors[sigma], lw=1.2, label=f"σ={sigma}")
            target = {"amplitude": cfg["target_amplitude_fraction"], "fake_peak": cfg["target_amplitude_fraction"],
                      "delay": cfg["target_delay_s"], "duration": cfg["target_duration_s"]}[case]
            ax.axvline(target, color="0.5", ls=":", lw=1)
            ax.axhline(cfg["detect_fraction"], color="0.5", ls="--", lw=0.8)
            ax.set_title(f"{family}・{tname}・{case}", fontsize=8)
            ax.set_xlabel("比" if case in ("amplitude", "fake_peak") else "s", fontsize=8)
    axes[0, 0].set_ylabel("検出の割合")
    axes[1, 0].set_ylabel("検出の割合")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_real(path: str, cfg: dict, voltage: np.ndarray, log10_c: np.ndarray, means: dict) -> None:
    plt = pyplot()
    t = time_axis()
    fig, axes = plt.subplots(len(means), 1, figsize=(10, 2.6 * len(means)), sharex=True)
    colors = {0.05: "#2a78d6", 0.1: "#eb6834", 0.25: "#1baf7a"}
    for ax, (c, y) in zip(axes, means.items()):
        for v in vm.baseline_correct(voltage[log10_c == c]):
            ax.plot(t, v, color="0.6", lw=0.5, alpha=0.3)
        ax.plot(t, y, color="black", lw=1.4, label="個体平均（非平滑）")
        for sigma, col in colors.items():
            ax.plot(t, vm.smooth(y, sigma), color=col, lw=1.1, label=f"σ={sigma} s")
        ax.axvspan(10, 20, color="0.92", zorder=0)
        ax.set_title(f"$10^{{{int(c)}}}$（n={int((log10_c == c).sum())}）", fontsize=9)
        ax.set_ylabel("V′ [%ΔF/F0]")
    axes[0].legend(fontsize=7, ncol=4)
    axes[-1].set_xlabel("時刻 [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- 実行
def main(config_path: str) -> None:
    cfg = json.load(open(config_path))
    voltage, log10_c = load_train()
    if -7.0 in set(log10_c.tolist()):
        raise ValueError("10⁻⁷ の記録が読み込まれた")
    means = vm.concentration_means(voltage, log10_c)
    means_raw = {c: voltage[log10_c == c].mean(0) for c in means}
    a_floor = vm.a_floor_from(voltage, log10_c)
    rng = np.random.default_rng(cfg["rng_seed"])
    fluct = {c: draw_fluctuations(residuals(voltage, log10_c, c), cfg["n_draws"], rng) for c in means}
    curves, single, mdd, flat = synthetic_checks(cfg, fluct, a_floor)
    shapes = real_shapes(cfg, means, fluct)
    tables = dict(fluctuation=fluctuation_summary(fluct), flat_case=flat, single_cases=single, mdd=mdd, curves=curves,
                  template_shapes=template_shapes(cfg), edge_shares=edge_shares(cfg, fluct), real_shapes=shapes,
                  reproducibility=reproducibility(cfg, voltage, log10_c), baseline=baseline_checks(voltage, log10_c, means_raw),
                  denominators=denominators(means, a_floor), zero_prediction=zero_prediction(cfg, means, a_floor),
                  frequency_response=frequency_response(cfg), adoption=adoption(cfg, single, mdd, shapes))
    if tables["fluctuation"].degenerate.any():
        raise ValueError("変動が 0 に退化した")
    with run_folder("v_metric_checks", "V の評価指標の確認（docs/v_metric_plan.md 第 3 版、モデルの予測は使わない）") as folder:
        for name, table in tables.items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        plot_curves(os.path.join(folder, "sensitivity_curves.png"), curves, cfg)
        plot_real(os.path.join(folder, "real_smoothing.png"), cfg, voltage, log10_c, means)
        info = dict(config=config_path, config_sha256=file_sha256(config_path), code_sha256={f: file_sha256(f) for f in CODE_FILES},
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                    a_floor=a_floor, n_records=len(log10_c), concentrations=sorted(set(log10_c.tolist())))
        json.dump(info, open(os.path.join(folder, "config.json"), "w"), indent=1, ensure_ascii=False)
        print(folder)
        print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
