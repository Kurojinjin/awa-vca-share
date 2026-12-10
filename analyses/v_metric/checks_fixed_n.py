"""合成試験の N を、固定の分母で計算し直す（docs/v_metric_plan.md 13.2・13.3 節、2026-11-12 の利用者の選択 ②）。

元の確認（analyses/v_metric/checks.py、results/2026-11-12/040117_v_metric_checks）は、N の分母を描画ごとの合成の観測から求めていた。
ここでは各ケースで、変動なしの真の観測 y_true から
  d_case = max(RMS_W(y_true), a_floor)
を求め、全描画・正しい予測と欠陥の予測・欠陥の大きさ・σ のすべてで共通に使う（平坦な観測では d_case = a_floor）。
合成の型・変動の描画（同じ設定・同じ乱数 seed で再生成）・閾値・目標の差・σ の候補は変えない。M と実データは計算し直さない。
確認：再生成した M が元の CSV と完全に一致すること（一致しなければ止まる）。固定分母の N と M の検出の判定の対応（違う行の数と境界の値）。
出力（新しい結果フォルダ）：curves_n_fixed.csv、single_cases_n_fixed.csv、mdd_n_fixed.csv、flat_case_n_fixed.csv、case_denominators.csv、
  m_vs_n_fixed.csv、adoption_n_fixed.csv、config.json、REPORT.md
使い方：python -m analyses.v_metric.checks_fixed_n configs/v_metric_checks.json results/2026-11-12/040117_v_metric_checks
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from analyses.v_metric import checks as mc
from awa_vca.voltage import metrics as vm
from awa_vca.base.data import file_sha256
from awa_vca.output import run_folder
from awa_vca.base.record_load import load_train

CODE_FILES = ["analyses/v_metric/checks_fixed_n.py", "analyses/v_metric/checks.py", "awa_vca/voltage/metrics.py"]


def case_denominator(y_true: np.ndarray, a_floor: float) -> float:
    """d_case = max(RMS_W(y_true), a_floor)（非平滑の真の観測から。σ・予測・描画によらない）。"""
    return float(vm.denominator(y_true, a_floor))


def make_error(family: str, d: float):
    """描画ごとの誤差の関数。M：E、N：sqrt(E) ÷ d（d は固定）。"""
    if family == "M":
        return lambda pred, obs, sigma: vm.squared_error(pred, obs, sigma)
    return lambda pred, obs, sigma: vm.nrmse_given(pred, obs, sigma, d)


def synthetic_fixed(cfg: dict, fluct: dict, a_floor: float) -> tuple:
    """metric_checks.synthetic_checks と同じ手順で、N の分母だけを d_case に固定する。"""
    q, need = cfg["quantile"], cfg["detect_fraction"]
    ag = cfg["amplitude_grid"]
    amp_grid = np.round(np.arange(ag["start"], ag["stop"] + 1e-9, ag["step"]), 6)
    tg = cfg["time_grid_frames"]
    time_grid = np.arange(tg["start"], tg["stop"] + 1) / vm.FS
    targets = {"amplitude": cfg["target_amplitude_fraction"], "delay": cfg["target_delay_s"], "duration": cfg["target_duration_s"],
               "fake_peak": cfg["target_amplitude_fraction"]}
    flat_obs = fluct[cfg["flat_concentration"]]
    small_wave = mc.base_template(cfg["templates"][cfg["fake_peak_template"]], cfg)
    denominators = [dict(case_observation="flat", d_case=case_denominator(np.zeros(mc.N_FRAMES), a_floor), rms_true=0.0)]
    curves, single, mdd, flat = [], [], [], []
    for family in ["M", "N"]:
        for sigma in cfg["sigmas_s"]:
            err = make_error(family, case_denominator(np.zeros(mc.N_FRAMES), a_floor))
            flat_ref = err(np.zeros(mc.N_FRAMES), flat_obs, sigma)
            flat.append(dict(family=family, sigma=sigma, median=float(np.median(flat_ref)), p95=float(np.percentile(flat_ref, 95))))
            rows = [mc.detection(flat_ref, err(small_wave * g, flat_obs, sigma), q, need) for g in amp_grid]
            for g, (fr, ok) in zip(amp_grid, rows):
                curves.append(dict(family=family, sigma=sigma, template="flat", case="fake_peak", delta=g, fraction=fr, detected=ok))
            mdd.append(dict(family=family, sigma=sigma, template="flat", case="fake_peak", mdd=mc.minimum_detectable(amp_grid, np.array([r[1] for r in rows])),
                            target=targets["fake_peak"], unit="小の型のピーク振幅に対する比"))
            for name, params in cfg["templates"].items():
                base = mc.base_template(params, cfg)
                obs = base[None] + fluct[params["concentration"]]
                d = case_denominator(base, a_floor)
                if family == "N" and sigma == cfg["sigmas_s"][0]:
                    denominators.append(dict(case_observation=name, d_case=d, rms_true=float(vm.response_rms(base))))
                err = make_error(family, d)
                ref = err(base, obs, sigma)
                for case, pred in [("zero", np.zeros(mc.N_FRAMES)), ("peak_missing", mc.template(params, cfg, cfg["t_on_s"], cfg["t_off_s"], with_peak=False))]:
                    fr, ok = mc.detection(ref, err(pred, obs, sigma), q, need)
                    single.append(dict(family=family, sigma=sigma, template=name, case=case, fraction=fr, detected=ok))
                for case, grid in [("amplitude", amp_grid), ("delay", time_grid), ("duration", time_grid)]:
                    rows = [mc.detection(ref, err(p, obs, sigma), q, need) for p in mc.defect_predictions(case, params, cfg, grid)]
                    for g, (fr, ok) in zip(grid, rows):
                        curves.append(dict(family=family, sigma=sigma, template=name, case=case, delta=g, fraction=fr, detected=ok))
                    mdd.append(dict(family=family, sigma=sigma, template=name, case=case, mdd=mc.minimum_detectable(grid, np.array([r[1] for r in rows])),
                                    target=targets[case], unit="ピーク振幅に対する比" if case == "amplitude" else "s"))
    return pd.DataFrame(curves), pd.DataFrame(single), pd.DataFrame(mdd), pd.DataFrame(flat), pd.DataFrame(denominators)


def check_m_unchanged(original: str, curves: pd.DataFrame, single: pd.DataFrame, mdd: pd.DataFrame) -> dict:
    """再生成した M が元の CSV と完全に一致すること（一致しなければ止まる）。"""
    out = {}
    for name, new in [("curves", curves), ("single_cases", single), ("mdd", mdd)]:
        old = pd.read_csv(os.path.join(original, f"{name}.csv"), float_precision="round_trip")
        old_m = old[old.family == "M"].reset_index(drop=True)
        new_m = new[new.family == "M"].reset_index(drop=True)
        pd.testing.assert_frame_equal(old_m, new_m, check_dtype=False, check_exact=True)
        out[f"{name}_m_rows"] = len(new_m)
    return out


def m_vs_n(curves: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:
    """同じケース・σ・差で、M と固定分母の N の検出の割合と判定を並べる。"""
    key = ["sigma", "template", "case", "delta"]
    c = curves.pivot_table(index=key, columns="family", values=["fraction", "detected"], aggfunc="first")
    c.columns = [f"{v}_{f}" for v, f in c.columns]
    s = single.assign(delta=np.nan).pivot_table(index=key, columns="family", values=["fraction", "detected"], aggfunc="first", dropna=False)
    s.columns = [f"{v}_{f}" for v, f in s.columns]
    table = pd.concat([c.reset_index(), s.dropna(how="all").reset_index()], ignore_index=True)
    table["fraction_diff"] = table.fraction_N - table.fraction_M
    table["detected_differs"] = table.detected_N.astype(bool) != table.detected_M.astype(bool)
    return table


def adoption_fixed(cfg: dict, single: pd.DataFrame, mdd: pd.DataFrame, original: str) -> pd.DataFrame:
    """採用の規則（8 節）を、固定分母の N と元の実データの表（real_shapes.csv、変更なし）で判定し直す。"""
    shapes = pd.read_csv(os.path.join(original, "real_shapes.csv"))
    return mc.adoption(cfg, single, mdd, shapes)


def main(config_path: str, original: str) -> None:
    cfg = json.load(open(config_path))
    original_config = json.load(open(os.path.join(original, "config.json")))
    if file_sha256(config_path) != original_config["config_sha256"]:
        raise ValueError("設定が元の確認と違う")
    voltage, log10_c = load_train()
    if -7.0 in set(log10_c.tolist()):
        raise ValueError("10⁻⁷ の記録が読み込まれた")
    a_floor = vm.a_floor_from(voltage, log10_c)
    if a_floor != original_config["a_floor"]:
        raise ValueError(f"a_floor が元の確認と違う: {a_floor} ≠ {original_config['a_floor']}")
    rng = np.random.default_rng(cfg["rng_seed"])
    means = vm.concentration_means(voltage, log10_c)
    fluct = {c: mc.draw_fluctuations(mc.residuals(voltage, log10_c, c), cfg["n_draws"], rng) for c in means}   # 元と同じ順・同じ乱数
    curves, single, mdd, flat, denominators = synthetic_fixed(cfg, fluct, a_floor)
    unchanged = check_m_unchanged(original, curves, single, mdd)
    comparison = m_vs_n(curves, single)
    adoption = adoption_fixed(cfg, single, mdd, original)
    with run_folder("v_metric_checks_fixed_n", f"合成試験の N を固定の分母で計算し直す（元：{original}）") as folder:
        curves[curves.family == "N"].to_csv(os.path.join(folder, "curves_n_fixed.csv"), index=False)
        single[single.family == "N"].to_csv(os.path.join(folder, "single_cases_n_fixed.csv"), index=False)
        mdd[mdd.family == "N"].to_csv(os.path.join(folder, "mdd_n_fixed.csv"), index=False)
        flat.to_csv(os.path.join(folder, "flat_case_n_fixed.csv"), index=False)
        denominators.to_csv(os.path.join(folder, "case_denominators.csv"), index=False)
        comparison.to_csv(os.path.join(folder, "m_vs_n_fixed.csv"), index=False)
        adoption.to_csv(os.path.join(folder, "adoption_n_fixed.csv"), index=False)
        info = dict(config=config_path, config_sha256=file_sha256(config_path), original=original, a_floor=a_floor,
                    code_sha256={f: file_sha256(f) for f in CODE_FILES}, m_unchanged=unchanged,
                    n_rows_compared=len(comparison), n_detected_differs=int(comparison.detected_differs.sum()),
                    max_abs_fraction_diff=float(comparison.fraction_diff.abs().max()))
        json.dump(info, open(os.path.join(folder, "config.json"), "w"), indent=1, ensure_ascii=False)
        print(folder)
        print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
