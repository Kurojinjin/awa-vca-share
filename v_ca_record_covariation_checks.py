"""V と Ca の記録ごとの対応：critic の後の追加の確認（docs/v_ca_record_covariation_plan.md 付録）。

1 基線の一次近似、2 刺激前の偽の窓、3 ずらした対、4 1 記録・1 濃度を除く、5 応答の 4 窓の max|ρ| の帰無。
データ・窓・ρ の定義は v_ca_record_covariation.py と同じ（関数をそのまま使う）。
使い方：python v_ca_record_covariation_checks.py
"""
import os
import sys

import numpy as np
import pandas as pd

import v_ca_record_covariation as base
from awa_vca.ca_stage_a_scoring import markdown_table
from awa_vca.check_folder import run_folder

RESPONSE = ["onset_narrow", "onset_wide", "sustained", "post"]
PSEUDO = {f"pre_{a}_{a + 1}": (a, a + 1) for a in range(1, 9)}
T_PRE = np.arange(200) / 20.0


# ---------------------------------------------------------------- 基線
def detrend(trace: np.ndarray) -> np.ndarray:
    """記録ごとに 0〜10 s へ当てた直線を、全 30 s で引く。trace (records, 600) → (records, 600)。"""
    t_all = np.arange(trace.shape[1]) / 20.0
    slope, intercept = np.polyfit(T_PRE, trace[:, :200].T, 1)
    return trace - (slope[:, None] * t_all[None, :] + intercept[:, None])


def window_features(trace: np.ndarray, windows: dict) -> dict:
    return {name: trace[:, base.frames(w)].mean(axis=1) for name, w in windows.items()}


def pooled(a: np.ndarray, b: np.ndarray, log10_c: np.ndarray) -> float:
    return base.rho(base.within_rank(a, log10_c), base.within_rank(b, log10_c))


def per_concentration(a: np.ndarray, b: np.ndarray, log10_c: np.ndarray) -> dict:
    return {int(c): base.rho(a[log10_c == c], b[log10_c == c]) for c in np.unique(log10_c)}


# ---------------------------------------------------------------- 1・2・5
def null_draws(fv: dict, fc: dict, names: list, log10_c: np.ndarray, rng: np.random.Generator) -> dict:
    """同じ入れ替えを全特徴に共通に当てたときの pooled ρ。{名前: (N,)}。"""
    out = {name: np.empty(base.N_PERMUTATIONS) for name in names}
    concentrations = np.unique(log10_c)
    for k in range(base.N_PERMUTATIONS):
        order = np.arange(len(log10_c))
        for c in concentrations:
            idx = np.flatnonzero(log10_c == c)
            order[idx] = rng.permutation(idx)
        for name in names:
            out[name][k] = pooled(fv[name], fc[name][order], log10_c)
    return out


def window_table(fv: dict, fc: dict, names: list, log10_c: np.ndarray, baseline: str, null: dict) -> pd.DataFrame:
    rows = []
    for name in names:
        row = dict(baseline=baseline, feature=name, pooled_rho=pooled(fv[name], fc[name], log10_c),
                   null_abs_q95=float(np.quantile(np.abs(null[name]), 0.95)))
        row.update({f"rho_{c}": r for c, r in per_concentration(fv[name], fc[name], log10_c).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def max_null_q95(null: dict, names: list) -> float:
    return float(np.quantile(np.max(np.abs(np.array([null[n] for n in names])), axis=0), 0.95))


# ---------------------------------------------------------------- 3 ずらした対
def shifted_order(log10_c: np.ndarray, ids: list, k: int) -> np.ndarray:
    """濃度の中で recording_id の順に並べ、i 番目に (i + k) mod n 番目を当てる添字。"""
    order = np.arange(len(log10_c))
    for c in np.unique(log10_c):
        idx = np.flatnonzero(log10_c == c)
        idx = idx[np.argsort([ids[i] for i in idx])]
        order[idx] = np.roll(idx, -k)
    return order


def shift_table(fv: dict, fc: dict, log10_c: np.ndarray, ids: list, baseline: str) -> pd.DataFrame:
    n_max = int(max((log10_c == c).sum() for c in np.unique(log10_c)))
    rows = []
    for k in range(n_max):
        order = shifted_order(log10_c, ids, k)
        for name in RESPONSE:
            rows.append(dict(baseline=baseline, shift=k, feature=name, pooled_rho=pooled(fv[name], fc[name][order], log10_c)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4 頑健さ
def leave_one_record(fv: dict, fc: dict, log10_c: np.ndarray, ids: list, baseline: str) -> pd.DataFrame:
    rows = []
    for name in RESPONSE:
        for c in np.unique(log10_c):
            idx = np.flatnonzero(log10_c == c)
            full = base.rho(fv[name][idx], fc[name][idx])
            drops = [base.rho(np.delete(fv[name][idx], j), np.delete(fc[name][idx], j)) for j in range(len(idx))]
            j_big = int(np.argmax(np.abs(np.array(drops) - full)))
            rows.append(dict(baseline=baseline, feature=name, concentration=int(c), rho=full, rho_min=min(drops), rho_max=max(drops),
                             most_influential=ids[idx[j_big]], rho_without_it=drops[j_big]))
    return pd.DataFrame(rows)


def leave_one_concentration(fv: dict, fc: dict, log10_c: np.ndarray, baseline: str) -> pd.DataFrame:
    rows = []
    for name in RESPONSE:
        row = dict(baseline=baseline, feature=name, all=pooled(fv[name], fc[name], log10_c))
        for c in np.unique(log10_c):
            keep = log10_c != c
            row[f"without_{int(c)}"] = pooled(fv[name][keep], fc[name][keep], log10_c[keep])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 報告
def md(df: pd.DataFrame) -> str:
    return markdown_table(df, 3)


def report_text(folder: str, windows: pd.DataFrame, max_q95: dict, shifts: pd.DataFrame, lag_true: pd.DataFrame, lag_shift: pd.DataFrame,
                loo_r: pd.DataFrame, loo_c: pd.DataFrame) -> str:
    shift_wide = shifts.pivot_table(index=["baseline", "feature"], columns="shift", values="pooled_rho").reset_index()
    lag_cmp = lag_true.merge(lag_shift, on=["concentration", "lag_s"], suffixes=("_true", "_shift1"))
    lag_cmp = lag_cmp.pivot_table(index="concentration", columns="lag_s", values=["median_r_true", "median_r_shift1"])
    lag_cmp.columns = [f"{a.replace('median_r_', '')} {b:+.0f}s" for a, b in lag_cmp.columns]
    return "\n".join([
        "# V と Ca の記録ごとの対応：critic の後の追加の確認",
        "",
        "- 計画：docs/v_ca_record_covariation_plan.md 付録（2026-12-01、利用者と合意）。本文の実行 results/2026-12-01/v_ca_record_covariation/100745/ と同じデータ・窓・ρ。",
        f"- 結果フォルダ：{folder}。基線：pre_mean = 0〜10 s の平均を引く（本文と同じ）、linear = 0〜10 s に当てた直線を全区間で引く。",
        f"- 帰無：濃度の中で Ca の記録を入れ替え {base.N_PERMUTATIONS} 回（seed {base.SEED}、全特徴に同じ入れ替え）。|ρ| の 95 % 点は検定ではなく目安。",
        "",
        "## 1・2 応答の窓と刺激前の偽の窓（pooled ρ と濃度ごとの ρ）",
        md(windows),
        "",
        "## 5 多重性：応答の 4 窓の max|pooled ρ| の帰無の 95 % 点",
        md(pd.DataFrame([dict(baseline=k, max_abs_q95=v) for k, v in max_q95.items()])),
        "",
        "## 3 ずらした対：濃度の中で recording_id の順に k ずらした対の pooled ρ（k = 0 が本来の対）",
        "n = 8 の濃度では k ≥ 8 は k mod 8 と同じ対になる。",
        md(shift_wide),
        "",
        "時間のずれの相関（本文 4 節、pre_mean の基線）：本来の対（true）と k = 1 の対（shift1）の濃度ごとの中央値",
        md(lag_cmp.reset_index()),
        "",
        "## 4 頑健さ：1 記録ずつ除いた ρ（濃度ごと）",
        md(loo_r),
        "",
        "1 濃度ずつ除いた pooled ρ",
        md(loo_c),
        "",
        "## 解釈",
        "（案を利用者に見せたあとに追記する）",
        "",
    ])


def main() -> int:
    with run_folder("v_ca_record_covariation", "V と Ca の記録ごとの対応：critic の後の追加の確認（基線・偽の窓・ずらした対・頑健さ・多重性）") as folder:
        v, ca, log10_c, ids = base.load()
        traces = dict(pre_mean=(v, ca), linear=(detrend(v), detrend(ca)))
        rng = np.random.default_rng(base.SEED)
        tables, shifts, loo_r, loo_c, max_q95 = [], [], [], [], {}
        for name, (tv, tc) in traces.items():
            windows = {**base.WINDOWS, **PSEUDO}
            fv, fc = window_features(tv, windows), window_features(tc, windows)
            null = null_draws(fv, fc, list(windows), log10_c, rng)
            tables.append(window_table(fv, fc, list(windows), log10_c, name, null))
            max_q95[name] = max_null_q95(null, RESPONSE)
            shifts.append(shift_table(fv, fc, log10_c, ids, name))
            loo_r.append(leave_one_record(fv, fc, log10_c, ids, name))
            loo_c.append(leave_one_concentration(fv, fc, log10_c, name))
        windows_t, shifts_t = pd.concat(tables), pd.concat(shifts)
        loo_r_t, loo_c_t = pd.concat(loo_r), pd.concat(loo_c)
        lag_true = base.lag_table(v, ca, log10_c)
        lag_shift = base.lag_table(v, ca[shifted_order(log10_c, ids, 1)], log10_c)
        for fname, df in dict(windows=windows_t, shifts=shifts_t, leave_one_record=loo_r_t, leave_one_concentration=loo_c_t,
                              lag_true=lag_true, lag_shift1=lag_shift,
                              max_null=pd.DataFrame([dict(baseline=k, max_abs_q95=x) for k, x in max_q95.items()])).items():
            df.to_csv(os.path.join(folder, f"{fname}.csv"), index=False)
        with open(os.path.join(folder, "REPORT.md"), "w") as f:
            f.write(report_text(folder, windows_t, max_q95, shifts_t, lag_true, lag_shift, loo_r_t, loo_c_t))
        print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
