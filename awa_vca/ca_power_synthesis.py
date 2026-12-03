"""段階 0.5（第 4.0 版）の純粋関数（docs/ca_record_cv_plan_v4.md 2〜4 節・9 節、付録 A1・A2）。ファイルは読まない・書かない。

記号：W = フレーム 200〜599、C = 濃度の数（5）、T = 600、d (C,) = d_c^T、u ∈ [0, 1]^p は座標。
    診断：     r_k = √((1/C) Σ_c RMS_W(F̂_fit − F̂_true)² / d_c²)，  r_noise,k = √((1/C) Σ_c RMS_W(ε_k,c)² / d_c²)，  ρ_k = r_k / r_noise,k
    識別：     範囲_j = max_k u_j,k − min_k u_j,k（失敗の無い実現だけ）≥ w_I なら、その点で係数 j は識別されない
    予測の距離： D(x, x′) = √((1/C) Σ_c RMS_W(F̂(x) − F̂(x′))² / d_c²)
    雑音の模型： s_c(t) = √(n/(n−1) · mean_k e_k(t)²)，  Σ_c(t, t′) = s_c(t) s_c(t′) ρ_c(|t − t′|)，  ρ_c = 標準化した残差の偏りのある自己相関（ρ(0) = 1）
乱数は (seed, split_set, outer_fold, 用途, 組) のローカルの Generator（組の数が変わっても各組の結果は変わらない）。
"""
import numpy as np
from scipy.linalg import toeplitz
from scipy.stats import beta as beta_distribution

from awa_vca import ca_prior_sensitivity as cps

PURPOSE = dict(diagnosis=1, power_main=3, power_noise_low=4, power_noise_high=5, power_alternate=6, false_positive_main=7, power_delay=8, false_positive_delay=9)
OPEN, MANUAL, CLOSED = "開いてよい（第 2 回の承認の対象）", "自動では開かない（利用者の判断）", "開かない"
DIRECT_PAIRS = (("direct", "linear"), ("direct", "gated"))
ALL_PAIRS = DIRECT_PAIRS + (("linear", "gated"),)


# ---------------------------------------------------------------- 乱数
def set_rng(seed: int, split_set: int, outer_fold: int, purpose: int, index: int) -> np.random.Generator:
    """(seed, セット, fold, 用途, 組) のローカルの Generator。"""
    return np.random.default_rng([seed, split_set, outer_fold, purpose, index])


# ---------------------------------------------------------------- 境界（2.3 節）
def bound_rows(initial: dict, v_min: float, v_max: float) -> list:
    """係数ごとの境界の行。initial {候補: {係数: [下限, 上限]}}、[v_min, v_max] = fold のモデルの腕の V̂ の窓 W での範囲。

    主：初期の想定領域。θ_g だけ [v_min, v_max] を含むように広げる（広げたかを widened_by_v_range に記録）。
    感度：主を 1 桁広げたもの（log の係数は各端 10 倍、θ_g・log A は幅を各端に足す。cps.margin）。
    """
    rows = []
    for candidate, ranges in initial.items():
        for name in cps.COEFFICIENTS[candidate]:
            low, high = ranges[name]
            main_low, main_high = (min(low, v_min), max(high, v_max)) if name == "theta_g" else (low, high)
            sens_low, sens_high = cps.margin(main_low, main_high, cps.LOG_SCALE[name])
            rows.append(dict(candidate=candidate, name=name, initial_low=low, initial_high=high, low=main_low, high=main_high,
                             sensitivity_low=sens_low, sensitivity_high=sens_high, widened_by_v_range=bool(main_low < low or main_high > high)))
    return rows


def main_ranges(rows: list) -> dict:
    """bound_rows → {候補: {係数: [下限, 上限]}}（主の境界。cps.make_region に渡す）。"""
    out = {}
    for row in rows:
        out.setdefault(row["candidate"], {})[row["name"]] = [row["low"], row["high"]]
    return out


# ---------------------------------------------------------------- 診断・識別（2.2・3.1 節）
def failure_flags(rho: float, met: bool, loss_fit: float, loss_true: float, rho_max: float) -> dict:
    """最適化の失敗の 3 つの印：ρ > ρ_max、代表解が一次最適性の基準を満たさない、L(x_fit) > L(x_true)。"""
    return dict(fail_rho=bool(rho > rho_max), fail_unmet=not met, fail_loss=bool(loss_fit > loss_true))


def point_identification(u: np.ndarray, failed: np.ndarray, min_usable: int) -> dict:
    """1 つの真の点：u (K, p)＝実現ごとの代表解の座標、failed (K,)。失敗の無い実現が min_usable 未満なら判定できない。

    返り値：n_usable、determinable、ranges (p,)・sd (p,)（判定できなければ None）。sd は ddof = 1。
    """
    if min_usable < 2:
        raise ValueError(f"min_usable が 2 未満: {min_usable}（実現の間の sd が定義できない）")
    usable = u[~failed]
    if len(usable) < min_usable:
        return dict(n_usable=len(usable), determinable=False, ranges=None, sd=None)
    return dict(n_usable=len(usable), determinable=True, ranges=usable.max(axis=0) - usable.min(axis=0), sd=usable.std(axis=0, ddof=1))


def unidentified_by_point(identifications: list, width: float) -> np.ndarray:
    """点ごとの識別されない係数 (points, p) bool：範囲 ≥ width。判定できない点は全て False。"""
    p = next(len(i["ranges"]) for i in identifications if i["determinable"])
    flags = np.zeros((len(identifications), p), bool)
    for row, i in zip(flags, identifications):
        if i["determinable"]:
            row[:] = i["ranges"] >= width
    return flags


def unidentified_coefficients(flags: np.ndarray, min_points: int) -> np.ndarray:
    """識別されない係数 (p,)：min_points 点以上で識別されない。"""
    return flags.sum(axis=0) >= min_points


def at_bound_fraction(u: np.ndarray, tolerance: float) -> np.ndarray:
    """代表解の座標 u (n, p) のうち、0 か 1 から tolerance 以内の割合 (p,)。"""
    return np.mean((u <= tolerance) | (u >= 1.0 - tolerance), axis=0)


def fixed_free_indices(unidentified: np.ndarray) -> np.ndarray:
    """3.3 節：固定せずに自由にする係数の添字。全係数が識別されない・識別されない係数が無いときは、全係数を自由にしたまま（固定しない）。"""
    if unidentified.all() or not unidentified.any():
        return np.arange(len(unidentified))
    return np.flatnonzero(~unidentified)


# ---------------------------------------------------------------- 予測が同等の集合（3.2 節）と別の真の点（4.2 節）
def prediction_distance(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> float:
    """D(a, b)。a・b (C, 600)、d (C,)。"""
    return cps.overall_recovery(cps.relative_rms_error(a, b, d))


def prediction_distances(references: np.ndarray, prediction: np.ndarray, d: np.ndarray) -> np.ndarray:
    """prediction (C, 600) から references (n, C, 600) の各々への D → (n,)。prediction_distance と同じ式。"""
    diff = references[:, :, cps.WINDOW] - prediction[None, :, cps.WINDOW]
    return np.sqrt(np.mean(np.mean(diff ** 2, axis=2) / d ** 2, axis=1))


def linf_distance(u: np.ndarray, u_reference: np.ndarray) -> np.ndarray:
    """座標の距離 max_j |u_j − u_ref,j|。u (n, p)、u_reference (p,) → (n,)。"""
    return np.max(np.abs(u - u_reference), axis=1)


def distance_bin_rows(distance: np.ndarray, linf: np.ndarray, du: np.ndarray, edges: list) -> list:
    """座標の距離の階級ごとに、D が最小の点：[dict(bin_low, bin_high, n, d_min, linf_at_min, du_at_min)]。最後の階級は上端を含む。du (n, p)。"""
    rows = []
    last = len(edges) - 2
    index = np.minimum(np.searchsorted(edges, linf, side="right") - 1, last)
    for b in range(last + 1):
        chosen = np.flatnonzero(index == b)
        row = dict(bin_low=edges[b], bin_high=edges[b + 1], n=len(chosen))
        if len(chosen):
            best = chosen[np.argmin(distance[chosen])]
            row.update(d_min=float(distance[best]), linf_at_min=float(linf[best]), du_at_min=du[best].tolist())
        else:
            row.update(d_min=None, linf_at_min=None, du_at_min=None)
        rows.append(row)
    return rows


def alternate_index(distance: np.ndarray, linf: np.ndarray, min_linf: float) -> int:
    """4.2 節の併記 2（線形・ゲートつき）：座標の距離が min_linf 以上の点のうち D が最小の添字。該当が無ければ止める。"""
    far = np.flatnonzero(linf >= min_linf)
    if len(far) == 0:
        raise ValueError(f"座標の距離が {min_linf} 以上の点が無い")
    return int(far[np.argmin(distance[far])])


def alternate_beta_indices(betas: list, beta_star: float, min_decades: float, tolerance: float = 1e-9) -> np.ndarray:
    """4.2 節の併記 2（直接 Ca）：log₁₀ β が β* から min_decades（桁）以上離れた格子の添字。無ければ止める。"""
    far = np.flatnonzero(np.abs(np.log10(np.asarray(betas)) - np.log10(beta_star)) >= min_decades - tolerance)
    if len(far) == 0:
        raise ValueError(f"β* から {min_decades} 桁以上離れた格子の点が無い")
    return far


def alternate_beta_index(distances: np.ndarray, candidates: np.ndarray, betas: list) -> int:
    """candidates（格子の添字）のうち D が最小の添字。厳密に等しければ大きい β。"""
    best = candidates[distances[candidates] == distances[candidates].min()]
    return int(best[np.argmax(np.asarray(betas)[best])])


def alternate_beta_report(betas: list, beta_star_index: int, alternate_index_: int, distance: float, r_noise: float, prediction: np.ndarray,
                          d: np.ndarray) -> dict:
    """付録 A1：β* と β′（格子の番号と値）、D、r_noise、濃度ごとの RMS_W(F̂_β′)/d_c、格子の端の印（退化の印）。prediction (C, 600)。"""
    rms = np.sqrt(np.mean(prediction[:, cps.WINDOW] ** 2, axis=1)) / d
    return dict(beta_star_index=int(beta_star_index), beta_star=float(betas[beta_star_index]), beta_alt_index=int(alternate_index_),
                beta_alt=float(betas[alternate_index_]), distance=float(distance), r_noise=float(r_noise),
                at_grid_end=bool(alternate_index_ in (0, len(betas) - 1)), **{f"rms_over_d_{i}": float(v) for i, v in enumerate(rms)})


# ---------------------------------------------------------------- 雑音の模型（4.3 節）
def standard_deviation_path(residuals: np.ndarray) -> np.ndarray:
    """s_c(t) = √(n/(n−1) · mean_k e_k(t)²)。residuals (n, T) → (T,)。n < 2 や s ≤ 0 は止める。"""
    n = len(residuals)
    if n < 2:
        raise ValueError(f"残差が 2 本未満: {n}")
    s = np.sqrt(n / (n - 1) * np.mean(residuals ** 2, axis=0))
    if (s <= 0).any():
        raise ValueError("時間ごとの標準偏差が 0 の時刻がある")
    return s


def biased_autocorrelation(standardized: np.ndarray) -> np.ndarray:
    """偏りのある自己相関 ρ(τ)（記録で平均、1/T で割る、ρ(0) = 1）。standardized (n, T) → (T,)。Toeplitz 行列が半正定値になる。"""
    t = standardized.shape[1]
    r = np.mean([np.correlate(row, row, "full")[t - 1:] / t for row in standardized], axis=0)
    return r / r[0]


def noise_covariance(s: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Σ(t, t′) = s(t) s(t′) ρ(|t − t′|) → (T, T)。"""
    return np.outer(s, s) * toeplitz(rho)


def psd_factor(covariance: np.ndarray, tolerance: float) -> tuple:
    """Σ = F Fᵀ の F (T, T) と、最小固有値 / 最大固有値。最小/最大 < −tolerance なら止める（切り捨てない）。
    tolerance 以内の負の固有値だけ、平方根の前に 0 とする（数値の誤差）。"""
    values, vectors = np.linalg.eigh(covariance)
    ratio = float(values.min() / values.max())
    if ratio < -tolerance:
        raise ValueError(f"共分散が半正定値でない: 最小/最大の固有値 {ratio:.3e}")
    return vectors * np.sqrt(np.maximum(values, 0.0)), ratio


def noise_model(residuals: np.ndarray, tolerance: float) -> dict:
    """1 濃度の雑音の模型。residuals (n_c, T)（記録 − 学習側の濃度別平均）。返り値：n、s、rho、factor、min_eigenvalue_ratio。"""
    s = standard_deviation_path(residuals)
    rho = biased_autocorrelation(residuals / s)
    factor, ratio = psd_factor(noise_covariance(s, rho), tolerance)
    return dict(n=len(residuals), s=s, rho=rho, factor=factor, min_eigenvalue_ratio=ratio)


def draw_noise(rng: np.random.Generator, factor: np.ndarray, count: int, scale: float) -> np.ndarray:
    """N(0, scale² Σ) から count 本を独立に → (count, T)。"""
    return scale * rng.standard_normal((count, factor.shape[0])) @ factor.T


def draw_slots(rng: np.random.Generator, models: list, labels: np.ndarray, concentrations: list, scale: float) -> np.ndarray:
    """記録の枠ごとの雑音 (slots, T)。labels (slots,) は各枠の濃度、models は濃度の順。濃度の順に、枠ごとに独立に作る。"""
    out = np.empty((len(labels), models[0]["factor"].shape[0]))
    for c, model in zip(concentrations, models):
        rows = np.flatnonzero(labels == c)
        out[rows] = draw_noise(rng, model["factor"], len(rows), scale)
    return out


def draw_noise_set(rng: np.random.Generator, models: list, train_labels: np.ndarray, eval_counts: list, concentrations: list, scale: float,
                   with_second: bool) -> dict:
    """1 組の雑音：first（学習側の枠 (n_train, T)）、evaluation（評価側の枠を濃度ごとに平均 (C, T)）、with_second なら second（独立な 2 組目の学習側）。
    乱数の使い方の順は first → evaluation → second で、second を足しても first・evaluation は変わらない。"""
    out = dict(first=draw_slots(rng, models, train_labels, concentrations, scale))
    out["evaluation"] = np.array([draw_noise(rng, m["factor"], n, scale).mean(axis=0) for m, n in zip(models, eval_counts)])
    if with_second:
        out["second"] = draw_slots(rng, models, train_labels, concentrations, scale)
    return out


def synthetic_records(truth: np.ndarray, noise: np.ndarray, labels: np.ndarray, concentrations: list) -> np.ndarray:
    """記録の枠ごとの合成の記録 = その濃度の真の予測 + 雑音。truth (C, T)、noise (slots, T)、labels (slots,) → (slots, T)。"""
    index = np.array([concentrations.index(int(c)) for c in labels])
    return truth[index] + noise


# ---------------------------------------------------------------- 振幅・遅れ（付録 B1）
def shift(f: np.ndarray, delta: int) -> np.ndarray:
    """shift(f, δ)(t) = f(t − δ)（t = 0〜T−1、δ は整数のフレーム）。t − δ < 0 では 0、t − δ > T−1 では f(T−1) で埋める（付録 B1）。f (..., T)。"""
    t = np.arange(f.shape[-1]) - int(delta)
    out = f[..., np.clip(t, 0, f.shape[-1] - 1)].copy()
    out[..., t < 0] = 0.0
    return out


def check_estimation_window(window: slice, max_frames: int, n_frames: int) -> None:
    """推定の窓の t − δ（|δ| ≤ max_frames）が、埋めた値でなく 0〜n_frames−1 の実際の値だけを使うことを確かめる。違えば止める。"""
    if window.start - max_frames < 0 or window.stop - 1 + max_frames > n_frames - 1:
        raise ValueError(f"窓 {window.start}〜{window.stop - 1} と |δ| ≤ {max_frames} では、埋めた値を使う")


def best_delay(record: np.ndarray, template: np.ndarray, window: slice, grid: np.ndarray) -> dict:
    """δ（grid の整数）ごとに a = m·y / m·m（閉じた形）、窓での残差二乗和が最小の δ。同じ値なら grid の先のもの。返り値：a、delta、rss。
    窓は埋めた値を使わない範囲（check_estimation_window）。a ≤ 0 の判定は呼び出し側（estimate_amplitude_delay）。"""
    y, best = record[window], None
    for delta in grid:
        m = shift(template, int(delta))[window]
        a = float(m @ y / (m @ m))
        rss = float(np.sum((y - a * m) ** 2))
        if best is None or rss < best["rss"]:
            best = dict(a=a, delta=int(delta), rss=rss)
    return best


def check_positive_amplitude(a: np.ndarray, label: str = "") -> None:
    """a ≤ 0 の記録があれば止める（log a が定義できない）。"""
    if (a <= 0).any():
        raise ValueError(f"{label} a ≤ 0 の記録がある: {int((a <= 0).sum())} 件（最小 {a.min():.3g}）")


def estimate_amplitude_delay(records: np.ndarray, log10_c: np.ndarray, concentrations: list, window: slice, max_frames: int) -> dict:
    """学習側の記録ごとの (a, δ)（付録 B1）。records (n, T)、当てるもの：その濃度の学習側平均 m_c。
    a ≤ 0 の判定はしない（呼び出し側が表を書いてから check_positive_amplitude で止める）。
    返り値：a (n,)、delta (n,)、log_a (n,)（a > 0 のときだけ有限）、residuals (n, T)（t = 0〜T−1、r = y − a · shift(m_c, δ)）、fraction_at_edge（|δ| = max_frames の割合）。
    残差の a・δ は、推定した値そのもの（センタリングも丸めもしない。付録 B1）。"""
    check_estimation_window(window, max_frames, records.shape[1])
    grid = np.arange(-max_frames, max_frames + 1)
    means = {c: records[log10_c == c].mean(axis=0) for c in concentrations}
    fits = [best_delay(row, means[int(c)], window, grid) for row, c in zip(records, log10_c)]
    a, delta = np.array([f["a"] for f in fits]), np.array([f["delta"] for f in fits])
    # 残差には、推定した (a, δ) をそのまま使う。センタリング・丸めした (log a, δ) は合成にだけ使う（center_amplitude_delay、付録 B1）
    residuals = np.array([row - amplitude * shift(means[int(c)], int(d)) for row, c, amplitude, d in zip(records, log10_c, a, delta)])
    with np.errstate(invalid="ignore", divide="ignore"):
        log_a = np.log(a)
    return dict(a=a, delta=delta, log_a=log_a, residuals=residuals, fraction_at_edge=float(np.mean(np.abs(delta) == max_frames)))


def center_amplitude_delay(log_a: np.ndarray, delta: np.ndarray) -> dict:
    """log a は fold の学習側の平均を引く。δ は平均を引いてから np.rint（0.5 は偶数へ）で整数に丸める。
    返り値：log_a、delta（整数）、rounding = 丸めた δ − 丸める前の δ。"""
    exact = delta - delta.mean()
    rounded = np.rint(exact)                                  # np.rint：0.5 ちょうどは偶数へ（付録 B1）。この値は合成にだけ使い、残差には使わない
    return dict(log_a=log_a - log_a.mean(), delta=rounded.astype(int), rounding=rounded - exact)


def delayed_records(truth: np.ndarray, noise: np.ndarray, labels: np.ndarray, concentrations: list, log_a: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """記録の枠ごとの合成の記録 = a · shift(F̂_true,c, δ) + 雑音。truth (C, T)、noise (slots, T)、labels・log_a・delta (slots,)。"""
    index = [concentrations.index(int(c)) for c in labels]
    return np.array([np.exp(a) * shift(truth[i], int(d)) for i, a, d in zip(index, log_a, delta)]) + noise


def draw_delay_set(rng: np.random.Generator, models: list, pairs: dict, train_labels: np.ndarray, eval_counts: list, concentrations: list,
                   with_second: bool) -> dict:
    """振幅・遅れの行の 1 組の乱数（真の予測に依らない）：学習側の枠（first、second）と評価側の枠（evaluation）それぞれに、雑音と、
    学習側 48 記録から濃度をまとめて復元抽出した (log a, δ) の添字 (index)。pairs = dict(log_a、delta)（センタリング後）。
    評価側の枠の濃度は eval_labels。順は first → evaluation → second。"""
    def slots(labels):
        return dict(noise=draw_slots(rng, models, labels, concentrations, 1.0), index=rng.integers(0, len(pairs["log_a"]), size=len(labels)), labels=labels)

    eval_labels = np.repeat(concentrations, eval_counts).astype(float)
    out = dict(first=slots(train_labels), evaluation=slots(eval_labels))
    if with_second:
        out["second"] = slots(train_labels)
    return out


def delayed_set_records(truth: np.ndarray, slots: dict, pairs: dict, concentrations: list) -> np.ndarray:
    """draw_delay_set の枠 1 組と真の予測から、合成の記録 (slots, T)。"""
    return delayed_records(truth, slots["noise"], slots["labels"], concentrations, pairs["log_a"][slots["index"]], pairs["delta"][slots["index"]])


def evaluation_mean(records: np.ndarray, labels: np.ndarray, concentrations: list) -> np.ndarray:
    """評価側の枠の記録 (slots, T) を濃度ごとに平均 → (C, T)。"""
    return np.array([records[labels == c].mean(axis=0) for c in concentrations])


# ---------------------------------------------------------------- 検出力・偽陽性・開く条件（4.4 節）
def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    """二項分布の片側 confidence の上限（Clopper–Pearson）。k = n なら 1。"""
    return 1.0 if k >= n else float(beta_distribution.ppf(confidence, k + 1, n - k))


def label_fraction(labels: list, wanted: str) -> float:
    """分類のうち wanted に当たる組の割合。"""
    return sum(label == wanted for label in labels) / len(labels)


def directional_fraction(labels: list) -> float:
    """偽陽性の割合：「前者が低い／後者が低い」のどちらかに当たった組の割合。"""
    return sum(label != cps.NO_DIRECTION for label in labels) / len(labels)


def pair_has_power(forward: float, backward: float, threshold: float) -> bool:
    """対が「検出力あり」：両方向とも threshold 以上。"""
    return forward >= threshold and backward >= threshold


def no_diagnosis_condition(folds_without_point: int, threshold: int) -> bool:
    """条件 2′：線形・ゲートつきのどちらにも診断を通った点が無い fold の数が threshold 以上。"""
    return folds_without_point >= threshold


def false_positive_condition(rates: dict, threshold: float) -> bool:
    """条件 4′：主の候補のどれかで、偽陽性の割合が threshold 以上。rates {候補: 割合}。"""
    return any(rate >= threshold for rate in rates.values())


def cost_condition(wall_hours: float, limit_hours: float) -> bool:
    """条件 3：段階 A の計算量の見積もり（4 並列の壁時計）が limit_hours を超える。"""
    return wall_hours > limit_hours


def opening_decision(condition_hits: dict, pair_power: dict) -> dict:
    """条件 1・2′・3・4′（True が「当たる」）と、対ごとの「検出力あり」から、扱いを決める。
    条件のどれかに当たれば開かない。当たらなければ、直接 Ca を含む対のどれかに検出力があれば開いてよい、線形 − ゲートつきだけなら自動では開かない、無ければ開かない。"""
    hits = [name for name, hit in condition_hits.items() if hit]
    if hits:
        return dict(decision=CLOSED, reason="開かない条件に当たった: " + "・".join(hits))
    if any(pair_power[pair] for pair in DIRECT_PAIRS):
        return dict(decision=OPEN, reason="直接 Ca を含む対に検出力がある")
    if pair_power[("linear", "gated")]:
        return dict(decision=MANUAL, reason="線形 − ゲートつきだけに検出力がある（直接 Ca との比較には答えられない）")
    return dict(decision=CLOSED, reason="検出力のある対が無い")
