"""記録単位 CV の採点と選択の式（docs/voltage/v_record_cv_design.md 4.1・4.4・7.2 節、docs/voltage/v_record_cv_inner_plan.md 0.1 節）。固定した式。

記号：W = フレーム 200〜599（|W| = 400）、C = 濃度の数（5）、y′ = 各記録の基準補正済みの波形 (records, 600) %ΔF/F0。
    ȳ_c^S = 集合 S の濃度 c の記録の平均 (600,)、σ²_c(S) = 平均からの窓 W の二乗偏差の平均
    M_c(S) = (1/|W|) Σ_{t∈W} (ŷ_c(t) − ȳ_c^S(t))²                    平均波形への MSE
    Q_c = M_c / d_c²（d_c は内側の学習集合 T_k の尺度）、N_c = √M_c / d_c、M_c^rec = M_c + σ²_c(S)
    J_sel(φ) = (1/(3·5)) Σ_k Σ_c Q_c(V_k; ŷ^{(T_k)}(φ))               濃度は等重み（1/5）、fold ごとに平均してから 3 fold を平均
行列 seed は 1 個なので |S_sel| = 1。Q の非有限値は止める（置き換えない）。
配列：予測 ŷ・平均 ȳ は (C, 600)、M・Q・N は (C,)、fold ごとの Q は (folds, C)。
"""
import numpy as np

from awa_vca.voltage import metrics as vm
from awa_vca.record_cv import objective as ro

LABELS = dict(optimized="最適化解", special="特殊解", unmet_only="未達のみ", invalid="無効")
SCOREABLE_LABELS = ("最適化解", "特殊解")
NO_SELECTION = "選択不能"


# ---------------------------------------------------------------- 集合の平均と誤差
def concentration_means(records: np.ndarray, log10_c: np.ndarray, concentrations: list) -> np.ndarray:
    """records (records, 600)、log10_c (records,) → ȳ_c (C, 600)。記録の無い濃度があれば止める。"""
    if any(not (log10_c == c).any() for c in concentrations):
        raise ValueError("記録の無い濃度がある")
    return np.array([records[log10_c == c].mean(axis=0) for c in concentrations])


def within_variance(records: np.ndarray, log10_c: np.ndarray, concentrations: list, mean: np.ndarray) -> np.ndarray:
    """σ²_c = mean_{i∈c} mean_W (y′_i − ȳ_c)² → (C,)。M_c^rec = M_c + σ²_c の分解に使う（モデルによらない）。"""
    return np.array([np.mean((records[log10_c == c][:, vm.WINDOW] - m[vm.WINDOW]) ** 2) for c, m in zip(concentrations, mean)])


def window_mse(prediction: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """M_c = mean_W (ŷ_c − ȳ_c)²。prediction・mean (C, 600) → (C,)。窓の外は使わない。"""
    if prediction.shape != mean.shape:
        raise ValueError(f"予測と平均の形が違う: {prediction.shape} ≠ {mean.shape}")
    m = np.mean((prediction[:, vm.WINDOW] - mean[:, vm.WINDOW]) ** 2, axis=1)
    if not np.isfinite(m).all():
        raise ValueError("M_c に非有限値がある")
    return m


def normalized_mse(m: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Q_c = M_c / d_c²（d は学習側の尺度）。非有限値は止める。"""
    q = m / d ** 2
    if not np.isfinite(q).all():
        raise ValueError(f"Q_c に非有限値がある: {q}")
    return q


def normalized_rmse(m: np.ndarray, d: np.ndarray) -> np.ndarray:
    """N_c = √M_c / d_c。"""
    return np.sqrt(m) / d


def record_mse(m: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """M_c^rec = M_c + σ²_c。"""
    return m + sigma2


def fold_score(q: np.ndarray) -> float:
    """1 fold の得点 (1/C) Σ_c Q_c。q (C,)。"""
    return float(np.mean(q))


def selection_score(q_by_fold: np.ndarray) -> float:
    """J_sel = (1/K) Σ_k (1/C) Σ_c Q_c。q_by_fold (K, C)。非有限値は止める。"""
    if not np.isfinite(q_by_fold).all():
        raise ValueError("Q に非有限値がある")
    return float(np.mean([fold_score(q) for q in q_by_fold]))


# ---------------------------------------------------------------- D の対象（設計 7.2 節）
def main_eligibility(labels: list) -> tuple:
    """主：3 fold（labels は fold ごとの採用のラベル）の全てが最適化解か特殊解のときだけ対象。(対象か, 理由)。採点できる fold だけで平均しない。"""
    bad = {k + 1: label for k, label in enumerate(labels) if label not in SCOREABLE_LABELS}
    if bad:
        return False, "採点できる代表解が無い fold がある: " + "、".join(f"fold {k} = {label}" for k, label in bad.items())
    return True, ""


def sensitivity_eligibility(labels: list) -> tuple:
    """感度の版：3 fold の全てで代表解（R ∪ 有効・未達の終点）がある（ラベルが無効でない）ときだけ対象。"""
    bad = {k + 1: label for k, label in enumerate(labels) if label == LABELS["invalid"]}
    if bad:
        return False, "代表解が無い fold がある: " + "、".join(f"fold {k} = {label}" for k, label in bad.items())
    return True, ""


# ---------------------------------------------------------------- 選択
def choose(rows: list, eps_abs: float, eps_rel: float) -> dict:
    """φ* = 対象の φ のうち J_sel 最小（同値なら β の大きい方、次に候補の番号の小さい方）。

    rows：dict(index, beta, j_sel, eligible, reason) のリスト。index は候補の番号（U の順 → τ_v の順 → β の順、D は h の順 → β の順）。
    対象が 1 つも無ければ status = 選択不能（数と理由を残し、別の規則に切り替えない）。
    返り値：status、n_candidates、n_eligible、（選択したとき）index、beta、j_sel、tied（最小と同値の対象の番号）、tie（同値が 2 つ以上か）、
    （選択不能のとき）reasons {理由: 数}。
    """
    eligible = [r for r in rows if r["eligible"]]
    out = dict(n_candidates=len(rows), n_eligible=len(eligible))
    if not eligible:
        reasons = {}
        for r in rows:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        return dict(out, status=NO_SELECTION, reasons=reasons)
    smallest = min(r["j_sel"] for r in eligible)
    tied = [r for r in eligible if ro.equivalent(r["j_sel"], smallest, eps_abs, eps_rel)]
    best = sorted(tied, key=lambda r: (-r["beta"], r["index"]))[0]
    return dict(out, status="選択", index=best["index"], beta=best["beta"], j_sel=best["j_sel"],
                tied=sorted(r["index"] for r in tied), tie=len(tied) > 1)
