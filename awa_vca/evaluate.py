"""評価。予測 (T,) を、その濃度の実測（個体 (recordings, T) と個体平均 (T,)）と比べる。窓は旧版と同じ。

特徴量：山（V は 10〜14 s、Ca は 10〜20 s の最大）、持続（14〜20 s の平均）、AUC（10〜20 s、%·s）、刺激後（20〜30 s の平均）
局面：刺激前 0.5〜9.5、前半 10〜14、後半 14〜20、刺激後 20〜30 s
参照：train の個体平均だけで作る波形（log 濃度での両隣の内挿、最も近い濃度）。モデルがこれより良いかを見るための比較用。
"""
import numpy as np

from awa_vca.data import FS

PHASES = {"pre": (0.5, 9.5), "early": (10, 14), "late": (14, 20), "post": (20, 30)}
PEAK_WINDOW = {"voltage": (10, 14), "calcium": (10, 20)}


def _frames(start_s: float, end_s: float) -> slice:
    return slice(int(round(start_s * FS)), int(round(end_s * FS)))


def features(trace: np.ndarray, channel: str) -> dict:
    """1 本の波形 (T,) の特徴量。"""
    return dict(peak=float(trace[_frames(*PEAK_WINDOW[channel])].max()),
                sustained=float(trace[_frames(14, 20)].mean()),
                auc=float(trace[_frames(10, 20)].sum() / FS),
                post=float(trace[_frames(20, 30)].mean()))


def compare(prediction: np.ndarray, observed: np.ndarray, channel: str) -> dict:
    """予測 (T,) と、ある濃度の実測 (recordings, T) の比較。"""
    mean = observed.mean(0)
    individual_rmse = np.sqrt(np.mean((observed - prediction) ** 2, axis=1))
    row = dict(n=len(observed),
               mse_to_mean=float(np.mean((prediction - mean) ** 2)),
               individual_rmse_median=float(np.median(individual_rmse)))
    for name, value in features(mean, channel).items():
        row[f"{name}_observed_mean"] = value
    for name, value in features(prediction, channel).items():
        row[f"{name}_predicted"] = value
    return row


def phase_residuals(prediction: np.ndarray, observed: np.ndarray) -> dict:
    """局面ごとの残差（実測 − 予測）の平均と RMSE。個体とフレームを等しく扱う。"""
    out = {}
    for phase, window in PHASES.items():
        r = observed[:, _frames(*window)] - prediction[_frames(*window)]
        out[phase] = dict(mean=float(r.mean()), rmse=float(np.sqrt(np.mean(r ** 2))))
    return out


def train_references(train_means: dict, target: float) -> dict:
    """train の個体平均 {c: (T,)} だけから作る参照波形。target の両側に train があるときだけ内挿を作る。"""
    lower = [c for c in train_means if c < target]
    upper = [c for c in train_means if c > target]
    nearest = min(train_means, key=lambda c: (abs(c - target), c))
    references = {"nearest_train_mean": train_means[nearest]}
    if lower and upper:
        a, b = max(lower), min(upper)
        w = (target - a) / (b - a)
        references["interpolated_train_means"] = (1 - w) * train_means[a] + w * train_means[b]
    return references
