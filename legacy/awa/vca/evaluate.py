"""誤差・特徴量・局面別の残差（窓は REPORT_A §10.3・§10.5 で実行前に固定）。

特徴量：山（V は 10〜14 s、Ca は 10〜20 s の最大）、持続部分（14〜20 s の平均）、AUC（10〜20 s、%·s）、刺激後（20〜30 s の平均）。
局面：刺激前 0.5〜9.5、前半 10〜14、後半 14〜20、刺激後 20〜30 s。
基線の延長：観測 Ca の刺激前（0.5〜9.5 s）に直線を当てはめ、各局面へ延ばした値の平均（評価の区分ごとに、その個体だけから作る。補正には使わない）。
"""
import numpy as np

FS = 20
PHASES = {"pre": (0.5, 9.5), "early": (10, 14), "late": (14, 20), "post": (20, 30)}
PEAK_WIN = {"V": (10, 14), "Ca": (10, 20)}


def _sl(a, b):
    return slice(int(round(a * FS)), int(round(b * FS)))


def features(x, ch):
    x = np.atleast_2d(x)
    return dict(peak=x[:, _sl(*PEAK_WIN[ch])].max(1), sustained=x[:, _sl(14, 20)].mean(1),
                auc=x[:, _sl(10, 20)].sum(1) / FS, post=x[:, _sl(20, 30)].mean(1))


def rmse_individual(pred, obs):
    """obs (N, T) の各個体と、pred (T,) の RMSE (N,)。"""
    return np.sqrt(np.mean((obs - pred[None]) ** 2, axis=1))


def phase_residuals(pred, obs):
    """局面ごとの残差（観測 − 予測）の平均と RMSE（個体とフレームを等しく扱う）。"""
    out = {}
    for ph, (a, b) in PHASES.items():
        r = obs[:, _sl(a, b)] - pred[None, _sl(a, b)]
        out[ph] = dict(mean=float(r.mean()), rmse=float(np.sqrt(np.mean(r ** 2))))
    return out


def baseline_extension(obs):
    """刺激前の直線を各局面へ延ばした値の平均（個体の平均）。"""
    t = np.arange(obs.shape[1]) / FS; s = _sl(*PHASES["pre"])
    coef = np.polyfit(t[s], obs[:, s].T, 1)          # (2, N)
    line = coef[0][:, None] * t[None] + coef[1][:, None]
    return {ph: float(line[:, _sl(a, b)].mean()) for ph, (a, b) in PHASES.items()}
