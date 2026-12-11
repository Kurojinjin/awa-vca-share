"""波形の特徴量と比較の指標（docs/b1/fig5_transfer_plan.md 4・9 節）。評価の窓 PHASES・PEAK_WINDOW は旧 evaluate.py と同じ。

波形は最後の軸が時間（600 フレーム、20 Hz、0〜30 s）。個体を束ねたものは (recordings, time)、単位は %ΔF/F0。
未定義の値は NaN にして、理由の文字列を別に返す（0 や既定値で埋めない）。理由が "" なら定義されている。
  low_response：低応答の印。特徴量を安定に記述できるかを決める操作上の規則で、応答の有無の判定ではない。ピークが雑音の 3 倍未満（またはピーク ≤ 0）
  nonpositive_denominator：比の分母が 0 以下
  nonpositive_reference：半減時間の基準（19〜20 s の平均）が 0 以下
  not_confirmed_by_9s：継続条件付きの半減を、刺激終了後 9.0 s までの開始時点で確認できず。20 フレーム続くかを確かめられる開始フレームは 580 以下だけで、
    580 までに条件を満たす開始が無い（581 以降で下がり始めた場合も同じ）。生理的な半減時間の下限を確定したという意味ではない
  zero_variance：Pearson の相関で、予測か実測のどちらかが窓で定数（分散 0）
ピークは窓内の最大なので、雑音で正に偏る。平均波形の雑音は SEM の時間平均、個体の雑音はその個体の刺激前の SD。
予測波形には雑音が無い（noise = 0）。そのとき低応答はピーク ≤ 0 だけ。
"""
import numpy as np

from awa_vca.base.data import FS

# 評価の窓（秒）。局面：刺激前 0.5〜9.5、前半 10〜14、後半 14〜20、刺激後 20〜30。山：V は 10〜14 s、Ca は 10〜20 s の最大
PHASES = {"pre": (0.5, 9.5), "early": (10, 14), "late": (14, 20), "post": (20, 30)}
PEAK_WINDOW = {"voltage": (10, 14), "calcium": (10, 20)}
BASELINE_WINDOW = PHASES["pre"]          # 秒。0.5〜9.5
SLOPE_WINDOW = (0, 10)
REFERENCE_WINDOW = (19, 20)              # 半減時間の基準
DECAY_WINDOW = (20, 30)
PEARSON_WINDOW = (10, 30)
WINDOW_ALL = (0, 30)
STAY_FRAMES = 20                         # 半分以下に続けてとどまるフレーム数（1 s）
LOW_RESPONSE_FACTOR = 3.0


# ---------------------------------------------------------------- 窓と特徴量
def _frames(start_s: float, end_s: float) -> slice:
    return slice(int(round(start_s * FS)), int(round(end_s * FS)))


def features(trace: np.ndarray, channel: str) -> dict:
    """1 本の波形 (T,) の特徴量。山（PEAK_WINDOW の最大）、持続（14〜20 s の平均）、AUC（10〜20 s、%·s）、刺激後（20〜30 s の平均）。"""
    return dict(peak=float(trace[_frames(*PEAK_WINDOW[channel])].max()),
                sustained=float(trace[_frames(14, 20)].mean()),
                auc=float(trace[_frames(10, 20)].sum() / FS),
                post=float(trace[_frames(20, 30)].mean()))


# ---------------------------------------------------------------- 基線と雑音
def window_mean(trace: np.ndarray, window: tuple) -> np.ndarray:
    """窓の平均。trace (..., T) → (...)。"""
    return trace[..., _frames(*window)].mean(-1)


def window_max(trace: np.ndarray, window: tuple) -> np.ndarray:
    """窓の最大。trace (..., T) → (...)。"""
    return trace[..., _frames(*window)].max(-1)


def baseline_mean(trace: np.ndarray) -> np.ndarray:
    """0.5〜9.5 s の平均。"""
    return window_mean(trace, BASELINE_WINDOW)


def baseline_sd(trace: np.ndarray) -> np.ndarray:
    """0.5〜9.5 s の標本 SD（ddof = 1）。"""
    return trace[..., _frames(*BASELINE_WINDOW)].std(-1, ddof=1)


def baseline_slope(trace: np.ndarray) -> np.ndarray:
    """0〜10 s の最小二乗の一次の傾き [%ΔF/F0 / s]：Σ(t − t̄)y / Σ(t − t̄)²。"""
    frames = np.arange(*[int(round(s * FS)) for s in SLOPE_WINDOW])
    t = frames / FS - (frames / FS).mean()
    return (trace[..., frames] * t).sum(-1) / np.sum(t ** 2)


def sem_over_time(individuals: np.ndarray) -> np.ndarray:
    """フレームごとの SEM (T,) = 個体間の標本 SD（ddof = 1）/ √n。individuals (n, T)。"""
    if len(individuals) < 2:
        raise ValueError("SEM には個体が 2 つ以上要る")
    return individuals.std(0, ddof=1) / np.sqrt(len(individuals))


def mean_sem(individuals: np.ndarray, window: tuple) -> float:
    """窓での SEM の時間平均。"""
    return float(sem_over_time(individuals)[_frames(*window)].mean())


def sampling_variation(individuals: np.ndarray, window: tuple = WINDOW_ALL) -> float:
    """標本変動の目安 = 窓での SEM² の時間平均 = mean_t[var_i(y_it) / n]。個体が独立なら、平均波形が母平均からずれる大きさの目安。"""
    return float((sem_over_time(individuals) ** 2)[_frames(*window)].mean())


# ---------------------------------------------------------------- 未定義の扱い
def is_low_response(peak: float, noise: float) -> bool:
    """ピーク < 3 · 雑音、またはピーク ≤ 0。"""
    return bool(peak <= 0 or peak < LOW_RESPONSE_FACTOR * noise)


def ratio(numerator: float, denominator: float, denominator_low_response: bool) -> tuple:
    """a / b。b が低応答か b ≤ 0 なら (NaN, 理由)。返り値：(値、理由)。"""
    if denominator_low_response:
        return float("nan"), "low_response"
    if denominator <= 0:
        return float("nan"), "nonpositive_denominator"
    return float(numerator / denominator), ""


def half_decay_time(trace: np.ndarray) -> tuple:
    """半減時間 [s]。基準 = 19〜20 s の平均（基線は 0）。20 s 以降で、基準の半分以下に STAY_FRAMES 続けてとどまる最初のフレームの時刻 − 20 s。

    基準 ≤ 0 → (NaN, nonpositive_reference)。開始フレームが 580 以下で条件を満たすものが無ければ (NaN, not_confirmed_by_9s)
    （581 フレーム以降で下がり始めても、20 フレーム続くかを確かめられないので同じ扱い）。trace (T,)。
    """
    reference = float(window_mean(trace, REFERENCE_WINDOW))
    if reference <= 0:
        return float("nan"), "nonpositive_reference"
    below = trace[_frames(*DECAY_WINDOW)] <= reference / 2
    stays = np.convolve(below.astype(int), np.ones(STAY_FRAMES, dtype=int), mode="valid") == STAY_FRAMES
    if not stays.any():
        return float("nan"), "not_confirmed_by_9s"
    return float(np.argmax(stays) / FS), ""


def peak_time(trace: np.ndarray, channel: str) -> float:
    """ピーク窓での最大の時刻 [s]。trace (T,)。"""
    window = _frames(*PEAK_WINDOW[channel])
    return float((window.start + np.argmax(trace[window])) / FS)


def undefined_columns(name: str, value: float, reason: str, low_response: bool) -> dict:
    """列 name と name_undefined_reason。低応答なら (NaN, low_response)、そうでなければ (value, reason)。"""
    if low_response:
        return {name: float("nan"), f"{name}_undefined_reason": "low_response"}
    return {name: value, f"{name}_undefined_reason": reason}


# ---------------------------------------------------------------- 1 本の波形
def wave_features(trace: np.ndarray, channel: str, noise: float) -> dict:
    """1 本の波形 (T,) の特徴量。noise は低応答の印に使う雑音の大きさ（平均波形は SEM の時間平均、個体は刺激前の SD、予測は 0）。

    peak・sustained・auc・post は低応答でも記録する。ピーク時刻・持続（sustained / peak）・半減時間は、低応答なら未定義。
    """
    values = features(trace, channel)
    low = is_low_response(values["peak"], noise)
    row = dict(**values, noise=float(noise), low_response=low, baseline_mean=float(baseline_mean(trace)),
               baseline_slope=float(baseline_slope(trace)), baseline_sd=float(baseline_sd(trace)))
    row.update(undefined_columns("peak_time", peak_time(trace, channel), "", low))
    row.update(undefined_columns("sustain_ratio", *ratio(values["sustained"], values["peak"], low), low))
    row.update(undefined_columns("half_time", *half_decay_time(trace), low))
    return row


def mean_wave_features(individuals: np.ndarray, channel: str) -> dict:
    """個体平均の波形の特徴量。雑音 = ピーク窓での SEM の時間平均。individuals (n, T)。"""
    noise = mean_sem(individuals, PEAK_WINDOW[channel])
    return dict(n=len(individuals), **wave_features(individuals.mean(0), channel, noise))


def individual_wave_features(individuals: np.ndarray, channel: str) -> list:
    """個体ごとの特徴量（個体の行の順）。雑音 = その個体の刺激前（0.5〜9.5 s）の SD。individuals (n, T)。"""
    return [wave_features(trace, channel, float(baseline_sd(trace))) for trace in individuals]


# ---------------------------------------------------------------- 2 本の波形の比較
def mse(prediction: np.ndarray, observed: np.ndarray, window: tuple = WINDOW_ALL) -> float:
    """窓での平均二乗誤差 mean_t (p − y)² [(%ΔF/F0)²]。prediction・observed (T,)。"""
    frames = _frames(*window)
    return float(np.mean((prediction[frames] - observed[frames]) ** 2))


def mse_columns(prediction: np.ndarray, observed: np.ndarray) -> dict:
    """全 600 フレーム（主）、10〜30 s、各局面の MSE。"""
    row = dict(mse_all=mse(prediction, observed), mse_10_30=mse(prediction, observed, PEARSON_WINDOW))
    row.update({f"mse_{phase}": mse(prediction, observed, window) for phase, window in PHASES.items()})
    return row


def pearson(a: np.ndarray, b: np.ndarray, window: tuple = PEARSON_WINDOW) -> tuple:
    """窓での Pearson の相関。どちらかが窓で定数（分散 0）なら (NaN, zero_variance)。a・b (T,)。"""
    frames = _frames(*window)
    if np.ptp(a[frames]) == 0 or np.ptp(b[frames]) == 0:
        return float("nan"), "zero_variance"
    x, y = a[frames] - a[frames].mean(), b[frames] - b[frames].mean()
    return float(np.sum(x * y) / np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))), ""
