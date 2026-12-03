"""記録単位 CV の外側の計算の本体（docs/v_record_cv_outer_plan.md、docs/v_record_cv_design.md 4.1〜4.6・7.1 節）。ファイルの読み書きはしない。

2 つの層を、別々の関数に分けている。
  1. 外側学習 T_out（48 ペア）だけの前処理と、各モデルの予測 ŷ (C, 600)。予測は入力（濃度）だけで決まるので、評価側（外側評価 E）の ids も記録も、
     この層の関数は受け取らない。内側の prepare_fold と違い、検証の ids の引数が無い。代表解は選ぶが採点しない（d_select は val_mean で採点するので使わない）。
  2. 第 2 段の採点：予測・T_out の尺度・E から作る ȳ_c^E と σ²_c(E) だけを受け取る。分母・尺度・平均予測・係数は E から作らない。
     主：J_out = (1/C) Σ_c Q_c、Q_c = M_c/d_c²。併記：N_c・M_c^rec・π_c・刺激中と刺激後の M_c。感度：4.5 節の S_raw・S_half・S_double・S_common。
形：状態 x (C, 600, n)、予測 ŷ・平均 ȳ (C, 600) %ΔF/F0、M・Q・N・σ²・π・d・a (C,)。C = 濃度の数（5）。濃度の順は config の log10_concentrations。
"""
import numpy as np

from awa_vca import record_cv_objective as ro
from awa_vca import record_cv_scoring as rs
from awa_vca import record_cv_tasks as rct
from awa_vca import voltage_fit as vf

STIMULUS, AFTER = slice(200, 400), slice(400, 600)        # 刺激中（フレーム 200〜399）・刺激後（400〜599）。採点の窓 W = 200〜599 の前半・後半
TRAIN_KEYS = rct.FOLD_KEYS
SCALE_NAMES = ("raw", "half", "double", "common")


# ================================================================ 1. T_out だけの前処理（4.2・4.6 節）
def prepare_outer_train(records: np.ndarray, log10_c: np.ndarray, concentrations: list, objective: dict) -> dict:
    """外側学習の記録 records (48, 600) %ΔF/F0・log10_c (48,) だけから、分母・ω・A_T・K_T を作る（設計 4.2・4.3 節）。評価側は引数に無い。

    返り値：scales（ro.denominators の返り値）、d (C,)、a_t = A_T、k_t = K_T。
    """
    scales = ro.denominators(records, log10_c, concentrations, objective["w2_coefficient"], objective["w3_ratio"])
    return dict(scales=scales, d=scales["d"], a_t=ro.amplitude_scale(scales), k_t=ro.record_variance_term(records, log10_c, scales))


def train_arrays(train: dict) -> dict:
    """prepare_outer_train の返り値 → npz に保存する配列。"""
    scales = train["scales"]
    arrays = {key: np.asarray(scales[key]) for key in TRAIN_KEYS}
    arrays.update(a_floor=np.array(scales["a_floor"]), h=np.array(scales["h"]), a_t=np.array(train["a_t"]), k_t=np.array(train["k_t"]))
    return arrays


def train_from_arrays(arrays: dict, concentrations: list) -> dict:
    """train_arrays の逆（ro・vf の関数が使う scales の形に戻す）。"""
    scales = {key: arrays[key] for key in TRAIN_KEYS}
    scales.update(concentrations=list(concentrations), a_floor=float(arrays["a_floor"]), h=float(arrays["h"]))
    return dict(scales=scales, d=arrays["d"], a_t=float(arrays["a_t"]), k_t=float(arrays["k_t"]))


def normalization_rows(scales: dict, concentrations: list) -> list:
    """設計 4.2 節の normalization_scales.csv の行（対象は外側学習 48 ペア）：n_c・a_c・a_floor・d_c・下限の有無・ω_c・ω̃_c・H・警告 W1〜W3。"""
    rows = []
    for i, c in enumerate(concentrations):
        rows.append(dict(target="外側学習 48 ペア", log10_concentration=c, n_train=int(scales["n"][i]), a=float(scales["a"][i]), a_floor=float(scales["a_floor"]),
                         d=float(scales["d"][i]), floor_active=bool(scales["floor_active"][i]), omega=float(scales["omega"][i]),
                         omega_tilde=float(scales["omega_tilde"][i]), h=float(scales["h"]), W1=scales["warnings"]["W1"], W2=scales["warnings"]["W2"],
                         W3=scales["warnings"]["W3"], w2_ratio=scales["w2_ratio"], w2_threshold=scales["w2_threshold"], w3_ratio=scales["w3_ratio"]))
    return rows


# ================================================================ 2. 予測 ŷ (C, 600)（T_out だけで学習、設計 4.3 節）
def checked(prediction: np.ndarray, name: str, p: np.ndarray, scales: dict) -> np.ndarray:
    """予測に非有限値があれば、その位置（濃度・フレーム）で vf.NonFiniteError。値は置き換えない。"""
    vf.raise_if_nonfinite(prediction, "prediction", vf.context_of(name, None, p, scales))
    return prediction


def ridge_prediction(x_by_c: np.ndarray, scales: dict, beta: float) -> tuple:
    """A・B・C・E のリッジ：(Σ_c ω_c X_cᵀX_c + βI) w = Σ_c ω_c X_cᵀ ȳ_c^T を窓 W の特徴で解き、ŷ_c = X_c w。x_by_c (C, 600, n) → (ŷ (C, 600), w (n,))。"""
    w = ro.ridge_weights(x_by_c, scales, [beta])[0]
    return x_by_c @ w, w


def reference_predictions(scales: dict) -> dict:
    """参照：予測 0、T_out の濃度別平均 ȳ_c^T。{名前: (C, 600)}。"""
    return dict(ref_zero=np.zeros_like(scales["mean"]), ref_train_mean=scales["mean"].copy())


def d_prediction(model: str, p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """D1・D2 の座標 p での予測 ŷ_c = v（濃度ごとの順伝播）。x (C, 600, n) → (C, 600)。"""
    forward = rct.d_model(model)["forward"]
    return np.array([forward(p, x_c)[0] for x_c in x])


def representative_solution(model: str, candidates: list, index, specials: dict, points: list, x: np.ndarray, scales: dict, name: str) -> tuple:
    """候補の番号 index の座標 p と予測。index が None なら (None, None)。予測の非有限値は NonFiniteError。"""
    if index is None:
        return None, None
    p = rct.parameters_of(candidates[index], specials, points)
    return p, checked(d_prediction(model, p, x), name, p, scales)


def d_representatives(model: str, x: np.ndarray, train: dict, specials: dict, fits: dict, objective: dict) -> dict:
    """D の代表解を選び、予測を作る。採点はしない（設計 7.1 節。評価側は引数に無い）。

    主：選択（vf.select_representative）のラベルが最適化解か特殊解のときだけ、予測を作る（採点可）。未達のみ・無効なら作らず、次点にも切り替えない。
    感度：R に有効・未達の終点を加えて選び直した代表解（vf.sensitivity_representative）。有効な候補があれば予測を作る。主と感度は別の座標・別の予測。
    返り値：label（日本語）、name、sensitivity_name、not_reaching・not_reaching_comparable、candidates（表）、representative（D2 へ渡す {p, standard} か None）、
    scoreable_main・scoreable_sens、p_main・prediction_main、p_sens・prediction_sens（無ければ None）。
    """
    eps_abs, eps_rel = objective["eps_abs"], objective["eps_rel"]
    candidates, points = rct.candidates_of(specials, fits, train["k_t"])
    selection = vf.select_representative(candidates, eps_abs, eps_rel)
    sensitivity = vf.sensitivity_representative(candidates, eps_abs, eps_rel)
    label = rs.LABELS[selection["label"]]
    scoreable_main = label in rs.SCOREABLE_LABELS
    p_main, prediction_main = representative_solution(model, candidates, selection["index"] if scoreable_main else None, specials, points, x, train["scales"], f"{model}:main")
    p_sens, prediction_sens = representative_solution(model, candidates, sensitivity["index"], specials, points, x, train["scales"], f"{model}:sens")
    return dict(label=label, name=selection["name"], sensitivity_name=sensitivity["name"], not_reaching=selection["not_reaching"],
                not_reaching_comparable=selection["not_reaching_comparable"],
                candidates=[dict(name=c["name"], kind=c["kind"], loss=c["loss"], valid=c["valid"], met=c["met"]) for c in candidates],
                representative=vf.d2_representative_input(selection, candidates, specials, points),
                scoreable_main=scoreable_main, scoreable_sens=sensitivity["index"] is not None,
                p_main=p_main, prediction_main=prediction_main, p_sens=p_sens, prediction_sens=prediction_sens)


# ================================================================ 3. 採点（第 2 段、設計 4.1・4.4・4.5 節）
def phase_mse(prediction: np.ndarray, mean: np.ndarray, window: slice) -> np.ndarray:
    """窓 window の MSE (C,) = mean_{t∈window} (ŷ_c − ȳ_c^E)²。刺激中（STIMULUS）・刺激後（AFTER）の M_c に使う。"""
    return np.mean((prediction[:, window] - mean[:, window]) ** 2, axis=1)


def contribution_shares(q: np.ndarray) -> np.ndarray:
    """π_c = Q_c / Σ_c' Q_c'（目的関数への寄与。モデルの誤差で決まる）。Σ Q が 0 以下なら止める。"""
    total = q.sum()
    if not total > 0:
        raise ValueError(f"Q の和が 0 以下で π が定まらない: {q}")
    return q / total


def scale_denominators(a: np.ndarray, a_floor: float) -> dict:
    """設計 4.5 節の尺度 d (C,)（T_out だけから）。raw = 1（非正規化）、half = max(a_c, 0.5 a_floor)、double = max(a_c, 2 a_floor)、common = √((1/C) Σ a_c²)（全濃度で共通）。"""
    return dict(raw=np.ones_like(a), half=np.maximum(a, 0.5 * a_floor), double=np.maximum(a, 2.0 * a_floor), common=np.full_like(a, np.sqrt(np.mean(a ** 2))))


def score_prediction(prediction: np.ndarray, scales: dict, mean_e: np.ndarray, sigma2_e: np.ndarray) -> dict:
    """1 つの予測 ŷ (C, 600) の採点。scales は T_out の尺度、mean_e (C, 600) = ȳ_c^E、sigma2_e (C,) = σ²_c(E)（E から作るのはこの 2 つだけ）。

    M_c = mean_W (ŷ_c − ȳ_c^E)²、Q_c = M_c/d_c²、N_c = √M_c/d_c、M_c^rec = M_c + σ²_c、π_c = Q_c/Σ Q、J_out = (1/C) Σ_c Q_c、
    sens_q[名前] = M_c/d_c²（d は scale_denominators）、sens_j[名前] = その濃度平均（S_raw・S_half・S_double・S_common）。
    """
    d = scales["d"]
    m = rs.window_mse(prediction, mean_e)
    q = rs.normalized_mse(m, d)
    sens_q = {name: m / scale ** 2 for name, scale in scale_denominators(scales["a"], scales["a_floor"]).items()}
    return dict(m=m, q=q, n=rs.normalized_rmse(m, d), m_rec=rs.record_mse(m, sigma2_e), pi=contribution_shares(q),
                m_stim=phase_mse(prediction, mean_e, STIMULUS), m_post=phase_mse(prediction, mean_e, AFTER), j_out=rs.fold_score(q),
                sens_q=sens_q, sens_j={name: float(np.mean(values)) for name, values in sens_q.items()})
