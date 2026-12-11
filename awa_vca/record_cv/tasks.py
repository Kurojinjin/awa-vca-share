"""記録単位 CV の内側の計算の本体（docs/voltage/v_record_cv_design.md 3〜7 節、docs/voltage/v_record_cv_inner_plan.md 4 節）。ファイルの読み書きはしない。

3 つの層を、別々の関数に分けている。
  1. 固定の状態（single_states・two_stage_states・delay_states）：行列 seed・ハイパーパラメータ・濃度だけで決まる。各濃度の入力 u(c) だけを使い、
     x₋₁ = 0 から濃度ごとに独立に走らせる（ペアの境界で状態を初期化する）。教師信号・データから推定した正規化・別の系列の終状態は使わない。
     学習集合に依らないので、内側 fold の間で共通。引数にデータも fold も無い。
  2. fold ごとの前処理（prepare_fold）：内側の学習集合 T_k の記録だけから、ȳ^T・d^T・ω・A_T・K_T を作る（検証集合 V_k は採点の平均と σ² だけ）。
  3. 学習と採点：T_k だけで学習し（リッジの w、C の初期解、D の当てはめ）、V_k の濃度別平均で M_c・Q_c を出す。
形：状態 x (C, 600, n)（C = 濃度の数 5、時間 600 フレーム、特徴 n）、予測 (C, 600)、M・Q (C,)。濃度の順は config の log10_concentrations。
"""
import hashlib

import numpy as np

from awa_vca.base import data
from awa_vca.voltage import delay_models
from awa_vca.reservoir import reservoir
from awa_vca.reservoir import single_reservoir
from awa_vca.voltage import passive_voltage as pv
from awa_vca.record_cv import objective as ro
from awa_vca.record_cv import scoring as rs
from awa_vca.voltage import amplification as va
from awa_vca.record_cv import voltage_fit as vf


# ================================================================ 1. 固定の状態（データにも fold にも依らない）
def single_states(matrix_seed: int, n: int, density: float, spectral_radius: float, alpha: float, input_scale: float, concentrations: list) -> np.ndarray:
    """A・C・D の上流の状態 x (C, 600, n)。x_k = (1−α) x_{k−1} + α tanh(W x_{k−1} + Win u_k)、x₋₁ = 0、u = 濃度 c の刺激。"""
    matrices = single_reservoir.make_matrices(matrix_seed, n, density, spectral_radius, input_scale)
    return np.array([single_reservoir.run(matrices, data.stimulus(c), alpha) for c in concentrations])


def two_stage_states(matrix_seed: int, spec: dict, alpha_s: float, alpha_v: float, input_scale: float, inter_scale: float, concentrations: list) -> np.ndarray:
    """B の後段の状態 xV (C, 600, n_voltage)。前段 xS の状態は読み出さない。spec：n_upstream、n_voltage、density、spectral_radius。"""
    matrices = reservoir.make_matrices(matrix_seed, spec["n_upstream"], spec["n_voltage"], spec["density"], spec["spectral_radius"], input_scale, inter_scale)
    return np.array([reservoir.run(matrices, data.stimulus(c), alpha_s, alpha_v)[1] for c in concentrations])


def delay_states(concentrations: list) -> np.ndarray:
    """E の特徴 (C, 600, max_lag + 1) = u(t), u(t−1), …, u(t−399)。行列 seed は無い。"""
    return np.array([delay_models.delay_features(data.stimulus(c)) for c in concentrations])


def state_sha256(x: np.ndarray) -> str:
    """状態の配列の同一性の確認用（同じ h の状態が作業の間で同じか）。比べる形を固定する：float64、3 次元（濃度 config の順, 時間 600, 特徴）、C の順。
    形・dtype・順序を見出しに含めてから、C の順の bytes の sha256 を取る（形や dtype が違えば、値が同じでも別の値になる）。"""
    if x.dtype != np.float64 or x.ndim != 3 or x.shape[1] != data.N_FRAMES:
        raise ValueError(f"状態の配列の形か dtype が固定の形と違う: {x.shape} {x.dtype}")
    header = f"shape={x.shape};dtype={x.dtype.str};order=C;axes=concentration,time,feature;".encode()
    return hashlib.sha256(header + np.ascontiguousarray(x).tobytes()).hexdigest()


def filtered_states(x: np.ndarray, g_v: list) -> list:
    """C の特徴 x̃：G_v の各 τ_v で x の各列に 1 次フィルタ（固定の線形変換）。(C, 600, n) → [(C, 600, n)] × len(g_v)。"""
    return [np.array([pv.filtered_states(x_c, tau) for x_c in x]) for tau in g_v]


# ================================================================ 2. fold ごとの前処理（T_k だけ）
FOLD_KEYS = ("mean", "n", "a", "d", "floor_active", "omega", "omega_tilde")


def prepare_fold(records: np.ndarray, log10_c: np.ndarray, ids: list, train_ids: list, val_ids: list, concentrations: list, objective: dict) -> dict:
    """内側 fold の前処理。records (48, 600)・log10_c (48,)・ids は外側学習の記録（行の順の pair_id）。

    scales は T_k（train_ids）だけから ro.denominators で作る。a_t = A_T、k_t = K_T も T_k だけ。
    検証（val_ids）は、採点の相手の濃度別平均 val_mean (C, 600)・σ²_c val_sigma2 (C,)・記録数 val_n (C,) だけ。
    """
    position = {i: row for row, i in enumerate(ids)}
    train, val = [position[i] for i in train_ids], [position[i] for i in val_ids]
    if set(train) & set(val):
        raise ValueError("学習と検証に同じ記録がある")
    scales = ro.denominators(records[train], log10_c[train], concentrations, objective["w2_coefficient"], objective["w3_ratio"])
    val_mean = rs.concentration_means(records[val], log10_c[val], concentrations)
    return dict(scales=scales, d=scales["d"], a_t=ro.amplitude_scale(scales), k_t=ro.record_variance_term(records[train], log10_c[train], scales),
                val_mean=val_mean, val_sigma2=rs.within_variance(records[val], log10_c[val], concentrations, val_mean),
                val_n=np.array([int(np.sum(log10_c[val] == c)) for c in concentrations]))


def fold_arrays(fold: dict) -> dict:
    """prepare_fold の返り値 → npz に保存する配列（学習側の scales は FOLD_KEYS と a_floor・h）。"""
    scales = fold["scales"]
    arrays = {key: np.asarray(scales[key]) for key in FOLD_KEYS}
    arrays.update(a_floor=np.array(scales["a_floor"]), h=np.array(scales["h"]), a_t=np.array(fold["a_t"]), k_t=np.array(fold["k_t"]),
                  val_mean=fold["val_mean"], val_sigma2=fold["val_sigma2"], val_n=fold["val_n"])
    return arrays


def fold_from_arrays(arrays: dict, concentrations: list) -> dict:
    """fold_arrays の逆（ro・vf の関数が使う scales の形に戻す）。"""
    scales = {key: arrays[key] for key in FOLD_KEYS}
    scales.update(concentrations=list(concentrations), a_floor=float(arrays["a_floor"]), h=float(arrays["h"]))
    return dict(scales=scales, a_t=float(arrays["a_t"]), k_t=float(arrays["k_t"]), val_mean=arrays["val_mean"], val_sigma2=arrays["val_sigma2"],
                val_n=arrays["val_n"], d=arrays["d"])


def scale_meta(scales: dict) -> dict:
    """警告 W1〜W3 と W2 の値（JSON に保存する）。"""
    return dict(warnings=scales["warnings"], w2_ratio=scales["w2_ratio"], w2_threshold=scales["w2_threshold"], w2_note=scales["w2_note"], w3_ratio=scales["w3_ratio"])


# ================================================================ 3. 学習と採点
def score_predictions(predictions: list, fold: dict) -> tuple:
    """予測 (C, 600) のリスト → M (len, C)、Q (len, C)。相手は V_k の濃度別平均、分母は T_k の d。"""
    m = np.array([rs.window_mse(p, fold["val_mean"]) for p in predictions])
    return m, np.array([rs.normalized_mse(row, fold["d"]) for row in m])


def ridge_scores(x_by_c: np.ndarray, fold: dict, betas: list) -> tuple:
    """W2 のリッジ（1 回の SVD で全 β）：T_k で w を解き、予測 x w を V_k で採点。M・Q (len(betas), C)。"""
    weights = ro.ridge_weights(x_by_c, fold["scales"], betas)
    return score_predictions([x_by_c @ w for w in weights], fold)


def ac_arrays(x: np.ndarray, folds: list, betas: list, g_v: list) -> dict:
    """A（β ごと）と C（τ_v × β）の M・Q：a_m・a_q (K, B, C)、c_m・c_q (K, T, B, C)。K = fold の数。"""
    tilde = filtered_states(x, g_v)
    a = [ridge_scores(x, fold, betas) for fold in folds]
    c = [[ridge_scores(x_tilde, fold, betas) for x_tilde in tilde] for fold in folds]
    return dict(a_m=np.array([m for m, _ in a]), a_q=np.array([q for _, q in a]),
                c_m=np.array([[m for m, _ in per_fold] for per_fold in c]), c_q=np.array([[q for _, q in per_fold] for per_fold in c]))


def b_arrays(x_v: np.ndarray, folds: list, betas: list) -> dict:
    """B（後段 xV だけを読む）の M・Q：b_m・b_q (K, B, C)。"""
    scores = [ridge_scores(x_v, fold, betas) for fold in folds]
    return dict(b_m=np.array([m for m, _ in scores]), b_q=np.array([q for _, q in scores]))


def e_ref_arrays(features: np.ndarray, folds: list, betas: list) -> dict:
    """E（遅延入力）の e_m・e_q (K, B, C)、参照の M・Q：予測 0（zero_m・zero_q）、T_k の濃度別平均（mean_m・mean_q）(K, C)。"""
    e = [ridge_scores(features, fold, betas) for fold in folds]
    zero = [score_predictions([np.zeros_like(fold["val_mean"])], fold) for fold in folds]
    train_mean = [score_predictions([fold["scales"]["mean"]], fold) for fold in folds]
    return dict(e_m=np.array([m for m, _ in e]), e_q=np.array([q for _, q in e]),
                zero_m=np.array([m[0] for m, _ in zero]), zero_q=np.array([q[0] for _, q in zero]),
                mean_m=np.array([m[0] for m, _ in train_mean]), mean_q=np.array([q[0] for _, q in train_mean]))


# ---------------------------------------------------------------- D
def d_model(name: str) -> dict:
    """D1 か D2 の順伝播・ヤコビ行列・有効性・範囲の関数。"""
    if name == "D1":
        return dict(forward=va.d1_forward, jacobian=va.d1_jacobian, validity=vf.d1_validity, bounds=vf.d1_bounds)
    if name == "D2":
        return dict(forward=va.d2_forward, jacobian=va.d2_jacobian, validity=vf.d2_validity, bounds=vf.d2_bounds)
    raise ValueError(f"D1 か D2: {name}")


def special_storage(record: dict) -> tuple:
    """特殊解の記録 → (p, p 以外の JSON にできる記録)。"""
    return record["p"], {k: (list(v) if k == "standard" else v) for k, v in record.items() if k != "p"}


def special_from_storage(p: np.ndarray, record: dict) -> dict:
    return dict(record, p=p)


def d_initial(x: np.ndarray, fold: dict, beta: float, g_v: list, objective: dict) -> dict:
    """D の (T_k, h, β) の前半：C の初期解（G_v の各 τ_v のリッジから ‖f‖² 最小）→ D1 の S_C（κ = 0）→ 有効性。返り値：init、special（vf.special_record）。"""
    init = ro.passive_initial(x, fold["scales"], np.array(g_v), beta, objective["eps_abs"], objective["eps_rel"])
    special = vf.d1_special(init["w"], init["tau_v"], fold["a_t"])["S_C"]
    cost = vf.cost_of(va.d1_forward, special["p"], x, fold["scales"], beta, "S_C")
    check = vf.d1_validity(special["p"], x, fold["scales"], fold["a_t"], "S_C")
    source = dict(origin="C の初期解", tau_v_init=init["tau_v"], grid_index=init["index"], standard=list(special["standard"]))
    return dict(init=init, special=vf.special_record("S_C", special, cost, check, source))


def start_point(model: str, start: str, init: dict, a_t: float, representative: dict) -> np.ndarray:
    """開始点の座標。D1-a〜c、D2-c は C の初期解から。D2-a・b は D1 の代表解 representative {p, standard}（D1 の開始点では None）から。"""
    if model == "D1":
        return vf.d1_start_points(init["w"], init["tau_v"], a_t)[start]
    return vf.d2_start_points(representative, init["w"], init["tau_v"], a_t)[start]


def d_fit(model: str, x: np.ndarray, fold: dict, beta: float, start: str, p0: np.ndarray, settings: dict) -> list:
    """1 つの開始点の系列（第 1 段 → 最大 1 回の継続）。点のリスト（vf.fit_series）。"""
    functions = d_model(model)
    lower, upper = functions["bounds"](x.shape[2], fold["a_t"])
    return vf.fit_series(functions["forward"], functions["jacobian"], functions["validity"], p0, lower, upper, x, fold["scales"], fold["a_t"], beta, start, settings)


def point_storage(points: list) -> tuple:
    """系列の点 → (配列 {params_<stage>, start_params_<stage>}、配列を除いた記録のリスト)。"""
    arrays = {}
    for point in points:
        arrays[f"params_{point['stage']}"] = point["params"]
        arrays[f"start_params_{point['stage']}"] = point["start_params"]
    return arrays, [{k: v for k, v in p.items() if k not in ("params", "start_params")} for p in points]


def points_from_storage(arrays: dict, records: list) -> list:
    return [dict(r, params=arrays[f"params_{r['stage']}"], start_params=arrays[f"start_params_{r['stage']}"]) for r in records]


def series_summary(points: list) -> dict:
    """系列の要約（平たい列）：第 1 段 *_first と継続 *_cont の status・nfev・njev・seconds・q_opt・met_first_order・solver_success・valid・警告数。"""
    out = dict(continued=len(points) == 2, adopted_stage=next((p["stage"] for p in points if p["adopted"]), None))
    for point in points:
        suffix = "first" if point["stage"] == "first" else "cont"
        for key in ("status", "nfev", "njev", "seconds", "q_opt", "met_first_order", "solver_success", "valid", "solver_warning_count"):
            out[f"{key}_{suffix}"] = point[key]
    return out


def candidates_of(specials: dict, fits: dict, k_t: float) -> tuple:
    """候補（特殊解 → 開始点の順の系列の点）と、全ての点のリスト。specials {名前: 記録}、fits {開始点: 点のリスト}（config の開始点の順）。"""
    points = [p for series in fits.values() for p in series]
    candidates = [vf.special_candidate(name, vf.loss_from_cost(s["cost"], k_t), s["valid"]) for name, s in specials.items()]
    candidates += [vf.end_candidate(p, k_t) for p in points]
    return candidates, points


def parameters_of(candidate: dict, specials: dict, points: list) -> np.ndarray:
    """候補の座標 p：特殊解は特殊解の p、終点は (系列, 段) が一致する点の params。"""
    if candidate["kind"] == "special":
        return specials[candidate["name"]]["p"]
    return next(q for q in points if (q["series"], q["stage"]) == (candidate["series"], candidate["stage"]))["params"]


def d_select(model: str, x: np.ndarray, fold: dict, specials: dict, fits: dict, objective: dict) -> dict:
    """代表解（主）と感度の版（有効・未達を含める）を選び、それぞれの予測を V_k で採点する。

    返り値：label（日本語）、name、sensitivity_name、not_reaching・not_reaching_comparable、candidates（表）、representative（D2 へ渡す {p, standard} か None。D1 だけ意味を持つ）、
    m_main・q_main（主の代表解の予測の M・Q (C,)。無効なら None。未達のみのときも採点する）、m_sens・q_sens（感度の版）。
    D の主の J_sel に使うのは、ラベルが最適化解か特殊解の fold だけ（rs.main_eligibility）。
    """
    eps_abs, eps_rel = objective["eps_abs"], objective["eps_rel"]
    candidates, points = candidates_of(specials, fits, fold["k_t"])
    selection = vf.select_representative(candidates, eps_abs, eps_rel)
    sensitivity = vf.sensitivity_representative(candidates, eps_abs, eps_rel)
    forward = d_model(model)["forward"]

    def score(index):
        if index is None:
            return None, None
        p = parameters_of(candidates[index], specials, points)
        m, q = score_predictions([np.array([forward(p, x_c)[0] for x_c in x])], fold)
        return m[0], q[0]
    m_main, q_main = score(selection["index"])
    m_sens, q_sens = score(sensitivity["index"])
    return dict(label=rs.LABELS[selection["label"]], name=selection["name"], sensitivity_name=sensitivity["name"],
                not_reaching=selection["not_reaching"], not_reaching_comparable=selection["not_reaching_comparable"],
                candidates=[dict(name=c["name"], kind=c["kind"], loss=c["loss"], valid=c["valid"], met=c["met"]) for c in candidates],
                representative=vf.d2_representative_input(selection, candidates, specials, points),
                m_main=m_main, q_main=q_main, m_sens=m_sens, q_sens=q_sens)


def d2_special_records(x: np.ndarray, fold: dict, beta: float, init: dict, representative: dict, d1_representative_name: dict) -> dict:
    """D2 の特殊解 S_C（κ = 0、g_r = 0）と S_D1（D1 の代表解に g_r = 0。representative が None なら作らない）の記録 {名前: 記録}。"""
    records = {}
    for name, special in vf.d2_specials(representative, init["w"], init["tau_v"], fold["a_t"]).items():
        cost = vf.cost_of(va.d2_forward, special["p"], x, fold["scales"], beta, name)
        check = vf.d2_validity(special["p"], x, fold["scales"], fold["a_t"], name)
        source = (dict(origin="C の初期解", tau_v_init=init["tau_v"], standard=list(special["standard"])) if name == "S_C"
                  else dict(origin="D1 の代表解", d1_representative=d1_representative_name, standard=list(special["standard"])))
        records[name] = vf.special_record(name, special, cost, check, source)
    return records

