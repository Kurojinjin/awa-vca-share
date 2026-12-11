"""D1・D2 の範囲・開始点・特殊解・当てはめ・有効性・代表解（docs/voltage/v_record_cv_design.md 6・7 節、第 5 版）。

座標・形は voltage_amplification.py と同じ。x は状態 (C, 600, n)、scales は record_cv_objective.denominators の返り値。
cost = ½‖f‖²（trf の cost）。代表解の選択と「届かない」の印は L_T = 2·cost + K_T（7.1 節）で比べ、同値は record_cv_objective.equivalent。
標準値（6.3 節）は予測を計算するための展開値で、推定値ではない。どの座標が標準値かの印（standard）を特殊解に持たせる。

採用の判定（第 5 版、7.1 節）：q_opt = optimality / max(1, cost) ≤ τ_opt（tol_opt）、かつ有限・有効。status は終了の理由として保存し、採用の条件にしない。
    met_first_order（一次最適性の基準を満たした）と solver_success（status ∈ {1, 2, 3, 4}）は別の項目。
    trf は optimality < gtol で止まる。max(1, cost) ≥ 1 なので、gtol ≤ τ_opt での停止は q_opt < τ_opt の十分条件。cost > 1 では同値でない
    （optimality ≥ τ_opt でも q_opt ≤ τ_opt になりうる）。
開始点の系列（6.5 節）：第 1 段（ftol = xtol = 1e-8、gtol = 1e-6、max_nfev = N_eval）→ 最終検査 → 有効・未達なら 1 回だけ継続
    （ftol = xtol = None、gtol = 1e-6、max_nfev = N_cont、第 1 段の終点から）→ 最終検査。2 つの点は上書きせず、別々に検査・保存する。
"""
import time
import warnings

import numpy as np
import scipy
from scipy.optimize import least_squares

from awa_vca.voltage import amplification as va
from awa_vca.voltage import stability as vs
from awa_vca.record_cv.objective import equivalent, first_equivalent_to_min, residual_jacobian, residual_vector

STATE_NAMES = ("v", "m", "r")
V_LIMIT_FACTOR = 10.0                    # B_v = 10 A_T
STD_M_REST, STD_S_FACTOR = 0.25, 0.2     # 標準値：m_rest、s = 0.2 A_T
TAU_M_RANGE, TAU_R_RANGE = (0.05, 10.0), (0.05, 30.0)


class NonFiniteError(ValueError):
    """状態・残差・ヤコビ行列に非有限値が出た位置。start（開始点の名前）、evaluation（残差の評価の番号、0 から）、params、
    concentration（log10 c、罰則の行は None）、frame（罰則の行は None）、quantity。"""

    def __init__(self, start, evaluation, params, concentration, frame, quantity):
        super().__init__(f"非有限値：開始点 {start}、評価 {evaluation}、濃度 {concentration}、フレーム {frame}、量 {quantity}")
        self.start, self.evaluation, self.params = start, evaluation, params
        self.concentration, self.frame, self.quantity = concentration, frame, quantity


# ---------------------------------------------------------------- 範囲（6.1 節）
def d1_bounds(n: int, a_t: float) -> tuple:
    """D1 の座標の下限・上限 (n + 5,)。w は制約なし。τ_v [0.01, 10]、τ_m [0.05, 10]、s [0.02 A_T, 2 A_T]（log）、m_rest [0.1, 0.5]、κ [0, 0.9]。"""
    lower = np.concatenate([np.full(n, -np.inf), [np.log(0.01), np.log(TAU_M_RANGE[0]), np.log(0.02 * a_t), 0.1, 0.0]])
    upper = np.concatenate([np.full(n, np.inf), [np.log(10.0), np.log(TAU_M_RANGE[1]), np.log(2.0 * a_t), 0.5, 0.9]])
    return lower, upper


def d2_bounds(n: int, a_t: float) -> tuple:
    """D2 の座標の下限・上限 (n + 7,)。D1 の後に g_r [0, 2]、τ_r [0.05, 30]（log）。"""
    lower, upper = d1_bounds(n, a_t)
    return (np.concatenate([lower, [0.0, np.log(TAU_R_RANGE[0])]]), np.concatenate([upper, [2.0, np.log(TAU_R_RANGE[1])]]))


def range_position(p: np.ndarray, lower: np.ndarray, upper: np.ndarray, n: int) -> np.ndarray:
    """w を除く座標の、範囲の中の位置 0〜1。"""
    return (p[n:] - lower[n:]) / (upper[n:] - lower[n:])


# ---------------------------------------------------------------- 開始点（6.2 節）と特殊解（6.3 節）
def standard_tau_m(tau_init: float) -> float:
    """τ_m の標準値 clip(τ_v^init, 0.05, 10)。"""
    return float(np.clip(tau_init, *TAU_M_RANGE))


def recovery_tau(tau_init: float) -> float:
    """τ_r の標準値 clip(4 τ_v^init, 0.05, 30)。"""
    return float(np.clip(4.0 * tau_init, *TAU_R_RANGE))


def d1_start_points(w_c: np.ndarray, tau_init: float, a_t: float) -> dict:
    """D1-a・b・c の座標 {名前: p (n + 5,)}。"""
    s = STD_S_FACTOR * a_t
    return {"D1-a": va.d1_pack(w_c, tau_init, standard_tau_m(tau_init), s, STD_M_REST, 0.05),
            "D1-b": va.d1_pack(w_c, tau_init, standard_tau_m(tau_init), s, STD_M_REST, 0.3),
            "D1-c": va.d1_pack(w_c, tau_init, float(np.clip(4.0 * tau_init, *TAU_M_RANGE)), s, 0.15, 0.3)}


def d2_start_points(d1_representative: dict, w_c: np.ndarray, tau_init: float, a_t: float) -> dict:
    """D2-a・b・c の座標 {名前: p (n + 7,)}。d1_representative は D1 の代表解 {p, standard} か、有効な代表解が無ければ None。
    None なら D2-a・D2-b は作らず（別の開始点で置き換えない）、D2-c だけを返す。"""
    starts = {}
    if d1_representative is not None:
        for name, g_r in (("D2-a", 0.1), ("D2-b", 0.5)):
            starts[name] = np.concatenate([d1_representative["p"], [g_r, np.log(recovery_tau(tau_init))]])
    starts["D2-c"] = va.d2_pack(w_c, tau_init, standard_tau_m(tau_init), STD_S_FACTOR * a_t, STD_M_REST, 0.3, 0.5, 2.0)
    return starts


def d1_special(w_c: np.ndarray, tau_init: float, a_t: float) -> dict:
    """D1 の S_C：C の初期解に κ = 0。{名前: {p, standard}}。標準値の座標は τ_m・s・m_rest。"""
    p = va.d1_pack(w_c, tau_init, standard_tau_m(tau_init), STD_S_FACTOR * a_t, STD_M_REST, 0.0)
    return {"S_C": dict(p=p, standard=("tau_m", "s", "m_rest"))}


def d2_specials(d1_representative: dict, w_c: np.ndarray, tau_init: float, a_t: float) -> dict:
    """D2 の S_C（κ = 0、g_r = 0。D1 と無関係）と S_D1（D1 の代表解に g_r = 0。代表解が None なら作らない）。{名前: {p, standard}}。"""
    tau_r = recovery_tau(tau_init)
    p_c = va.d2_pack(w_c, tau_init, standard_tau_m(tau_init), STD_S_FACTOR * a_t, STD_M_REST, 0.0, 0.0, tau_r)
    specials = {"S_C": dict(p=p_c, standard=("tau_m", "s", "m_rest", "tau_r"))}
    if d1_representative is not None:
        p_d1 = np.concatenate([d1_representative["p"], [0.0, np.log(tau_r)]])
        specials["S_D1"] = dict(p=p_d1, standard=tuple(d1_representative["standard"]) + ("tau_r",))
    return specials


# ---------------------------------------------------------------- 残差とヤコビ行列（非有限値の検出つき）
def context_of(start: str, evaluation, p: np.ndarray, scales: dict) -> dict:
    return dict(start=start, evaluation=evaluation, params=p.copy(), concentrations=scales["concentrations"])


def raise_if_nonfinite(values: np.ndarray, quantity: str, context: dict) -> None:
    """values の最初の非有限値の位置で NonFiniteError。(C, T)・(C, T, p) は濃度・フレーム（・座標）、(rows,) は残差の行。"""
    bad = np.argwhere(~np.isfinite(values))
    if len(bad) == 0:
        return
    index = bad[0]
    if values.ndim == 1:
        concentration, frame, quantity = residual_row(int(index[0]), context)
    else:
        concentration, frame = context["concentrations"][index[0]], int(index[1])
        quantity = quantity if values.ndim == 2 else f"{quantity}[{index[2]}]"
    raise NonFiniteError(context["start"], context["evaluation"], context["params"], concentration, frame, quantity)


def residual_row(row: int, context: dict) -> tuple:
    """残差の行 → (濃度, フレーム, 量)。データの行は濃度ごとに 400 行（フレーム 200〜599）、その後に w の罰則の行。"""
    n_data = 400 * len(context["concentrations"])
    if row < n_data:
        return context["concentrations"][row // 400], 200 + row % 400, "residual"
    return None, None, f"residual penalty w[{row - n_data}]"


def make_residual(forward, x: np.ndarray, scales: dict, beta: float, start: str, counter: dict):
    """f(p)：残差 (C·400 + n,)。呼ぶたびに counter["evaluation"] を 1 増やす（最初は −1 から）。状態と残差の非有限値で止まる。"""
    n = x.shape[2]

    def residual(p):
        counter["evaluation"] += 1
        context = context_of(start, counter["evaluation"], p, scales)
        states = [forward(p, x_c) for x_c in x]
        for q, name in enumerate(STATE_NAMES[:len(states[0])]):
            raise_if_nonfinite(np.array([state[q] for state in states]), name, context)
        f = residual_vector(np.array([state[0] for state in states]), scales, p[:n], beta)
        raise_if_nonfinite(f, "residual", context)
        return f
    return residual


def make_jacobian(jacobian, x: np.ndarray, scales: dict, beta: float, start: str, counter: dict):
    """J(p)：(C·400 + n, p)。評価の番号は直前の残差の評価のもの。ヤコビ行列の非有限値で止まる。"""
    n = x.shape[2]

    def jac(p):
        context = context_of(start, counter["evaluation"], p, scales)
        dv = np.array([jacobian(p, x_c)[1] for x_c in x])
        raise_if_nonfinite(dv, "dv/dp", context)
        return residual_jacobian(dv, scales, n, beta)
    return jac


def cost_of(forward, p: np.ndarray, x: np.ndarray, scales: dict, beta: float, start: str) -> float:
    """cost = ½‖f(p)‖²（特殊解の評価に使う）。"""
    residual = make_residual(forward, x, scales, beta, start, dict(evaluation=-1))
    return 0.5 * float(np.sum(residual(p) ** 2))


# ---------------------------------------------------------------- 一次最適性（7.1 節）
def first_order_ratio(optimality: float, cost: float) -> float:
    """q_opt = optimality / max(1, cost)。"""
    return optimality / max(1.0, cost)


def meets_first_order(optimality: float, cost: float, tol_opt: float) -> bool:
    """一次最適性の基準：q_opt ≤ τ_opt。"""
    return first_order_ratio(optimality, cost) <= tol_opt


def solver_success(status: int) -> bool:
    """SciPy の成功終了：status ∈ {1, 2, 3, 4}。採用の条件には使わない（記録だけ）。"""
    return status in (1, 2, 3, 4)


def is_converged(status: int, optimality: float, cost: float, tol_opt: float) -> bool:
    """旧規則（第 4 版まで）の収束：status ∈ {1, 2, 3, 4} かつ q_opt ≤ τ_opt。採用には使わず、再分類の記録（old_rule_converged）だけに使う。"""
    return solver_success(status) and meets_first_order(optimality, cost, tol_opt)


# ---------------------------------------------------------------- 当てはめ（6.5 節）
def warning_records(caught: list) -> list:
    """least_squares の呼び出しの間に出た警告（SciPy の内部を含む）：種類・文面・発生箇所。値は変えない。"""
    return [dict(category=w.category.__name__, message=str(w.message), filename=w.filename, lineno=w.lineno) for w in caught]


def fit_from_start(forward, jacobian, p0: np.ndarray, lower: np.ndarray, upper: np.ndarray, x: np.ndarray, scales: dict,
                   beta: float, start: str, settings: dict) -> dict:
    """trf（解析ヤコビ行列、x_scale = "jac"）で 1 つの開始点から当てはめる。settings：ftol、xtol、gtol（None 可）、max_nfev、tol_opt。

    記録：start、status、message、nfev、njev、optimality、cost、initial_cost、q_opt、met_first_order、solver_success、old_rule_converged、
    seconds（least_squares の実時間）、params、at_bound（範囲の中の位置 < 0.01 か > 0.99 の座標、w は対象外）、start_params（指定した初期値の写し）、
    start_on_bound（指定した初期値が境界上だった座標）、solver_warnings（警告の一覧）、solver_warning_count、scipy_version、settings。
    initial_cost の評価も残差の評価の番号に数える。非有限値は NonFiniteError（make_residual・make_jacobian）で止まる。
    trf は境界上の初期値を内側へずらすが、ずらした後の初期値とその量は least_squares から取り出せないので記録しない（設計草案 6.2 節）。
    """
    counter = dict(evaluation=-1)
    residual = make_residual(forward, x, scales, beta, start, counter)
    jac = make_jacobian(jacobian, x, scales, beta, start, counter)
    initial_cost = 0.5 * float(np.sum(residual(p0) ** 2))
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = least_squares(residual, p0, jac=jac, bounds=(lower, upper), method="trf", x_scale="jac",
                               ftol=settings["ftol"], xtol=settings["xtol"], gtol=settings["gtol"], max_nfev=settings["max_nfev"])
    seconds = time.perf_counter() - started
    n = x.shape[2]
    names = va.SCALAR_NAMES[:len(p0) - n]
    end_position = range_position(result.x, lower, upper, n)
    start_position = range_position(p0, lower, upper, n)
    status, optimality, cost = int(result.status), float(result.optimality), float(result.cost)
    found = warning_records(caught)
    return dict(start=start, status=status, message=str(result.message), nfev=int(result.nfev), njev=int(result.njev),
                optimality=optimality, cost=cost, initial_cost=initial_cost, q_opt=first_order_ratio(optimality, cost),
                met_first_order=meets_first_order(optimality, cost, settings["tol_opt"]), solver_success=solver_success(status),
                old_rule_converged=is_converged(status, optimality, cost, settings["tol_opt"]), seconds=seconds,
                params=result.x, start_params=p0.copy(), scipy_version=scipy.__version__,
                at_bound=[name for name, z in zip(names, end_position) if z < 0.01 or z > 0.99],
                start_on_bound=[name for name, z in zip(names, start_position) if z <= 0.0 or z >= 1.0],
                solver_warnings=found, solver_warning_count=len(found),
                settings={k: settings[k] for k in ("ftol", "xtol", "gtol", "max_nfev", "tol_opt")})


def continuation_settings(settings: dict) -> dict:
    """継続の設定：ftol = xtol = None、gtol と max_nfev は settings["continuation"]、tol_opt は第 1 段と同じ。"""
    c = settings["continuation"]
    return dict(ftol=c["ftol"], xtol=c["xtol"], gtol=c["gtol"], max_nfev=c["max_nfev"], tol_opt=settings["tol_opt"])


# ---------------------------------------------------------------- 有効性（7.1 節）
def validity(v_all: np.ndarray, radius: float, a_t: float) -> dict:
    """無効：max_{c,t}|v| > B_v = 10 A_T、または基礎状態のスペクトル半径 ≥ 1。v_all (C, 600)。"""
    max_abs_v = float(np.max(np.abs(v_all)))
    limit = V_LIMIT_FACTOR * a_t
    return dict(max_abs_v=max_abs_v, v_limit=limit, radius=float(radius), valid=bool(max_abs_v <= limit and radius < 1.0))


def d1_validity(p: np.ndarray, x: np.ndarray, scales: dict, a_t: float, start: str) -> dict:
    """D1 の有効性。x の全濃度で |v| を見る。v に非有限値があれば NonFiniteError。"""
    v_all = np.array([va.d1_forward(p, x_c)[0] for x_c in x])
    raise_if_nonfinite(v_all, "v", context_of(start, None, p, scales))
    _, tau_v, tau_m, s, m_rest, kappa = va.d1_unpack(p)
    return validity(v_all, vs.spectral_radius(vs.d1_base_matrix(tau_v, tau_m, m_rest, s, kappa)), a_t)


def d2_validity(p: np.ndarray, x: np.ndarray, scales: dict, a_t: float, start: str) -> dict:
    """D2 の有効性。"""
    v_all = np.array([va.d2_forward(p, x_c)[0] for x_c in x])
    raise_if_nonfinite(v_all, "v", context_of(start, None, p, scales))
    _, tau_v, tau_m, s, m_rest, kappa, g_r, tau_r = va.d2_unpack(p)
    return validity(v_all, vs.spectral_radius(vs.d2_base_matrix(tau_v, tau_m, tau_r, m_rest, s, kappa, g_r)), a_t)


# ---------------------------------------------------------------- 開始点の系列（第 1 段と、最大 1 回の継続）
def checked_point(record: dict, validity_of, x: np.ndarray, scales: dict, a_t: float, series: str, stage: str) -> dict:
    """当てはめの終点の最終検査（有効性。有限性は当てはめの中と validity_of の中で検査）。採用候補 = 有効 かつ met_first_order。
    stage は "first"（第 1 段）か "continued"（継続）。"""
    check = validity_of(record["params"], x, scales, a_t, record["start"])
    return dict(record, series=series, stage=stage, valid=check["valid"], max_abs_v=check["max_abs_v"], v_limit=check["v_limit"],
                radius=check["radius"], adopted=bool(check["valid"] and record["met_first_order"]))


def needs_continuation(point: dict) -> bool:
    """継続の条件：第 1 段の点が有効で、一次最適性の基準を満たさない（特殊解との損失の比較は条件にしない）。"""
    return point["stage"] == "first" and point["valid"] and not point["met_first_order"]


def fit_series(forward, jacobian, validity_of, p0: np.ndarray, lower: np.ndarray, upper: np.ndarray, x: np.ndarray, scales: dict,
               a_t: float, beta: float, series: str, settings: dict) -> list:
    """1 つの開始点の系列：第 1 段 → 最終検査 → 必要なら 1 回だけ継続 → 最終検査。返り値：点のリスト（1 つか 2 つ、第 1 段が先）。
    継続の点は第 1 段の点を上書きしない。継続の後が無効でも、第 1 段の点はそのまま残る。"""
    stage_one = {k: settings[k] for k in ("ftol", "xtol", "gtol", "max_nfev", "tol_opt")}
    first = checked_point(fit_from_start(forward, jacobian, p0, lower, upper, x, scales, beta, series, stage_one),
                          validity_of, x, scales, a_t, series, "first")
    if not needs_continuation(first):
        return [first]
    record = fit_from_start(forward, jacobian, first["params"], lower, upper, x, scales, beta, series + "+cont", continuation_settings(settings))
    return [first, checked_point(record, validity_of, x, scales, a_t, series, "continued")]


# ---------------------------------------------------------------- 特殊解の記録
def special_record(name: str, special: dict, cost: float, check: dict, source: dict) -> dict:
    """特殊解の記録。最適化をしないので、met_first_order・solver_success は判定対象外（None）とし、D 全体の一次最適性の達成解とは扱わない。
    source は元になった解の情報（S_C：C の初期解、S_D1：D1 の代表解）。"""
    return dict(name=name, kind="special", p=special["p"], standard=special["standard"], cost=cost, valid=check["valid"],
                max_abs_v=check["max_abs_v"], radius=check["radius"], met_first_order=None, solver_success=None,
                first_order_judgement="判定対象外（特殊解）", source=source)


# ---------------------------------------------------------------- 代表解の選択（7.1 節）
def loss_from_cost(cost: float, k_t: float) -> float:
    """L_T = ‖f‖² + K_T = 2·cost + K_T。"""
    return 2.0 * cost + k_t


def special_candidate(name: str, loss: float, valid: bool) -> dict:
    """特殊解（S_C か S_D1）の候補。loss = L_T。一次最適性は判定対象外（met = None）。"""
    return dict(name=name, kind="special", loss=loss, valid=valid, met=None, series=None, stage=None)


def point_name(point: dict) -> str:
    return point["series"] if point["stage"] == "first" else point["series"] + "+cont"


def end_candidate(point: dict, k_t: float) -> dict:
    """開始点の系列の 1 つの点（checked_point の返り値）の候補。loss = L_T = 2·cost + K_T、met = met_first_order。"""
    return dict(name=point_name(point), kind="end", loss=loss_from_cost(point["cost"], k_t), valid=point["valid"], met=point["met_first_order"],
                series=point["series"], stage=point["stage"])


def priority_order(candidates: list) -> list:
    """同値のときの優先順の候補の添字：S_C → S_D1 → 終点（candidates の中の順 = 開始点の番号、系列の中は第 1 段 → 継続）。"""
    specials = [i for name in ("S_C", "S_D1") for i, c in enumerate(candidates) if c["kind"] == "special" and c["name"] == name]
    return specials + [i for i in range(len(candidates)) if i not in specials]


def cheapest(candidates: list, indices: list, eps_abs: float, eps_rel: float) -> int:
    """indices（優先順）の中で L_T 最小と同値な最初の候補の添字。"""
    losses = np.array([candidates[i]["loss"] for i in indices])
    return indices[first_equivalent_to_min(losses, eps_abs, eps_rel)]


def select_representative(candidates: list, eps_abs: float, eps_rel: float) -> dict:
    """代表解と採用のラベル（第 5 版）。

    R = 有効な特殊解 ∪ 採用候補の終点（有効 かつ met）。R があれば L_T 最小（label = special か optimized）。
    R が空で有効・未達の終点（met = False）があれば、その中の L_T 最小（unmet_only）。それも無ければ invalid（index = None）。
    各系列の採用候補は高々 1 つ（継続は第 1 段が未達のときだけ）なので、系列ごとの採用候補を全て並べて選べばよい。
    印：not_reaching_comparable（有効な特殊解と採用候補の終点が両方あるか）と not_reaching（比べられるときだけ、採用候補の終点の最小 L_T が
    有効な特殊解の最小 L_T より同値の判定で大きいか。比べられなければ None）。
    「未完了」（系列のどれかが外部の打ち切りで終わっていない）は、この関数を呼ぶ側で決める（候補がそろわないので選ばない）。
    """
    order = priority_order(candidates)
    in_r = [i for i in order if candidates[i]["valid"] and (candidates[i]["kind"] == "special" or candidates[i]["met"])]
    unmet = [i for i in order if candidates[i]["valid"] and candidates[i]["kind"] == "end" and not candidates[i]["met"]]
    pool = in_r if in_r else unmet
    if not pool:
        return dict(label="invalid", name=None, index=None, not_reaching_comparable=False, not_reaching=None)
    index = cheapest(candidates, pool, eps_abs, eps_rel)
    label = ("special" if candidates[index]["kind"] == "special" else "optimized") if in_r else "unmet_only"
    comparable, reaching = not_reaching(candidates, order, eps_abs, eps_rel)
    return dict(label=label, name=candidates[index]["name"], index=index, not_reaching_comparable=comparable, not_reaching=reaching)


def sensitivity_representative(candidates: list, eps_abs: float, eps_rel: float) -> dict:
    """感度の確認：R に有効・未達の終点（第 1 段と継続の両方）を加えて、L_T 最小を選び直す。"""
    order = priority_order(candidates)
    pool = [i for i in order if candidates[i]["valid"]]
    if not pool:
        return dict(name=None, index=None)
    index = cheapest(candidates, pool, eps_abs, eps_rel)
    return dict(name=candidates[index]["name"], index=index)


def not_reaching(candidates: list, order: list, eps_abs: float, eps_rel: float) -> tuple:
    """最適化が特殊解に届かない：採用候補の終点の最小 L_T > 有効な特殊解の最小 L_T（同値を除く）。
    返り値 (比べられるか, 結果)。どちらかが無ければ (False, None)（判定対象外）。"""
    specials = [candidates[i]["loss"] for i in order if candidates[i]["valid"] and candidates[i]["kind"] == "special"]
    ends = [candidates[i]["loss"] for i in order if candidates[i]["valid"] and candidates[i]["kind"] == "end" and candidates[i]["met"]]
    if not specials or not ends:
        return False, None
    return True, bool(min(ends) > min(specials) and not equivalent(min(ends), min(specials), eps_abs, eps_rel))


def d2_representative_input(selection: dict, candidates: list, specials: dict, points: list) -> dict:
    """D1 の代表解を D2-a・D2-b と S_D1 の材料にする形 {p, standard}。label が special か optimized のときだけ。
    unmet_only・invalid なら None（D2-a・D2-b と S_D1 を作らない）。specials {名前: {p, standard}}、points は全ての系列の点。"""
    if selection["label"] == "special":
        special = specials[selection["name"]]
        return dict(p=special["p"], standard=special["standard"])
    if selection["label"] == "optimized":
        chosen = candidates[selection["index"]]
        point = next(q for q in points if (q["series"], q["stage"]) == (chosen["series"], chosen["stage"]))
        return dict(p=point["params"], standard=())
    return None
