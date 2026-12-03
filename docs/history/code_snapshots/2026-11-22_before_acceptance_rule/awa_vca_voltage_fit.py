"""D1・D2 の範囲・開始点・特殊解・当てはめ・有効性・代表解（docs/v_record_cv_design.md 6・7 節）。照合と後の時間測定に要る最小限。

座標・形は voltage_amplification.py と同じ。x は状態 (C, 600, n)、scales は record_cv_objective.denominators の返り値。
cost = ½‖f‖²（trf の cost）。代表解の選択・「届かない」の印・追加の計算の対象は L_T = 2·cost + K_T（7.1 節）で比べ、同値は record_cv_objective.equivalent。
標準値（6.3 節）は予測を計算するための展開値で、推定値ではない。どの座標が標準値かの印（standard）を特殊解に持たせる。
"""
import numpy as np
import scipy
from scipy.optimize import least_squares

from awa_vca import voltage_amplification as va
from awa_vca import voltage_stability as vs
from awa_vca.record_cv_objective import equivalent, first_equivalent_to_min, residual_jacobian, residual_vector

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


# ---------------------------------------------------------------- 当てはめ（6.5 節）
def is_converged(status: int, optimality: float, cost: float, tol_opt: float) -> bool:
    """収束：status ∈ {1, 2, 3, 4} かつ optimality ≤ tol_opt·max(1, cost)。"""
    return status in (1, 2, 3, 4) and optimality <= tol_opt * max(1.0, cost)


def fit_from_start(forward, jacobian, p0: np.ndarray, lower: np.ndarray, upper: np.ndarray, x: np.ndarray, scales: dict,
                   beta: float, start: str, settings: dict) -> dict:
    """trf（解析ヤコビ行列、x_scale = "jac"）で 1 つの開始点から当てはめる。settings：ftol、xtol、gtol、max_nfev、tol_opt。

    記録：start、status、nfev、njev、optimality、cost、initial_cost、converged、params、at_bound（範囲の中の位置 < 0.01 か > 0.99 の座標、w は対象外）、
    start_params（指定した初期値 p0 の写し）、start_on_bound（指定した初期値が境界上だった座標）、scipy_version。initial_cost の評価も残差の評価の番号に数える。
    trf は境界上の初期値を内側へずらすが、ずらした後の初期値とその量は least_squares から取り出せないので記録しない（設計草案 6.2 節）。
    """
    counter = dict(evaluation=-1)
    residual = make_residual(forward, x, scales, beta, start, counter)
    jac = make_jacobian(jacobian, x, scales, beta, start, counter)
    initial_cost = 0.5 * float(np.sum(residual(p0) ** 2))
    result = least_squares(residual, p0, jac=jac, bounds=(lower, upper), method="trf", x_scale="jac",
                           ftol=settings["ftol"], xtol=settings["xtol"], gtol=settings["gtol"], max_nfev=settings["max_nfev"])
    n = x.shape[2]
    names = va.SCALAR_NAMES[:len(p0) - n]
    end_position = range_position(result.x, lower, upper, n)
    start_position = range_position(p0, lower, upper, n)
    return dict(start=start, status=int(result.status), nfev=int(result.nfev), njev=int(result.njev),
                optimality=float(result.optimality), cost=float(result.cost), initial_cost=initial_cost,
                converged=is_converged(int(result.status), float(result.optimality), float(result.cost), settings["tol_opt"]),
                params=result.x, start_params=p0.copy(), scipy_version=scipy.__version__,
                at_bound=[name for name, z in zip(names, end_position) if z < 0.01 or z > 0.99],
                start_on_bound=[name for name, z in zip(names, start_position) if z <= 0.0 or z >= 1.0])


def resume_fit(forward, jacobian, end_record: dict, lower: np.ndarray, upper: np.ndarray, x: np.ndarray, scales: dict,
               beta: float, settings: dict) -> dict:
    """追加の計算：終点から max_nfev = 2 × N_eval（N_eval = settings["max_nfev"]）で 1 回再開する。"""
    longer = dict(settings, max_nfev=2 * settings["max_nfev"])
    return fit_from_start(forward, jacobian, end_record["params"], lower, upper, x, scales, beta, end_record["start"] + "+resume", longer)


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


# ---------------------------------------------------------------- 代表解の選択（7.1 節）
def loss_from_cost(cost: float, k_t: float) -> float:
    """L_T = ‖f‖² + K_T = 2·cost + K_T。"""
    return 2.0 * cost + k_t


def special_candidate(name: str, loss: float, valid: bool) -> dict:
    """特殊解（S_C か S_D1）の候補。loss = L_T。収束の有無は持たない。"""
    return dict(name=name, kind="special", loss=loss, valid=valid, converged=None)


def end_candidate(record: dict, k_t: float, valid: bool) -> dict:
    """trf の終点の候補（fit_from_start の記録と有効性から）。loss = L_T = 2·cost + K_T。"""
    return dict(name=record["start"], kind="end", loss=loss_from_cost(record["cost"], k_t), valid=valid, converged=record["converged"])


def priority_order(candidates: list) -> list:
    """同値のときの優先順の候補の添字：S_C → S_D1 → 終点（candidates の中の順 = 開始点の番号）。"""
    specials = [i for name in ("S_C", "S_D1") for i, c in enumerate(candidates) if c["kind"] == "special" and c["name"] == name]
    return specials + [i for i in range(len(candidates)) if i not in specials]


def cheapest(candidates: list, indices: list, eps_abs: float, eps_rel: float) -> int:
    """indices（優先順）の中で L_T 最小と同値な最初の候補の添字。"""
    losses = np.array([candidates[i]["loss"] for i in indices])
    return indices[first_equivalent_to_min(losses, eps_abs, eps_rel)]


def select_representative(candidates: list, eps_abs: float, eps_rel: float) -> dict:
    """代表解と採用ラベル。

    R = 有効な特殊解 ∪ 有効・収束の終点。R があれば L_T 最小（label = special か optimized）。R が空で有効・未収束の終点があれば
    その中の L_T 最小（unconverged_only）。それも無ければ invalid（index = None）。
    印：not_reaching_comparable（有効な特殊解と、有効・収束の終点が両方あるか）と not_reaching（比べられるときだけ、収束した有効な終点の
    最小 L_T が有効な特殊解の最小 L_T より同値の判定で大きいか。比べられなければ None = 判定対象外）、
    extra_target（追加の計算の対象の添字。有効・未収束の終点で L_T が代表より同値の判定で小さいものの最小。R が空なら代表は +∞）。
    """
    order = priority_order(candidates)
    in_r = [i for i in order if candidates[i]["valid"] and (candidates[i]["kind"] == "special" or candidates[i]["converged"])]
    unconverged = [i for i in order if candidates[i]["valid"] and candidates[i]["kind"] == "end" and not candidates[i]["converged"]]
    pool = in_r if in_r else unconverged
    if not pool:
        return dict(label="invalid", name=None, index=None, not_reaching_comparable=False, not_reaching=None, extra_target=None)
    index = cheapest(candidates, pool, eps_abs, eps_rel)
    label = ("special" if candidates[index]["kind"] == "special" else "optimized") if in_r else "unconverged_only"
    comparable, reaching = not_reaching(candidates, order, eps_abs, eps_rel)
    return dict(label=label, name=candidates[index]["name"], index=index,
                not_reaching_comparable=comparable, not_reaching=reaching,
                extra_target=extra_target(candidates, unconverged, None if not in_r else candidates[index]["loss"], eps_abs, eps_rel))


def not_reaching(candidates: list, order: list, eps_abs: float, eps_rel: float) -> tuple:
    """最適化が特殊解に届かない：収束した有効な終点の最小 L_T > 有効な特殊解の最小 L_T（同値を除く）。
    返り値 (比べられるか, 結果)。どちらかが無ければ (False, None)（判定対象外）。"""
    specials = [candidates[i]["loss"] for i in order if candidates[i]["valid"] and candidates[i]["kind"] == "special"]
    ends = [candidates[i]["loss"] for i in order if candidates[i]["valid"] and candidates[i]["kind"] == "end" and candidates[i]["converged"]]
    if not specials or not ends:
        return False, None
    return True, bool(min(ends) > min(specials) and not equivalent(min(ends), min(specials), eps_abs, eps_rel))


def extra_target(candidates: list, unconverged: list, representative_cost, eps_abs: float, eps_rel: float):
    """追加の計算の対象：有効・未収束の終点のうち L_T が代表より（同値を除いて）小さいものの最小の添字。無ければ None。
    representative_cost（代表の L_T）が None（R が空）なら +∞ として、有効・未収束の終点の最小。"""
    if representative_cost is None:
        qualifying = unconverged
    else:
        qualifying = [i for i in unconverged if candidates[i]["loss"] < representative_cost
                      and not equivalent(candidates[i]["loss"], representative_cost, eps_abs, eps_rel)]
    return cheapest(candidates, qualifying, eps_abs, eps_rel) if qualifying else None
