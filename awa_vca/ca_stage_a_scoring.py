"""段階 A の採点の段の純粋関数（docs/ca_stage_a_scope.md 3 節、計画書 第 3.5 版 7・8 節、付録 D）。外側評価の Ca を読む read_evaluation 以外は、ファイルを読まない。

記号：W = フレーム 200〜599、C = 濃度の数（5）、ŷ_c = 凍結の予測 (C, 600)、ȳ_c^E = 外側評価の Ca の濃度別平均 (C, 600)、d_c^T = 凍結の分母（外側学習 48 から）。
    M_c = mean_W (ŷ_c − ȳ_c^E)²，  J_Ca = (1/C) Σ_c M_c / d_c²，  J_Ca^{-c} = 濃度 c を除いた 4 濃度の平均，  ΔJ_Ca = J_前者 − J_後者
    ノイズの床：σ²_c(E)/n_c^E（評価記録の記録間分散を、評価側の記録数で割ったもの）
分類（第 3.5 版 8.1 節）は、直接 − ゲートつきの対だけに当てる（付録 D2）。他の対は ΔJ の数値だけを出す。
配列：予測・目標 (C, 600)、fold ごとのベクトル (20,)（FOLDS の順）。予測の名前は 行:腕:候補（直接 Ca は上流の腕 A・B・C・D1・D2 だけに持つ）、参照は reference:zero・reference:train_mean。
"""
import numpy as np
import pandas as pd

from awa_vca import ca_data as cd
from awa_vca import ca_prior_sensitivity as cps
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_scoring as rs

FOLDS = inp.FOLDS
MODEL_ARMS = ("A", "B", "C", "D1", "D2")
WINDOWS = dict(main=slice(200, 600), full=slice(0, 600), stimulus=slice(200, 400), after=slice(400, 600))
STRONG, SAME, DIVERGENT = "強い一致", "同じ向き", "向きが揃わない"
SIDE_NAME = {"front": cps.FRONT_LOWER, "back": cps.BACK_LOWER, "none": "なし"}
SENTENCES = {
    cps.BACK_LOWER: "ゲートつきの方が、取り置いた Ca の誤差が小さいことと整合する。少ない係数の候補が有利になる効果（パーシモニー）と区別できない。",
    cps.FRONT_LOWER: "ゲートつきが表せない形が、取り置いた Ca にあることと整合する。",
    cps.NO_DIRECTION: "この分類では区別できなかった。検出力が 80 % 前後で、真の違いがあっても 2 割前後は見逃しうる。"}
LABEL_TEXT = {cps.FRONT_LOWER: "直接が低い", cps.BACK_LOWER: "ゲートつきが低い", cps.NO_DIRECTION: "一貫した向きなし"}


# ---------------------------------------------------------------- 外側評価の Ca（凍結の台帳の照合の後だけ）
def read_evaluation(pairs: pd.DataFrame, split: pd.DataFrame, concentrations: list) -> dict:
    """外側評価 16 記録の Ca だけを読み（ca_data.read_calcium、外側学習の列は禁止、180〜199 の平均が 1 から 1e-3 以内でなければ止める）、
    ȳ_c^E (C, 600)・σ²_c(E) (C,)・n_c^E (C,) を作る。"""
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    records, log10_c, columns, _ = cd.read_calcium(pairs, evaluation, evaluation, train)
    mean = rs.concentration_means(records, log10_c, concentrations)
    return dict(ids=evaluation, columns=columns, mean=mean, sigma2=rs.within_variance(records, log10_c, concentrations, mean),
                n=np.array([int(np.sum(log10_c == c)) for c in concentrations]))


# ---------------------------------------------------------------- 1 つの予測の採点
def parse_key(key: str) -> tuple:
    """予測の名前 → (行, 腕, 候補)。参照は (reference, "-", 名前)。"""
    parts = key.split(":")
    if parts[0] == "reference" and len(parts) == 2:
        return "reference", "-", parts[1]
    if len(parts) != 3:
        raise ValueError(f"予測の名前が 行:腕:候補 の形でない: {key}")
    return tuple(parts)


def window_mse(prediction: np.ndarray, target: np.ndarray, window: slice) -> np.ndarray:
    """M_c = mean_window (ŷ_c − ȳ_c)² → (C,)。形が違う・非有限なら止める。"""
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError(f"予測の形か値が不正: {prediction.shape} / {target.shape}")
    return np.mean((prediction[:, window] - target[:, window]) ** 2, axis=1)


def score_rows(key: str, prediction: np.ndarray, target: dict, d: np.ndarray, concentrations: list) -> tuple:
    """1 つの予測の採点。返り値：(fold 行 dict、濃度ごとの行のリスト)。
    fold 行：j = J_Ca、j_full（全区間の窓）、mse（非正規化）、q_stimulus・q_after（刺激中・刺激後の M_c/d² の平均）、j_without_<c>（濃度 c を除いた J_Ca。-9 は探索的な J_Ca^{-9}）。"""
    row, arm, candidate = parse_key(key)
    m = {name: window_mse(prediction, target["mean"], window) for name, window in WINDOWS.items()}
    q = m["main"] / d ** 2
    fold = dict(row=row, arm=arm, candidate=candidate, j=float(q.mean()), j_full=float((m["full"] / d ** 2).mean()), mse=float(m["main"].mean()),
                q_stimulus=float((m["stimulus"] / d ** 2).mean()), q_after=float((m["after"] / d ** 2).mean()),
                **{f"j_without_{int(c)}": float(np.delete(q, i).mean()) for i, c in enumerate(concentrations)})
    by_concentration = [dict(row=row, arm=arm, candidate=candidate, concentration=c, d=float(d[i]), m_main=float(m["main"][i]), m_full=float(m["full"][i]),
                             m_stimulus=float(m["stimulus"][i]), m_after=float(m["after"][i]), sigma2_eval=float(target["sigma2"][i]), n_eval=int(target["n"][i]),
                             noise_floor=float(target["sigma2"][i] / target["n"][i])) for i, c in enumerate(concentrations)]
    return fold, by_concentration


# ---------------------------------------------------------------- fold ごとのベクトル
def source_arm(arm: str, candidate: str) -> str:
    """直接 Ca は V̂ を通らない。観測 V・摂動の腕は腕 A の予測を共有する。"""
    return arm if candidate != "direct" or arm in MODEL_ARMS else "A"


def fold_vector(table: pd.DataFrame, row: str, arm: str, candidate: str, column: str) -> np.ndarray:
    """table（split_set・outer_fold・row・arm・candidate の列を持つ）から、FOLDS の順の列 column のベクトル (20,)。fold が揃わなければ止める。"""
    chosen = table[(table.row == row) & (table.arm == source_arm(arm, candidate)) & (table.candidate == candidate)].set_index(["split_set", "outer_fold"])
    if len(chosen) != len(FOLDS) or chosen.index.duplicated().any():
        raise ValueError(f"{row}:{arm}:{candidate} の fold の数が {len(FOLDS)} でない: {len(chosen)}")
    return chosen.loc[FOLDS][column].to_numpy(float)


def swapped_vector(table: pd.DataFrame, config: dict, arm: str, candidate: str, column: str) -> np.ndarray:
    """σ の入れ替えの行（sigma_swap）：入れ替えた解がある fold はその値、無い fold は主の値（入れ替えの終点が無いので、主と同じ）。"""
    main = fold_vector(table, config["sigma_swap"]["source_row"], arm, candidate, column)
    swapped = table[(table.row == "sigma_swap") & (table.arm == arm) & (table.candidate == candidate)].set_index(["split_set", "outer_fold"])
    return np.array([swapped.loc[fold, column] if fold in swapped.index else main[i] for i, fold in enumerate(FOLDS)])


def row_for(config: dict, row: str, candidate: str) -> str:
    """候補が行に無い（直接 Ca は境界・固定に依らない）ときは、主の行の値を使う。"""
    return row if candidate in config["rows"][row]["candidates"] else "main"


def candidate_vector(table: pd.DataFrame, config: dict, row: str, arm: str, candidate: str, column: str) -> np.ndarray:
    if row == "sigma_swap":
        if candidate in config["sigma_swap"]["candidates"]:
            return swapped_vector(table, config, arm, candidate, column)
        return fold_vector(table, config["sigma_swap"]["source_row"], arm, candidate, column)
    return fold_vector(table, row_for(config, row, candidate), arm, candidate, column)


def is_excluded(config: dict, row: str, arm: str, pair: list) -> bool:
    """対のどちらかが、設定の exclusions で当てなかった組か（その対の ΔJ は表に出さない）。"""
    excluded = {(e["row"], e["arm"], e["candidate"]) for e in config["exclusions"]}
    return any((row_for(config, row, c), arm, c) in excluded for c in pair)


def pair_delta(table: pd.DataFrame, config: dict, row: str, arm: str, pair: list, column: str) -> tuple:
    """(前者の J (20,)、ΔJ = J_前者 − J_後者 (20,))。"""
    front, back = (candidate_vector(table, config, row, arm, c, column) for c in pair)
    return front, front - back


def split_sets() -> np.ndarray:
    return np.array([s for s, _ in FOLDS])


# ---------------------------------------------------------------- 分類（直接 − ゲートつきだけ）と数値だけの対
def role_of(row: str, arm: str) -> str:
    """表での位置づけ。主 = 腕 A の主の行。検出力を確かめたのは腕 A だけ（付録 D3）。"""
    if row == "main" and arm == "A":
        return "主"
    if row == "main" and arm in MODEL_ARMS:
        return "感度（検出力を確かめていない）"
    if row == "main":
        return "診断"
    return "感度"


def classify_arm_set(table: pd.DataFrame, config: dict, row: str, arms: list, pair: list, column: str) -> dict:
    """{腕: 8.1 節の分類 + 余裕（件数）+ ΔJ の相対の大きさ}。分類する対だけに呼ぶ。相対の大きさ = 平均 ΔJ / 前者（対照）の J の 20 fold 中央値。"""
    out = {}
    for arm in arms:
        front, delta = pair_delta(table, config, row, arm, pair, column)
        result = cps.classify_direction(delta, split_sets())
        out[arm] = dict(result, margin_front=result["n_front"] - cps.MIN_FOLDS, margin_back=result["n_back"] - cps.MIN_FOLDS,
                        relative_delta=result["mean_delta"] / float(np.median(front)), median_front=float(np.median(front)))
    return out


def classification_rows(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """分類の表：config["pairs"]["classified"]（直接 − ゲートつき）だけ。行 × 腕。サンプルの列：label、n_front、n_back、mean_delta、sets_front、sets_back、余裕、相対の大きさ。"""
    rows = []
    for pair in config["pairs"]["classified"]:
        for row in list(config["rows"]) + ["sigma_swap"]:
            for arm, result in classify_arm_set(table, config, row, config["arms"], pair, "j").items():
                rows.append(dict(pair="-".join(pair), row=row, arm=arm, role=role_of(row, arm), power_checked=arm == "A", **result))
    return pd.DataFrame(rows)


def indefinite_rows(classification: pd.DataFrame) -> pd.DataFrame:
    """「不定」の判定：主の行と σ の入れ替えの行で、分類が変わる (対, 腕)。主の分類は書き換えない。"""
    main = classification[classification.row == "main"].set_index(["pair", "arm"])
    swap = classification[classification.row == "sigma_swap"].set_index(["pair", "arm"])
    table = pd.DataFrame(dict(label_main=main.label, label_sigma_swap=swap.label)).reset_index()
    table["indefinite"] = table.label_main != table.label_sigma_swap
    return table


def delta_rows(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """ΔJ_Ca の数値（分類しない）：全ての対（分類する対も含む）× 行 × 腕。列：平均・中央値・前者の J の中央値・相対の大きさ・分割セットごとの平均。分類（label）の列は持たない。"""
    rows = []
    for pair in config["pairs"]["classified"] + config["pairs"]["numbers_only"]:
        for row in config["rows"]:
            for arm in [a for a in config["arms"] if not is_excluded(config, row, a, pair)]:
                front, delta = pair_delta(table, config, row, arm, pair, "j")
                set_means = [float(delta[split_sets() == s].mean()) for s in sorted(set(split_sets().tolist()))]
                rows.append(dict(pair="-".join(pair), row=row, arm=arm, mean_delta=float(delta.mean()), median_delta=float(np.median(delta)),
                                 median_front=float(np.median(front)), relative_delta=float(delta.mean() / np.median(front)),
                                 **{f"set{i + 1}_mean_delta": m for i, m in enumerate(set_means)}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 一致（第 3.5 版 8.2 節。表に並べるだけで、根拠にしない）
def side_of_sign(mean_delta: float) -> str:
    return "front" if mean_delta < 0 else "back" if mean_delta > 0 else "none"


def side_of_counts(n_front: int, n_back: int) -> str:
    return "front" if n_front > n_back else "back" if n_front < n_back else "none"


def agreement(results: dict) -> dict:
    """モデル V の腕 A・B・C・D1・D2（付録 E で C を足した）の分類（{腕: classify_direction の返り値}）→ 一致の 3 区分。
    同じ向き：平均の符号と、引き分けを除いた多数側の両方が、全ての腕で同じ側（多数側なしの腕が 1 つでもあれば当たらない）。
    強い一致：同じ向きで、かつ 8.1 節の分類が全ての腕で同じ側（5 腕とも「前者が低い」、または 5 腕とも「後者が低い」）。
    返り値：category、sides（腕ごとの平均の符号・多数側）、n_directional（前者が低い／後者が低いに当たった腕の数）。"""
    signs = {arm: side_of_sign(r["mean_delta"]) for arm, r in results.items()}
    majorities = {arm: side_of_counts(r["n_front"], r["n_back"]) for arm, r in results.items()}
    sides = set(signs.values()) | set(majorities.values())
    same = len(sides) == 1 and "none" not in sides
    labels = {r["label"] for r in results.values()}
    strong = same and len(labels) == 1 and labels != {cps.NO_DIRECTION}
    category = STRONG if strong else SAME if same else DIVERGENT
    return dict(category=category, sides={arm: (signs[arm], majorities[arm]) for arm in results},
                n_directional=sum(r["label"] != cps.NO_DIRECTION for r in results.values()))


def sign_agreement_rows(table: pd.DataFrame, config: dict, pair: list) -> pd.DataFrame:
    """補助の数：腕 A と他のモデル V の腕で、fold ごとの ΔJ の符号が一致する fold の数（どちらかが引き分けの fold を除く）。"""
    _, base = pair_delta(table, config, "main", "A", pair, "j")
    rows = []
    for arm in [a for a in config["arms"] if a in MODEL_ARMS and a != "A"]:
        _, other = pair_delta(table, config, "main", arm, pair, "j")
        usable = (base != 0) & (other != 0)
        rows.append(dict(pair="-".join(pair), arm=arm, n_usable=int(usable.sum()), n_same_sign=int((np.sign(base) * np.sign(other) > 0).sum())))
    return pd.DataFrame(rows)


def agreement_rows(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """一致の表：主の評価指標と、濃度を 1 つずつ除いた 5 通りの J_Ca（探索的な J_Ca^{-9} を含む）。除いた濃度ごとに、主と区分が変わるかを併記する。"""
    arms = [a for a in config["arms"] if a in MODEL_ARMS]
    rows = []
    for pair in config["pairs"]["classified"]:
        for column in ["j"] + [f"j_without_{c}" for c in config["log10_concentrations"]]:
            results = classify_arm_set(table, config, "main", arms, pair, column)
            summary = agreement(results)
            rows.append(dict(pair="-".join(pair), metric=column, category=summary["category"], n_directional=summary["n_directional"],
                             **{f"label_{arm}": r["label"] for arm, r in results.items()}, **{f"side_{arm}": "/".join(summary["sides"][arm]) for arm in results}))
    frame = pd.DataFrame(rows)
    main = frame[frame.metric == "j"].set_index("pair").category
    frame["changed_from_main"] = [category != main[pair] for pair, category in zip(frame.pair, frame.category)]
    return frame


# ---------------------------------------------------------------- 参照・ノイズの床・採用率
def reference_rows(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """参照（予測 0・学習平均）との差 ΔJ = J_候補 − J_参照 を、全候補・全腕・主の行について、分類の表と同じ形（平均・中央値・低い fold の数）で。"""
    rows = []
    for arm in config["arms"]:
        for candidate in config["rows"]["main"]["candidates"]:
            j = fold_vector(table, "main", arm, candidate, "j")
            for reference in ("zero", "train_mean"):
                delta = j - fold_vector(table, "reference", "-", reference, "j")
                rows.append(dict(arm=arm, candidate=candidate, reference=reference, mean_j=float(j.mean()), mean_delta=float(delta.mean()), median_delta=float(np.median(delta)),
                                 n_lower=int((delta < 0).sum()), n_higher=int((delta > 0).sum())))
    return pd.DataFrame(rows)


def concentration_matrix(by_concentration: pd.DataFrame, config: dict, row: str, arm: str, candidate: str, column: str) -> np.ndarray:
    """(20, 5)：FOLDS の順 × 濃度の順の列 column（濃度別の表から）。"""
    chosen = by_concentration[(by_concentration.row == row) & (by_concentration.arm == source_arm(arm, candidate)) & (by_concentration.candidate == candidate)]
    pivot = chosen.pivot(index=["split_set", "outer_fold"], columns="concentration", values=column)
    if len(pivot) != len(FOLDS):
        raise ValueError(f"{row}:{arm}:{candidate} の濃度別の fold の数が {len(FOLDS)} でない")
    return pivot.loc[FOLDS][config["log10_concentrations"]].to_numpy(float)


def noise_floor_rows(by_concentration: pd.DataFrame, config: dict) -> pd.DataFrame:
    """濃度ごとに、対の差 ΔM_c = M_前者 − M_後者 がノイズの床（σ²_c(E)/n_c^E）以内かを、主の行・腕ごとに（20 fold の平均と、以内の fold の数）。
    対：config の全ての対と、直接・線形・ゲートつきの学習平均との差。以内の差は「区別できない」と書く。"""
    pairs = config["pairs"]["classified"] + config["pairs"]["numbers_only"] + [[c, "train_mean"] for c in ("direct", "linear", "gated")]
    rows = []
    for arm in config["arms"]:
        for front, back in pairs:
            row_back, arm_back = ("reference", "-") if back == "train_mean" else ("main", arm)
            a = concentration_matrix(by_concentration, config, "main", arm, front, "m_main")
            b = concentration_matrix(by_concentration, config, row_back, arm_back, back, "m_main")
            floor = concentration_matrix(by_concentration, config, "main", arm, front, "noise_floor")
            for i, c in enumerate(config["log10_concentrations"]):
                delta = a[:, i] - b[:, i]
                rows.append(dict(pair=f"{front}-{back}", arm=arm, concentration=c, mean_delta_m=float(delta.mean()), mean_noise_floor=float(floor[:, i].mean()),
                                 n_within_floor=int((np.abs(delta) <= floor[:, i]).sum()), n_folds=len(delta)))
    return pd.DataFrame(rows)


def adoption_rows(fits: pd.DataFrame) -> pd.DataFrame:
    """当てはめ（直接 Ca を除く）の (行, 腕, 候補) ごとの、未達のみの数・継続の数・境界解の数・σ の下限解の数（fold の数 n のうち）。"""
    nonlinear = fits[fits.candidate != "direct"]
    return nonlinear.groupby(["row", "arm", "candidate"]).agg(
        n=("met", "size"), unmet=("representative", lambda x: int((x == "未達のみ").sum())), continued=("stage", lambda x: int((x == "continued").sum())),
        at_bound=("at_bound", lambda x: int(x.notna().sum())), sigma_at_lower=("sigma_at_lower", lambda x: int(x.eq(True).sum()))).reset_index()


def grid_end_rows(fits: pd.DataFrame, config: dict) -> pd.DataFrame:
    """直接 Ca の β が格子の端（10⁻¹² か 10⁵）の fold の数を、腕ごとに（行ごと）。観測 V・摂動の腕は腕 A の直接 Ca を共有する。"""
    direct = fits[fits.candidate == "direct"].set_index(["row", "arm"]).sort_index()
    rows = []
    for row in sorted(direct.index.get_level_values("row").unique()):
        for arm in config["arms"]:
            chosen = direct.loc[(row, source_arm(arm, "direct"))]
            rows.append(dict(row=row, arm=arm, upstream_arm=source_arm(arm, "direct"), n_folds=len(chosen), at_grid_end=int(chosen.at_grid_end.sum()),
                             at_lower_end=int((chosen.beta_index == 0).sum())))
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """DataFrame → Markdown の表（数値は有効桁 digits）。"""
    def cell(value):
        return f"{value:.{digits}g}" if isinstance(value, (float, np.floating)) else str(value)
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)
