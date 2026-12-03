"""記録単位 CV の展開の集計（採点の後に使う）。docs/v_record_cv_expansion_plan.md の 4・6・11 節。

入力：展開の結果フォルダ（freeze_ledger.json）・台帳の sha256・採点の結果フォルダ（record_cv_expansion.py score が作った score_index.json）。
台帳の sha256・最終の状態・ハッシュ、採点の結果フォルダの manifest の sha256（台帳の凍結の sha256 と同じか）を確かめてから読む。(1,1) は既存の採点（開封済み）を使う。

出す表（results/YYYY-MM-DD/record_cv_expansion_aggregate/HHMMSS/）：
    summary_by_fold.csv・scores_by_fold.csv：fold × モデル（× 濃度）の J_out・Q_c・M_c・N_c・π_c・刺激中・刺激後・M^rec・S_raw・S_half・S_double・S_common（採点の結果そのまま）と開封の状況。
    status_by_fold.csv：fold × モデルの採点の可否と、欠の理由（未完了・選択失敗・採点不能）。
    primary_*.csv：主の指標 J_out の set_means（分割セットごとの 4 fold 平均。4 fold 全てで採点できたセットだけ。他は「欠」と理由）・set_summary（5 セットの値・最小・中央値・最大。記述）・
        reference_difference（ΔJ = J_out(モデル) − J_out(参照)、fold ごと）・reference_counts（参照より低い fold の数 ／ 採点できた fold の数）・
        common_fold_differences（全モデルが採点できた共通の fold の集合 1 つでの差）・pairwise_differences（対ごとの集合での差。さらに補助）。
    sensitivity_*.csv：同じ形で、S_raw・S_half・S_double・S_common と J_out^{−9}（探索的・事後追加）。主の表とは別のファイル。
    reference_difference_by_concentration.csv：濃度別 ΔQ_c = Q_c(モデル) − Q_c(参照)。
    d_representatives_by_fold.csv：D の代表解のラベルと特殊解（S_C・S_D1）の採用。denominators_by_fold.csv：fold ごとの分母の下限が効いた濃度と W1〜W3。
    補助（2026-11-24、利用者の指示。採点の前に定義を固定）：
        *_set_summary_sets2to5.csv：セット 1（(1,1) が開封済み）を除いたセット 2〜5 の set_summary。独立な確認実験ではない（同じ 64 記録の別の分割）。
        inner_minus9_share.csv：各 fold の内側の選択で選ばれた φ（と参照）の内側 J_sel に占める 10⁻⁹ の寄与率
            share_−9 = Σ_k Q_{−9,k} / Σ_k Σ_c Q_{c,k}（k = 内側 fold。内側の scores.csv から）。診断で、選択・実行順・継続の判断には使わない。
    J_out^{−c} を 10⁻⁹ 以外の濃度について出すことはしない（利用者の決定）。
    REPORT.md。標準誤差・信頼区間・p 値は作らない（5 セットは同じ 64 記録の再利用で独立でない。セットの間のばらつきは「分割依存性」の記述で、新しいデータでの不確かさの推定ではない）。
使い方：python record_cv_expansion_aggregate.py results/YYYY-MM-DD/record_cv_expansion/HHMMSS <台帳の sha256> results/YYYY-MM-DD/record_cv_expansion_score/HHMMSS
"""
import os
import sys

import numpy as np
import pandas as pd

import record_cv_expansion as exp
import record_cv_inner as ri
import record_cv_outer_refit as refit
import record_cv_timing as rt
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の展開の集計（fold 別・分割セット別・参照との差・モデル間の差。採点の後）"
MODELS = tuple(refit.ROLES)                                     # A、B、C、E、D1、D2、A_aux、C_aux、D1_sens、D2_sens、ref_zero、ref_train_mean
NON_REFERENCE = tuple(m for m in MODELS if refit.ROLES[m] != "reference")
MAIN_MODELS = tuple(m for m in MODELS if refit.ROLES[m] == "main")
REFERENCES = tuple(m for m in MODELS if refit.ROLES[m] == "reference")
SPECIALS = ("S_C", "S_D1")
D_MODELS = refit.D_MODELS
EXCLUDED_CONCENTRATION = -9
PRIMARY = "j_out"
EXPLORATORY = "j_out_minus9_exploratory"
SENSITIVITY = ("j_raw", "j_half", "j_double", "j_common", EXPLORATORY)
EXPLORATORY_NOTE = "探索的・事後追加（既存 fold (1,1) の結果を見た後に追加）。主指標・選択・探索規則には使わない"
SETS_WITHOUT_FIRST = (2, 3, 4, 5)
SETS_NOTE = "補助：セット 1（(1,1) が開封済み）を除くセット 2〜5。同じ 64 記録の別の分割で、独立な確認実験ではない"
SHARE_NOTE = "診断：選ばれた φ の内側 J_sel に占める 10⁻⁹ の寄与率。選択・実行順・継続の判断には使わない"
CODE_FILES = ["record_cv_expansion_aggregate.py"]
SHARE_COLUMNS = ["fold", "split_set", "outer_fold", "opened", "model", "role", "status", "detail", "share_minus9", "share_minus9_by_inner_fold", "mean_q_minus9", "j_sel"]
FOLD_COLUMNS = ["fold", "split_set", "outer_fold"]


# ================================================================ 入力
def read_inputs(folder: str, ledger_sha256: str, score_folder: str) -> tuple:
    """台帳（sha256・最終・ハッシュを確かめる）と採点の索引を読む。返り値：(ledger, {fold: 採点の結果フォルダ})。完了した fold に採点が無ければ止める。"""
    ledger = exp.read_ledger(folder, ledger_sha256)
    exp.check_final(ledger)
    exp.verify_ledger_files(ledger)
    index = ri.read_json(os.path.join(score_folder, "score_index.json"))
    if index["ledger_sha256"] != ledger_sha256 or any(f["returncode"] != 0 for f in index["folds"].values()):
        raise ValueError("採点の索引の台帳の sha256 が違うか、失敗した採点がある")
    folders = {k: (e["score_folder"] if e["reused"] else index["folds"].get(k, {}).get("score_folder")) for k, e in ledger["folds"].items() if e["state"] == exp.COMPLETE}
    missing = [k for k, f in folders.items() if f is None]
    if missing:
        raise ValueError(f"完了した fold に採点が無い: {missing}")
    for k, f in folders.items():
        if ri.read_json(os.path.join(f, "meta.json"))["manifest_sha256"] != ledger["folds"][k]["refit"]["result_sha256"]:
            raise ValueError(f"fold {k} の採点が、台帳の凍結の manifest の sha256 と違う凍結を採点している")
    return ledger, folders


def opening(entry: dict) -> str:
    """開封の状況：(1,1) は既存の採点を見た後、追加 fold は台帳の固定の後に採点した。"""
    return "開封済み（既存の採点を見た後）" if entry["opened"] == exp.OPENED else "追加 fold：台帳の固定の後に採点"


def fold_columns(table: pd.DataFrame, key: str, entry: dict) -> pd.DataFrame:
    return table.assign(fold=key, split_set=entry["split_set"], outer_fold=entry["outer_fold"], opened=opening(entry))


def load_tables(ledger: dict, folders: dict) -> dict:
    """採点した fold の scores.csv・summary.csv、凍結の normalization_scales.csv を、fold の列を付けて束ねる。"""
    parts = dict(scores=[], summary=[], denominators=[])
    for key, score_folder in folders.items():
        entry = ledger["folds"][key]
        parts["scores"].append(fold_columns(pd.read_csv(os.path.join(score_folder, "scores.csv")), key, entry))
        parts["summary"].append(fold_columns(pd.read_csv(os.path.join(score_folder, "summary.csv")), key, entry))
        parts["denominators"].append(fold_columns(pd.read_csv(os.path.join(entry["refit"]["folder"], "frozen", "normalization_scales.csv")), key, entry))
    return {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}


# ================================================================ 採点の可否と欠の理由
def status_table(ledger: dict, summary: pd.DataFrame) -> pd.DataFrame:
    """fold × モデルの行：status（採点・欠）、cause（未完了・選択失敗・採点不能）、detail。完了していない fold は全モデルが欠（未完了）。"""
    rows = []
    for key, entry in ledger["folds"].items():
        base = dict(fold=key, split_set=entry["split_set"], outer_fold=entry["outer_fold"])
        scored = summary[summary.fold == key].set_index("model") if entry["state"] == exp.COMPLETE else None
        for model in MODELS:
            if scored is None:
                rows.append(dict(base, model=model, role=refit.ROLES[model], status="欠", cause=entry["state"], detail=entry["reason"]))
                continue
            row = scored.loc[model]
            cause = None if row.status == "採点" else ("選択失敗" if str(row.reason).startswith("選択失敗") else "採点不能")
            rows.append(dict(base, model=model, role=refit.ROLES[model], status="採点" if cause is None else "欠", cause=cause, detail=None if cause is None else row.reason))
    return pd.DataFrame(rows)


def fold_status_table(ledger: dict, status: pd.DataFrame) -> pd.DataFrame:
    """fold ごとの状態（台帳）・開封の状況・採点できたモデルの数・選択失敗・欠のモデルと理由。"""
    rows = []
    for key, entry in ledger["folds"].items():
        s = status[status.fold == key]
        rows.append(dict(fold=key, state=entry["state"], reason=entry["reason"], opened=opening(entry), n_scored=int((s.status == "採点").sum()), n_models=len(s),
                         selection_failures=";".join(entry["selection_failures"]), missing="; ".join(f"{r.model}（{r.cause}）" for r in s[s.status == "欠"].itertuples())))
    return pd.DataFrame(rows)


# ================================================================ 指標
def metric_values(summary: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """採点できた (fold, モデル) の指標の長い表：fold の列、model、role、metric、value。
    J_out・S_*（summary.csv）と、J_out^{−9} = (1/4) Σ_{c≠10⁻⁹} Q_c（scores.csv の Q_c から。探索的・事後追加。主指標・選択には使わない）。"""
    keys = FOLD_COLUMNS + ["model", "role"]
    scored = summary[summary.status == "採点"]
    wide = scored.rename(columns={"j_out": PRIMARY}).set_index(keys)[[PRIMARY, "j_raw", "j_half", "j_double", "j_common"]]
    minus9 = scores[scores.log10_concentration != EXCLUDED_CONCENTRATION].groupby(keys).q.mean().rename(EXPLORATORY)
    long = wide.join(minus9, how="inner").reset_index().melt(id_vars=keys, var_name="metric", value_name="value")
    if not np.isfinite(long.value).all():
        raise ValueError("指標に非有限値がある")
    return long


def set_means(values: pd.DataFrame, status: pd.DataFrame, metrics: tuple) -> pd.DataFrame:
    """分割セット × モデル × 指標の 4 fold 平均。そのモデルがセットの全 fold で採点できたときだけ。他は status = 欠、value は空、missing に fold と理由。"""
    rows = []
    for (split_set, model), s in status.groupby(["split_set", "model"], sort=False):
        scored, absent = s[s.status == "採点"], s[s.status == "欠"]
        detail = "; ".join(f"fold {r.outer_fold}：{r.cause}" for r in absent.itertuples())
        for metric in metrics:
            v = values[(values.metric == metric) & (values.model == model) & (values.split_set == split_set)].value
            complete = len(absent) == 0
            rows.append(dict(split_set=split_set, model=model, role=refit.ROLES[model], metric=metric, n_folds=len(s), n_scored=len(scored),
                             status="平均" if complete else "欠", value=float(v.mean()) if complete else np.nan, missing=detail))
    return pd.DataFrame(rows)


def set_summary(means: pd.DataFrame) -> pd.DataFrame:
    """モデル × 指標：分割セットごとの 4 fold 平均（欠は空）と、揃ったセットの最小・中央値・最大・セット数（記述。標準誤差・信頼区間・p 値は作らない）。欠のセットを列挙する。"""
    rows = []
    for (model, metric), g in means.groupby(["model", "metric"], sort=False):
        by_set = g.set_index("split_set")
        v = g[g.status == "平均"].value
        row = dict(model=model, role=refit.ROLES[model], metric=metric, **{f"set{s}": by_set.value.get(s, np.nan) for s in sorted(by_set.index)}, n_sets=len(v),
                   missing_sets=";".join(str(s) for s in by_set.index[by_set.status == "欠"]))
        row.update(min=v.min() if len(v) else np.nan, median=v.median() if len(v) else np.nan, max=v.max() if len(v) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def reference_differences(values: pd.DataFrame) -> pd.DataFrame:
    """fold ごとの ΔJ = J(モデル) − J(参照)（モデルと参照の両方が採点できた fold）。参照は予測 0 と学習の濃度別平均。"""
    keys = FOLD_COLUMNS + ["metric"]
    refs = values[values.model.isin(REFERENCES)].rename(columns={"model": "reference", "value": "reference_value"}).drop(columns="role")
    models = values[~values.model.isin(REFERENCES)]
    merged = models.merge(refs, on=keys)
    return merged.assign(delta=merged.value - merged.reference_value)[keys + ["model", "role", "reference", "value", "reference_value", "delta"]]


def reference_counts(diffs: pd.DataFrame) -> pd.DataFrame:
    """「参照より低い fold の数 ／ 採点できた fold の数」（記述。判定基準は置かない）。"""
    rows = [dict(model=m, reference=r, metric=metric, n_lower=int((g.delta < 0).sum()), n_scored=len(g), lower_over_scored=f"{int((g.delta < 0).sum())}/{len(g)}",
                 median_delta=float(g.delta.median()))
            for (m, r, metric), g in diffs.groupby(["model", "reference", "metric"], sort=False)]
    return pd.DataFrame(rows)


def concentration_differences(scores: pd.DataFrame) -> pd.DataFrame:
    """濃度別 ΔQ_c = Q_c(モデル) − Q_c(参照)（主の分母 d_c）。"""
    keys = FOLD_COLUMNS + ["log10_concentration"]
    refs = scores[scores.model.isin(REFERENCES)].rename(columns={"model": "reference", "q": "q_reference"})[keys + ["reference", "q_reference"]]
    models = scores[~scores.model.isin(REFERENCES)][keys + ["model", "role", "q"]]
    merged = models.merge(refs, on=keys)
    return merged.assign(delta_q=merged.q - merged.q_reference)


def common_folds(status: pd.DataFrame, models: tuple) -> list:
    """models の全てが採点できた fold（台帳の順）。"""
    scored = status[status.model.isin(models) & (status.status == "採点")].groupby("fold", sort=False).size()
    return [k for k in status.fold.unique() if scored.get(k, 0) == len(models)]


def pair_differences(values: pd.DataFrame, models: tuple, folds: list) -> pd.DataFrame:
    """models の対（a が前）について、folds での差 J(a) − J(b)。folds の各 fold で両方が採点できていなければ止める。"""
    rows = []
    for metric, g in values.groupby("metric", sort=False):
        pivot = g.pivot(index="fold", columns="model", values="value")
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                for k in folds:
                    rows.append(dict(fold=k, model_a=a, model_b=b, metric=metric, delta=pivot.loc[k, a] - pivot.loc[k, b]))
    return pd.DataFrame(rows, columns=["fold", "model_a", "model_b", "metric", "delta"])


def common_fold_differences(values: pd.DataFrame, status: pd.DataFrame, group: str, models: tuple) -> tuple:
    """全モデルが採点できた共通の fold の集合 1 つでの、モデル間の差（fold ごと）と対ごとの要約。返り値：(fold ごとの差, 要約, 使った fold の一覧)。"""
    folds = common_folds(status, models)
    diffs = pair_differences(values, models, folds)
    summary = pd.DataFrame([dict(group=group, model_a=a, model_b=b, metric=metric, n_folds=len(g), mean_delta=g.delta.mean(), n_a_lower=int((g.delta < 0).sum()))
                            for (a, b, metric), g in diffs.groupby(["model_a", "model_b", "metric"], sort=False)])
    return diffs.assign(group=group), summary, folds


def own_set_differences(values: pd.DataFrame, status: pd.DataFrame, models: tuple) -> pd.DataFrame:
    """対ごとの集合（その 2 モデルが採点できた fold）での差の要約（補助の補助。対ごとに fold の集合が違うので、推移性は保証されない）。"""
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            folds = common_folds(status, (a, b))
            diffs = pair_differences(values, (a, b), folds)
            rows += [dict(model_a=a, model_b=b, metric=metric, n_folds=len(g), folds=";".join(folds), mean_delta=g.delta.mean(), n_a_lower=int((g.delta < 0).sum()))
                     for metric, g in diffs.groupby("metric", sort=False)]
    return pd.DataFrame(rows)


# ================================================================ 補助：内側 J_sel に占める 10⁻⁹ の寄与率（診断）
def minus9_share(q: pd.DataFrame) -> dict:
    """q (内側 fold, 濃度) の表（列 q_-9..q_-5）→ share_−9 = Σ_k Q_{−9,k} / Σ_k Σ_c Q_{c,k}、内側 fold ごとの寄与率、J_sel = mean_k mean_c Q_{c,k}。"""
    total = q.to_numpy().sum()
    by_fold = q[f"q_{EXCLUDED_CONCENTRATION}"] / q.sum(axis=1)
    return dict(share_minus9=float(q[f"q_{EXCLUDED_CONCENTRATION}"].sum() / total), share_minus9_by_inner_fold=";".join(f"{v:.4f}" for v in by_fold),
                mean_q_minus9=float(q[f"q_{EXCLUDED_CONCENTRATION}"].mean()), j_sel=float(q.to_numpy().mean()))


def inner_minus9_shares(ledger: dict) -> pd.DataFrame:
    """内側の選択が完了した fold ごと・モデルごと（選択されたモデルと参照）の 10⁻⁹ の寄与率（SHARE_NOTE）。選択失敗のモデルは行を作らず、理由を残す。
    selection.json の sha256 は台帳と照合済み（verify_ledger_files）。scores.csv の J_sel が selection.json の J_sel と合わなければ止める。"""
    rows = []
    for key, entry in ledger["folds"].items():
        if entry["inner"]["result_sha256"] is None:
            continue
        folder = entry["inner"]["folder"]
        selection = ri.read_json(os.path.join(folder, "selection.json"))
        scores = pd.read_csv(os.path.join(folder, "scores.csv"), low_memory=False)
        q_columns = [c for c in scores.columns if c.startswith("q_")]
        base = dict(fold=key, split_set=entry["split_set"], outer_fold=entry["outer_fold"], opened=opening(entry))
        chosen = {m: (v["index"], v["j_sel"]) for m, v in selection["models"].items() if v["status"] == "選択"}
        chosen.update({m: (0, v["j_sel"]) for m, v in selection["references"].items()})
        for model in MODELS:
            if model not in chosen:
                rows.append(dict(base, model=model, role=refit.ROLES[model], status="選択失敗", detail=entry["selection_failures"].get(model)))
                continue
            index, j_sel = chosen[model]
            q = scores[(scores.model == model) & (scores["index"] == index)].sort_values("fold")[q_columns]
            share = minus9_share(q)
            if len(q) == 0 or not np.isclose(share["j_sel"], j_sel, rtol=1e-12, atol=0.0):
                raise ValueError(f"fold {key} の {model}：scores.csv の J_sel が selection.json と合わない")
            rows.append(dict(base, model=model, role=refit.ROLES[model], status="選択", **share))
    return pd.DataFrame(rows, columns=SHARE_COLUMNS)


# ================================================================ D の代表解・分母
def d_representatives(summary: pd.DataFrame) -> pd.DataFrame:
    """fold ごとの D の代表解のラベルと、特殊解（S_C・S_D1）を採用したか。"""
    d = summary[summary.model.isin(D_MODELS)]
    return d.assign(is_special=d.representative.isin(SPECIALS))[FOLD_COLUMNS + ["opened", "model", "status", "label", "representative", "sensitivity_representative", "is_special"]]


def special_rates(reps: pd.DataFrame) -> pd.DataFrame:
    scored = reps[reps.status == "採点"]
    return pd.DataFrame([dict(model=m, n_scored=len(g), n_special=int(g.is_special.sum()), rate=f"{int(g.is_special.sum())}/{len(g)}") for m, g in scored.groupby("model", sort=False)])


def denominator_summary(denominators: pd.DataFrame) -> pd.DataFrame:
    """fold ごとに、分母の下限（a_floor）が効いた濃度と、W1〜W3（外側学習 48 ペアの分母の診断）。"""
    rows = [dict(fold=k, floor_active=",".join(str(int(c)) for c in g[g.floor_active].log10_concentration), W1=bool(g.W1.iloc[0]), W2=bool(g.W2.iloc[0]), W3=bool(g.W3.iloc[0]))
            for k, g in denominators.groupby("fold", sort=False)]
    return pd.DataFrame(rows)


# ================================================================ 出力
def split_tables(tables: dict, path: str, names: list) -> None:
    """表を、主の指標（primary_<名前>.csv）と感度（sensitivity_<名前>.csv。探索的・事後追加の J_out^{−9} を含む）に分けて書く。"""
    for name in names:
        table = tables[name]
        table[table.metric == PRIMARY].to_csv(os.path.join(path, f"primary_{name}.csv"), index=False)
        table[table.metric.isin(SENSITIVITY)].to_csv(os.path.join(path, f"sensitivity_{name}.csv"), index=False)


def analysis(ledger: dict, loaded: dict) -> dict:
    """全ての集計表（辞書）。各分割セットの外側 fold が 4 つそろっていなければ止める（4 fold 平均の前提）。"""
    per_set = pd.DataFrame([dict(split_set=e["split_set"], outer_fold=e["outer_fold"]) for e in ledger["folds"].values()]).groupby("split_set").outer_fold.nunique()
    if (per_set != rd.N_OUTER).any():
        raise ValueError(f"台帳の分割セットの外側 fold の数が {rd.N_OUTER} でない: {per_set.to_dict()}")
    status = status_table(ledger, loaded["summary"])
    values = metric_values(loaded["summary"], loaded["scores"])
    diffs = reference_differences(values)
    means = set_means(values, status, (PRIMARY,) + SENSITIVITY)
    tables = dict(status=status, values=values, set_means=means, set_summary=set_summary(means),
                  set_summary_sets2to5=set_summary(means[means.split_set.isin(SETS_WITHOUT_FIRST)]).assign(note=SETS_NOTE),
                  reference_difference=diffs, reference_counts=reference_counts(diffs),
                  pairwise_differences=own_set_differences(values, status, NON_REFERENCE), fold_status=fold_status_table(ledger, status))
    common = {g: common_fold_differences(values, status, g, m) for g, m in (("全モデル", NON_REFERENCE), ("主 6 モデル", MAIN_MODELS))}
    tables["common_fold_differences"] = pd.concat([c[0] for c in common.values()], ignore_index=True)
    tables["common_fold_summary"] = pd.concat([c[1] for c in common.values()], ignore_index=True)
    tables["common_folds"] = {g: c[2] for g, c in common.items()}
    tables["concentration_differences"] = concentration_differences(loaded["scores"])
    reps = d_representatives(loaded["summary"])
    tables.update(d_representatives=reps, special_rates=special_rates(reps), denominators=denominator_summary(loaded["denominators"]),
                  inner_minus9_share=inner_minus9_shares(ledger).assign(note=SHARE_NOTE))
    return tables


def write_tables(path: str, loaded: dict, tables: dict) -> None:
    loaded["summary"].to_csv(os.path.join(path, "summary_by_fold.csv"), index=False)
    loaded["scores"].to_csv(os.path.join(path, "scores_by_fold.csv"), index=False)
    loaded["denominators"].to_csv(os.path.join(path, "denominators_by_fold.csv"), index=False)
    tables["status"].to_csv(os.path.join(path, "status_by_fold.csv"), index=False)
    tables["fold_status"].to_csv(os.path.join(path, "fold_status.csv"), index=False)
    tables["d_representatives"].to_csv(os.path.join(path, "d_representatives_by_fold.csv"), index=False)
    tables["special_rates"].to_csv(os.path.join(path, "special_rates.csv"), index=False)
    tables["denominators"].to_csv(os.path.join(path, "denominator_flags_by_fold.csv"), index=False)
    tables["concentration_differences"].to_csv(os.path.join(path, "reference_difference_by_concentration.csv"), index=False)
    tables["inner_minus9_share"].to_csv(os.path.join(path, "inner_minus9_share.csv"), index=False)
    pd.DataFrame([dict(group=g, folds=";".join(f)) for g, f in tables["common_folds"].items()]).to_csv(os.path.join(path, "common_folds.csv"), index=False)
    split_tables(tables, path,
                 ["set_means", "set_summary", "set_summary_sets2to5", "reference_difference", "reference_counts", "pairwise_differences", "common_fold_differences", "common_fold_summary"])


LIMITS = [
    "個体 ID・測定日が無い。同じ個体の記録が、学習と評価に分かれている可能性がある（個体の漏れ）。分割セットの間のばらつきは「分割依存性」の記述で、新しいデータでの不確かさの推定ではない。",
    "全記録を過去の解析で見ている（既存データでの取り置きで、未見データでの確認ではない）。",
    "窓・a_floor・β の格子などの設計の選択は、全記録を見た後に決まった。J_out の絶対値は汎化の推定として読まない。結論は参照（予測 0・学習の濃度別平均）との相対比較までにする。",
    "行列 seed は 1 個（20261201）。上流の乱数による揺れは含まない。",
    "D の候補集合は限られる（U_D 2 点 × B_D 5 点）。",
    "開封済みなのは (1,1) だけ（既存の採点を見た後）。追加 fold は台帳の固定の後に採点した。",
    "内側の J_sel と外側の J_out の絶対値は比べない（内側は 3 fold の平均、外側は別の評価集合で、分母も違う）。",
    "部分完了（未完了の fold がある）とき、そろった範囲は実行の順と計算時間の影響を受ける。部分完了の結果を 20 fold 全体の代わりに扱わない。",
    "モデル間の比較は記述まで。構造一般の優劣、機構の同定、生物学的な必然性は結論しない。",
    "標準誤差・信頼区間・p 値は作らない。5 セットは同じ 64 記録の再利用で独立でなく、学習集合も重なる。「何 fold で符号がそろったら成功」という基準は置かない（設計 4.5 節）。",
]


def report_text(ledger: dict, ledger_sha256: str, tables: dict) -> str:
    status, summary = tables["status"], tables["set_summary"]
    primary = summary[summary.metric == PRIMARY].drop(columns=["metric", "role"])
    minus9 = summary[summary.metric == EXPLORATORY].drop(columns=["metric", "role"])
    counts = tables["reference_counts"]
    sets2to5 = tables["set_summary_sets2to5"]
    shares = tables["inner_minus9_share"]
    share_table = shares[shares.status == "選択"].pivot(index="fold", columns="model", values="share_minus9").reindex(columns=list(MODELS)).reset_index()
    n_complete = sum(e["state"] == exp.COMPLETE for e in ledger["folds"].values())
    return "\n".join([
        "# 記録単位 CV の展開の集計", "",
        f"台帳の sha256：{ledger_sha256}。fold {len(ledger['folds'])} 個のうち完了 {n_complete}、未完了 {len(ledger['folds']) - n_complete}。(1,1) は既存の採点（開封済み）、追加 fold は台帳の固定の後に採点した。",
        "欠けた fold を黙って除いた 4 fold 平均は作らない。そのモデルが分割セットの 4 fold 全てで採点できたときだけ平均を出し、他は「欠」と理由を出す（primary_set_means.csv）。", "",
        "## 主の指標 J_out：分割セットごとの 4 fold 平均と、5 セットの値・最小・中央値・最大（記述。分割依存性）", "", rt.markdown_table(primary), "",
        f"## 補助：セット 2〜5 の J_out（{SETS_NOTE}）", "", rt.markdown_table(sets2to5[sets2to5.metric == PRIMARY].drop(columns=["metric", "role", "note"])), "",
        "## 参照より低い fold の数 ／ 採点できた fold の数（主の指標、記述）", "", rt.markdown_table(counts[counts.metric == PRIMARY].drop(columns="metric")), "",
        "## fold ごとの状態（欠の理由。選択失敗・未完了・採点不能）", "", rt.markdown_table(tables["fold_status"]), "",
        "## モデル間の差（補助）", "全モデルが採点できた共通の fold の集合を 1 つ使う。使った fold：",
        *[f"- {g}：{', '.join(f) if f else '（無し）'}" for g, f in tables["common_folds"].items()],
        "対ごとの集合での差は、さらに補助として pairwise_differences の表に分けた（対ごとに fold の集合が違う）。失敗の多いモデルは、採点できた fold が少ない分、有利にも不利にも見えうる。", "",
        "## D の代表解と特殊解（S_C・S_D1）の採用", "", rt.markdown_table(tables["special_rates"]), "",
        "## 分母の下限が効いた濃度と W1〜W3（fold ごと）", "", rt.markdown_table(tables["denominators"]), "",
        "## 感度分析（主の表とは別のファイル：sensitivity_*.csv）",
        "- S_raw・S_half・S_double・S_common：同じ予測を別の分母で採点し直したもの（選択には使わない）。",
        f"- {EXPLORATORY}：J_out^{{−9}} = (1/4) Σ_{{c≠10⁻⁹}} Q_c。**{EXPLORATORY_NOTE}**。分割セットごとの平均と 5 セットの値：", "",
        rt.markdown_table(minus9), "",
        "- 感度の尺度で順位が変わっても、主指標や選択を変えない。差は「尺度に依存する」として報告する。", "",
        f"## 内側 J_sel に占める 10⁻⁹ の寄与率（{SHARE_NOTE}）", "", rt.markdown_table(share_table), "",
        "## 限界（何を支持しないか）", *[f"- {line}" for line in LIMITS], ""])


def main(folder: str, ledger_sha256: str, score_folder: str) -> int:
    ledger, folders = read_inputs(folder, ledger_sha256, score_folder)
    loaded = load_tables(ledger, folders)
    tables = analysis(ledger, loaded)
    with run_folder("record_cv_expansion_aggregate", PURPOSE) as out:
        print("結果フォルダ:", out, flush=True)
        write_tables(out, loaded, tables)
        ri.write_json(os.path.join(out, "inputs.json"), dict(expansion_folder=folder, ledger_sha256=ledger_sha256, score_folder=score_folder, score_folders=folders,
                                                           exploratory_note=EXPLORATORY_NOTE, sets_note=SETS_NOTE, share_note=SHARE_NOTE,
                                                           code={f: data.file_sha256(f) for f in CODE_FILES}))
        with open(os.path.join(out, "REPORT.md"), "x") as f:
            f.write(report_text(ledger, ledger_sha256, tables))
    print(out)
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3:
        sys.exit(main(*args))
    raise SystemExit("使い方: python record_cv_expansion_aggregate.py <展開の結果フォルダ> <台帳の sha256> <採点の結果フォルダ>")
