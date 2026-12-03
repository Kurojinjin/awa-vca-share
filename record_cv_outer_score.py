"""記録単位 CV の限定実験（分割セット 1・外側 fold 1）：外側の採点（第 2 段）。docs/v_record_cv_outer_plan.md、docs/v_record_cv_design.md（第 5 版）4.1・4.4・4.5・4.6 節。
第 1 段（record_cv_outer_refit.py）で凍結した予測 ŷ_c (5, 600) を、外側評価 E の 16 ペアの V の列から作る濃度別平均で採点する。

引数：config、第 1 段の結果フォルダ、凍結の manifest（freeze_manifest.json）の sha256。
外側評価の列を読む前に、manifest の sha256（引数）・freeze_sha256.txt・manifest に記録した frozen/ の全ファイルの sha256・frozen/ にファイルが増えていないこと・
config の selection と科学的な仕様が manifest の記録と同じことを確かめる。1 つでも違えば止まり、評価の列は読まない。
E から作るのは ȳ_c^E (5, 600) と σ²_c(E) (5,) だけ。分母 d_c・尺度 a_c・a_floor・平均予測・係数は、凍結した T_out のものを使う（E から作らない）。

採点：主 J_out = (1/5) Σ_c Q_c、Q_c = M_c/d_c²、M_c = (1/|W|) Σ_{t∈W} (ŷ_c − ȳ_c^E)²（設計 4.1・4.4 節）。併記：非正規化 MSE、N_c = √M_c/d_c とその平均、
M_c^rec = M_c + σ²_c、π_c = Q_c/Σ Q、刺激中（200〜399）・刺激後（400〜599）の M_c。感度（4.5 節。同じ予測の採点し直し。選択には使わない）：S_raw・S_half・S_double・S_common。
主比較で採点するのは、主の代表解のラベルが最適化解か特殊解のモデルだけ。他は「採点不能」と、ラベルと理由を残す（次点・感度の代表解に切り替えない）。
感度の代表解（D1_sens・D2_sens）は、有効な代表解があれば別の行として採点する。

出力：config.json、meta.json、code_sha256.csv、data_separation.json、scores.csv（モデル × 濃度）、summary.csv・summary.json（モデルごと）、REPORT.md。
使い方：python record_cv_outer_score.py configs/record_cv_outer.json results/YYYY-MM-DD/record_cv_outer_refit/HHMMSS <manifest の sha256>
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys

import numpy as np
import pandas as pd

import record_cv_inner as ri
import record_cv_timing as rt
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_outer as rco
from awa_vca import record_cv_scoring as rs
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の外側の採点（凍結した予測を外側評価 16 ペアの濃度別平均で採点する）"
CODE_FILES = ["record_cv_outer_score.py", "record_cv_inner.py", "record_cv_timing.py", "awa_vca/record_cv_outer.py",
              "awa_vca/record_cv_data.py", "awa_vca/record_cv_scoring.py", "awa_vca/record_cv_objective.py", "awa_vca/data.py", "v_metrics.py"]
SCALE_LABELS = dict(raw="S_raw", half="S_half", double="S_double", common="S_common")


# ================================================================ 評価の列を読む前の検査
def check_freeze(refit_folder: str, manifest_sha256: str, cfg: dict) -> dict:
    """凍結の manifest の sha256（引数）・freeze_sha256.txt・frozen/ の全ファイルの sha256・ファイルの増減・config の selection と科学的な仕様を確かめる。返り値：manifest。"""
    if len(manifest_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in manifest_sha256):
        raise ValueError(f"凍結の manifest の sha256 が不正: {manifest_sha256!r}")
    path = os.path.join(refit_folder, "freeze_manifest.json")
    if not os.path.exists(path):
        raise ValueError(f"凍結の manifest が無い（第 1 段が凍結していない）: {path}")
    if data.file_sha256(path) != manifest_sha256:
        raise ValueError("freeze_manifest.json の sha256 が引数と違う")
    with open(os.path.join(refit_folder, "freeze_sha256.txt")) as f:
        if f.read().strip() != manifest_sha256:
            raise ValueError("freeze_sha256.txt が引数と違う")
    manifest = ri.read_json(path)
    changed = [name for name, sha in manifest["files"].items() if data.file_sha256(os.path.join(refit_folder, name)) != sha]
    if changed:
        raise ValueError(f"凍結のファイルが manifest の記録と違う: {changed}")
    listed = {f"frozen/{name}" for name in os.listdir(os.path.join(refit_folder, "frozen"))}
    if listed != set(manifest["files"]):
        raise ValueError(f"frozen/ のファイルが manifest と違う: {sorted(listed ^ set(manifest['files']))}")
    if manifest["selection"] != cfg["selection"] or manifest["config_scientific_sha256"] != ri.digest(ri.scientific_config(cfg)):
        raise ValueError("config の selection か科学的な仕様が、凍結の manifest の記録と違う")
    return manifest


# ================================================================ 外側評価 E（凍結の検査の後だけ）
def read_evaluation(cfg: dict, manifest: dict) -> dict:
    """外側評価 16 ペアの V の列だけを読み（rd.read_voltage、allowed = 外側評価の ids、forbidden = 外側学習の ids）、ȳ_c^E (5, 600)・σ²_c(E) (5,)・n_c^E を作る。
    manifest に記録した第 1 段が読んだ 48 ペアと、評価の 16 ペアが重ならないことも確かめる。"""
    pairs = rd.pair_table(cfg["recordings"])
    split = rd.select_split(rd.load_splits(ri.record_cv_paths(cfg)["splits"]), cfg["split"]["split_set"], cfg["split"]["outer_fold"])
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    train = sorted(split[split.role == rd.OUTER_TRAIN].pair_id)
    if len(evaluation) != 16 or sorted(manifest["read"]["ids"]) != train or set(manifest["read"]["ids"]) & set(evaluation):
        raise ValueError("外側評価が 16 ペアでないか、第 1 段が読んだ 48 ペアと食い違う")
    records, log10_c, columns = rd.read_voltage(pairs, evaluation, evaluation, train)
    concentrations = cfg["log10_concentrations"]
    mean = rs.concentration_means(records, log10_c, concentrations)
    return dict(ids=evaluation, columns=columns, mean=mean, sigma2=rs.within_variance(records, log10_c, concentrations, mean),
                n=np.array([int(np.sum(log10_c == c)) for c in concentrations]))


# ================================================================ 採点
def score_models(table: dict, predictions: dict, scales: dict, target: dict) -> dict:
    """models.json の scoreable なモデルだけ採点する（{モデル: rco.score_prediction の返り値}）。採点不能のモデルは含めない（次点に切り替えない）。"""
    return {model: rco.score_prediction(predictions[row["prediction"]], scales, target["mean"], target["sigma2"]) for model, row in table.items() if row["scoreable"]}


def score_rows(scores: dict, table: dict, scales: dict, target: dict, concentrations: list) -> list:
    """scores.csv の行（モデル × 濃度）。q_raw・q_half・q_double・q_common は感度の尺度での M_c/d²（設計 4.5 節）。"""
    rows = []
    for model, s in scores.items():
        for i, c in enumerate(concentrations):
            rows.append(dict(model=model, role=table[model]["role"], log10_concentration=c, n_eval=int(target["n"][i]), d=float(scales["d"][i]), m=float(s["m"][i]),
                             q=float(s["q"][i]), n=float(s["n"][i]), m_rec=float(s["m_rec"][i]), sigma2=float(target["sigma2"][i]), pi=float(s["pi"][i]),
                             m_stim=float(s["m_stim"][i]), m_post=float(s["m_post"][i]), **{f"q_{k}": float(s["sens_q"][k][i]) for k in rco.SCALE_NAMES}))
    return rows


def summary_rows(scores: dict, table: dict) -> list:
    """モデルごとの要約（表の順）。採点不能のモデルは status = 採点不能、ラベルと理由を残し、数値は空。"""
    rows = []
    for model, row in table.items():
        base = dict(model=model, role=row["role"], status="採点" if row["scoreable"] else "採点不能", reason=row["reason"], label=row.get("label"),
                    representative=row.get("representative"), sensitivity_representative=row.get("sensitivity_representative"))
        if model in scores:
            s = scores[model]
            base.update(j_out=s["j_out"], mse=float(np.mean(s["m"])), n_mean=float(np.mean(s["n"])), mse_rec=float(np.mean(s["m_rec"])),
                        m_stim=float(np.mean(s["m_stim"])), m_post=float(np.mean(s["m_post"])), **{f"j_{k}": s["sens_j"][k] for k in rco.SCALE_NAMES})
        rows.append(base)
    return rows


def report_text(cfg: dict, manifest_sha256: str, manifest: dict, summary: pd.DataFrame, target: dict, scales: dict) -> str:
    shown = summary.drop(columns=["reason", "representative", "sensitivity_representative"])
    unscored = summary[summary.status == "採点不能"]
    reasons = "\n".join(f"- {r.model}（ラベル {r.label}）：{r.reason}" for r in unscored.itertuples()) or "- 無し"
    return "\n".join([
        "# 記録単位 CV の外側の採点（第 2 段）", "",
        f"分割セット {cfg['split']['split_set']}・外側 fold {cfg['split']['outer_fold']}。第 1 段で凍結した予測（外側学習 48 ペアで学習）を、外側評価 16 ペアの濃度別平均で採点した。", "",
        "## 条件",
        f"- 凍結の manifest の sha256：{manifest_sha256}（引数と一致。manifest に記録した frozen/ の全ファイルの sha256 と一致してから、評価の列を読んだ）。",
        f"- selection.json の sha256：{manifest['selection']['sha256']}。φ* は内側の選択のまま（選び直しも、次点への切り替えも、外側の結果を見ての変更も無い）。",
        f"- 評価の記録数（濃度 {cfg['log10_concentrations']} の順）：{target['n'].tolist()}。読んだ列：評価の 16 ペアの V の列だけ（data_separation.json）。",
        f"- 分母 d_c（外側学習 48 ペアから。E から作っていない）：{[round(float(v), 6) for v in scales['d']]}。a_floor = {scales['a_floor']:.6g}。", "",
        "## 採点式（設計 `docs/v_record_cv_design.md` 第 5 版）",
        "- 4.1 節：M_c = (1/|W|) Σ_{t∈W} (ŷ_c − ȳ_c^E)²（W = フレーム 200〜599）、N_c = √M_c / d_c、M_c^rec = M_c + σ²_c(E)（σ²_c は予測に依らない）。",
        "- 4.2 節：d_c = max(a_c, a_floor)、a_c と a_floor は外側学習 48 ペアの濃度別平均から。",
        "- 4.4 節：主 J_out = (1/5) Σ_c Q_c、Q_c = M_c / d_c²。併記：非正規化 MSE (1/5) Σ M_c（= S_raw）、N の平均、π_c = Q_c / Σ Q、刺激中（200〜399）・刺激後（400〜599）の M_c。",
        "- 4.5 節（正規化の感度、同じ予測の採点し直し）：S_raw（d = 1）、S_half（max(a_c, 0.5 a_floor)）、S_double（max(a_c, 2 a_floor)）、S_common（√((1/5) Σ a_c²)）。尺度は全て外側学習から。選択には使わない。", "",
        "## 結果（summary.csv。濃度別は scores.csv）", "", rt.markdown_table(shown), "",
        "## 採点不能のモデルと理由（主の代表解が最適化解か特殊解でないモデル。次点・感度の代表解に切り替えない）", reasons, "",
        "## 主と感度の分離",
        "- 主：A・B・C・E・D1・D2。補助：A_aux・C_aux（A・C を D と同じ探索候補集合に制限した比較）。感度：D1_sens・D2_sens（感度の代表解 = R に有効・未達の終点を加えて選び直したもの）。参照：予測 0、外側学習の濃度別平均。",
        "- 主・補助・感度・参照は別の行で、混ぜた順位や平均はつくらない。D1_sens・D2_sens の φ* は内側で別に選ばれたもので、D1・D2 と同じとは限らない（summary.csv の model と models.json の φ）。", "",
        "## 何を支持し、何を支持しないか",
        "- 支持する：固定した推定手順（φ* の選択と外側学習での再学習）が、取り置いた 16 ペアの濃度別平均をどの程度再現したか。既存データでの取り置きで、未見データでの確認ではない（全記録は過去の解析で見ている）。",
        "- 支持しない：構造の一般的な優劣、他の分割セット・外側 fold・行列 seed での安定性（1 つの分割・1 つの行列 seed・上流 2 点の結果）、生物学的な機構との対応、個々の記録の予測。",
        "- 外側評価の記録は 16 ペアで、濃度ごとには 2〜4 ペア。個体 ID・測定日が無いので、同じ個体の記録が学習と評価に分かれうる。差の大きさと不確かさの評価は、この 1 つの分割だけではできない。",
        "- 結果を見て φ・モデル・分母の規則を変えない。変えた場合、この外側評価は独立な評価として扱わない。", ""])


# ================================================================ 入口
def main(config_path: str, refit_folder: str, manifest_sha256: str) -> int:
    cfg = ri.load_config(config_path)
    with run_folder("record_cv_outer_score", PURPOSE) as folder:
        print("結果フォルダ:", folder, flush=True)
        manifest = check_freeze(refit_folder, manifest_sha256, cfg)
        ri.check_record_cv(cfg)
        frozen = os.path.join(refit_folder, "frozen")
        table = ri.read_json(os.path.join(frozen, "models.json"))
        predictions = ri.read_npz(os.path.join(frozen, "predictions.npz"))
        scales = rco.train_from_arrays(ri.read_npz(os.path.join(frozen, "preprocessing.npz")), cfg["log10_concentrations"])["scales"]
        target = read_evaluation(cfg, manifest)
        scores = score_models(table, predictions, scales, target)
        ri.write_json(os.path.join(folder, "config.json"), cfg)
        meta = dict(config_path=config_path, refit_folder=refit_folder, manifest_sha256=manifest_sha256, code={f: data.file_sha256(f) for f in CODE_FILES})
        ri.write_json(os.path.join(folder, "meta.json"), meta)
        pd.DataFrame(dict(file=list(meta["code"]), sha256=list(meta["code"].values()))).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
        ri.write_json(os.path.join(folder, "data_separation.json"),
                      dict(read_for_scoring=dict(ids=target["ids"], columns=target["columns"]), read_by_refit=manifest["read"]["ids"],
                           id_overlap=sorted(set(target["ids"]) & set(manifest["read"]["ids"])), note="採点で読んだのは外側評価 16 ペアの V の列だけ"))
        pd.DataFrame(score_rows(scores, table, scales, target, cfg["log10_concentrations"])).to_csv(os.path.join(folder, "scores.csv"), index=False)
        summary = pd.DataFrame(summary_rows(scores, table))
        summary.to_csv(os.path.join(folder, "summary.csv"), index=False)
        ri.write_json(os.path.join(folder, "summary.json"), summary.astype(object).where(summary.notna(), None).to_dict(orient="records"))
        with open(os.path.join(folder, "REPORT.md"), "x") as f:
            f.write(report_text(cfg, manifest_sha256, manifest, summary, target, scales))
    print(folder)
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3:
        sys.exit(main(*args))
    raise SystemExit("使い方: python record_cv_outer_score.py <config> <第 1 段の結果フォルダ> <凍結の manifest の sha256>")
