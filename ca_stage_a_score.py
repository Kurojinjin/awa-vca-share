"""段階 A の採点の段（docs/ca_stage_a_scope.md 3 節、docs/ca_record_cv_plan_v4_appendix_d.md D2〜D4・D6）。

凍結の段（ca_stage_a.py）が作った予測を、外側評価の 16 記録の Ca の濃度別平均で採点する。
外側評価の Ca を読む前に、凍結の台帳の sha256（引数・freeze_sha256.txt・frozen/ の全ファイル・予測ファイルの一覧・採点の段のコード・計画書・設定）を照合する。
1 つでも違えば止まり、外側評価の Ca は読まない。
採点：主指標 J_Ca（窓 W = 200〜599）、副指標（1 濃度ずつ除いた 5 通り、全区間の窓、非正規化の MSE、刺激中・刺激後、探索的な J_Ca^{-9}）、参照との差、ノイズの床、
分類（直接 − ゲートつきの対だけ）、一致、診断の腕、境界解・σ の下限解・未達・β が格子の端の数、多重性。
使い方：python ca_stage_a_score.py configs/ca_stage_a.json results/YYYY-MM-DD/ca_stage_a/HHMMSS <凍結の台帳の sha256>
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

from awa_vca import ca_prior_sensitivity as cps
from awa_vca import ca_stage_a_inputs as inp
from awa_vca import ca_stage_a_scoring as sc
from awa_vca import data
from awa_vca import record_cv_data as rd
from awa_vca.check_folder import run_folder

RUN_NAME = "ca_stage_a"
PURPOSE = "Ca 計画の段階 A：採点の段（凍結の台帳の照合の後、外側評価の Ca の濃度別平均で採点し、分類・一致・報告を作る）"
SENTENCE_OLD_RULE = "第 3.4 版の規則のままなら、段階 A は開かない（計画書 15 節）。"
POWER_NOTE = ("合成での検出力（腕 A、直接 − ゲートつき）：直接 → ゲートつきが 0.90（18/20）、ゲートつき → 直接が 0.80（16/20、閾値ちょうど）。"
              "ゲートつき → 直接の 16/20 の Clopper–Pearson 両側 95 % 区間は 0.563〜0.943 で、「検出力なし」の側も含む（付録 D1）。")
CEILING_NOTE = ("天井の注記：線形・ゲートつきが真で直接 Ca を当てた合成では、真の候補が勝つ fold の割合は雑音の倍率によらず約 0.78 で止まった（J_直接 / J_真 の中央値は約 1.1〜1.2）。"
                "n_前 の大小（16 と 18 など）は読まない。「15/20 以上」に当たったかどうかだけを読む（付録 D1・D4）。")
THRESHOLD_TABLE = """| 行 | 閾値 0.75 | 閾値 0.80（規則） | 閾値 0.85 |
|---|---|---|---|
| 主（雑音 × 1） | 直接 − ゲートつき、直接 − 線形 | 直接 − ゲートつき | なし |
| 雑音 × 0.5（0.80） | — | なし | — |
| 雑音 × 1.5（0.80） | — | なし（直接 → ゲートつきは 0.15） | — |
| 別の真の点（0.80） | — | なし | — |"""
OBSERVATION_SENTENCE = ("モデル V の腕では{x}、観測 V を入れた条件付きの再現では逆だった。観測 V と V̂ の違い（V̂ の予測の誤差、刺激前の揺れ、4.5 Hz を含む成分、記録の雑音）が、"
                        "Ca の変換の比較に影響しうる。どの違いが効いたかは、この比較では分けられない。")
PERTURBATION_CHANGED = ("V̂ を{kind}で人為的に変えると対の向きが変わった（摂動の大きさは腕の間の V̂ の差の {x:.2f} 倍）。"
                        "腕の間で向きが同じであることは、V̂ の違いに対して向きが変わりえない、という意味ではない。")
PERTURBATION_KEPT = ("V̂ を{kind}で人為的に変えても対の向きは変わらなかった（摂動の大きさは腕の間の V̂ の差の {x:.2f} 倍）。"
                     "この大きさまでの V̂ の違いに対して向きが保たれた、とまでは言える。")
ARMS_NOTE = ("モデル V の腕は A（主）・B・C・D1・D2（感度）。C は付録 E（2026-11-30、外側評価の Ca を読む前）で足した。"
             "V の検証で比べた E は入れていない（理由は計画書に記載なし）。8.2 節の一致は 5 腕で判定するので、4 腕のときより定義上当たりにくい。")
DEVIATION_SENTENCE = ("計画からの逸脱：内側 V̂ の学び直しと、その感度（外側の凍結 V̂ を内側で使う版）は実装しなかった（利用者の決定）。理由：内側で選ぶのは直接 Ca の β だけで、これは V̂ に依らない。"
                      "限界：上流の点 h と D の動態が、外側学習 48 の V で選ばれていること。")


# ================================================================ 外側評価の Ca を読む前の照合
def check_freeze(config: dict, config_path: str, folder: str, manifest_sha256: str) -> dict:
    """凍結の台帳を照合する。manifest の sha256（引数）・freeze_sha256.txt・frozen/ の全ファイルの sha256・ファイルの増減・予測ファイルの一覧の sha256・
    採点の段のコードの sha256・計画書（付録 D を含む）・設定の sha256。1 つでも違えば止まる（外側評価の Ca はまだ読んでいない）。返り値：manifest。"""
    if not re.fullmatch("[0-9a-f]{64}", manifest_sha256):
        raise ValueError(f"凍結の台帳の sha256 が不正: {manifest_sha256!r}")
    path = os.path.join(folder, "freeze_manifest.json")
    if data.file_sha256(path) != manifest_sha256:
        raise ValueError("freeze_manifest.json の sha256 が引数と違う")
    with open(os.path.join(folder, "freeze_sha256.txt")) as f:
        if f.read().strip() != manifest_sha256:
            raise ValueError("freeze_sha256.txt が引数と違う")
    with open(path) as f:
        manifest = json.load(f)
    if inp.frozen_listing(folder) != manifest["files"]:
        raise ValueError("frozen/ のファイルが、台帳の記録（ファイルの増減・sha256）と違う")
    predictions = {name: sha for name, sha in manifest["files"].items() if name.startswith(os.path.join("frozen", "predictions"))}
    if inp.listing_sha256(predictions) != manifest["predictions_listing_sha256"] or len(predictions) != len(inp.FOLDS):
        raise ValueError("予測ファイルの一覧の sha256 か、ファイルの数（20）が台帳と違う")
    if "ca_stage_a_score.py" not in manifest["scoring_code"] or any(data.file_sha256(p) != sha for p, sha in manifest["scoring_code"].items()):
        raise ValueError("採点の段のコードの sha256 が、台帳の記録と違う")
    if inp.plan_record(config) != manifest["plans"] or data.file_sha256(config_path) != manifest["config_sha256"]:
        raise ValueError("計画書か設定の sha256 が、台帳の記録と違う")
    return manifest


# ================================================================ 採点
def fold_denominators(frozen: str, split_set: int, outer_fold: int, concentrations: list) -> np.ndarray:
    """凍結した d_c^T (C,)（外側学習 48 の Ca から作ったもの。frozen/denominators.csv の outer）。"""
    table = pd.read_csv(os.path.join(frozen, "denominators.csv"))
    chosen = table[(table.split_set == split_set) & (table.outer_fold == outer_fold) & (table.scope == "outer")].set_index("concentration")
    return chosen.loc[concentrations].d.to_numpy(float)


def score_fold(config: dict, folder: str, pairs: pd.DataFrame, splits: pd.DataFrame, split_set: int, outer_fold: int) -> dict:
    """1 fold：外側評価の Ca を読み（ここが最初）、凍結した全ての予測を採点する。返り値：fold の行、濃度ごとの行、読んだ列。"""
    concentrations = config["log10_concentrations"]
    target = sc.read_evaluation(pairs, rd.select_split(splits, split_set, outer_fold), concentrations)
    d = fold_denominators(os.path.join(folder, "frozen"), split_set, outer_fold, concentrations)
    key = dict(split_set=split_set, outer_fold=outer_fold)
    folds, by_concentration = [], []
    with np.load(os.path.join(folder, "frozen", "predictions", f"{split_set}-{outer_fold}.npz")) as z:
        for name in z.files:
            fold_row, rows = sc.score_rows(name, z[name], target, d, concentrations)
            folds.append(dict(key, **fold_row))
            by_concentration += [dict(key, **r) for r in rows]
    return dict(folds=folds, by_concentration=by_concentration, columns=target["columns"])


def perturbation_ratios(frozen: str, config: dict) -> dict:
    """摂動の大きさ / 腕の間の V̂ の差（RMS_W/d_c^T の fold・濃度をまとめた中央値の比）。{摂動の腕: x}。"""
    size = pd.read_csv(os.path.join(frozen, "perturbation_size.csv"))
    differences = pd.read_csv(os.path.join(frozen, "arm_differences.csv"))
    return {arm: float(group.rms_over_d.median() / differences.rms_over_d.median()) for arm, group in size.groupby("arm")}


# ================================================================ 報告
def claim_line(a: pd.Series, indefinite: bool) -> str:
    """腕 A の主張の文型（付録 D2）。不定のときは、第 3.5 版 8.1 節のとおり「不定」と並べて書く。"""
    sentence = (f"Fig1D の N2 の 64 記録・5 濃度、記録単位の入れ子 CV（20 fold、行列 seed 1 個）で、腕 A では、直接 Ca とゲートつきの取り置いた濃度別平均 Ca の誤差の差は"
                f"「{sc.LABEL_TEXT[a.label]}」だった。合成での検出力は、この対で 0.90・0.80（閾値ちょうど）だった。")
    return sentence + ("ただし、主の代表解と σ の入れ替えの感度で分類が変わるので「不定」と並べて書く。" if indefinite else "")


def diagnostic_lines(classification: pd.DataFrame, ratios: dict) -> list:
    """診断の腕（観測 V・摂動）：分類を主の腕 A と並べ、第 3.5 版 8.2 節の事前の文を、当てはまるものだけ書く。判定には使わない。"""
    main = classification[classification.row == "main"].set_index("arm")
    base = main.loc["A"].label
    lines = []
    for arm in ("obs_mean", "obs_records"):
        if arm in main.index and {base, main.loc[arm].label} == {cps.FRONT_LOWER, cps.BACK_LOWER}:
            lines.append(f"- {arm}：" + OBSERVATION_SENTENCE.format(x=f"「{sc.LABEL_TEXT[base]}」"))
    for arm, x in ratios.items():
        kind = "振幅" if "amp" in arm else "時間"
        template = PERTURBATION_CHANGED if main.loc[arm].label != base else PERTURBATION_KEPT
        lines.append(f"- {arm}：" + template.format(kind=kind, x=x))
    return lines or ["- 観測 V の腕で向きが逆になった・摂動で向きが変わった、のどちらにも事前の文を当てる場合は無かった。"]


def weaker_lines(reference: pd.DataFrame) -> list:
    """8.3 節：腕 A・主の行で、直接 Ca・参照より誤差が大きい結果（20 fold の平均 J で比べる）を、事前の文で書く。"""
    a = reference[reference.arm == "A"]
    lines = []
    mean_j = a.drop_duplicates("candidate").set_index("candidate").mean_j
    for candidate in ("linear", "gated"):
        if mean_j[candidate] > mean_j["direct"]:
            lines.append(f"- {candidate}：V を経由する変換は、この条件では直接 Ca より誤差が大きかった（平均 J：{mean_j[candidate]:.3g} 対 {mean_j['direct']:.3g}）。V の段が不要とは書かない。")
    for row in a.itertuples():
        if row.mean_delta > 0 and row.candidate in ("direct", "linear", "gated"):
            name = "学習平均" if row.reference == "train_mean" else "予測 0"
            lines.append(f"- Ca 候補 {row.candidate} は、この条件では参照 {name} より誤差が大きかった（平均 ΔJ = {row.mean_delta:.3g}）。参照は変換ではないので、「変換より」とは書かない。")
    return lines or ["- 直接・線形・ゲートつきのいずれも、腕 A の主の行で、学習平均・予測 0 より平均 J が大きいことは無かった。"]


def report_text(config: dict, manifest_sha: str, t: dict, ratios: dict, manifest_deviations: list) -> str:
    """REPORT.md の本文。結果がどちらでも、同じ構成と同じ詳しさで書く（第 4.0 版 0.2 節）。t = 表の辞書。"""
    cl, md = t["classification"], sc.markdown_table
    main_a = cl[(cl.row == "main") & (cl.arm == "A")].iloc[0]
    indefinite = bool(t["indefinite"].set_index("arm").loc["A"].indefinite)
    model = cl[(cl.row == "main") & cl.arm.isin(sc.MODEL_ARMS)]
    diagnostic = cl[(cl.row == "main") & ~cl.arm.isin(sc.MODEL_ARMS)]
    columns = ["arm", "label", "n_front", "n_back", "mean_delta", "sets_front", "sets_back", "margin_front", "margin_back", "relative_delta"]
    agreement = t["agreement"]
    classified = int(model.shape[0])
    directional = int((model.label != cps.NO_DIRECTION).sum())
    lines = [
        "# 段階 A：採点の段", "",
        f"- {SENTENCE_OLD_RULE}",
        f"- 凍結の台帳の sha256 `{manifest_sha}` を照合してから、外側評価の 16 記録の Ca を読んだ（20 fold、各 fold の 180〜199 の平均が 1 から 10⁻³ 以内であることを確認）。設定：configs/ca_stage_a.json。",
        f"- {DEVIATION_SENTENCE}",
        *[f"- 計画からの逸脱：{d['item']}。理由：{d['reason']}。限界：{d['limit']}。" for d in manifest_deviations[1:]], "",
        "## 分類（腕 A、主：直接 − ゲートつき。第 3.5 版 8.1 節、閾値 15/20・平均差・4/5 セットは変えない）",
        f"- {claim_line(main_a, indefinite)}",
        f"- {sc.SENTENCES[main_a.label]}",
        f"- {CEILING_NOTE}", f"- {POWER_NOTE}", f"- {SENTENCE_OLD_RULE}", "",
        "閾値と感度の行の表（付録 D1。閾値は結果を見て動かさない）", THRESHOLD_TABLE, "",
        "腕 A の分類（主の行）と、閾値からの余裕（n_前 − 15 など）・ΔJ の相対の大きさ（平均 ΔJ / 直接 Ca の J の中央値）",
        md(model[model.arm == "A"][columns]), "",
        "## 他の腕（B・C・D1・D2）：検出力を確かめていない（付録 D3・E）。一致は表に並べるだけで、主張の根拠にしない",
        f"- {ARMS_NOTE}",
        md(model[model.arm != "A"][columns]), "",
        "一致（第 3.5 版 8.2 節の 3 区分）と、濃度を 1 つずつ除いた 5 通り（J_Ca^{-9} = j_without_-9 は探索的な指標。除いた濃度ごとに主と区分が変わるかを併記）", md(agreement), "",
        "補助の数：腕 A と他の腕で、fold ごとの ΔJ の符号が一致する fold の数", md(t["sign_agreement"]), "",
        "## 診断の腕（観測 V・摂動。判定には使わない）", md(diagnostic[columns]), "", *diagnostic_lines(cl, ratios), "",
        "## 他の対：ΔJ_Ca の数値だけ。検出力が不足のため分類しない（付録 D2）", "- 全ての行・腕・対の数値は delta_numbers.csv。主の行・腕 A：",
        md(t["delta_numbers"][(t["delta_numbers"].row == "main") & (t["delta_numbers"].arm == "A")]), "",
        "## 感度の行（判定・分類・一致には使わない）：直接 − ゲートつきの分類を、主と同じ表に並べる",
        md(cl[(cl.arm == "A") & (cl.row != "main")][["row", "role"] + columns[1:]]), "",
        f"- 「不定」の判定（主の行と σ の入れ替えの行で分類が変わる対）：\n{md(t['indefinite'])}",
        "- 固定の行は、識別されない係数を座標の中央に固定した版で、固定した版の検出力は確かめていない（付録 D5）。全係数が識別されない候補・fold は固定せず、主と同じ。"
        "係数の値は機構として読まない（ゲートつきの τ_C は 20/20 fold、線形の τ_C は 15/20 fold で識別されない）。", "",
        "## 参照（予測 0・学習平均）との差と、帰無より弱い結果（第 3.5 版 8.3 節）。exp・線形の整流版（linear_relu）は感度で、主表に載せない", md(t["reference"][t["reference"].arm == "A"]), "", *weaker_lines(t["reference"]),
        "",
        "## 濃度別のノイズの床（評価側の σ²_c(E)/n_c^E）。差がノイズの床以内の濃度・fold は「区別できない」", md(t["noise_floor"][t["noise_floor"].arm == "A"]), "",
        "## 当てはめの記録（未達のみ・継続・境界解・σ の下限解の数。n は fold の数。主の行・腕 A）", md(t["adoption"][(t["adoption"].row == "main") & (t["adoption"].arm == "A")]), "",
        "## 直接 Ca の β が格子の端（10⁻¹² か 10⁵）の fold の数（腕ごと。格子は広げない）", md(t["grid_end"][t["grid_end"].row == "main"]), "",
        "## 多重性（数えるだけ。補正しない）",
        f"- 分類した対（対 × モデル V の腕）：{classified}（直接 − ゲートつき × {classified} 腕）。そのうち「前者が低い／後者が低い」に当たった数：{directional}。"
        f"診断の腕を含めると {int(cl[cl.row == 'main'].shape[0])} のうち {int((cl[cl.row == 'main'].label != cps.NO_DIRECTION).sum())}。",
        "- 段階 0.5：調べた対と方向 3 対 × 2 方向 = 6（腕 A）、「検出力あり」の対 1。", "",
        "## 限界（付録 D7・D5）",
        "- 誤指定：どの候補も真でない場合の分類の振る舞いは確かめていない。合成の雑音と外側評価の残差の比較は、規則上行わなかった。検出力は楽観的な見積もりである。",
        "- 結果を見た後の規則：段階 A を開く規則は、第 3.4 版の結果を見た後に決めた（第 4.0 版 0 節）。",
        "- 行列 seed は 1 個で、腕の間で上流の偶然を共有している。20 fold は同じ 64 記録の反復分割で、独立ではない。観測 V・摂動の腕の θ_g は、モデルの腕の範囲で決めた境界のまま使った。",
        "- 分類は直接 − ゲートつきの対だけ。ゲートの機構の支持・V を経由する段の要否は、この結果から書かない。", ""]
    return "\n".join(lines)


def score_and_report(config: dict, manifest: dict, manifest_sha256: str, folder: str, pairs: pd.DataFrame, splits: pd.DataFrame, out: str) -> None:
    """外側評価の Ca を読んで 20 fold を採点し（ここが最初の読み込み）、表と REPORT.md を out に書く。"""
    folds = [score_fold(config, folder, pairs, splits, s, f) for s, f in inp.FOLDS]
    scores = pd.DataFrame([row for r in folds for row in r["folds"]])
    by_concentration = pd.DataFrame([row for r in folds for row in r["by_concentration"]])
    fits = pd.read_csv(os.path.join(folder, "frozen", "fits.csv"))
    classification = sc.classification_rows(scores, config)
    tables = dict(scores=scores, scores_by_concentration=by_concentration, classification=classification, indefinite=sc.indefinite_rows(classification),
                  delta_numbers=sc.delta_rows(scores, config), agreement=sc.agreement_rows(scores, config),
                  sign_agreement=sc.sign_agreement_rows(scores, config, config["pairs"]["classified"][0]), reference=sc.reference_rows(scores, config),
                  noise_floor=sc.noise_floor_rows(by_concentration, config), adoption=sc.adoption_rows(fits), grid_end=sc.grid_end_rows(fits, config))
    for name, frame in tables.items():
        frame.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(dict(freeze_folder=folder, freeze_manifest_sha256=manifest_sha256, plans=manifest["plans"], scoring_code=manifest["scoring_code"],
                       config_sha256=manifest["config_sha256"], git=manifest["git"], deviations=manifest["deviations"],
                       eval_calcium_columns_read={f"{s}-{f_}": r["columns"] for (s, f_), r in zip(inp.FOLDS, folds)}), f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "REPORT.md"), "w") as f:
        f.write(report_text(config, manifest_sha256, tables, perturbation_ratios(os.path.join(folder, "frozen"), config), manifest["deviations"]))


def run_score(config: dict, config_path: str, folder: str, manifest_sha256: str) -> None:
    """凍結の台帳の照合（外側評価の Ca を読む前）→ 新しい結果フォルダで採点 → 表・REPORT.md。"""
    manifest = check_freeze(config, config_path, folder, manifest_sha256)
    pairs = rd.pair_table(config["recordings"])
    splits = rd.load_splits(os.path.join(config["record_cv"]["folder"], "splits.csv"))
    with run_folder(RUN_NAME, PURPOSE) as out:
        print(out, flush=True)
        score_and_report(config, manifest, manifest_sha256, folder, pairs, splits, out)
        print(f"採点を終えた: {out}")


def main(argv: list) -> int:
    if len(argv) != 4:
        raise ValueError("使い方: python ca_stage_a_score.py <設定> <凍結の結果フォルダ> <凍結の台帳の sha256>")
    with open(argv[1]) as f:
        config = json.load(f)
    run_score(config, argv[1], argv[2], argv[3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
