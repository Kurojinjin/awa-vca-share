"""数値照合 N1〜N10 の正式の実行（参照計算法の改訂による新しい判定。docs/v_record_cv_design.md 第 4 版 8 節）。合成入力だけ。

N1（改訂後）：
    1. 基本参照：全対象列で Richardson 照合（jacobian_richardson_check）。主参照 R(h_main)、照合参照 R(h_main/2)。
       解析列と主参照、参照同士の両方が基準内なら「整合（基本参照）」。参照同士が基準内で解析列が基準外なら「解析列との不一致」（補完で救済しない）。
    2. 補完参照：基本参照で「数値参照未確定」の列だけに、固定した複素ステップ手順（complex_step_check、configs/complex_step_check.json の
       刻み・主参照・写しの一致基準）を当てる。写しの事前照合、解析列と複素主参照、複素刻み間の比較がすべて基準内なら「整合（補完参照）」。
    3. 基準は旧 N1 の n1（相対・絶対・小さい列の閾値）のまま。列ごとに刻みを選ばない。
    最終が整合でない列（不一致・補完でも未確定）が 1 つでもあれば、N1 の記録を保存して止める（N2〜N10 は実行しない）。
旧 N1（voltage_numeric_checks.py の h = 1e-6 の中心差分）は、この実行では使わない。旧 N1 の結果は過去の結果フォルダに残す。
N2〜N10：voltage_numeric_checks.py の関数をそのまま呼ぶ（同じ config、同じ合成入力）。

出力（新しい結果フォルダ）：checks.csv、n1_columns.csv（全列の基本参照と最終判定）、n1_complement_columns.csv・n1_complement_copy_match.csv
（補完の対象があれば）、n8_points.csv、REPORT.md、code_sha256.csv、environment.json。不合格・停止なら終了コード 1。
使い方：python formal_numeric_checks.py configs/formal_numeric_checks.json
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time

import pandas as pd

import complex_step_check as cs
import jacobian_richardson_check as jr
import voltage_numeric_checks as vnc
from awa_vca import data
from awa_vca.check_folder import run_folder

CODE_FILES = ["formal_numeric_checks.py", "jacobian_richardson_check.py", "complex_step_check.py", "voltage_numeric_checks.py",
              "awa_vca/passive_voltage.py", "awa_vca/voltage_amplification.py", "awa_vca/voltage_stability.py",
              "awa_vca/record_cv_objective.py", "awa_vca/voltage_fit.py"]
BASIC_CONSISTENT, COMPLEMENT_CONSISTENT = "整合（基本参照）", "整合（補完参照）"
LATER_STEPS = [("N2", vnc.n2_kappa_limit), ("N3", vnc.n3_x_scale), ("N4", vnc.n4_stability), ("N5", vnc.n5_nesting), ("N6", vnc.n6_base_state),
               ("N7a", vnc.n7a_ridge_vs_least_squares), ("N7b", vnc.n7b_residual_definition), ("N8", vnc.n8_fixed_points),
               ("N9", vnc.n9_equivalence), ("N10", vnc.n10_selection)]
KEYS = ["model", "beta", "point", "coordinate"]


# ---------------------------------------------------------------- N1：基本参照と補完参照
def complement_targets(basic: pd.DataFrame) -> list:
    """基本参照で数値参照未確定の列 [{model, point, coordinate, role}]（β をまとめて 1 つ）。"""
    unsettled = basic[basic["category"] == jr.REFERENCE_UNSETTLED][["model", "point", "coordinate"]].drop_duplicates()
    return [dict(model=r.model, point=r.point, coordinate=r.coordinate, role="補完：基本参照で数値参照未確定") for r in unsettled.itertuples()]


def complement(base: dict, syn: dict, cs_cfg: dict, targets: list) -> tuple:
    """補完参照（複素ステップ）。返り値 (写しの事前照合の表, 列の表)。写しが本体と一致しなければ CopyMismatchError。"""
    points = cs.target_points(dict(targets=targets), base, syn)
    match = pd.DataFrame([row for name, label, p, _ in points
                          for row in cs.match_rows(name, label, p, syn["x"], vnc.model_inputs(syn, name)[3]["scales"], base["n1"]["betas"], cs_cfg["copy_tol"])])
    if not match["passed"].all():
        return match, None
    columns = pd.DataFrame([row for name, label, p, coordinates in points
                            for row in cs.target_rows(name, label, p, coordinates, syn, base, cs_cfg["steps"], cs_cfg["h_main"])])
    return match, columns


def final_verdicts(basic: pd.DataFrame, complement_columns) -> pd.Series:
    """列ごとの最終判定。基本参照が整合 → 整合（基本参照）。基本参照で不一致 → 不一致（補完しない）。
    基本参照で未確定 → 補完の分類（整合なら 整合（補完参照）、他は「補完でも〜」）。"""
    verdicts = basic["category"].map({jr.CONSISTENT: BASIC_CONSISTENT, jr.ANALYTIC_MISMATCH: jr.ANALYTIC_MISMATCH, jr.REFERENCE_UNSETTLED: jr.REFERENCE_UNSETTLED})
    if complement_columns is None or len(complement_columns) == 0:
        return verdicts
    lookup = {tuple(r[k] for k in KEYS): r["category"] for r in complement_columns.to_dict("records")}
    for i in basic.index[basic["category"] == jr.REFERENCE_UNSETTLED]:
        category = lookup[tuple(basic.loc[i, k] for k in KEYS)]
        verdicts[i] = COMPLEMENT_CONSISTENT if category == jr.CONSISTENT else f"補完でも{category}"
    return verdicts


def n1_rows(table: pd.DataFrame, c: dict, h_main: float, cs_cfg: dict) -> list:
    """モデル × β の N1 の行。全列の最終判定が整合なら合格。"""
    rows = []
    for (model, beta), t in table.groupby(["model", "beta"], sort=False):
        counts = t["final"].value_counts()
        others = t[~t["final"].isin([BASIC_CONSISTENT, COMPLEMENT_CONSISTENT])]
        listed = "；".join(f"{r.point}:{r.coordinate}（{r.final}）" for r in others.itertuples()) or "なし"
        complemented = "；".join(f"{r.point}:{r.coordinate}" for r in t[t["final"] == COMPLEMENT_CONSISTENT].itertuples()) or "なし"
        measured = (f"列 {len(t)}。{BASIC_CONSISTENT} {int(counts.get(BASIC_CONSISTENT, 0))}、{COMPLEMENT_CONSISTENT} {int(counts.get(COMPLEMENT_CONSISTENT, 0))}"
                    f"（{complemented}）、整合でない列 {len(others)}（{listed}）。解析と主参照の相対誤差の最大 {t['analytic_rel_error'].max():.2e}、"
                    f"参照同士の相対誤差の最大 {t['reference_rel_error'].max():.2e}。摂動点が箱の外・定義域の外 "
                    f"{int((~t[[x for x in t.columns if x.startswith('in_box@')]].all(axis=1)).sum())}・{int((~t[[x for x in t.columns if x.startswith('in_domain@')]].all(axis=1)).sum())}")
        rows.append(vnc.row("N1", f"{model} 解析ヤコビ行列と数値参照（β={beta:g}、参照計算法の改訂による新しい判定）",
                            f"旧 N1 と同じ点 {t['point'].nunique()}。基本参照 R({h_main:g})・R({h_main / 2:g})（Richardson）、未確定の列だけ複素ステップ h={cs_cfg['steps']}（主 {cs_cfg['h_main']:g}）",
                            "全列で整合", f"相対 {c['rel_tol']:g}、‖主参照‖<{c['small_norm']:g} の列は絶対 {c['abs_tol']:g}（解析と主参照、参照同士の両方）",
                            measured, len(others) == 0))
    return rows


def run_n1(base: dict, syn: dict, cfg: dict, cs_cfg: dict) -> tuple:
    """返り値 (行, {表の名前: 表}, 停止か)。"""
    h_main = cfg["richardson_h_main"]
    basic = pd.concat([jr.model_table(base, syn, name, h_main) for name in ("D1", "D2")], ignore_index=True)
    targets = complement_targets(basic)
    tables = {}
    complement_columns = None
    if targets:
        match, complement_columns = complement(base, syn, cs_cfg, targets)
        tables["n1_complement_copy_match"] = match
        if complement_columns is None:
            basic["final"] = basic["category"].where(basic["category"] != jr.REFERENCE_UNSETTLED, "補完不能（写しが本体と不一致）")
            tables["n1_columns"] = basic
            return n1_rows(basic, base["n1"], h_main, cs_cfg), tables, True
        tables["n1_complement_columns"] = complement_columns
    basic["final"] = final_verdicts(basic, complement_columns)
    tables["n1_columns"] = basic
    rows = n1_rows(basic, base["n1"], h_main, cs_cfg)
    return rows, tables, any(r["合否"] != "合格" for r in rows)


# ---------------------------------------------------------------- 実行と保存
def run_all(base: dict, cfg: dict, cs_cfg: dict) -> tuple:
    """返り値 (行, 表, 所要時間, 合成入力, N1 で停止したか)。"""
    syn = vnc.build_synthetic(base)
    started = time.perf_counter()
    rows, tables, stopped = run_n1(base, syn, cfg, cs_cfg)
    seconds = {"N1": round(time.perf_counter() - started, 1)}
    if stopped:
        return rows, tables, seconds, syn, True
    for name, step in LATER_STEPS:
        started = time.perf_counter()
        output = step(base, syn)
        if isinstance(output, tuple):
            output, extra = output
            tables.update(extra)
        rows += output
        seconds[name] = round(time.perf_counter() - started, 1)
    return rows, tables, seconds, syn, False


def report_text(cfg: dict, cs_cfg: dict, base: dict, rows: list, seconds: dict, stopped: bool) -> str:
    n = {verdict: sum(r["合否"] == verdict for r in rows) for verdict in ("合格", "不合格", "記録のみ")}
    lines = ["# 数値照合 N1〜N10（参照計算法の改訂による新しい判定、合成入力）", "",
             "実データは読まない。設計は docs/v_record_cv_design.md 第 4 版 8 節。本体コード・モデル式・解析ヤコビ行列は変えていない。",
             "旧 N1（h = 1e-6 の中心差分）の不合格の結果は `results/2026-11-22/voltage_numeric_checks/`（081524・082028・162807）に残す。この実行の N1 は、改訂した参照計算法による新しい判定。", "",
             "## 条件",
             f"- N1 基本参照：全列で Richardson R({cfg['richardson_h_main']:g}) = (4D({cfg['richardson_h_main'] / 2:g}) − D({cfg['richardson_h_main']:g}))/3 と照合参照 R({cfg['richardson_h_main'] / 2:g})。",
             f"- N1 補完参照：基本参照で数値参照未確定の列だけ、複素ステップ（`{cfg['complex_config']}`：h = {cs_cfg['steps']}、主 {cs_cfg['h_main']:g}、写しの一致 {cs_cfg['copy_tol']:g}）。基本参照で不一致の列は補完しない。",
             f"- 基準：相対 {base['n1']['rel_tol']:g}、‖主参照‖ < {base['n1']['small_norm']:g} の列は絶対 {base['n1']['abs_tol']:g}。列ごとに刻みを選ばない。",
             f"- N2〜N10：voltage_numeric_checks.py の関数（`{cfg['base_config']}`）。",
             f"- 所要時間（秒）：{seconds}。", "",
             "## 結果", ("**N1 で停止した（N2〜N10 は実行していない）。**" if stopped else ""),
             f"合格 {n['合格']}、不合格 {n['不合格']}、記録のみ {n['記録のみ']}（全 {len(rows)} 行）。", "",
             "| id | 項目 | 基準 | 実測値 | 合否 |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['項目']} | {r['基準']} | {r['実測値']} | {r['合否']} |".replace("\n", " ") for r in rows]
    lines += ["", "## 何を支持し、何を支持しないか",
              "- 合格した項目は、この合成入力・この点の集合で、実装が設計草案の式どおりであることを支持する。実データでの収束・時間・予測の良さは支持しない。",
              "- N1 の補完参照は診断用の写し（complex_step_check.py）の微分で、写しが実数の入力で本体と一致すること（事前照合）が前提。",
              "- 点の集合は有限で、全ての範囲の点での正しさは保証しない。"]
    return "\n".join(lines) + "\n"


def save(folder: str, paths: list, cfg: dict, cs_cfg: dict, base: dict, rows: list, tables: dict, seconds: dict, stopped: bool) -> None:
    pd.DataFrame(rows).to_csv(os.path.join(folder, "checks.csv"), index=False)
    for name, table in tables.items():
        table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
    with open(os.path.join(folder, "REPORT.md"), "w") as f:
        f.write(report_text(cfg, cs_cfg, base, rows, seconds, stopped))
    files = CODE_FILES + paths
    pd.DataFrame(dict(file=files, sha256=[data.file_sha256(path) for path in files])).to_csv(os.path.join(folder, "code_sha256.csv"), index=False)
    with open(os.path.join(folder, "environment.json"), "w") as f:
        json.dump(vnc.environment(seconds), f, indent=1, ensure_ascii=False)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main(config_path: str) -> int:
    cfg = load_json(config_path)
    base, cs_cfg = load_json(cfg["base_config"]), load_json(cfg["complex_config"])
    with run_folder("formal_numeric_checks", "数値照合 N1〜N10（参照計算法の改訂による新しい判定）") as folder:
        rows, tables, seconds, _, stopped = run_all(base, cfg, cs_cfg)
        save(folder, [config_path, cfg["base_config"], cfg["complex_config"]], cfg, cs_cfg, base, rows, tables, seconds, stopped)
        print(folder)
    return 1 if stopped or any(r["合否"] == "不合格" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
