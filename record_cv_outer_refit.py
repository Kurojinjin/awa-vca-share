"""記録単位 CV の限定実験（分割セット 1・外側 fold 1）：外側の再学習（第 1 段）。docs/v_record_cv_outer_plan.md、docs/v_record_cv_design.md（第 5 版）4.1〜4.6・7.1〜7.2 節。
内側で選んだ各モデルの φ*（selection.json）を、外側学習 T_out の 48 ペアだけで学習し直し、各モデルの予測 ŷ (5, 600) を作る。外側評価の 16 ペアの列は、どこでも読まない。採点は第 2 段。

実行の前に、selection.json の sha256（config に書いた完全な値）を読む前に照合し、data/record_cv の manifest の sha256・各ファイル・候補集合の再生成、
照合済みのモデル本体のコード（validated_code）、内側の結果フォルダの config.json（データ・候補・seed・採点・当てはめ・開始点が config と同じ値か）、
内側の実行のモデル本体・推定のコード（meta.json の awa_vca/ と v_metrics.py）が今と同じことを確かめる。違えば止まる。内側の結果フォルダの tasks/ は読まない。
φ は selection.json から読むだけ。選び直し・次点への切り替え・追加の開始点・評価回数の追加は無い。
内側選択が「選択不能」（内側の規則どおりに対象の φ が無い）のモデルは、そのモデルだけ「選択失敗」として frozen/models.json に記録し（scoreable = false）、再学習の作業を作らない。他のモデルは進める
（docs/v_record_cv_outer_plan.md 6 節、docs/v_record_cv_expansion_plan.md 7 節）。selection の欠損・破損・ハッシュ不一致、モデルの集合が期待と違う、φ が候補集合と合わない場合は、整合性の誤りとして止まる。

作業（plan.json、tasks/<作業 ID>/ に結果を書く）：
    ac:<モデル>（A・A_aux・C・C_aux のリッジ）、b（B）、e（E）、
    D は (h, β) ごとの連鎖：d_prep:h:b → d1_fit × 3 → d1_select、D2 または D2_sens がその (h, β) にあれば d2c_fit、d2ab_fit（D1 の代表解が最適化解か特殊解のときだけ作る）→ d2_select。
    D1 は D1 の φ、D1_sens は D1_sens の φ、D2・D2_sens は D2 の φ の連鎖（D2 の前提の D1 も D2 の φ で学習する）。同じ (h, β) の同じ作業だけを共有する。
    選択の作業（d1_select・d2_select）は、主の代表解（ラベルが最適化解か特殊解のときだけ予測を作る）と感度の代表解を別々に保存する。採点はしない。
    参照（予測 0、T_out の濃度別平均）は作業を作らず、凍結のときに T_out の尺度から作る。
上流の状態：内側と同じ（固定、h ごとに決定的）。状態の sha256 を作業ごとに残し、同じ h で一致しなければ「共有状態の不一致で停止」。

実行の仕組み：record_cv_inner.py の、作業の種類に依らない関数（入出力・依存の管理・共有状態の検査・時間の累計・進み具合・ワーカーの初期化）を import して使う（record_cv_inner.py・
record_cv_aggregate.py は変えない）。作業の本体・入力の識別・作業の実行・試行は、内側のものが内側の作業の一覧に固定されているので、このファイルに書く。

出力：config.json、meta.json、code_sha256.csv、environment.json、plan.json・plan.csv、prepared/（outer.npz、columns_read.json、data_separation.json、normalization_scales.csv）、
    tasks/、attempts.jsonl、progress.csv、tasks_attempt<n>.csv、shared_state_attempt<n>.json。
    全作業が完了し、共有状態が一致し、非有限値・異常終了が無いときだけ：frozen/（predictions.npz、coefficients.npz、preprocessing.npz、normalization_scales.csv、models.json、
    d_representatives.json）、freeze_manifest.json、freeze_sha256.txt、tasks.csv、REPORT.md。それ以外では凍結しない。
使い方：python record_cv_outer_refit.py configs/record_cv_outer.json
        python record_cv_outer_refit.py configs/record_cv_outer.json --resume results/YYYY-MM-DD/record_cv_outer_refit/HHMMSS
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"           # numpy を読み込む前に、スレッドを 1 つにする（spawn のワーカーも、この主のファイルを先に読み込む）
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import io
import json
import multiprocessing
import platform
import signal
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime

import numpy as np
import pandas as pd
import scipy
import threadpoolctl

import record_cv_aggregate as agg
import record_cv_inner as ri
import record_cv_timing as rt
from awa_vca import check_folder, data
from awa_vca import record_cv_data as rd
from awa_vca import record_cv_outer as rco
from awa_vca import record_cv_scoring as rs
from awa_vca import record_cv_tasks as rct
from awa_vca import voltage_fit as vf
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の外側の再学習（分割セット 1・外側 fold 1、内側で選んだ φ* を外側学習 48 ペアで学習し直す）"
CODE_FILES = ["record_cv_outer_refit.py", "record_cv_inner.py", "record_cv_aggregate.py", "record_cv_timing.py",
              "awa_vca/record_cv_outer.py", "awa_vca/record_cv_data.py", "awa_vca/record_cv_scoring.py", "awa_vca/record_cv_tasks.py",
              "awa_vca/passive_voltage.py", "awa_vca/voltage_amplification.py", "awa_vca/voltage_stability.py", "awa_vca/record_cv_objective.py",
              "awa_vca/voltage_fit.py", "awa_vca/single_reservoir.py", "awa_vca/reservoir.py", "awa_vca/delay_models.py", "awa_vca/data.py",
              "awa_vca/train.py", "awa_vca/check_folder.py", "v_metrics.py"]
SAME_AS_INNER = ("recordings", "validated_code", "record_cv", "split", "log10_concentrations", "sobol", "upstream", "candidates", "objective", "fit",
                 "d1_starts", "d2_starts")
CLOSED = ("A", "A_aux", "B", "C", "C_aux", "E")
D_MODELS = ("D1", "D1_sens", "D2", "D2_sens")
ROLES = dict(A="main", B="main", C="main", E="main", D1="main", D2="main", A_aux="aux", C_aux="aux", D1_sens="sens", D2_sens="sens",
             ref_zero="reference", ref_train_mean="reference")
MAIN_GRID = ("A", "B", "C", "E")                  # β の格子が beta_main のモデル。他（補助・D）は beta_d


# ================================================================ config・selection・内側の記録の検査
def read_selection(cfg: dict) -> dict:
    """selection.json を、完全な sha256（config の値）が一致するときだけ読む（読む前に照合する）。分割は config と同じでなければ止まる。"""
    path, sha = cfg["selection"]["path"], cfg["selection"]["sha256"]
    if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
        raise ValueError(f"config の selection の sha256 が未記入か不正: {sha!r}")
    if os.path.dirname(path) != cfg["inner_run"]:
        raise ValueError(f"selection の path が内側の結果フォルダの中にない: {path}、{cfg['inner_run']}")
    if data.file_sha256(path) != sha:
        raise ValueError("selection.json の sha256 が config の記録と違う")
    selection = ri.read_json(path)
    if selection["split"] != cfg["split"]:
        raise ValueError("selection.json の分割が config と違う")
    return selection


def check_inner(cfg: dict) -> None:
    """内側の結果フォルダの config.json（SAME_AS_INNER の値が同じか）と meta.json（モデル本体・推定のコードが今と同じか）、validated_code を確かめる。tasks/ は読まない。"""
    inner = ri.read_json(os.path.join(cfg["inner_run"], "config.json"))
    different = [k for k in SAME_AS_INNER if cfg[k] != inner[k]]
    if different:
        raise ValueError(f"config が内側の config.json と違う: {different}")
    saved = ri.read_json(os.path.join(cfg["inner_run"], "meta.json"))["code"]
    changed = [f for f, sha in saved.items() if (f.startswith("awa_vca/") or f == "v_metrics.py") and data.file_sha256(f) != sha]
    if changed:
        raise ValueError(f"内側の実行の後に、モデル本体・推定のコードが変わっている: {changed}")
    rt.check_validated_code(cfg["validated_code"])


def check_phi(model: str, entry: dict, cfg: dict, u: np.ndarray, u_b: np.ndarray) -> dict:
    """selection.json の φ* を、config の格子と候補集合の点に照らして確かめ、返す。「選択」のモデルだけを渡す。"""
    if entry["status"] != "選択":
        raise ValueError(f"{model}: 内側の選択が {entry['status']}")
    phi, c = entry["phi"], cfg["candidates"]
    if c["beta_main" if model in MAIN_GRID else "beta_d"][phi["beta_index"]] != phi["beta"]:
        raise ValueError(f"{model}: β が格子と違う: {phi}")
    if model in ("C", "C_aux") and c["g_v"][phi["tau_index"]] != phi["tau_v"]:
        raise ValueError(f"{model}: τ_v が格子と違う: {phi}")
    if model == "E":
        return phi
    names, points = (("alpha_s", "alpha_v", "input_scale", "inter_scale"), u_b) if model == "B" else (("alpha", "input_scale"), u)
    if [phi[n] for n in names] != points[phi["h"]].tolist():
        raise ValueError(f"{model}: 上流の点が候補集合の h = {phi['h']} と違う: {phi}")
    if model in D_MODELS and phi["h"] >= cfg["sobol"]["n_d_points"]:
        raise ValueError(f"{model}: h = {phi['h']} が U_D の外")
    return phi


def check_selection_models(selection: dict) -> None:
    """モデルの集合が CLOSED と D_MODELS（内側の agg.SELECTING）に一致し、各モデルの status が「選択」か「選択不能」であることを確かめる。違えば止める。"""
    if set(selection["models"]) != set(agg.SELECTING) or set(CLOSED + D_MODELS) != set(agg.SELECTING):
        raise ValueError(f"selection.json のモデルが期待と違う: {sorted(selection['models'])}")
    unknown = {m: e["status"] for m, e in selection["models"].items() if e["status"] not in ("選択", rs.NO_SELECTION)}
    if unknown:
        raise ValueError(f"selection.json の status が「選択」「選択不能」でない: {unknown}")


def phis_from_selection(selection: dict, cfg: dict, u: np.ndarray, u_b: np.ndarray) -> dict:
    """{モデル: φ*}（内側で「選択」したモデルだけ。CLOSED・D_MODELS の順）。"""
    check_selection_models(selection)
    return {model: check_phi(model, selection["models"][model], cfg, u, u_b) for model in CLOSED + D_MODELS if selection["models"][model]["status"] == "選択"}


def selection_failures(selection: dict) -> dict:
    """{モデル: 理由}（内側の選択が選択不能のモデル。内側の既存の規則だけで決まり、外側の情報は使わない）。"""
    check_selection_models(selection)
    return {model: f"選択失敗：内側の選択が選択不能（対象の φ が無い。{json.dumps(selection['models'][model]['reasons'], ensure_ascii=False)}）"
            for model in CLOSED + D_MODELS if selection["models"][model]["status"] == rs.NO_SELECTION}


def current_meta(config_path: str, cfg: dict) -> dict:
    """科学的な仕様・コード・入力（selection と内側の config・meta を含む）・ライブラリの版の記録（再開の照合に使う）。limit_seconds は記録するが照合しない。"""
    files = dict(recordings=cfg["recordings"], validated_code=cfg["validated_code"], selection=cfg["selection"]["path"],
                 inner_config=os.path.join(cfg["inner_run"], "config.json"), inner_meta=os.path.join(cfg["inner_run"], "meta.json"), **ri.record_cv_paths(cfg))
    inputs = {k: data.file_sha256(v) for k, v in files.items()}
    inputs["config_scientific"] = ri.digest(ri.scientific_config(cfg))
    return dict(config_path=config_path, execution={k: cfg[k] for k in ri.EXECUTION_KEYS}, inputs=inputs, code={f: data.file_sha256(f) for f in CODE_FILES},
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                              threadpoolctl=threadpoolctl.__version__))


# ================================================================ 作業の一覧
def closed_task(model: str, phi: dict) -> dict:
    """閉じた形のモデル 1 つの作業。A・A_aux・C・C_aux は kind ac（同じ h の上流の状態を共有状態の検査に出す）、B は b、E は e。"""
    if model == "B":
        return ri.task("b", "", model=model, h=phi["h"], alpha_s=phi["alpha_s"], alpha_v=phi["alpha_v"], input_scale=phi["input_scale"],
                       inter_scale=phi["inter_scale"], beta=phi["beta"])
    if model == "E":
        return ri.task("e", "", model=model, beta=phi["beta"])
    task = ri.task("ac", model, model=model, h=phi["h"], alpha=phi["alpha"], input_scale=phi["input_scale"], beta=phi["beta"])
    if model in ("C", "C_aux"):
        task["tau_v"] = phi["tau_v"]
    return task


def chain_key(phi: dict) -> str:
    return f"h{phi['h']}:b{phi['beta_index']}"


def select_id(model: str, phi: dict) -> str:
    """D のモデルの代表解を作る作業の ID（D1・D1_sens は d1_select、D2・D2_sens は d2_select）。"""
    return f"{'d1' if model.startswith('D1') else 'd2'}_select:{chain_key(phi)}"


def d_chain(cfg: dict, h: int, j: int, point: np.ndarray, beta: float, with_d2: bool) -> list:
    """D の 1 つの (h, β) の作業：d_prep → d1_fit × 3 → d1_select（→ with_d2 なら d2c_fit → d2ab_fit × 2 → d2_select）。"""
    key = f"h{h}:b{j}"
    common = dict(h=h, j=j, alpha=float(point[0]), input_scale=float(point[1]), beta=float(beta))
    prep = ri.task("d_prep", key, **common)
    d1_fits = [ri.task("d1_fit", f"{key}:{s}", [prep["id"]], model="D1", start=s, prep=prep["id"], **common) for s in cfg["d1_starts"]]
    d1_select = ri.task("d1_select", key, [prep["id"]] + [t["id"] for t in d1_fits], model="D1", prep=prep["id"], fits={t["start"]: t["id"] for t in d1_fits}, **common)
    tasks = [prep] + d1_fits + [d1_select]
    if with_d2:
        d2c = ri.task("d2c_fit", key, [prep["id"]], model="D2", start="D2-c", prep=prep["id"], **common)
        d2ab = [ri.task("d2ab_fit", f"{key}:{s}", [prep["id"], d1_select["id"]], model="D2", start=s, prep=prep["id"], select=d1_select["id"],
                        requires=dict(task=d1_select["id"], key="passed_to_d2"), **common) for s in cfg["d2_starts"] if s in ("D2-a", "D2-b")]
        d2_fits = {t["start"]: t["id"] for t in d2ab + [d2c]}
        d2_select = ri.task("d2_select", key, [prep["id"], d1_select["id"]] + [t["id"] for t in d2ab + [d2c]], model="D2", prep=prep["id"],
                            d1_select=d1_select["id"], fits={s: d2_fits[s] for s in cfg["d2_starts"]}, **common)
        tasks += [d2c] + d2ab + [d2_select]
    return tasks


def d_chains(phis: dict) -> dict:
    """{(h, β の番号): D2 か D2_sens がその (h, β) にあるか}。D1・D1_sens・D2・D2_sens の φ から、同じ (h, β) を 1 つにまとめる（初出の順）。選択失敗のモデルは含めない。"""
    chains = {}
    for model in (m for m in D_MODELS if m in phis):
        key = (phis[model]["h"], phis[model]["beta_index"])
        chains[key] = chains.get(key, False) or model in ("D2", "D2_sens")
    return chains


def build_plan(cfg: dict, phis: dict, u: np.ndarray) -> list:
    """作業の一覧（依存の順。D の長い作業を先に、閉じた形を後に）。ID の重複・前提が後ろにあることは止める。"""
    plan = []
    for (h, j), with_d2 in d_chains(phis).items():
        plan += d_chain(cfg, h, j, u[h], cfg["candidates"]["beta_d"][j], with_d2)
    plan += [closed_task(model, phis[model]) for model in CLOSED if model in phis]
    ids = [t["id"] for t in plan]
    if len(ids) != len(set(ids)):
        raise ValueError("作業の ID が重複している")
    position = {i: n for n, i in enumerate(ids)}
    if any(position[d] >= position[t["id"]] for t in plan for d in t["depends_on"]):
        raise ValueError("前提の作業が後ろにある")
    return plan


# ================================================================ 準備（主のプロセス）：T_out の 48 ペアだけ
def prepare(folder: str, cfg: dict) -> dict:
    """外側学習 48 ペアの V の列だけを読み、T_out だけから尺度を作って prepared/ に保存する。返り値：{ファイル名: sha256}。"""
    out = os.path.join(folder, "prepared")
    os.makedirs(out)
    pairs = rd.pair_table(cfg["recordings"])
    split = rd.select_split(rd.load_splits(ri.record_cv_paths(cfg)["splits"]), cfg["split"]["split_set"], cfg["split"]["outer_fold"])
    outer = rd.read_outer_train(pairs, split)
    train = rco.prepare_outer_train(outer["records"], outer["log10_c"], cfg["log10_concentrations"], cfg["objective"])
    ri.write_npz(os.path.join(out, "outer.npz"), rco.train_arrays(train))
    ri.write_json(os.path.join(out, "scale_warnings.json"), rct.scale_meta(train["scales"]))
    ri.write_json(os.path.join(out, "columns_read.json"), dict(columns=outer["columns"], ids=outer["ids"],
                                                              note="V の列だけを usecols で読んだ。Ca の列と外側評価のペアの列は読んでいない"))
    ri.write_json(os.path.join(out, "data_separation.json"), data_separation(pairs, split, outer))
    pd.DataFrame(rco.normalization_rows(train["scales"], cfg["log10_concentrations"])).to_csv(os.path.join(out, "normalization_scales.csv"), index=False)
    return {name: data.file_sha256(os.path.join(out, name)) for name in sorted(os.listdir(out))}


def data_separation(pairs: pd.DataFrame, split: pd.DataFrame, outer: dict) -> dict:
    """データ分離の記録と検査：読んだ pair_id と列（ファイル・列番号。CSV は見出し無しなので列名は列番号）が 48 ペアで、外側評価の 16 ペアと ID も列も重ならない。
    1 つでも成り立たなければ止める。"""
    rows = pairs.set_index("recording_id")
    evaluation = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    read_ids = list(outer["ids"])
    read_columns = {(path, c) for path, cols in outer["columns"].items() for c in cols}
    eval_columns = {(rows.loc[i, "v_file"], int(rows.loc[i, "v_column"])) for i in evaluation}
    record = dict(read=[dict(pair_id=i, v_file=rows.loc[i, "v_file"], v_column=int(rows.loc[i, "v_column"])) for i in read_ids], n_read=len(read_ids),
                  n_outer_eval=len(evaluation), outer_eval_ids=evaluation, read_eval_id_overlap=sorted(set(read_ids) & set(evaluation)),
                  read_eval_column_overlap=sorted(read_columns & eval_columns), note="外側評価の pair_id は分割表から ID だけを取り、その波形の列は読んでいない")
    problems = [name for name, bad in (("読んだペアが 48 でない", record["n_read"] != 48), ("外側評価が 16 でない", record["n_outer_eval"] != 16),
                                       ("読んだ ID が外側評価と重なる", bool(record["read_eval_id_overlap"])),
                                       ("読んだ列が外側評価の列と重なる", bool(record["read_eval_column_overlap"]))) if bad]
    if problems:
        raise ValueError(f"準備のデータ分離の検査に通らない: {problems}")
    return dict(record, checks_passed=True)


# ================================================================ ワーカー側：作業の本体
def load_train(ctx: dict) -> dict:
    """prepared/outer.npz を読む（sha256 が準備の記録と同じことを確かめる）。"""
    path = os.path.join(ctx["folder"], "prepared", "outer.npz")
    if data.file_sha256(path) != ctx["prepared_sha256"]["outer.npz"]:
        raise ValueError("outer.npz の sha256 が準備の記録と違う")
    return rco.train_from_arrays(ri.read_npz(path), ctx["cfg"]["log10_concentrations"])


def ridge_outputs(features: np.ndarray, task: dict, train: dict) -> dict:
    prediction, w = rco.ridge_prediction(features, train["scales"], task["beta"])
    return dict(prediction=rco.checked(prediction, task["model"], w, train["scales"]), w=w)


def body_ac(task: dict, ctx: dict) -> tuple:
    x = ri.upstream_states(task, ctx["cfg"])
    features = rct.filtered_states(x, [task["tau_v"]])[0] if task["model"] in ("C", "C_aux") else x
    return ridge_outputs(features, task, load_train(ctx)), dict(state_sha256=rct.state_sha256(x))


def body_b(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x_v = rct.two_stage_states(cfg["upstream"]["matrix_seed"], cfg["candidates"]["two_stage"], task["alpha_s"], task["alpha_v"], task["input_scale"],
                               task["inter_scale"], cfg["log10_concentrations"])
    return ridge_outputs(x_v, task, load_train(ctx)), dict(state_sha256=rct.state_sha256(x_v))


def body_e(task: dict, ctx: dict) -> tuple:
    features = rct.delay_states(ctx["cfg"]["log10_concentrations"])
    return ridge_outputs(features, task, load_train(ctx)), dict(state_sha256=rct.state_sha256(features))


def body_d_prep(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x = ri.upstream_states(task, cfg)
    out = rct.d_initial(x, load_train(ctx), task["beta"], cfg["candidates"]["g_v"], cfg["objective"])
    p, record = rct.special_storage(out["special"])
    init = out["init"]
    arrays = dict(w_c=init["w"], tau_v_init=np.array(init["tau_v"]), special_p=p, f_squared=init["f_squared"])
    return arrays, dict(grid_index=int(init["index"]), tau_v_init=float(init["tau_v"]), special=record, state_sha256=rct.state_sha256(x))


def body_d_fit(task: dict, ctx: dict) -> tuple:
    cfg = ctx["cfg"]
    x, train = ri.upstream_states(task, cfg), load_train(ctx)
    init, _ = ri.prep_of(ctx, task)
    representative = None
    if task["kind"] == "d2ab_fit":
        representative = ri.representative_of(ctx, task["select"])
        if representative is None:
            raise ValueError("D1 の代表解が無いのに D2-a・b が作られた")
    p0 = rct.start_point(task["model"], task["start"], init, train["a_t"], representative)
    points = rct.d_fit(task["model"], x, train, task["beta"], task["start"], p0, cfg["fit"])
    arrays, records = rct.point_storage(points)
    return arrays, dict(series=rct.series_summary(points), points=records, state_sha256=rct.state_sha256(x))


def body_d_select(task: dict, ctx: dict) -> tuple:
    """代表解（主と感度）を選び、予測を作る（採点しない）。主・感度の座標と予測は別の配列に保存する。"""
    cfg = ctx["cfg"]
    x, train = ri.upstream_states(task, cfg), load_train(ctx)
    init, special_c = ri.prep_of(ctx, task)
    if task["kind"] == "d1_select":
        specials, skip = {"S_C": special_c}, ()
    else:
        representative = ri.representative_of(ctx, task["d1_select"])
        _, d1_result = ri.read_task(ctx["folder"], task["d1_select"])
        specials = rct.d2_special_records(x, train, task["beta"], init, representative, dict(name=d1_result["name"], label=d1_result["label"]))
        skip = () if representative is not None else ("D2-a", "D2-b")
    selection = rco.d_representatives(task["model"], x, train, specials, ri.fits_of(ctx, task["fits"], skip), cfg["objective"])
    stored = ("p_main", "prediction_main", "p_sens", "prediction_sens")
    arrays = {name: selection[name] for name in stored if selection[name] is not None}
    result = {k: v for k, v in selection.items() if k not in stored + ("representative",)}
    result.update(state_sha256=rct.state_sha256(x), specials=[dict(name=n, cost=s["cost"], valid=s["valid"]) for n, s in specials.items()])
    if task["kind"] == "d1_select":
        result.update(passed_to_d2=selection["representative"] is not None,
                      rep_standard=list(selection["representative"]["standard"]) if selection["representative"] is not None else None)
        if selection["representative"] is not None:
            arrays["rep_p"] = selection["representative"]["p"]
    return arrays, result


BODIES = dict(ac=body_ac, b=body_b, e=body_e, d_prep=body_d_prep, d1_fit=body_d_fit, d2c_fit=body_d_fit, d2ab_fit=body_d_fit,
              d1_select=body_d_select, d2_select=body_d_select)


def input_digests(task: dict, folder: str, prepared_sha256: dict) -> dict:
    """作業の入力の sha256：prepared/outer.npz と、前提の作業の出力。"""
    inputs = {"prepared/outer.npz": prepared_sha256["outer.npz"]}
    inputs.update({f"task/{d}": ri.dependency_digest(folder, d) for d in task["depends_on"]})
    return inputs


def run_task(task: dict, ctx: dict) -> dict:
    """ワーカー：1 つの作業を実行し、tasks/<ID>/ にだけ書く。例外は failed.json に記録して状態を返す（続きの作業を決めるのは主）。"""
    directory = ri.task_dir(ctx["folder"], task["id"])
    ri.claim(directory)
    started, clock = time.time(), time.perf_counter()
    try:
        inputs = input_digests(task, ctx["folder"], ctx["prepared_sha256"])
        arrays, result = BODIES[task["kind"]](task, ctx)
        ri.write_npz(os.path.join(directory, "arrays.npz"), arrays)
        ri.write_json(os.path.join(directory, "result.json"), result)
        outputs = {name: data.file_sha256(os.path.join(directory, name)) for name in ("arrays.npz", "result.json")}
        info = [dict(user_api=i["user_api"], internal_api=i["internal_api"], num_threads=i["num_threads"]) for i in threadpoolctl.threadpool_info()]
        ri.write_json(os.path.join(directory, "done.json"),
                      dict(task_id=task["id"], task_sha256=ri.digest(task), inputs=inputs, outputs=outputs, code_sha256=ctx["meta"]["code"], versions=ctx["meta"]["versions"],
                           state_sha256=result.get("state_sha256"), pid=os.getpid(), started_unix=started, ended_unix=time.time(),
                           seconds=time.perf_counter() - clock, threads=info, **ri.memory()))
        return dict(id=task["id"], status="done")
    except vf.NonFiniteError as error:
        ri.write_json(os.path.join(directory, "failed.json"), ri.failure_record(error, "nonfinite"))
        return dict(id=task["id"], status="nonfinite")
    except Exception as error:
        ri.write_json(os.path.join(directory, "failed.json"), ri.failure_record(error, "exception"))
        return dict(id=task["id"], status="failed")


# ================================================================ 主：状態・再開・試行
def verify_done(task: dict, folder: str, meta: dict, prepared_sha256: dict) -> None:
    """done.json が今の作業の定義・入力・コード・版・出力ファイルと一致することを確かめる。違えば止まる。"""
    directory = ri.task_dir(folder, task["id"])
    done = ri.read_json(os.path.join(directory, "done.json"))
    problems = []
    if done["task_sha256"] != ri.digest(task):
        problems.append("作業の定義")
    if done["inputs"] != input_digests(task, folder, prepared_sha256):
        problems.append("入力")
    if done["code_sha256"] != meta["code"] or done["versions"] != meta["versions"]:
        problems.append("コードか版")
    if any(data.file_sha256(os.path.join(directory, name)) != sha for name, sha in done["outputs"].items()):
        problems.append("出力ファイル")
    if problems:
        raise ValueError(f"{task['id']} の done.json が記録と一致しない: {problems}")


def initial_states(plan: list, folder: str, meta: dict, prepared_sha256: dict, attempt: int) -> tuple:
    """作業の状態と注記。done.json があって記録と一致する作業は完了（再利用）、done の無い作業は途中の結果を移して未着手。"""
    states, notes = {}, {}
    for t in plan:
        if os.path.exists(os.path.join(ri.task_dir(folder, t["id"]), "done.json")):
            verify_done(t, folder, meta, prepared_sha256)
            states[t["id"]] = ri.DONE
        else:
            states[t["id"]] = ri.PENDING
            if ri.move_aside(folder, t["id"], attempt):
                notes[t["id"]] = f"前の試行の途中の結果を aborted_{attempt}/ へ移した"
    return states, notes


def run_attempt(folder: str, cfg: dict, plan: list, states: dict, notes: dict, ctx: dict, attempt: int, stop: dict, before: float,
                registry: dict, flag: str) -> str:
    """1 回の試行。作業の依存を管理しながら、ワーカーへ前提のそろった作業を渡す（実行中は最大 processes 個）。返り値：試行の結果。
    非有限値・共有状態の不一致・ワーカーの異常終了では、新しい作業を渡さない（flag。始めから INCONSISTENT なら何も渡さない）。"""
    progress = ri.Progress(folder, attempt, states)
    started = time.time()
    plan_by_id = {t["id"]: t for t in plan}
    executor = ProcessPoolExecutor(max_workers=cfg["processes"], mp_context=multiprocessing.get_context("spawn"), initializer=ri.worker_init)
    inflight, reason = {}, None
    while True:
        ri.settle(plan, states, notes, folder)
        reason = ri.stop_reason(stop, started, before, cfg["limit_seconds"])
        if reason or flag in (ri.CRASHED, ri.NONFINITE, ri.INCONSISTENT) and not inflight:
            break
        for t in ([] if flag else ri.ready_tasks(plan, states)):
            if len(inflight) >= cfg["processes"]:
                break
            states[t["id"]] = ri.RUNNING
            inflight[executor.submit(run_task, t, ctx)] = t["id"]
            progress.log("start", t["id"], len(inflight))
        if not inflight:
            break
        finished, _ = wait(list(inflight), timeout=0.2, return_when=FIRST_COMPLETED)
        flag = ri.collect(finished, inflight, states, notes, progress, folder, plan_by_id, registry) or flag
        if flag == ri.CRASHED:
            reason = ri.CRASHED
            break
    if reason:
        ri.kill_children()
    executor.shutdown(wait=True, cancel_futures=True)
    for task_id in inflight.values():
        finished_before_stop = os.path.exists(os.path.join(ri.task_dir(folder, task_id), "done.json"))     # 止める直前に完了していた作業は完了として数える
        states[task_id] = ri.DONE if finished_before_stop else reason
    ri.settle(plan, states, notes, folder)
    return reason or flag or ("失敗の作業あり" if any(s in ri.FAILED_STATES for s in states.values()) else ri.COMPLETE)


# ================================================================ 凍結（全作業が完了したときだけ）
def write_npz_fixed(path: str, arrays: dict) -> None:
    """同じ内容なら同じ bytes の npz（キーの昇順、zip の時刻を固定）。np.savez は zip に書き込み時刻を入れるので、凍結の sha256 には使わない。"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(arrays[name]), allow_pickle=False)
            archive.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0)), buffer.getvalue())


def model_row(model: str, phi, task_id, scoreable: bool, reason: str, **extra) -> dict:
    """models.json の 1 行：モデル、役割（main・aux・sens・reference）、φ、作業、この行の採点可否（D1・D2 は主の代表解、D1_sens・D2_sens は感度の代表解）と理由。"""
    return dict(model=model, role=ROLES[model], phi=phi, task=task_id, scoreable=scoreable, reason=reason, **extra)


def d_reason(version: str, result: dict) -> str:
    if version == "main":
        return f"主の代表解のラベルが {result['label']}（最適化解・特殊解でない）。次点・感度の代表解に切り替えない"
    return "感度の代表解が無い（有効な候補が無い）"


def failed_row(model: str, reason: str) -> dict:
    """選択失敗のモデルの行：φ・作業・予測を持たず、採点できない（理由は「選択失敗：…」）。"""
    return model_row(model, None, None, False, reason, prediction=None, selection_failed=True)


def assemble(phis: dict, results: dict, scales: dict, failures: dict) -> tuple:
    """凍結する予測 {名前: (5, 600)}・係数 {名前: 配列}・モデル表 {モデル: 行}。採点できないモデルの予測は作らない（次点に切り替えない）。選択失敗のモデルは failures の理由を持つ行だけ。"""
    predictions, coefficients, table = {}, {}, {}
    for model in CLOSED:
        if model in failures:
            table[model] = failed_row(model, failures[model])
            continue
        task_id = closed_task(model, phis[model])["id"]
        predictions[model], coefficients[f"w_{model}"] = results[task_id][0]["prediction"], results[task_id][0]["w"]
        table[model] = model_row(model, phis[model], task_id, True, "", prediction=model)
    for model in D_MODELS:
        if model in failures:
            table[model] = failed_row(model, failures[model])
            continue
        task_id = select_id(model, phis[model])
        arrays, result = results[task_id]
        version = "sens" if model.endswith("_sens") else "main"
        scoreable = result[f"scoreable_{version}"]
        if scoreable:
            predictions[model], coefficients[f"p_{model}"] = arrays[f"prediction_{version}"], arrays[f"p_{version}"]
        table[model] = model_row(model, phis[model], task_id, scoreable, "" if scoreable else d_reason(version, result), prediction=model if scoreable else None,
                                 label=result["label"], representative=result["name"], sensitivity_representative=result["sensitivity_name"])
    for name, prediction in rco.reference_predictions(scales).items():
        predictions[name] = prediction
        table[name] = model_row(name, None, None, True, "", prediction=name)
    return predictions, coefficients, table


def new_json(path: str, obj) -> None:
    with open(path, "x") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=ri.jsonable, allow_nan=False)


def freeze(folder: str, config_path: str, cfg: dict, plan: list, states: dict, phis: dict, failures: dict, meta: dict) -> dict:
    """全作業が完了したときだけ呼ぶ。frozen/ に予測・係数・前処理量・モデル表を書き、freeze_manifest.json（各ファイルの sha256 など）と freeze_sha256.txt を書く。
    frozen/ は frozen.tmp に作ってから名前を変える。既にあれば止まる（上書きしない）。返り値：manifest。"""
    if any(s not in (ri.DONE, ri.NOT_CREATED) for s in states.values()):
        raise ValueError("完了していない作業があるので、凍結しない")
    if os.path.exists(os.path.join(folder, "frozen")):
        raise FileExistsError("frozen/ は既にある（上書きしない）")
    results = {t["id"]: (ri.read_npz(os.path.join(ri.task_dir(folder, t["id"]), "arrays.npz")), ri.read_json(os.path.join(ri.task_dir(folder, t["id"]), "result.json")))
               for t in plan if states[t["id"]] == ri.DONE}
    shared = agg.state_checks(cfg, plan, results)
    if not all(entry["identical"] for entry in shared.values()):
        raise ValueError(f"同じ h の上流の状態が作業の間で違うので、凍結しない: {[h for h, e in shared.items() if not e['identical']]}")
    prepared = os.path.join(folder, "prepared")
    preprocessing = ri.read_npz(os.path.join(prepared, "outer.npz"))
    train = rco.train_from_arrays(preprocessing, cfg["log10_concentrations"])
    predictions, coefficients, table = assemble(phis, results, train["scales"], failures)
    final, temp = os.path.join(folder, "frozen"), os.path.join(folder, "frozen.tmp")
    os.makedirs(temp)
    write_npz_fixed(os.path.join(temp, "predictions.npz"), predictions)
    write_npz_fixed(os.path.join(temp, "coefficients.npz"), coefficients)
    write_npz_fixed(os.path.join(temp, "preprocessing.npz"), preprocessing)
    pd.read_csv(os.path.join(prepared, "normalization_scales.csv")).to_csv(os.path.join(temp, "normalization_scales.csv"), index=False)
    new_json(os.path.join(temp, "models.json"), table)
    new_json(os.path.join(temp, "d_representatives.json"), {t["id"]: results[t["id"]][1] for t in plan if t["kind"] in ("d1_select", "d2_select")})
    os.rename(temp, final)
    manifest = dict(created_jst=datetime.now(check_folder.JST).isoformat(timespec="seconds"),
                    files={f"frozen/{name}": data.file_sha256(os.path.join(final, name)) for name in sorted(os.listdir(final))},
                    selection=cfg["selection"], record_cv_manifest_sha256=cfg["record_cv"]["manifest_sha256"], config_path=config_path,
                    config_sha256=data.file_sha256(config_path), config_scientific_sha256=meta["inputs"]["config_scientific"], code=meta["code"], versions=meta["versions"],
                    read=ri.read_json(os.path.join(prepared, "columns_read.json")), eval_columns_read=[], state_sha256_by_h=shared,
                    note="読んだのは外側学習 48 ペアの V の列だけ。外側評価 16 ペアの列は読んでいない。第 2 段はこの manifest の sha256 と全ファイルが一致したときだけ評価の列を読む")
    path = os.path.join(folder, "freeze_manifest.json")
    new_json(path, manifest)
    with open(os.path.join(folder, "freeze_sha256.txt"), "x") as f:
        f.write(data.file_sha256(path) + "\n")
    return manifest


def report_text(cfg: dict, plan: list, tasks: pd.DataFrame, phis: dict, failures: dict, manifest_sha256: str, scale_meta: dict, attempts: list, max_running: int) -> str:
    counts = tasks.state.value_counts().to_dict()
    kinds = {k: int(n) for k, n in pd.Series([t["kind"] for t in plan]).value_counts().items()}
    return "\n".join([
        "# 記録単位 CV の外側の再学習（第 1 段）", "",
        f"分割セット {cfg['split']['split_set']}・外側 fold {cfg['split']['outer_fold']}。内側で選んだ φ*（selection.json、sha256 {cfg['selection']['sha256']}）を、"
        "外側学習 48 ペアだけで学習し直した。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json、prepared/data_separation.json）。", "",
        "## 条件",
        f"- 作業 {len(plan)} 件（{kinds}）の状態：{counts}。試行 {len(attempts) // 2} 回、同時に動いた最大のプロセス数 {max_running}（processes = {cfg['processes']}、各 1 スレッド）。",
        f"- 凍結の manifest の sha256：{manifest_sha256}（freeze_manifest.json、freeze_sha256.txt）。第 2 段にはこの値を渡す。",
        f"- 分母の警告（外側学習 48 ペア）：{scale_meta['warnings']}。値は prepared/normalization_scales.csv と frozen/normalization_scales.csv。",
        "- 当てはめの設定・探索範囲・β の格子・開始点・評価回数は、内側と同じ（config は内側の config.json と照合済み）。次点・追加の開始点・評価回数の追加は無い。", "",
        "## 各モデルの φ* と採点の可否", "",
        rt.markdown_table(pd.DataFrame([dict(model=m, h=p["h"], beta=p["beta"], tau_v=p["tau_v"]) for m, p in phis.items()])), "",
        "選択失敗（内側の選択が選択不能。再学習を作らない）：" + ("、".join(f"{m}" for m in failures) if failures else "無し"), "",
        "採点の可否（主の代表解のラベル、感度の代表解の有無、理由）は frozen/models.json。D の候補の表は frozen/d_representatives.json。", "",
        "## 何を支持し、何を支持しないか",
        "- この段は、固定した φ* の外側学習での再学習と予測の保存だけで、採点していない。外側の得点は見ていない。",
        "- 予測の保存・凍結は、モデルが良いことも、実装に不具合が無いことも意味しない。採点は第 2 段で、凍結の manifest の sha256 が一致したときだけ行う。",
        "- 主の代表解が最適化解か特殊解でないモデルは、次点に切り替えず「採点不能」として扱う（感度の代表解は別に保存した）。", ""])


# ================================================================ 試行
def execute(folder: str, config_path: str, cfg: dict, plan: list, meta: dict, prepared_sha256: dict, phis: dict, failures: dict) -> str:
    """試行を 1 回行い、記録（attempts.jsonl・tasks_attempt<n>.csv）を残す。全作業が完了したときだけ凍結する。返り値：試行の結果。"""
    path = os.path.join(folder, "attempts.jsonl")
    attempt = len([e for e in ri.read_attempts(folder) if e["event"] == "start"]) + 1
    before = ri.previous_elapsed(folder)
    states, notes = initial_states(plan, folder, meta, prepared_sha256, attempt)
    registry, problems = ri.shared_state_registry(plan, states, folder)
    started = time.time()
    ri.append_line(path, json.dumps(dict(attempt=attempt, event="start", unix=started, iso=datetime.now(check_folder.JST).isoformat(timespec="seconds"),
                                         reused=sum(s == ri.DONE for s in states.values()), limit_seconds=cfg["limit_seconds"], elapsed_before=before,
                                         config_path=config_path, config_sha256=data.file_sha256(config_path), shared_state_problems=problems), ensure_ascii=False))
    stop = dict(sigterm=False)
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.update(sigterm=True))
    ctx = dict(folder=folder, cfg=cfg, meta=meta, prepared_sha256=prepared_sha256)
    try:
        outcome = run_attempt(folder, cfg, plan, states, notes, ctx, attempt, stop, before, registry, ri.INCONSISTENT if problems else "")
    finally:
        signal.signal(signal.SIGTERM, previous)
    ri.append_line(path, json.dumps(dict(attempt=attempt, event="end", unix=time.time(), elapsed=time.time() - started, outcome=outcome,
                                         counts=pd.Series(list(states.values())).value_counts().to_dict()), ensure_ascii=False))
    agg.tasks_table(folder, plan, states, notes).to_csv(os.path.join(folder, f"tasks_attempt{attempt}.csv"), index=False)
    ri.write_json(os.path.join(folder, f"shared_state_attempt{attempt}.json"),
                  dict(outcome=outcome, consistent=not any(e["mismatches"] for e in registry.values()), by_h=registry,
                       note="同じ h の上流の状態（float64、(濃度, 時間 600, 特徴)、C の順）の sha256 が作業の間で同じか。不一致は整合性の誤りで、凍結しない"))
    if outcome == ri.COMPLETE:
        write_final(folder, config_path, cfg, plan, states, notes, phis, failures, meta)
    return outcome


def write_final(folder: str, config_path: str, cfg: dict, plan: list, states: dict, notes: dict, phis: dict, failures: dict, meta: dict) -> None:
    """凍結し、tasks.csv と REPORT.md を書く。"""
    freeze(folder, config_path, cfg, plan, states, phis, failures, meta)
    tasks = agg.tasks_table(folder, plan, states, notes)
    tasks.to_csv(os.path.join(folder, "tasks.csv"), index=False)
    progress = pd.read_csv(os.path.join(folder, "progress.csv"))
    with open(os.path.join(folder, "attempts.jsonl")) as f:
        attempts = [line for line in f if line.strip()]
    with open(os.path.join(folder, "REPORT.md"), "x") as f:
        f.write(report_text(cfg, plan, tasks, phis, failures, data.file_sha256(os.path.join(folder, "freeze_manifest.json")),
                            ri.read_json(os.path.join(folder, "prepared", "scale_warnings.json")), attempts, int(progress.n_running.max())))


# ================================================================ 入口
def set_status(folder: str, status: str) -> None:
    """日付フォルダ・検証フォルダの README の状態を書き換える（実行フォルダのパスから日付・検証名・時刻を取る）。"""
    run_folder_path = os.path.normpath(folder)
    group_folder = os.path.dirname(run_folder_path)
    day_folder = os.path.dirname(group_folder)
    run = os.path.basename(run_folder_path)
    row = dict(time=f"{run[0:2]}:{run[2:4]}:{run[4:6]}", purpose=PURPOSE)
    check_folder.record(day_folder, group_folder, os.path.basename(group_folder), run, row, status)


def start_run(folder: str, config_path: str, cfg: dict, plan: list, meta: dict) -> dict:
    """新しい実行フォルダに、config の写し・コードの sha256・環境・作業の一覧を保存し、準備を行う。返り値：prepared の sha256。"""
    ri.write_json(os.path.join(folder, "config.json"), cfg)
    ri.write_json(os.path.join(folder, "meta.json"), meta)
    pd.DataFrame(dict(file=list(meta["code"]) + list(meta["inputs"]), sha256=list(meta["code"].values()) + list(meta["inputs"].values()))).to_csv(
        os.path.join(folder, "code_sha256.csv"), index=False)
    ri.write_json(os.path.join(folder, "environment.json"), dict(meta["versions"], executable=sys.executable, cpu_count=os.cpu_count(), processes=cfg["processes"],
                                                               worker_threads="OMP・OPENBLAS・MKL = 1、threadpool_limits(1)", plan_counts=ri.plan_counts(plan),
                                                               n_tasks=len(plan)))
    ri.write_json(os.path.join(folder, "plan.json"), plan)
    pd.DataFrame(plan).assign(depends_on=lambda t: t["depends_on"].map(";".join)).to_csv(os.path.join(folder, "plan.csv"), index=False)
    prepared = prepare(folder, cfg)
    ri.write_json(os.path.join(folder, "prepared_sha256.json"), prepared)
    return prepared


def main(config_path: str, resume=None) -> int:
    cfg = ri.load_config(config_path)
    selection = read_selection(cfg)
    ri.check_record_cv(cfg)
    check_inner(cfg)
    u, u_b = ri.candidate_points(cfg)
    phis, failures = phis_from_selection(selection, cfg, u, u_b), selection_failures(selection)
    plan = build_plan(cfg, phis, u)
    meta = current_meta(config_path, cfg)
    if resume is None:
        with run_folder("record_cv_outer_refit", PURPOSE) as folder:
            print("結果フォルダ:", folder, flush=True)
            prepared = start_run(folder, config_path, cfg, plan, meta)
            outcome = execute(folder, config_path, cfg, plan, meta, prepared, phis, failures)
    else:
        folder = resume
        print("再開:", folder, flush=True)
        prepared = ri.resume_run(folder, meta, plan)
        set_status(folder, "実行中（再開）")
        try:
            outcome = execute(folder, config_path, cfg, plan, meta, prepared, phis, failures)
        except BaseException:
            set_status(folder, "失敗")
            raise
    set_status(folder, "完了" if outcome == ri.COMPLETE else outcome)
    print(folder, outcome)
    return 0 if outcome == ri.COMPLETE else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1:
        sys.exit(main(args[0]))
    if len(args) == 3 and args[1] == "--resume":
        sys.exit(main(args[0], args[2]))
    raise SystemExit("使い方: python record_cv_outer_refit.py <config> [--resume <結果フォルダ>]")
