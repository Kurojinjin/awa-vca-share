"""段階 A の入力の読み込みと照合（docs/ca_stage_a_scope.md 2.1・2.2 節、docs/ca_record_cv_plan_v4_appendix_d.md D6）。

照合するもの（違えば止める）：計画書（第 4.0 版・付録 A〜D）・境界 20 組・摂動・固定の表の sha256（設定の値）、凍結 V̂（freeze_manifest）、
直接 Ca の上流の状態（凍結の記録の state_sha256。BLAS は 1 スレッドで作る）。
読む Ca は外側学習 48 記録だけ（ca_data.read_outer_train_calcium）。外側評価の Ca は、この凍結の段では読まない。
観測 V′ は外側学習と外側評価の記録を読む（V は V の検証ですでに評価に使った量で、Ca ではない）。
配列：Ca・V′ の記録 (records, 600) %ΔF/F0、濃度別平均・V̂ (5, 600)、状態 x (5, 600, P)。
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import threadpoolctl

from awa_vca.calcium import data as cd
from awa_vca.calcium import prior_sensitivity as cps
from awa_vca.base import data
from awa_vca.record_cv import data as rd
from awa_vca.record_cv import scoring as rs
from awa_vca.record_cv import tasks as rct

FOLDS = [(s, f) for s in range(1, 6) for f in range(1, 5)]
FIXED_PLANS = ("v4", "appendix", "appendix_b", "appendix_c", "appendix_d", "appendix_e")
TWO_STAGE_ARM = "B"


# ---------------------------------------------------------------- 計画書・境界・摂動・固定の表の照合
def check_sha256(path: str, expected: str) -> str:
    """path の sha256 が expected と違えば止める。返り値：sha256。"""
    sha = data.file_sha256(path)
    if sha != expected:
        raise ValueError(f"{path} の sha256 が設定の値と違う: {sha}")
    return sha


def plan_record(config: dict) -> dict:
    """計画書の sha256 の記録 {名前: dict(path, sha256)}。第 4.0 版と付録 A〜E が設定の値と違えば止める（第 3.5 版は記録するだけ）。"""
    plans = config["plans"]
    record = {name: dict(path=plans[name], sha256=data.file_sha256(plans[name])) for name in ("v35",) + FIXED_PLANS}
    for name in FIXED_PLANS:
        if record[name]["sha256"] != plans[f"{name}_sha256"]:
            raise ValueError(f"{plans[name]} の sha256 が固定の値と違う: {record[name]['sha256']}")
    return record


def bounds_listing(config: dict) -> dict:
    """境界の manifest.json の sha256 を設定と照合し、20 組のファイル名が揃っていることを確かめて、一覧 {ファイル名: sha256} を返す。"""
    folder = config["bounds"]["folder"]
    manifest = os.path.join(folder, "manifest.json")
    check_sha256(manifest, config["bounds"]["manifest_sha256"])
    with open(manifest) as f:
        listed = json.load(f)["files"]
    if sorted(listed) != sorted(f"{s}-{f}.json" for s, f in FOLDS):
        raise ValueError(f"{manifest}: 20 組の境界が揃っていない: {sorted(listed)}")
    return listed


def load_bounds(config: dict, split_set: int, outer_fold: int) -> dict:
    """1 fold の境界 {候補: {係数: dict(main=[下限, 上限]、sensitivity=[…]、…)}}。ファイルの sha256 を manifest の一覧と照合する。"""
    listed = bounds_listing(config)
    name = f"{split_set}-{outer_fold}.json"
    path = os.path.join(config["bounds"]["folder"], name)
    check_sha256(path, listed[name])
    with open(path) as f:
        bounds = json.load(f)
    if (bounds["split_set"], bounds["outer_fold"]) != (split_set, outer_fold):
        raise ValueError(f"{path}: 分割が ({split_set}, {outer_fold}) と違う")
    return bounds["candidates"]


def regions_of(bounds: dict, kind: str) -> dict:
    """{候補: Region}。kind = main（主の境界）か sensitivity（1 桁広げた境界）。"""
    return {candidate: cps.make_region(candidate, {name: row[kind] for name, row in coefficients.items()}) for candidate, coefficients in bounds.items()}


def load_fixing(config: dict) -> dict:
    """段階 0.5 の fold ごとの固定 {(セット, fold, 候補): [固定する係数の名前]}（sha256 を設定と照合）。"""
    check_sha256(config["fixing"]["path"], config["fixing"]["sha256"])
    table = pd.read_csv(config["fixing"]["path"], keep_default_na=False, dtype={"fixed": str})
    return {(row.split_set, row.outer_fold, row.candidate): [n for n in row.fixed.split(",") if n] for row in table.itertuples()}


def free_indices(names: tuple, fixed: list) -> np.ndarray:
    """固定しない係数の添字。fixed の名前が係数に無ければ止める。"""
    unknown = set(fixed) - set(names)
    if unknown:
        raise ValueError(f"固定の表の係数が候補に無い: {sorted(unknown)}")
    return np.array([j for j, name in enumerate(names) if name not in fixed])


def load_perturbations(config: dict) -> list:
    """摂動の腕 [dict(name, kind, …)]。sha256 を設定と照合する。"""
    check_sha256(config["perturbation"]["path"], config["perturbation"]["sha256"])
    with open(config["perturbation"]["path"]) as f:
        return json.load(f)["arms"]


def shift_frames(v: np.ndarray, frames: int, pad: str) -> np.ndarray:
    """V̂[k] → V̂[k − frames]（時間の軸 = 最後の軸）。frames > 0（遅らせる）は先頭を 0 で埋める（pad = zero_at_start）。
    frames < 0（早める）は末尾を V̂[599] で埋める（pad = repeat_last_at_end）。pad が向きと合わなければ止める。"""
    expected = "zero_at_start" if frames > 0 else "repeat_last_at_end"
    if frames == 0 or pad != expected:
        raise ValueError(f"摂動のずらしが不正: frames={frames}, pad={pad}")
    out = np.empty_like(v)
    if frames > 0:
        out[..., :frames] = 0.0
        out[..., frames:] = v[..., :-frames]
    else:
        out[..., :frames] = v[..., -frames:]
        out[..., frames:] = v[..., -1:]
    return out


def perturb(v_hat: np.ndarray, spec: dict) -> np.ndarray:
    """摂動した V̂ (5, 600)。振幅は全体に掛け、時間のずらしは shift_frames。"""
    if spec["kind"] == "amplitude":
        return spec["factor"] * v_hat
    if spec["kind"] == "shift":
        return shift_frames(v_hat, spec["frames"], spec["pad"])
    raise ValueError(f"摂動の種類が不明: {spec['kind']}")


# ---------------------------------------------------------------- 凍結の台帳（凍結の段が作り、採点の段が照合する）
def listing_sha256(listing: dict) -> str:
    """{ファイル名: sha256} の一覧の sha256（キーの順に並べた JSON の sha256）。"""
    return hashlib.sha256(json.dumps(listing, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def frozen_listing(out: str) -> dict:
    """out/frozen/ の全ファイルの {out からの相対パス: sha256}。"""
    folder = os.path.join(out, "frozen")
    return {os.path.relpath(os.path.join(root, name), out): data.file_sha256(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in sorted(names)}


# ---------------------------------------------------------------- 直接 Ca の上流の状態
def single_arm_states(models: dict, cfg: dict, arm: str, concentrations: list) -> np.ndarray:
    """A・D1・D2 の上流の状態 x (5, 600, 256)（凍結の phi から再生成）。"""
    u, phi = cfg["upstream"], models[arm]["phi"]
    return rct.single_states(u["matrix_seed"], u["n"], u["density"], u["spectral_radius"], phi["alpha"], phi["input_scale"], concentrations)


def two_stage_arm_states(models: dict, cfg: dict, arm: str, concentrations: list) -> np.ndarray:
    """B の後段の状態 xV (5, 600, 128)（凍結の phi から再生成）。"""
    phi = models[arm]["phi"]
    return rct.two_stage_states(cfg["upstream"]["matrix_seed"], cfg["candidates"]["two_stage"], phi["alpha_s"], phi["alpha_v"], phi["input_scale"],
                                phi["inter_scale"], concentrations)


def upstream_states(refit_folder: str, arm: str, concentrations: list) -> dict:
    """腕 arm の直接 Ca の上流の状態。refit の models.json（sha256 照合済み）の phi と config から再生成し、
    tasks/<models[arm].task>/result.json の state_sha256 と違えば止める。返り値：x、state_sha256、phi、betas（refit の β の格子 35 点）。"""
    with open(cd.checked_frozen(refit_folder, "models.json")) as f:
        models = json.load(f)
    with open(os.path.join(refit_folder, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(refit_folder, "tasks", models[arm]["task"], "result.json")) as f:
        recorded = json.load(f)["state_sha256"]
    if cfg["log10_concentrations"] != concentrations or len(cfg["candidates"]["beta_main"]) != 35:
        raise ValueError(f"{refit_folder}: 濃度か β の格子が期待と違う")
    make = two_stage_arm_states if arm == TWO_STAGE_ARM else single_arm_states
    with threadpoolctl.threadpool_limits(1):
        x = make(models, cfg, arm, concentrations)
    if rct.state_sha256(x) != recorded:
        raise ValueError(f"{refit_folder}（腕 {arm}）: 再生成した状態の sha256 が記録と違う")
    return dict(x=x, state_sha256=recorded, phi=models[arm]["phi"], betas=cfg["candidates"]["beta_main"])


# ---------------------------------------------------------------- fold の入力
def inner_positions(split: pd.DataFrame, ids: list) -> list:
    """内側 3 分割：[dict(train=行の添字、val=行の添字)]（行 = ids の順の外側学習 48 記録）。"""
    position = {pair_id: row for row, pair_id in enumerate(ids)}
    assignment = rd.inner_assignment(split)
    return [dict(train=np.array([position[i] for i in assignment[k]["train"]]), val=np.array([position[i] for i in assignment[k]["val"]]))
            for k in sorted(assignment)]


def data_separation(pairs: pd.DataFrame, split: pd.DataFrame, ids: list, columns: dict) -> dict:
    """データ分離の記録：Ca を読んだ記録が外側学習 48 と一致し、外側評価の Ca の列を 1 つも読んでいないこと。違えば止める。"""
    train_ids = set(split[split.role == rd.OUTER_TRAIN].pair_id)
    eval_ids = set(split[split.role == rd.OUTER_EVAL].pair_id)
    rows = pairs.set_index("recording_id")
    eval_columns = {(rows.loc[i].ca_file, int(rows.loc[i].ca_column)) for i in eval_ids}
    read = {(path, int(c)) for path, cols in columns.items() for c in cols}
    if set(ids) != train_ids or train_ids & eval_ids:
        raise ValueError("Ca を読んだ記録が外側学習 48 と一致しない")
    if read & eval_columns:
        raise ValueError("外側評価の記録の Ca の列を読んだ")
    return dict(n_ids_read=len(ids), n_outer_train=len(train_ids), n_outer_eval_not_read=len(eval_ids), n_columns_read=len(read), eval_columns_read=0)


def observed_voltage(pairs: pd.DataFrame, split: pd.DataFrame, concentrations: list) -> dict:
    """観測 V′（基準補正済み %ΔF/F0）：外側学習 48 の記録 train (48, 600)・train_log10_c・train_ids と、外側評価の記録 evaluation (16, 600)・evaluation_log10_c、その濃度別平均 evaluation_mean (5, 600)。
    外側評価の V は読んでよい（V は Ca ではない）。外側学習の V の列は外側評価の読み込みで禁止、逆も同じ。"""
    train = rd.read_outer_train(pairs, split)
    evaluation_ids = sorted(split[split.role == rd.OUTER_EVAL].pair_id)
    records, log10_c, columns = rd.read_voltage(pairs, evaluation_ids, evaluation_ids, train["ids"])
    return dict(train=train["records"], train_log10_c=train["log10_c"], train_ids=train["ids"],
                evaluation=records, evaluation_log10_c=log10_c,
                evaluation_mean=rs.concentration_means(records, log10_c, concentrations), evaluation_columns=columns)


def read_fold_inputs(config: dict, pairs: pd.DataFrame, splits: pd.DataFrame, score_folder: str, split_set: int, outer_fold: int) -> dict:
    """1 fold の入力。外側学習 48 の Ca（外側評価の Ca は読まない）、凍結 V̂（腕ごと）、上流の状態（腕ごと）、観測 V′、内側 3 分割、境界、n_c^E。"""
    concentrations = config["log10_concentrations"]
    split = rd.select_split(splits, split_set, outer_fold)
    train = cd.read_outer_train_calcium(pairs, split)
    frozen = {arm: cd.frozen_voltage(score_folder, split_set, outer_fold, arm, concentrations) for arm in config["frozen"]["model_arms"]}
    refit_folder = frozen["A"]["refit_folder"]
    states = {arm: upstream_states(refit_folder, arm, concentrations) for arm in frozen}
    observed = observed_voltage(pairs, split, concentrations)
    if observed["train_ids"] != train["ids"] or not np.array_equal(observed["train_log10_c"], train["log10_c"]):
        raise ValueError("観測 V′ と Ca の記録の並びが違う")
    return dict(split_set=split_set, outer_fold=outer_fold, ids=train["ids"], records=train["records"], log10_c=train["log10_c"], baseline=train["baseline"],
                columns=train["columns"], v_hat={arm: f["v_hat"] for arm, f in frozen.items()}, states=states, observed=observed,
                inner=inner_positions(split, train["ids"]), bounds=load_bounds(config, split_set, outer_fold),
                separation=data_separation(pairs, split, train["ids"], train["columns"]), n_eval=cd.evaluation_counts(pairs, split, concentrations),
                frozen={arm: dict(path=f["path"], sha256=f["sha256"]) for arm, f in frozen.items()}, refit_folder=refit_folder)
