"""128 ノードの本探索の外側の評価（固定仕様：docs/outer_evaluation_128_spec.md）。**実データでの実行は、利用者の最終承認の後**。

対象：凍結した 480 snapshot（selections.jsonl の h*・β*）。系列 current・wide × 探索の方法 sobol・tpe（Sobol+TPE）× 予算 256・512 × 構造 5 × 反復 3 × 外側 fold 4。
  主比較：tpe・512（current と wide を並べる）。感度：sobol・512、両方法の 256。外側の得点で範囲・方法・予算を選び直さない。
  方法は stream のフォルダから取る（search_method）。選択点が由来する評価記録の方法は h_source_method に残す。
再適合：保存した h*・β* をそのまま使い、評価用 seed（20261114〜18）ごとに、その外側 fold の train3 で読み出しを設計行列の SVD
  （train.design_matrix・train.ridge_svd、切り捨てなし）で解き直す。β は選び直さない。held の観測は、予測を作った後の得点にだけ使う。
主指標：held の濃度の個体平均の V 波形に対する、全 600 フレームの MSE を評価用 seed ごとに求める。
構造の比較（主）：Ē_{m,k} = 反復 3 × 評価用 seed 5 の MSE の平均。Δ_{m,k} = Ē_{m,k} − Ē_{S128,k}（負なら誤差が小さい）。4 fold の Δ を全部示し、負・正・0 の数を数える。
  同じ seed の番号でも、構造の間で行列は同じではない（共通乱数の強い対応とは扱わない）。同じ反復の番号どうしの 12 セルの符号は主の根拠にしない。
副：相対差 R_{m,k} = Δ_{m,k} ÷ Ē_{S128,k}（平均の後の比。Ē_S128 = 0 なら未定義）、4 fold の等重みの平均、補間（held 10⁻⁸・10⁻⁶）と外挿（10⁻⁹・10⁻⁵）の
  2 fold の平均、反復ごとの表（seed の平均と SD）、区間（刺激前 0〜199・刺激中 200〜399・刺激後 400〜599）の MSE、基準の予測（0 と train3 の等濃度重みの平均波形）、
  内側の fold 別の差（外側の前に凍結した表）との符号の一致、T 系の内部の対。
読む前に：manifest.csv の sha256、manifest と読むファイル・コード・β の格子の設定・pyproject.toml・内側の差の表の sha256、pip freeze の同一、train の濃度と記録数を確かめる。

使い方（リポジトリの根から、複製環境、スレッド 1）:
  python outer_evaluation_128.py <探索> <manifest.csv> --manifest-sha256 <sha256> --inner-deltas <inner_fold_delta.csv> --workers 8
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from awa_vca import train
from awa_vca.data import file_sha256
from awa_vca.nested_selection import EVALUATION_SEEDS, STRUCTURES, readout_states, verified_plan_betas

BASE = "S128"
FOLDS = [0, 1, 2, 3]
INTERPOLATION, EXTRAPOLATION = [1, 2], [0, 3]                                   # held 10⁻⁸・10⁻⁶ と 10⁻⁹・10⁻⁵
METHODS = ["sobol", "tpe"]
N_REPS = 3
INTERVALS = {"all": slice(0, 600), "pre": slice(0, 200), "stim": slice(200, 400), "post": slice(400, 600)}
CONDITION = ["series", "search_method", "budget"]
CODE_FILES = ["outer_evaluation_128.py", "structure_search_128.py", "run.py", "awa_vca/__init__.py", "awa_vca/data.py", "awa_vca/train.py",
              "awa_vca/nested_selection.py", "awa_vca/reservoir.py", "awa_vca/single_reservoir.py", "awa_vca/output.py",
              "data/recordings.csv", "data/source_manifest.csv", "configs/beta_grid_search_35.json", "pyproject.toml"]
EXPECTED_COUNTS = {-9.0: 8, -8.0: 16, -6.0: 8, -5.0: 16}                         # train の濃度と記録数（外側 fold k は k 番目の濃度を held にする）


# ---------------------------------------------------------------- 凍結との照合
def verify_manifest(manifest: str, paths: list) -> None:
    """paths の各ファイルの sha256 が manifest.csv（列 file・sha256）と一致することを確かめる。無い・違うなら止まる。"""
    table = pd.read_csv(manifest).set_index("file").sha256
    for path in paths:
        if path not in table.index:
            raise ValueError(f"manifest に無いファイル：{path}")
        if file_sha256(path) != table[path]:
            raise ValueError(f"sha256 が manifest と一致しない：{path}")


def check_manifest_sha256(manifest: str, expected: str) -> None:
    """manifest.csv そのものの sha256 が、凍結のときに報告した値と一致することを確かめる。"""
    if file_sha256(manifest) != expected:
        raise ValueError("manifest.csv の sha256 が凍結の値と一致しない")


def check_environment(manifest: str) -> None:
    """今の pip freeze が、manifest に記録した凍結の pip_freeze.txt と同じ内容であることを確かめる（numpy・scipy などの版）。"""
    import subprocess
    import sys
    table = pd.read_csv(manifest)
    frozen = table[(table.kind == "environment") & table.file.str.endswith("pip_freeze.txt")].file
    if len(frozen) != 1:
        raise ValueError("manifest に pip_freeze.txt が 1 つでない")
    now = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    if now != open(frozen.iloc[0]).read():
        raise ValueError("実行環境（pip freeze）が凍結と違う")


def check_train_data(log10_c: np.ndarray) -> None:
    """train の濃度と記録数が EXPECTED_COUNTS どおりであること（fold の番号と濃度の対応の前提）。"""
    counts = {float(c): int((log10_c == c).sum()) for c in sorted(set(log10_c.tolist()))}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"train の濃度・記録数が想定と違う：{counts}")


# ---------------------------------------------------------------- snapshot
def stream_name(series: str, structure: str, rep: int, method: str, fold: int) -> str:
    """structure_search_128.stream_dir と同じ stream のフォルダ名。"""
    return f"{series}_{structure}_rep{rep}_{method}_fold{fold}"


def expected_streams(plan: dict) -> dict:
    """plan.json の系列・構造・反復と、方法 2 つ・外側 fold 4 つから {stream のフォルダ名: (系列, 構造, 反復, 方法, fold, 予算のリスト)}。"""
    out = {}
    for series, info in plan["series"].items():
        for structure, rep, method, fold in itertools.product(plan["structures"], plan["reps"], METHODS, FOLDS):
            out[stream_name(series, structure, rep, method, fold)] = (series, structure, rep, method, fold, info["budgets"])
    return out


def search_files(search_folder: str) -> list:
    """外側の評価が読む探索のファイル：plan.json と、期待する各 stream の selections.jsonl。"""
    plan = json.load(open(os.path.join(search_folder, "plan.json")))
    return [os.path.join(search_folder, "plan.json")] + [os.path.join(search_folder, "streams", name, "selections.jsonl")
                                                         for name in sorted(expected_streams(plan))]


def check_record_key(record: dict, key: tuple, n_init: int) -> None:
    """snapshot の記録の欄と stream の鍵の照合。系列・構造・反復・fold は一致すること。方法は一致するか、
    TPE の stream で h* が共有の最初の n_init 点（試行 ≤ n_init）から選ばれたときだけ記録の欄が sobol（select_at が評価記録の欄を写すため）。"""
    series, structure, rep, method, fold = key
    if (record["series"], record["structure"], record["rep"], record["fold"]) != (series, structure, rep, fold):
        raise ValueError(f"snapshot の欄が stream と違う：{stream_name(*key)}")
    if record["method"] != method and not (method == "tpe" and record["method"] == "sobol" and record["trial"] <= n_init):
        raise ValueError(f"snapshot の方法の欄が説明できない：{stream_name(*key)}、試行 {record['trial']}")


def load_snapshots(search_folder: str) -> list:
    """期待する全 stream の selections.jsonl の snapshot。鍵（系列・構造・反復・search_method・fold）は stream のフォルダから取り、
    記録の method 欄は h_source_method として残す（照合は check_record_key）。各 stream の予算が plan どおり 1 つずつで、
    streams/ に期待外のフォルダが無く、β* が plan の格子の beta_index の値と == で一致することを確かめる。ファイルは読むだけ。"""
    plan = json.load(open(os.path.join(search_folder, "plan.json")))
    betas, _ = verified_plan_betas(plan)
    streams = expected_streams(plan)
    found = set(os.listdir(os.path.join(search_folder, "streams")))
    if found != set(streams):
        raise ValueError(f"stream のフォルダの過不足：不足 {len(set(streams) - found)}、余剰 {len(found - set(streams))}")
    snapshots = []
    for name in sorted(streams):
        *key, budgets = streams[name]
        with open(os.path.join(search_folder, "streams", name, "selections.jsonl")) as f:
            records = [json.loads(line) for line in f]
        if sorted(r["budget"] for r in records) != sorted(budgets):
            raise ValueError(f"予算の snapshot の過不足・重複：{name}")
        for r in records:
            check_record_key(r, tuple(key), plan["n_init"])
            if betas[r["beta_index"]] != r["beta"]:
                raise ValueError(f"β* が格子と一致しない：{name} 予算 {r['budget']}")
            snapshot = {k: v for k, v in r.items() if k != "method"}
            snapshots.append(dict(snapshot, series=key[0], structure=key[1], rep=key[2], search_method=key[3], fold=key[4], h_source_method=r["method"]))
    return snapshots


def role(search_method: str, budget: int) -> str:
    """主比較は Sobol+TPE（search_method tpe）の 512。他は感度分析。"""
    return "primary" if search_method == "tpe" and budget == 512 else "sensitivity"


# ---------------------------------------------------------------- 再適合と予測
def train3_only(voltage: np.ndarray, log10_c: np.ndarray, fold: int) -> tuple:
    """train 4 濃度から外側 held の記録を除く。返り値：voltage3 (recordings3, 600)、log10_c3、held の濃度。"""
    held = sorted(set(log10_c.tolist()))[fold]
    keep = log10_c != held
    return voltage[keep], log10_c[keep], held


def predict_held(structure: str, params: dict, beta: float, seed: int, voltage3: np.ndarray, log10_c3: np.ndarray, held: float) -> np.ndarray:
    """評価用 seed の状態で、train3（voltage3・log10_c3 だけ）で読み出しを解き、held の濃度の状態から V̂ (600,) を作る。
    held の観測は受け取らない（log10_c3 に held があれば止まる）。"""
    if held in set(log10_c3.tolist()):
        raise ValueError("外側 held の観測が再適合に渡された")
    kind, n_nodes = STRUCTURES[structure]
    members = sorted(set(log10_c3.tolist()))
    states = readout_states(kind, n_nodes, params, seed, members + [held])
    z, y = train.design_matrix(states, voltage3, log10_c3, members)
    w = train.ridge_svd(z, y, [beta])[0]
    return states[held] @ w


def predict_snapshot(task: tuple) -> np.ndarray:
    """1 snapshot の評価用 seed ごとの V̂ (seeds, 600)。"""
    snapshot, seeds, voltage3, log10_c3, held = task
    return np.stack([predict_held(snapshot["structure"], snapshot["params"], snapshot["beta"], seed, voltage3, log10_c3, held) for seed in seeds])


def train3_mean_wave(voltage3: np.ndarray, log10_c3: np.ndarray) -> np.ndarray:
    """基準の予測：train3 の 3 濃度の個体平均の波形を、濃度で等しい重みにした平均 (600,)（記録数で重みを付けた全記録の平均ではない）。"""
    return np.mean([voltage3[log10_c3 == c].mean(0) for c in sorted(set(log10_c3.tolist()))], axis=0)


def interval_mse(predictions: np.ndarray, observed: np.ndarray) -> dict:
    """予測 (n, 600) ごとの、held の個体平均 (600,) に対する区間の MSE {区間: (n,)}。3 区間は同じ長さなので all = 3 区間の平均を確かめる。"""
    out = {name: np.mean((predictions[:, window] - observed[None, window]) ** 2, axis=1) for name, window in INTERVALS.items()}
    if not np.allclose(out["all"], (out["pre"] + out["stim"] + out["post"]) / 3, rtol=1e-12, atol=0):
        raise ValueError("全区間の MSE が 3 区間の平均と一致しない")
    return out


# ---------------------------------------------------------------- 集約
def rep_table(rows: pd.DataFrame, value: str) -> pd.DataFrame:
    """反復ごとの表：評価用 seed 5 の平均と SD（ddof = 1）。探索のばらつきを見るため。"""
    size = rows.groupby(CONDITION + ["structure", "fold", "rep"])[value].size()
    if (size != len(EVALUATION_SEEDS)).any():
        raise ValueError("評価用 seed の数がそろわないセルがある")
    return rows.groupby(CONDITION + ["structure", "fold", "rep"])[value].agg(seed_mean="mean", seed_sd=lambda x: x.std(ddof=1)).reset_index()


def fold_table(rows: pd.DataFrame, value: str) -> pd.DataFrame:
    """Ē_{m,k}：反復 3 × 評価用 seed 5 の平均。反復ごとの seed 平均の最小・最大も添える。"""
    reps = rep_table(rows, value)
    out = reps.groupby(CONDITION + ["structure", "fold"]).agg(n_reps=("rep", "size"), mean=("seed_mean", "mean"),
                                                               rep_min=("seed_mean", "min"), rep_max=("seed_mean", "max"),
                                                               seed_sd_mean=("seed_sd", "mean")).reset_index()
    if (out.n_reps != N_REPS).any():
        raise ValueError(f"反復の数が {N_REPS} でない fold がある")
    return out


def structure_pairs(structures: list) -> list:
    """(基準 S128, 他) の主の対と、残りの全部の対（副。a は並びの前の構造）。"""
    main = [(BASE, s) for s in structures if s != BASE]
    rest = [(a, b) for a, b in itertools.combinations(structures, 2) if a != BASE]
    return main + rest


def fold_deltas(folds: pd.DataFrame, pairs: list) -> pd.DataFrame:
    """fold ごとの Δ = Ē_b − Ē_a と相対差 R = Δ ÷ Ē_a（平均の後の比。Ē_a = 0 なら NaN と relative_undefined）。"""
    keys = CONDITION + ["fold"]
    out = []
    for a, b in pairs:
        left = folds[folds.structure == a][keys + ["mean"]].rename(columns={"mean": "mean_a"})
        right = folds[folds.structure == b][keys + ["mean"]].rename(columns={"mean": "mean_b"})
        merged = left.merge(right, on=keys, how="outer", validate="one_to_one", indicator=True)
        if (merged._merge != "both").any():
            raise ValueError(f"{a} と {b} の fold が対応しない")
        merged = merged.drop(columns="_merge").assign(structure_a=a, structure_b=b)
        merged["delta"] = merged.mean_b - merged.mean_a
        merged["relative_undefined"] = merged.mean_a == 0
        merged["relative"] = np.where(merged.relative_undefined, np.nan, merged.delta / merged.mean_a.where(merged.mean_a != 0))
        out.append(merged)
    table = pd.concat(out, ignore_index=True)
    table["comparison"] = np.where(table.structure_a == BASE, "main_vs_S128", "secondary")
    table["fold_type"] = np.where(table.fold.isin(INTERPOLATION), "interpolation", "extrapolation")
    return table


def fold_phrase(n_negative: int, n_positive: int) -> str:
    """事前に固定した文言。4/4・3/4 で同じ向きなら、その数を言う。それ以外は向きが異なる。"""
    if n_negative == 4:
        return "4 fold すべてで誤差が小さい"
    if n_negative == 3:
        return "4 fold 中 3 fold で小さいが、例外がある"
    if n_positive == 4:
        return "4 fold すべてで誤差が大きい"
    if n_positive == 3:
        return "4 fold 中 3 fold で大きいが、例外がある"
    return "fold により向きが異なる"


def delta_summary(deltas: pd.DataFrame) -> pd.DataFrame:
    """条件 × 対ごとに、4 fold の Δ の符号の数・文言、4 fold の等重みの平均、補間と外挿の 2 fold の平均（副）。"""
    rows = []
    for key, t in deltas.groupby(CONDITION + ["structure_a", "structure_b", "comparison"]):
        if sorted(t.fold) != FOLDS:
            raise ValueError("外側 fold が 4 つそろわない")
        n_negative, n_positive = int((t.delta < 0).sum()), int((t.delta > 0).sum())
        rows.append(dict(zip(CONDITION + ["structure_a", "structure_b", "comparison"], key), role=role(key[1], key[2]),
                         n_negative=n_negative, n_positive=n_positive, n_zero=int((t.delta == 0).sum()), phrase=fold_phrase(n_negative, n_positive),
                         equal_weight_mean=t.delta.mean(), interpolation_mean=t[t.fold.isin(INTERPOLATION)].delta.mean(),
                         extrapolation_mean=t[t.fold.isin(EXTRAPOLATION)].delta.mean(),
                         **{f"delta_fold{f}": float(t[t.fold == f].delta.iloc[0]) for f in FOLDS}))
    return pd.DataFrame(rows)


def condition_overview(summary: pd.DataFrame) -> pd.DataFrame:
    """範囲・方法・予算の間で、S128 との差の等重みの平均の符号が保たれるかの一覧（行：構造、列：条件）。"""
    main = summary[summary.comparison == "main_vs_S128"].copy()
    main["condition"] = main.series + "・" + main.search_method + "・" + main.budget.astype(str)
    main["sign"] = np.sign(main.equal_weight_mean).astype(int)
    return main.pivot(index="structure_b", columns="condition", values="sign").reset_index()


def inner_outer_agreement(deltas: pd.DataFrame, inner: pd.DataFrame) -> pd.DataFrame:
    """同じ条件・対・fold の、内側（外側の前に凍結した表の delta_inner）と外側の Δ の符号の一致。"""
    keys = CONDITION + ["structure_a", "structure_b", "fold"]
    merged = deltas[keys + ["delta"]].merge(inner[keys + ["delta_inner"]], on=keys, how="outer", validate="one_to_one", indicator=True)
    if (merged._merge != "both").any():
        raise ValueError("内側の差の表と外側の差が対応しない")
    merged = merged.drop(columns="_merge")
    merged["sign_outer"], merged["sign_inner"] = np.sign(merged.delta).astype(int), np.sign(merged.delta_inner).astype(int)
    merged["agree"] = merged.sign_outer == merged.sign_inner
    return merged


def baseline_table(voltage: np.ndarray, log10_c: np.ndarray) -> pd.DataFrame:
    """基準の予測（0 と train3 の等濃度重みの平均波形）の、fold ごとの区間の MSE。行列 seed・探索の反復は無いので fold ごとに 1 行。"""
    rows = []
    for fold in FOLDS:
        voltage3, log10_c3, held = train3_only(voltage, log10_c, fold)
        predictions = np.stack([np.zeros(600), train3_mean_wave(voltage3, log10_c3)])
        observed = voltage[log10_c == held].mean(0)                                 # held の観測を使うのは得点だけ
        mse = interval_mse(predictions, observed)
        for i, name in enumerate(["zero", "train3_mean"]):
            rows.append(dict(baseline=name, fold=fold, held_out=held, **{f"mse_{k}": float(v[i]) for k, v in mse.items()}))
    return pd.DataFrame(rows)


def baseline_compare(folds: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """モデルの Ē_{m,k}（全区間）と基準の MSE の差（fold ごと）。基準は fold ごとに 1 つで、モデルの行への結合は複製であり独立の件数ではない。"""
    wide = baselines.pivot(index="fold", columns="baseline", values="mse_all").reset_index().rename(
        columns={"zero": "mse_zero", "train3_mean": "mse_train3_mean"})
    out = folds.merge(wide, on="fold", how="left", validate="many_to_one")
    out["minus_zero"] = out["mean"] - out.mse_zero
    out["minus_train3_mean"] = out["mean"] - out.mse_train3_mean
    return out


def aggregate(rows: pd.DataFrame, structures: list, baselines: pd.DataFrame, inner: pd.DataFrame) -> dict:
    """評価用 seed の行（列：CONDITION・structure・rep・fold・eval_seed・mse_all・mse_pre・mse_stim・mse_post）から全部の表。"""
    tables = {"rep_all": rep_table(rows, "mse_all")}
    folds = {name: fold_table(rows, f"mse_{name}").assign(interval=name) for name in INTERVALS}
    tables["fold_mse"] = folds["all"]
    tables["fold_mse_intervals"] = pd.concat(folds.values(), ignore_index=True)
    deltas = fold_deltas(folds["all"], structure_pairs(structures))
    tables["fold_delta"] = deltas
    tables["delta_summary"] = delta_summary(deltas)
    tables["condition_overview"] = condition_overview(tables["delta_summary"])
    interval_deltas = [fold_deltas(folds[name], structure_pairs(structures)).assign(interval=name) for name in INTERVALS]
    tables["fold_delta_intervals"] = pd.concat(interval_deltas, ignore_index=True)
    tables["baselines"] = baselines
    tables["baseline_compare"] = baseline_compare(folds["all"], baselines)
    tables["inner_outer_agreement"] = inner_outer_agreement(deltas, inner)
    return tables


# ---------------------------------------------------------------- 実行
def evaluate(snapshots: list, voltage: np.ndarray, log10_c: np.ndarray, workers: int) -> tuple:
    """全 snapshot の V̂（評価用 seed ごと）を train3 だけで作り、その後で held の個体平均に対する区間の MSE を求める。"""
    tasks = [(s, EVALUATION_SEEDS, *train3_only(voltage, log10_c, s["fold"])) for s in snapshots]
    with ProcessPoolExecutor(workers) as pool:
        predictions = list(pool.map(predict_snapshot, tasks, chunksize=4))
    rows = []
    for s, pred in zip(snapshots, predictions):
        held = sorted(set(log10_c.tolist()))[s["fold"]]
        mse = interval_mse(pred, voltage[log10_c == held].mean(0))                   # held の観測を使うのはここだけ
        for i, seed in enumerate(EVALUATION_SEEDS):
            rows.append(dict(series=s["series"], search_method=s["search_method"], budget=s["budget"], structure=s["structure"], rep=s["rep"],
                             fold=s["fold"], held_out=held, trial=s["trial"], h_source_method=s["h_source_method"], beta=s["beta"],
                             role=role(s["search_method"], s["budget"]), eval_seed=seed, **{f"mse_{k}": float(v[i]) for k, v in mse.items()}))
    return pd.DataFrame(rows), np.stack(predictions)


def write_report(folder: str, search_folder: str, manifest: str, tables: dict, wall: float) -> None:
    """条件・定義・数値の表だけ（解釈は書かない）。"""
    main = tables["delta_summary"][tables["delta_summary"].comparison == "main_vs_S128"]
    lines = ["# 外側の評価（128 ノードの本探索の 480 snapshot）", "",
             f"- 探索：{search_folder}。凍結：{manifest}（照合済み）。仕様：docs/outer_evaluation_128_spec.md。実時間 {wall:.1f} s。",
             "- 主：Ē = 反復 3 × 評価用 seed 5 の 600 フレーム MSE の平均。Δ = Ē_構造 − Ē_S128（fold ごと、負なら誤差が小さい）。主比較は tpe・512。",
             "- 文言は事前に固定した fold_phrase。4/4 でも「統計的に確証」「一般に優れる」とは言わない。", "",
             "## S128 との差（fold ごと）", "", "```", main.to_string(index=False), "```", "",
             "## 範囲・方法・予算の間の符号の一覧（等重みの平均の符号）", "", "```", tables["condition_overview"].to_string(index=False), "```", "",
             "## 基準の予測（fold ごと）", "", "```", tables["baselines"].to_string(index=False), "```", "",
             "表：outer_mse_seed.csv、predictions.npz、rep_all・fold_mse・fold_mse_intervals・fold_delta・delta_summary・condition_overview・"
             "fold_delta_intervals・baselines・baseline_compare・inner_outer_agreement.csv。"]
    open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def main(search_folder: str, manifest: str, manifest_sha256: str, inner_deltas: str, workers: int) -> None:
    from awa_vca.output import run_folder
    from structure_search_128 import load_train
    check_manifest_sha256(manifest, manifest_sha256)
    verify_manifest(manifest, search_files(search_folder) + CODE_FILES + [inner_deltas])
    check_environment(manifest)
    snapshots = load_snapshots(search_folder)
    inner = pd.read_csv(inner_deltas)
    voltage, log10_c = load_train()                                        # 元データの hash は load_train が台帳と照合する
    check_train_data(log10_c)
    with run_folder("outer_evaluation_128", f"外側の評価（探索 {search_folder} の 480 snapshot、凍結 {manifest}）") as folder:
        start = time.perf_counter()
        rows, predictions = evaluate(snapshots, voltage, log10_c, workers)
        baselines = baseline_table(voltage, log10_c)
        wall = time.perf_counter() - start
        rows.to_csv(os.path.join(folder, "outer_mse_seed.csv"), index=False)
        np.savez_compressed(os.path.join(folder, "predictions.npz"), predictions=predictions, eval_seeds=np.array(EVALUATION_SEEDS),
                            keys=np.array([json.dumps([s["series"], s["search_method"], s["budget"], s["structure"], s["rep"], s["fold"]]) for s in snapshots]))
        tables = aggregate(rows, list(STRUCTURES), baselines, inner)
        for name, table in tables.items():
            table.to_csv(os.path.join(folder, f"{name}.csv"), index=False)
        json.dump(dict(search_folder=search_folder, manifest=manifest, manifest_sha256=manifest_sha256, inner_deltas=inner_deltas,
                       evaluation_seeds=EVALUATION_SEEDS, n_snapshots=len(snapshots), workers=workers, wall_seconds=wall),
                  open(os.path.join(folder, "config.json"), "w"), indent=1)
        write_report(folder, search_folder, manifest, tables, wall)
        print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("search_folder")
    parser.add_argument("manifest")
    parser.add_argument("--manifest-sha256", required=True, help="凍結のときに報告した manifest.csv の sha256")
    parser.add_argument("--inner-deltas", required=True, help="外側の前に凍結した内側の fold 別の差の表（inner_fold_deltas.py の出力）")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.search_folder, args.manifest, args.manifest_sha256, args.inner_deltas, args.workers)
