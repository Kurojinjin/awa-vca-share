"""外側の評価（outer_evaluation_128.py）の完了後の確認と、出力の hash の凍結（2026-11-12 の指示 3・5 節）。読むだけで、予測・得点は計算しない。

確かめること：
  config.json の manifest の sha256、日付フォルダの README の状態
  outer_mse_seed.csv：2,400 行、鍵（条件・構造・反復・fold・評価用 seed）の欠け・重複が無い、snapshot の 480 件と鍵・試行・β* が一致、各 snapshot の seed が評価用 seed
  NaN・Inf の数（列ごと）と、相対差の未定義（relative_undefined）の数を分けて数える
  全区間の MSE と 3 区間の平均の照合、predictions.npz の刺激前（フレーム 0〜199）が厳密に 0、予測の並びが snapshot と同じ
  基準の予測が (baseline, fold) ごとに 1 行
  元の探索結果：manifest の kind = search の全ファイルの sha256 が一致
出力（新しい結果フォルダ）：checks.json、nonfinite.csv、output_sha256.csv、REPORT.md
使い方：python outer_run_checks.py <外側の結果フォルダ> <manifest.csv> <探索の結果フォルダ>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import outer_evaluation_128 as oe
from awa_vca.data import file_sha256
from awa_vca.output import run_folder

KEY = ["series", "search_method", "budget", "structure", "rep", "fold"]
N_ROWS = 480 * 5


def check_rows(rows: pd.DataFrame, snapshots: list) -> dict:
    expected = pd.DataFrame([dict(series=s["series"], search_method=s["search_method"], budget=s["budget"], structure=s["structure"],
                                  rep=s["rep"], fold=s["fold"], trial_expected=s["trial"], beta_expected=s["beta"]) for s in snapshots])
    merged = rows.merge(expected, on=KEY, how="outer", validate="many_to_one", indicator=True)
    seeds_ok = rows.groupby(KEY).eval_seed.apply(lambda x: list(x) == oe.EVALUATION_SEEDS).all()
    return dict(n_rows=len(rows), n_rows_ok=len(rows) == N_ROWS, n_duplicate_keys=int(rows.duplicated(KEY + ["eval_seed"]).sum()),
                n_unmatched=int((merged._merge != "both").sum()), n_snapshots_in_rows=int(rows[KEY].drop_duplicates().shape[0]),
                trial_beta_match=bool(((merged.trial == merged.trial_expected) & (merged.beta == merged.beta_expected)).all()),
                seeds_ok=bool(seeds_ok),
                interval_ok=bool(np.allclose(rows.mse_all, (rows.mse_pre + rows.mse_stim + rows.mse_post) / 3, rtol=1e-12, atol=0)))


def nonfinite(folder: str) -> pd.DataFrame:
    out = []
    for name in sorted(f for f in os.listdir(folder) if f.endswith(".csv")):
        table = pd.read_csv(os.path.join(folder, name))
        for column in table.select_dtypes("number").columns:
            values = table[column].to_numpy(float)
            out.append(dict(file=name, column=column, n_nan=int(np.isnan(values).sum()), n_inf=int(np.isinf(values).sum())))
    return pd.DataFrame(out)


def main(outer: str, manifest: str, search_folder: str) -> None:
    config = json.load(open(os.path.join(outer, "config.json")))
    checks = dict(manifest_sha256_in_config=config["manifest_sha256"], manifest_sha256_now=file_sha256(manifest),
                  manifest_match=config["manifest_sha256"] == file_sha256(manifest))
    day = os.path.dirname(outer.rstrip("/"))
    readme = [line for line in open(os.path.join(day, "README.md")) if os.path.basename(outer.rstrip("/")) in line]
    checks["readme_row"] = readme[-1].strip() if readme else None
    snapshots = oe.load_snapshots(search_folder)
    rows = pd.read_csv(os.path.join(outer, "outer_mse_seed.csv"), float_precision="round_trip")   # β* を == で照合するため
    checks.update(check_rows(rows, snapshots))
    npz = np.load(os.path.join(outer, "predictions.npz"))
    keys = [json.loads(k) for k in npz["keys"]]
    checks["prediction_order_ok"] = keys == [[s["series"], s["search_method"], s["budget"], s["structure"], s["rep"], s["fold"]] for s in snapshots]
    checks["prestimulus_prediction_zero"] = bool((npz["predictions"][:, :, :200] == 0).all())
    checks["prediction_shape"] = list(npz["predictions"].shape)
    baselines = pd.read_csv(os.path.join(outer, "baselines.csv"))
    checks["baselines_unique"] = bool(len(baselines) == 8 and not baselines.duplicated(["baseline", "fold"]).any())
    deltas = pd.read_csv(os.path.join(outer, "fold_delta.csv"))
    checks["n_relative_undefined"] = int(deltas.relative_undefined.sum())
    table = pd.read_csv(manifest)
    search = table[table.kind == "search"]
    changed = [f for f, h in zip(search.file, search.sha256) if file_sha256(f) != h]
    checks.update(n_search_files=len(search), n_search_changed=len(changed))
    bad = nonfinite(outer)
    with run_folder("outer_run_checks", f"外側の評価の完了後の確認と出力の hash（{outer}）") as folder:
        bad.to_csv(os.path.join(folder, "nonfinite.csv"), index=False)
        files = sorted(os.path.join(d, f) for d, _, fs in os.walk(outer) for f in fs)
        pd.DataFrame([dict(file=f, sha256=file_sha256(f), bytes=os.path.getsize(f)) for f in files]).to_csv(os.path.join(folder, "output_sha256.csv"), index=False)
        checks["output_sha256_csv"] = file_sha256(os.path.join(folder, "output_sha256.csv"))
        json.dump(checks, open(os.path.join(folder, "checks.json"), "w"), indent=1, ensure_ascii=False)
        lines = ["# 外側の評価の完了後の確認", "", f"- 外側の結果フォルダ：{outer}。manifest：{manifest}。", "",
                 "```", json.dumps(checks, indent=1, ensure_ascii=False), "```", "",
                 f"- NaN・Inf（列ごと、nonfinite.csv）：NaN の合計 {int(bad.n_nan.sum())}、Inf の合計 {int(bad.n_inf.sum())}。"
                 "相対差の NaN は relative_undefined の数（上）と照合する。",
                 f"- 出力の hash：output_sha256.csv（{len(files)} ファイル）。"]
        open(os.path.join(folder, "REPORT.md"), "w").write("\n".join(lines) + "\n")
        print(folder)
        print(json.dumps(checks, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
