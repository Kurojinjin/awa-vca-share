"""記録単位 CV の展開の集計への補足（2026-11-25）。保存済みの記録だけを読み、新しい計算・採点はしない。

1. 感度版（D1_sens・D2_sens）の特殊解の採用：固定の集計（record_cv_expansion_aggregate.py cadab362…）の special_rates は、
   感度版の行でも連鎖の「主の代表解」（representative）で数えている。感度版の予測に使うのは「感度の代表解」（sensitivity_representative。
   record_cv_outer_refit.py の models.json、awa_vca/record_cv_outer.py）なので、予測に使った代表解で数え直した表を別に出す。固定の集計は変えない。
2. 台帳に記録したソルバーの RuntimeWarning の 3 系列が、主版・感度版の代表解（外側の最終予測、内側の選択に使った代表解）に使われたかの対応付け。

使い方：python record_cv_expansion_supplement.py <集計の結果フォルダ> <展開の結果フォルダ> <台帳の sha256>
"""
import os
import sys

import pandas as pd

import record_cv_expansion as exp
import record_cv_inner as ri
from awa_vca import data
from awa_vca.check_folder import run_folder

PURPOSE = "記録単位 CV の展開の集計への補足（感度版の特殊解の数え直し、RuntimeWarning の系列と代表解の対応。保存済みの記録だけ）"
SPECIALS = ("S_C", "S_D1")
WARNING_SERIES = [   # (fold, 段, 作業 ID, 内側 fold)：台帳の報告（2026-11-25 114716）で警告の数が 0 でなかった作業
    ("3-4", "refit", "d1_fit:h1:b3:D1-b", None),
    ("4-1", "inner", "d1_fit:k2:h1:b4:D1-c", 2),
    ("4-1", "inner", "d2ab_fit:k3:h1:b4:D2-a", 3),
]


def special_by_prediction(reps: pd.DataFrame) -> pd.DataFrame:
    """予測に使った代表解で数えた特殊解の採用：D1・D2 は主の代表解、D1_sens・D2_sens は感度の代表解。"""
    used = reps.representative.where(~reps.model.str.endswith("_sens"), reps.sensitivity_representative)
    reps = reps.assign(used_representative=used, used_is_special=used.isin(SPECIALS))
    scored = reps[reps.status == "採点"]
    rows = [dict(model=m, basis="感度の代表解" if m.endswith("_sens") else "主の代表解", n_scored=len(g), n_special=int(g.used_is_special.sum()),
                 rate=f"{int(g.used_is_special.sum())}/{len(g)}", folds_special=";".join(g[g.used_is_special].fold))
            for m, g in scored.groupby("model", sort=False)]
    return reps, pd.DataFrame(rows)


def series_of(task: str) -> tuple:
    """作業 ID → (連鎖の (h, b) の文字列, 開始点の名前)。例 d1_fit:k2:h1:b4:D1-c → ("h1:b4", "D1-c")。"""
    parts = task.split(":")
    return ":".join(p for p in parts if p[0] in "hb" and p[1:].isdigit()), parts[-1]


def warning_rows(ledger: dict) -> list:
    rows = []
    for fold, stage, task, k in WARNING_SERIES:
        entry = ledger["folds"][fold]
        hb, start = series_of(task)
        chain_kind = "d1_select" if task.startswith("d1_fit") else "d2_select"
        if stage == "refit":
            reps = ri.read_json(os.path.join(entry["refit"]["folder"], "frozen", "d_representatives.json"))
            rep = reps[f"{chain_kind}:{hb}"]
            names = dict(main=rep["name"], sens=rep["sensitivity_name"])
            models = ri.read_json(os.path.join(entry["refit"]["folder"], "frozen", "models.json"))
            users = [m for m in ("D1", "D1_sens", "D2", "D2_sens") if models[m]["task"] == f"{chain_kind}:{hb}"
                     or (chain_kind == "d1_select" and m.startswith("D2") and models[m]["task"] == f"d2_select:{hb}")]
        else:
            result = ri.read_json(os.path.join(entry["inner"]["folder"], "tasks", f"{chain_kind}:k{k}:{hb}", "result.json"))
            names = dict(main=result["name"], sens=result["sensitivity_name"])
            selection = ri.read_json(os.path.join(entry["inner"]["folder"], "selection.json"))["models"]
            h, b = int(hb.split(":")[0][1:]), int(hb.split(":")[1][1:])
            index = h * 5 + b                       # D の候補の番号 = h の順 → β の順（B_D 5 点）
            family = ("D1", "D1_sens") if chain_kind == "d1_select" else ("D2", "D2_sens")
            users = [m for m in family if selection[m].get("index") == index]
        warned = {start + "+cont"}                  # 警告は継続の段だけ（solver_warning_count_first = 0）
        rows.append(dict(fold=fold, stage=stage, task=task, inner_fold=k, chain=f"{chain_kind}:{hb}", main_representative=names["main"],
                         sensitivity_representative=names["sens"], warned_point=";".join(sorted(warned)),
                         warned_point_used_main=names["main"] in warned, warned_point_used_sens=names["sens"] in warned,
                         same_series_used=any(str(n).split("+")[0] == start for n in names.values()),
                         models_with_this_phi=";".join(users)))
    return rows


def main(aggregate_folder: str, expansion_folder: str, ledger_sha256: str) -> int:
    ledger = exp.read_ledger(expansion_folder, ledger_sha256)
    reps = pd.read_csv(os.path.join(aggregate_folder, "d_representatives_by_fold.csv"))
    reps, rates = special_by_prediction(reps)
    warnings = pd.DataFrame(warning_rows(ledger))
    with run_folder("record_cv_expansion_supplement", PURPOSE) as out:
        print("結果フォルダ:", out, flush=True)
        reps.to_csv(os.path.join(out, "d_representatives_used.csv"), index=False)
        rates.to_csv(os.path.join(out, "special_rates_by_prediction.csv"), index=False)
        warnings.to_csv(os.path.join(out, "warning_series_usage.csv"), index=False)
        ri.write_json(os.path.join(out, "inputs.json"), dict(aggregate_folder=aggregate_folder, expansion_folder=expansion_folder, ledger_sha256=ledger_sha256,
                                                            code={"record_cv_expansion_supplement.py": data.file_sha256("record_cv_expansion_supplement.py")}))
    print(out)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("使い方: python record_cv_expansion_supplement.py <集計の結果フォルダ> <展開の結果フォルダ> <台帳の sha256>")
    sys.exit(main(*sys.argv[1:]))
