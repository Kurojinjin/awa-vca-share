"""記録単位 CV の 20 fold の内訳の表（分割表 data/record_cv/splits.csv を並べ直すだけ。V・Ca のデータは読まない）。

表 1 folds：fold ごとの seed、外側学習・外側評価の記録数（濃度別）、内側 3 分割の内側検証の記録数。
表 2 membership：記録 × 分割セットで、その記録が外側評価に入る fold の番号（各セットで 1 回）。
表 3 eval_records：fold ごとの外側評価 16 記録の名前（濃度別）。
使い方：python record_cv_fold_layout.py
"""
import os

import pandas as pd

from awa_vca import data
from awa_vca.check_folder import run_folder

SPLITS = "data/record_cv/splits.csv"
CONCENTRATIONS = [-9, -8, -7, -6, -5]


def short(pair_id: str) -> str:
    """Fig1D_N2_c-5_col03 → c-5_03。"""
    return pair_id.replace("Fig1D_N2_", "").replace("_col", "_")


def fold_table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, f), g in s.groupby(["split_set", "outer_fold"]):
        ev, tr = g[g.role == "outer_eval"], g[g.role == "outer_train"]
        row = dict(split_set=k, outer_fold=f, split_seed=int(g.split_seed.iloc[0]), n_train=len(tr), n_eval=len(ev))
        row |= {f"eval_{c}": int((ev.log10_concentration == c).sum()) for c in CONCENTRATIONS}
        row |= {f"inner_val_{i}": int((tr.inner_fold == i).sum()) for i in (1, 2, 3)}
        rows.append(row)
    return pd.DataFrame(rows)


def membership(s: pd.DataFrame) -> pd.DataFrame:
    ev = s[s.role == "outer_eval"]
    table = ev.pivot_table(index=["log10_concentration", "pair_id"], columns="split_set", values="outer_fold", aggfunc="first")
    if table.isna().any().any() or len(table) != 64:
        raise ValueError("各記録が各セットでちょうど 1 回外側評価に入る、になっていない")
    table.columns = [f"set_{c}" for c in table.columns]
    return table.reset_index().assign(record=lambda t: t.pair_id.map(short)).drop(columns="pair_id")


def eval_records(s: pd.DataFrame) -> pd.DataFrame:
    ev = s[s.role == "outer_eval"].sort_values("pair_id")
    rows = []
    for (k, f), g in ev.groupby(["split_set", "outer_fold"]):
        row = dict(fold=f"{k}-{f}")
        row |= {f"10^{c}": " ".join(short(p) for p in g[g.log10_concentration == c].pair_id) for c in CONCENTRATIONS}
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + body)


def main() -> int:
    s = pd.read_csv(SPLITS)
    tables = dict(folds=fold_table(s), membership=membership(s), eval_records=eval_records(s))
    with run_folder("record_cv_fold_layout", f"記録単位 CV の 20 fold の内訳の表（{SPLITS} を並べ直すだけ）") as out:
        for name, t in tables.items():
            t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        with open(os.path.join(out, "REPORT.md"), "w") as f:
            f.write(f"# 記録単位 CV の 20 fold の内訳\n\n- 分割表：`{SPLITS}`（sha256 {data.file_sha256(SPLITS)}）\n\n"
                    "## fold ごとの記録数\n" + markdown(tables["folds"]) + "\n\n## 記録 × セット：外側評価に入る fold\n" + markdown(tables["membership"]) +
                    "\n\n## fold ごとの外側評価の記録\n" + markdown(tables["eval_records"]) + "\n")
        for t in tables.values():
            print(markdown(t))
            print()
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
