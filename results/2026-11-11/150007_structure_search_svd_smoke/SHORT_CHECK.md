# SVD の経路の短い確認（2026-11-11）

この確認は全探索ではない。実データの内側の J だけを使い、外側 held は計算していない。

- **目的**：改修後の探索コード（設計行列の SVD、外部の β の格子、current・wide の系列）が実データで動くことと、時間・メモリを確かめる。
- **格子**：短い確認のためだけの仮の 35 点（10⁻¹²〜10⁵、0.5 桁刻み）。本探索の格子としては未確定である。
- **コマンド**：`structure_search_128.py --series current wide --structures T128 S256 --reps 1 --folds 0 1 2 3 --n-init 8 --budgets 12 16 --beta-grid <仮の格子> --name structure_search_svd_smoke`
- **結果**
  - 終了コード 0、実時間 6 分 25 秒、最大メモリ 190 MB。
  - 記録は 384 件。全件の beta_grid_sha256 が plan.json と一致し、j_beta は 35 点だった。
- **時間（中央値）**

| 構造 | 状態の生成 | 読み出し（外側 1 fold、選択用 seed 5 × 内側 3 fold × 35 β） |
|---|---|---|
| T128 | 0.47 s | 0.41 s |
| S256 | 0.65 s | 1.06 s |

- **容量**：1 記録あたり 13.6 kB（evaluations.jsonl）。
