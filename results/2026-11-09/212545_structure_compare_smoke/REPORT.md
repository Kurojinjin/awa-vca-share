# 構造比較の短い確認（探索 1 回、予算 8）

- スクリプト：`structure_compare.py --searches 1 --budget 8 --name structure_compare_smoke`。設計は `docs/structure_comparison_design.md` 第 2 版。
- 実時間 35 s、CPU 時間 34 s（1 スレッド）。
- 照合：T100 の経路で、旧候補 0〜15 の S1 を相対差 0 で再現した（`old_reproduction.csv`）。参照の値（内挿 −8：0.0449、−6：0.0564、最近傍 0.1394 / 0.0626）は、旧探索の `references.csv` と一致した。
- 出力：全ファイルがそろった。fresh の S1 は、選んだ (h*, β*) を固定し、5 seed × 4 fold で評価した（`fresh_scores.csv` 100 行）。差は fresh seed ごとと平均で残した。
- 1 評価あたりの時間（中央値）：T100 0.48 s、S100 0.29 s、S200 0.75 s、T100-both 0.75 s、T100-tied 0.52 s。
- 予算 8 の数値は動作確認のためのもので、比較の結論には使わない。
