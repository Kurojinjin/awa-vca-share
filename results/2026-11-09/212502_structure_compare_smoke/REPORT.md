# 構造比較の短い確認 1 回目（失敗）

`structure_compare.py --searches 1 --budget 8`。fresh での再評価に入ったところで止まった（TypeError）。

原因：
- T 系は z が 4 列、S 系は 2 列で、`evaluations.csv` に追記するときに列がずれた。
- そのため `params` の欄に数値が入り、読み直せなかった。

z の列を全候補で z0〜z3 にそろえ（使わない列は NaN）、`212545_structure_compare_smoke` で再実行した。
