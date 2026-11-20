# 短い確認 1 回目（置き換え済み）

`search_compare.py --replicates 0 1 --budget 24`。評価・照合は正常に終わった。
ただし、比較の時点（32・64・128）がすべて予算 24 を超えたため、`comparison.csv` が空になった。
比較の時点に予算そのものを加えるよう直し、`210840_search_method_smoke` で再実行した。評価値は同じだった。
