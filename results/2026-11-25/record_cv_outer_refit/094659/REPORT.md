# 記録単位 CV の外側の再学習（第 1 段）

分割セット 5・外側 fold 1。内側で選んだ φ*（selection.json、sha256 cc4a06da1e353832d3204ef25990587a78cccd8f6946921e88e2d8a37b105a07）を、外側学習 48 ペアだけで学習し直した。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json、prepared/data_separation.json）。

## 条件
- 作業 34 件（{'d1_fit': 12, 'd_prep': 4, 'd1_select': 4, 'd2ab_fit': 4, 'ac': 4, 'd2c_fit': 2, 'd2_select': 2, 'b': 1, 'e': 1}）の状態：{'完了': 34}。試行 1 回、同時に動いた最大のプロセス数 4（processes = 4、各 1 スレッド）。
- 凍結の manifest の sha256：23f98b7fa1b5562ffc4894df77a95892114c04f4d1dcf64742cbb6a5b03270ca（freeze_manifest.json、freeze_sha256.txt）。第 2 段にはこの値を渡す。
- 分母の警告（外側学習 48 ペア）：{'W1': True, 'W2': False, 'W3': False}。値は prepared/normalization_scales.csv と frozen/normalization_scales.csv。
- 当てはめの設定・探索範囲・β の格子・開始点・評価回数は、内側と同じ（config は内側の config.json と照合済み）。次点・追加の開始点・評価回数の追加は無い。

## 各モデルの φ* と採点の可否

| model | h | beta | tau_v |
|---|---|---|---|
| A | 12 | 0.0001 |  |
| A_aux | 1 | 1e-08 |  |
| B | 2 | 0.0003162 |  |
| C | 120 | 3.162e-06 | 10 |
| C_aux | 1 | 1e-08 | 0.05623 |
| E |  | 3.162 |  |
| D1 | 0 | 1e-08 |  |
| D1_sens | 1 | 0.01 |  |
| D2 | 0 | 1 |  |
| D2_sens | 1 | 1 |  |

選択失敗（内側の選択が選択不能。再学習を作らない）：無し

採点の可否（主の代表解のラベル、感度の代表解の有無、理由）は frozen/models.json。D の候補の表は frozen/d_representatives.json。

## 何を支持し、何を支持しないか
- この段は、固定した φ* の外側学習での再学習と予測の保存だけで、採点していない。外側の得点は見ていない。
- 予測の保存・凍結は、モデルが良いことも、実装に不具合が無いことも意味しない。採点は第 2 段で、凍結の manifest の sha256 が一致したときだけ行う。
- 主の代表解が最適化解か特殊解でないモデルは、次点に切り替えず「採点不能」として扱う（感度の代表解は別に保存した）。
