# 記録単位 CV の外側の再学習（第 1 段）

分割セット 4・外側 fold 4。内側で選んだ φ*（selection.json、sha256 bde70a407154fcdb0ed99feb5469efd6383ae896a5b375456c3266cc11b72ef8）を、外側学習 48 ペアだけで学習し直した。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json、prepared/data_separation.json）。

## 条件
- 作業 20 件（{'d1_fit': 6, 'ac': 4, 'd_prep': 2, 'd2ab_fit': 2, 'd1_select': 2, 'd2c_fit': 1, 'd2_select': 1, 'b': 1, 'e': 1}）の状態：{'完了': 20}。試行 1 回、同時に動いた最大のプロセス数 4（processes = 4、各 1 スレッド）。
- 凍結の manifest の sha256：aa0e4c5df9d5784fffdcbd567a302eae8513f7a135a9c6b63e0e76f056073fec（freeze_manifest.json、freeze_sha256.txt）。第 2 段にはこの値を渡す。
- 分母の警告（外側学習 48 ペア）：{'W1': True, 'W2': False, 'W3': False}。値は prepared/normalization_scales.csv と frozen/normalization_scales.csv。
- 当てはめの設定・探索範囲・β の格子・開始点・評価回数は、内側と同じ（config は内側の config.json と照合済み）。次点・追加の開始点・評価回数の追加は無い。

## 各モデルの φ* と採点の可否

| model | h | beta | tau_v |
|---|---|---|---|
| A | 12 | 3.162e-05 |  |
| A_aux | 1 | 1e-06 |  |
| B | 124 | 0.03162 |  |
| C | 12 | 3.162e-05 | 0.02371 |
| C_aux | 1 | 1e-06 | 0.01 |
| E |  | 0.3162 |  |
| D1 | 1 | 0.0001 |  |
| D1_sens | 1 | 0.0001 |  |
| D2 | 0 | 0.0001 |  |
| D2_sens | 0 | 0.0001 |  |

選択失敗（内側の選択が選択不能。再学習を作らない）：無し

採点の可否（主の代表解のラベル、感度の代表解の有無、理由）は frozen/models.json。D の候補の表は frozen/d_representatives.json。

## 何を支持し、何を支持しないか
- この段は、固定した φ* の外側学習での再学習と予測の保存だけで、採点していない。外側の得点は見ていない。
- 予測の保存・凍結は、モデルが良いことも、実装に不具合が無いことも意味しない。採点は第 2 段で、凍結の manifest の sha256 が一致したときだけ行う。
- 主の代表解が最適化解か特殊解でないモデルは、次点に切り替えず「採点不能」として扱う（感度の代表解は別に保存した）。
