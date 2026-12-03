# 記録単位 CV の外側の再学習（第 1 段）

分割セット 2・外側 fold 2。内側で選んだ φ*（selection.json、sha256 6bf737726168ee728e4202d7af8eeec243d249f0aefc38954e788066efc8d769）を、外側学習 48 ペアだけで学習し直した。外側評価の 16 ペアの列は読んでいない（prepared/columns_read.json、prepared/data_separation.json）。

## 条件
- 作業 15 件（{'ac': 4, 'd1_fit': 3, 'd2ab_fit': 2, 'd_prep': 1, 'd1_select': 1, 'd2c_fit': 1, 'd2_select': 1, 'b': 1, 'e': 1}）の状態：{'完了': 15}。試行 1 回、同時に動いた最大のプロセス数 4（processes = 4、各 1 スレッド）。
- 凍結の manifest の sha256：bd95f15dc3618e9954365450a8aeacca450dbdc0f488225ec2457ba548ebfd38（freeze_manifest.json、freeze_sha256.txt）。第 2 段にはこの値を渡す。
- 分母の警告（外側学習 48 ペア）：{'W1': True, 'W2': False, 'W3': False}。値は prepared/normalization_scales.csv と frozen/normalization_scales.csv。
- 当てはめの設定・探索範囲・β の格子・開始点・評価回数は、内側と同じ（config は内側の config.json と照合済み）。次点・追加の開始点・評価回数の追加は無い。

## 各モデルの φ* と採点の可否

| model | h | beta | tau_v |
|---|---|---|---|
| A | 54 | 0.001 |  |
| A_aux | 1 | 1e-08 |  |
| B | 65 | 0.0001 |  |
| C | 108 | 0.0003162 | 0.1334 |
| C_aux | 1 | 1e-08 | 0.05623 |
| E |  | 1 |  |
| D1 | 1 | 0.0001 |  |
| D1_sens | 1 | 0.0001 |  |
| D2 | 1 | 0.0001 |  |
| D2_sens | 1 | 0.0001 |  |

選択失敗（内側の選択が選択不能。再学習を作らない）：無し

採点の可否（主の代表解のラベル、感度の代表解の有無、理由）は frozen/models.json。D の候補の表は frozen/d_representatives.json。

## 何を支持し、何を支持しないか
- この段は、固定した φ* の外側学習での再学習と予測の保存だけで、採点していない。外側の得点は見ていない。
- 予測の保存・凍結は、モデルが良いことも、実装に不具合が無いことも意味しない。採点は第 2 段で、凍結の manifest の sha256 が一致したときだけ行う。
- 主の代表解が最適化解か特殊解でないモデルは、次点に切り替えず「採点不能」として扱う（感度の代表解は別に保存した）。
