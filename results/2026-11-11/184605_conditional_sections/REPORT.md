# 軸ごとの条件付きの断面（選択には使わない）

- 探索の結果フォルダ：results/2026-11-11/153312_structure_search_128（読むだけ。h*・snapshot は上書きしていない）。対象：系列 wide、方法 tpe、予算 512 の h*：60 個。
- 各 h* で、その構造の探索変数の 1 つだけを wide の範囲（{'leak': (0.001, 1.0), 'input_scale': (0.001, 10.0), 'inter_scale': (0.001, 10.0)}）で 13 点（対数で等間隔、両端を含む。α は上端の 1 を含む）に動かし、他の変数は h* に固定した。
- 各点の内側の J(h)・J(h, β)・β* は、探索と同じ計算（point_states と fold_record：選択用 seed 5 つ、その fold の train3 だけ、plan.json の格子）。β* は格子の全点から選び、同値は大きい β。外側 held の観測は、fold_record が得点の関数に渡す前に除いている。
- h* の確認：記録の J と再計算の J が == で一致：60 / 60。
- 出力：sections.csv（2340 行：構造・反復・fold・軸・点の番号・変数の値・J・β*・beta_index・j_beta。hstar_value・hstar_j は h* の値と記録の J）、hstar_check.csv（60 行）。
- 並列：ProcessPoolExecutor 8 プロセス（スレッド 1）。

## 構造 × 軸の行数
```
structure        axis  n_rows
     S128       alpha     156
     S128 input_scale     156
     S256       alpha     156
     S256 input_scale     156
     T128     alpha_s     156
     T128     alpha_v     156
     T128 input_scale     156
     T128 inter_scale     156
T128-both     alpha_s     156
T128-both     alpha_v     156
T128-both input_scale     156
T128-both inter_scale     156
T128-tied       alpha     156
T128-tied input_scale     156
T128-tied inter_scale     156
```
