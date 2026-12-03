# 結合モデルの簡略確認：時間測定（第 1 段）

- fold 1-1、開始点 1 つ（Sobol の最初の点）。外側評価の V・Ca は読んでいない。
- prepare 0.1 s、fit 111.5 s（残差の評価 5923 回、非有限 0 回）、analyze 0.4 s。
- 終点（first = 第 1 段、continued = 継続）
| start | stage | status | nfev | loss | q_opt | met | seconds |
|---|---|---|---|---|---|---|---|
| 0 | first | 2 | 367 | 0.732 | 9.64e-06 | False | 107 |
| 0 | continued | 1 | 19 | 0.732 | 7.63e-07 | True | 4.79 |

- 見込み：CPU = 4 fold × (prepare + 4 開始点 × fit(1 開始点の実測) + analyze)、壁時計 = CPU / min(processes, 4)。開始点の収束の速さで変わる（1 点の実測）。CPU 29.8 分、4 並列の壁時計 7.4 分。
