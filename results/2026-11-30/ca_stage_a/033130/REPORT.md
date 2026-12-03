# 段階 A：時間測定

- fold 1-1、上限 300 s、経過 146 s。内側 V̂ の学び直しの分は含めない（実装しない。内側で選ぶのは直接 Ca の β だけで、これは V̂ に依らない）。
- 測った単位（秒）
| unit | seconds |
|---|---|
| load | 0.825 |
| context | 0.332 |
| description | 0.00507 |
| direct | 0.852 |
| main:standard:linear | 0.621 |
| main:standard:linear_relu | 0.392 |
| main:standard:gated | 1.39 |
| main:standard:exp | 1.16 |
| main:records:linear | 6.25 |
| main:records:linear_relu | 3.09 |
| main:records:gated | 9.96 |
| main:records:exp | 20.2 |
| sensitivity:standard:linear | 0.714 |
| sensitivity:standard:linear_relu | 0.462 |
| sensitivity:standard:gated | 1.16 |
| sensitivity:standard:exp | 5.19 |
| sensitivity:records:linear | 6.75 |
| sensitivity:records:linear_relu | 3.44 |
| sensitivity:records:gated | 82.9 |

- 見込み式：T_fold = t_読み込み + t_文脈 + t_記述 + Σ_(行, 腕, 候補) t(境界, 腕の種類, 候補)（直接 Ca は t_直接。固定の行は、固定で当てはめ直す fold の割合を掛ける。σ の入れ替えは当てはめなし）；壁時計 = 20 · T_fold / processes。腕の種類 = 標準（モデル V・観測 V（濃度別平均）・摂動）か、観測 V（各記録）。内側 V̂ の学び直しは含めない。
- 1 fold 415 s、全体の CPU 2.30 時間、4 並列の壁時計 0.58 時間。
- 条件 3（30 時間超なら開かない）：当たらない。
