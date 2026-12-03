# 115611/REPORT.md への訂正注記の変更記録

集計（record_cv_expansion_aggregate.py、sha256 cadab362… で固定）が出力した REPORT.md に、利用者の指示で訂正注記を追記した。自動生成された本文・表は保持した。CSV・予測・採点値は変更していない。

| 日時（JST） | 内容 | 変更後の REPORT.md の sha256 |
|---|---|---|
| 2026-11-25 午後 | 出力時（集計コードの出力のまま） | 28331a1eaf7f469f6568bccebf49a97b81f55a90c6312d7474e60d300414bc10 |
| 2026-11-25 午後 | 冒頭の訂正注記と、特殊解の表の直前の 1 行を追記（D1_sens・D2_sens の特殊解の数は主の代表解を数えた値で、正式な値は supplement/115746 を参照） | 996c3f6e08add9e2a645106a51b5d474b8dc636be9b9561999221e275c4bcb2f |
| 2026-11-25 14 時台 | 冒頭の注記の文言を「自動生成された本文・表は保持し、訂正注記を追記した」に直し、CSV 等を変えていないこと、この記録の場所を追記 | 52a8c20ae0eed93b2b1eaab4dc659421743f3aea5aa05a2eed159b277efb3505 |

正式な参照先：`results/2026-11-25/record_cv_expansion_supplement/115746/special_rates_by_prediction.csv`、`d_representatives_used.csv`。予測に使った代表解の種類（一次最適性の達成を含む）は `results/2026-11-25/record_cv_expansion_figures/140450/representative_kinds.csv`。
