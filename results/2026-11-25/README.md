# 2026-11-25 の実行結果

| 開始（JST） | 結果フォルダ | 目的 | 状態 |
|---|---|---|---|
| 11:43:58 | [record_cv_outer_refit/](record_cv_outer_refit/)（最後の実行 114358） | 記録単位 CV の外側の再学習（分割セット 1・外側 fold 1、内側で選んだ φ* を外側学習 48 ペアで学習し直す） | 完了 |
| 11:09:08 | [record_cv_inner/](record_cv_inner/)（最後の実行 110908） | 記録単位 CV の内側 3 fold（分割セット 1・外側 fold 1）の候補の学習と選択 | 完了 |
| 11:47:16 | [record_cv_expansion_ledger_report/](record_cv_expansion_ledger_report/)（最後の実行 114716） | 記録単位 CV の展開の凍結台帳の報告（採点の前。台帳と各段の記録だけを読む） | 完了 |
| 11:55:29 | [record_cv_expansion_score/](record_cv_expansion_score/)（最後の実行 115529） | 記録単位 CV の展開の採点（台帳が最終のときだけ、完了した追加 fold の凍結を採点する） | 完了 |
| 11:55:48 | [record_cv_outer_score/](record_cv_outer_score/)（最後の実行 115548） | 記録単位 CV の外側の採点（凍結した予測を外側評価 16 ペアの濃度別平均で採点する） | 完了 |
| 11:56:11 | [record_cv_expansion_aggregate/](record_cv_expansion_aggregate/)（最後の実行 115611） | 記録単位 CV の展開の集計（fold 別・分割セット別・参照との差・モデル間の差。採点の後） | 完了 |
| 11:57:46 | [record_cv_expansion_supplement/](record_cv_expansion_supplement/)（最後の実行 115746） | 記録単位 CV の展開の集計への補足（感度版の特殊解の数え直し、RuntimeWarning の系列と代表解の対応。保存済みの記録だけ） | 完了 |
| 14:04:50 | [record_cv_expansion_figures/](record_cv_expansion_figures/)（最後の実行 140450） | 記録単位 CV の展開（20 fold）の結果の図表（保存済みの CSV だけを読む。fold 単位の対応差・濃度別 Q_c・代表解の種類・正規化の感度） | 完了 |
| 16:42:53 | [v_conclusion_overview/](v_conclusion_overview/)（最後の実行 164253） | V の記録単位 CV（20 fold）の比較構成と、結果から言える範囲の概観図（保存済みの CSV だけを読む） | 完了 |
