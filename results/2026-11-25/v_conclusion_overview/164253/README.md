# V 応答モデルの比較構成と結論の範囲（概観図）

2026-11-25 作成。保存済みの CSV と文書だけから作った、論文向けの概観図です。新しい学習・探索・CV・再採点・検定はしていません。既存の結果・REPORT・方法図は変えていません。

## ファイル

| ファイル | 内容 |
|---|---|
| `v_conclusion_overview.{svg,pdf,png}` | 概観図（約 284 × 201 mm。SVG は文字を編集できる。PNG は確認用） |
| `captions_ja.md` | 日本語の図注 |
| `comparison_table.md` | 補足：比較の対応表（そろえたもの・違うもの・結果・読み方） |
| `claims_evidence.md` | 図中の主張と、その根拠の対応表 |
| `comparison_counts.csv` | 図 B の 14 の比較の件数と平均差 |
| `reference_counts.csv` | 参照との件数、10⁻⁹ で予測 0 より誤差の大きい fold 数 |
| `train_mean_contribution_by_concentration.csv` | モデル − 学習平均の ΔJ の、濃度別の寄与（fold 平均） |
| `minus9_share_of_jout.csv` | J_out に占める 10⁻⁹ の Q の割合（fold 中央値） |
| `inputs.json` | 入力 CSV と生成コードの完全な sha256、floor の件数 |

## 参照した資料

- 数値（読み込み。sha256 は inputs.json）：
  - 集計 115611：primary_common_fold_summary、primary_reference_counts、reference_difference_by_concentration、denominators_by_fold、scores_by_fold。
  - 図表 140450：paired_summary、worse_than_zero_counts、representative_kinds。
  - 補足 115746：special_rates_by_prediction（特殊解は正式な値 2・2・0・0 で照合）。
- 文書：
  - CLAUDE.md。
  - `docs/v_record_cv_design.md`（1〜3 節・5 節）、`docs/v_record_cv_inner_plan.md`（1.2 節）、`docs/v_record_cv_expansion_plan.md`（0・3・5 節）、`docs/handoff.md`（2026-11-25 の項）。
  - 115611/REPORT.md の訂正注記。
  - 方法図 `figures/v_method/`（sources.md、図 1 の新版）。
  - config：`configs/record_cv_inner.json`。
- 使わなかった資料：
  - `docs/v_structure_extension_plan.md`：旧来の濃度 LOCO 検証の計画で、今回の記録単位 CV とは別の検証。
  - `docs/v_record_cv_discussion.md`：存在しない。

## 生成コード

- `v_conclusion_overview.py`（sha256 9a38d4e8aa27d434a303b7ecd7c444520a228c614713cc0d7759d58a45b79fbd）。
- 描画の部品と色は、`figures/v_method/make_method_figures.py`（e1d0374c…f637、変更なし）を使う。
- スクリプトは、図に描く件数を、依頼文の照合値と 2 つの保存 CSV（140450 と 115611）の両方と照らす。一致しなければ止まる（描かない）。照合したもの：
  - 14 の比較。
  - 参照の件数。
  - 特殊解の数。

## 再生成

```
cd /data/Users/kuroki/awa-vca
/home/kuroki/mambaforge/envs/RC/bin/python v_conclusion_overview.py \
  results/2026-11-25/record_cv_expansion_aggregate/115611 \
  results/2026-11-25/record_cv_expansion_supplement/115746 \
  results/2026-11-25/record_cv_expansion_figures/140450
```

- 実行ごとに `results/<日付>/v_conclusion_overview/<時刻>/` に新しく出る。数秒で終わる。
- 図注・対応表・README は手で書いた文書なので、再生成では作られない。
- 動作確認した環境：matplotlib 3.9.2、Noto Sans CJK JP。PDF はフォントを Type 42 で埋め込む。

## 色と線

- モデルの箱の色は、方法図と同じ。灰は明示の電位なし（A・B・E・A_aux）、青は明示の電位 v あり（C・D1・D2）。破線の箱は補助版・感度版。
- 実線の片矢印は構造の追加、破線の両矢印と番号は比較の対応。
- 帯の 2 色（青灰・砂色）は「前者」「後者」の位置を表すだけで、優劣の意味はない。赤・緑は使っていない。
- C 欄の枠：
  - 実線：観察された結果。
  - 破線と灰色の斜体：未検証の解釈。
  - 点線：結論できないこと。
