# Ca の学習の濃度の重み：短い確認

## 条件

- スクリプト：`ca_weight_compare.py --searches 1 --seeds 0 1 --b1 --refit-check --name ca_weight_smoke`
- 計画：`docs/ca_weight_plan.md` 1〜11 節。10 節は骨格の承認時の決定と反映事項、11 節は critic 1 回とその扱い。
- 実装：implementer。主が差分を読んで確認した。
- 範囲
  - T100 探索 1 × fresh seed 2 つ（20261114・20261115）× 4 fold
  - B1 の 4 fold
  - 12 fold × 4 候補 = 48 推定
- 腕
  - 個体等重み：030740 の保存解を、最適化せずに再計算した。
  - 濃度等重み：新しく推定した。q_c = N_train/(3 n_c) を浮動小数のまま使い、総重みは N_train。
- `--refit-check`：q = 1 で重み付きの経路を使って推定し直し、030740 と比べた。記録用で、合否には使わない。
- 単体テスト：63 件合格（既存 51 件と、新規の `tests/test_ca_weights.py` 12 件）。

## 失敗した 1 回目（160052_ca_weight_smoke）

- 1 回目は、check_refit で direct の β のスコアを保存値と対応させるところで止まった。
- 原因は、pandas の既定の CSV 読み込みが浮動小数を 1 ulp ずらすことで、β の格子の値（9.999999999999999e−06 など）が保存値と一致しなかった。
- `read_saved` を `float_precision="round_trip"` で読むように直して、2 回目（この実行）を行った。
- 1 回目のフォルダは失敗の記録として残した（日付フォルダの README にも「失敗」と記載）。

## 照合

| 照合 | 件数 | 結果 |
|---|---|---|
| 旧解の再計算（合否の主）：030740 の採用解から、最適化なしで train・held の MSE を作り直す。direct は保存した β で q = 1 のリッジを解き直す | 48 | train・held とも最大の相対差 0（基準 1e−9）。全件合格 |
| held の V の MSE（構造比較の fresh_scores と照合） | T100 の 8 fold | 合格 |
| q = 1 での推定し直し（記録のみ） | 48 | gated・exp・linear：開始点ごとの loss、採用した開始点の番号、採用係数がすべて一致した（相対差 0）。direct：β、全 β × 内側 fold のスコア、train・held の MSE が一致した |
| 両方の目的での評価の不等式：L_1(旧) ≤ L_1(新)、L_q(新) ≤ L_q(旧) | 48 | gated・exp・linear の 36 件で、破れは 0 |
| direct の正則化つきの目的：L_q + β_new‖w‖²/(N·T) で 新 ≤ 旧（凸なので、破れたら止める） | 12 | 全件成立 |

- direct の正則化なしの L_1・L_q では、12 件中 9 件で不等式が破れた（L_1 で 5 件、L_q で 4 件）。
  - 旧と新で選ばれた β が違い、それぞれの解は正則化つきの目的の最小点なので、正則化なしの目的では順序が保証されない。
  - 診断として記録した。これは実装の誤りを示すものではない。

## 保存物（行数、ヘッダを除く）

| ファイル | 行数 | 内容 |
|---|---|---|
| weights.csv | 36 | 外側 4 fold × 3 濃度 ＋ 内側 12 × 2 濃度 |
| check_saved.csv | 48 | |
| check_refit.csv | 48 | |
| eval_objectives.csv | 48 | |
| fits.csv | 48 | 濃度等重みの採用解 |
| fit_starts.csv | 1 152 | 2 腕 × 36 推定 × 16 開始点。between・within・(loss − 最小)/within 付き |
| direct_beta_scores.csv | 396 | 12 fold × 11 β × 3 内側 fold |
| fold_metrics.csv | 48 | |
| train_loss_split.csv | 144 | |
| held_predictions.csv | 96 | 2 腕 × 48 |
| v_mse_by_concentration.csv | 48 | 12 fold × 4 濃度 |
| near_ties.csv | 72 | 2 腕 × 36 |
| differences.csv | 60 | |
| weight_differences.csv | 60 | 48 ＋ 4 fold 平均 12 |
| references.csv | 14 | 前段の 10 行 ＋ pooled_train3_individual 4 行 |

- start_predictions/*.npz は 6 個（2 腕 × 3 状態）。figures は 2 枚。
- sign_tags.csv と weight_sign_tags.csv は、3 探索 × 5 seed がそろわないので書いていない（前段と同じ扱い）。

## 時間

- 全体：1 分 58 秒（q = 1 の推定し直しを含む）。
- 濃度等重みの推定の合計：52 s（12 fold）。

本実行（64 fold、`--refit-check` なし）の見込みは約 6 分。濃度等重みの推定が約 4.6 分、旧解の再計算と集計がその残り。

## 注意

- npz は、状態（探索 × seed）の 4 fold が終わった時点で保存する。途中で止まると、その状態の npz は残らない（CSV は推定ごとに追記済み）。
- この確認の held の Ca の MSE の値は、結論に使わない（探索 1 だけ）。
