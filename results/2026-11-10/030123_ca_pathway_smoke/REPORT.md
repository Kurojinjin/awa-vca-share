# Ca 経路の比較：短い確認

## 条件
- 計画：`docs/ca_pathway_plan.md` 第 2 版（11・12 節を含む）。critic は実装の前に 1 回通した（12 節）。
- コマンド：`python ca_pathway_compare.py --searches 1 --seeds 0 1 --b1 --name ca_pathway_smoke`
  - python は `/home/kuroki/mambaforge/envs/py311_ts213/bin/python`（scipy 1.13.1、numpy 1.26.4）。
- 対象：T100 の探索 1 × fresh seed 2 つ（20261114・20261115）× 4 fold、B1 補助 × 4 fold。4 候補で計 48 回の推定。
  - 計画の短い確認（T100 の 32 回）に、B1 の経路の確認を足した。
- train の 48 記録だけを使い、test は読んでいない。
- 単体テストは、全体で 51 件合格した（新規の `tests/test_ca_pathways.py` は 16 件）。

## 照合
| 照合 | 結果 |
|---|---|
| held の V の MSE と `fresh_scores.csv`（T100 の 8 fold） | 一致（基準 1e−10）。止まらずに通った |
| (a) 保存した gated の係数で計算し直す（最適化なし。止める基準 1e−9） | train の MSE の最大相対差 2.2e−16、held の Ca の MSE 2.7e−15。8/8 で合格 |
| (b) gated を推定し直した結果と保存値（記録のみ） | train の MSE・held の Ca の MSE・4 係数の最大相対差は、いずれも 2.2e−16 以下 |

## 収束・境界（48 回の推定）
| 候補 | 採用解の終了状態 | 非収束の開始点 | 採用解の境界 | 1.01 倍以内の開始点（中央値） |
|---|---|---|---|---|
| gated | ftol 12 | 0 | G0 の上限 12 | 16 |
| exp | ftol 11、status 4（ftol と xtol） 1 | 0 | σ の下限 1 | 12.5 |
| linear | ftol 12 | 0 | なし | 16 |
| direct | — | — | β の格子の端 0（選ばれた β は 0.01・10・100） | — |

- exp の σ の下限の 1 回（T100 seed 20261115、held 10⁻⁶）
  - 開始点 16 個のうち 6 個が σ = 0.05 の境界解に、少なくとも 2 個が内部の解（σ ≈ 0.372）に収束した。
  - train の MSE は境界解が 15.205、内部の解が 15.241 で、採用の規則（train が最小）どおり境界解を採った。
  - 診断用に記録した held の Ca の MSE は、境界解が 21.1、内部の解が 3.09 だった。
  - 規則は変えていない。本実行では、境界解の採用を候補・fold ごとに数えて報告する。
- gated の診断：z の最大は train で −4.5〜−3.9、held で −8.1〜−3.4、φ の最大は 0.031 以下だった（ゲートはシグモイドの裾だけで使われた）。

## 実時間
- 全体は 59.7 s（03:01:23 開始）。fold ごとの推定時間の中央値は、gated 1.60 s、exp 1.37 s、linear 1.15 s、direct 0.026 s。
- 本実行（T100 の 60 fold ＋ B1 の 4 fold = 64 fold）の見込みは、約 5.3 分。

## 保存物
`fits.csv`（候補 × fold、係数・train の MSE・終了状態・境界・開始点の loss の幅・gated と exp の診断）、`fit_starts.csv`（開始点ごと 576 行）、`direct_beta_scores.csv`（全 β × 内側 fold 396 行）、`fold_metrics.csv`、`train_loss_split.csv`、`held_predictions.csv`、`references.csv`、`differences.csv`、`gated_check.csv`、`code_sha256.csv`、`data_sha256.csv`、`plan.json`、`figures/held_ca_search1.png`・`held_ca_b1.png`。
- `sign_tags.csv` は、3 探索 × 5 seed がそろう実行でだけ出す（`plan.json` に記録）。

## 何を支持して、何を支持しないか
- 実装・照合・保存の動作を確かめただけである。seed 2 つ・探索 1 つの held の値は、候補の比較には使わない。
