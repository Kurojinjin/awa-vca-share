# 範囲と予算の診断（探索の記録からの再集計。外側 held の性能は扱わない）

- 探索の結果フォルダ：results/2026-11-11/153312_structure_search_128（読むだけ）。計画：docs/structure_search_128_revision_plan.md（7 節）。
- 対象：系列 current・wide、構造 ['S128', 'S256', 'T128-tied', 'T128', 'T128-both']、反復 [1, 2, 3]、fold [0, 1, 2, 3]、n_init 128、予算 [256, 512]、β の格子 35 点（sha256 3ac9abbb2da8cf046a467bb88e383f4022ee583f428a2abe667dbe6abde74567）。
- 値は、記録（evaluations.jsonl・selections.jsonl・events.jsonl）の値だけから集計した。状態・読み出し・得点は再計算していない。
- TPE の方法の系列は、Sobol の最初の n_init 点 ＋ TPE の記録（structure_search_128.method_rows と同じ並び）。

## 完全性（completeness.csv）
- 期待する stream：240 本（系列 × 構造 × 反復 × 方法 × fold）。期待に無い stream フォルダ：0 件。
- 期待する記録数：Sobol は max(予算)、TPE は max(予算) − n_init。論理評価番号は Sobol が 1..、TPE が n_init + 1.. の連続。全記録の beta_grid_sha256 が plan.json と一致。j_beta の長さが格子の点数。snapshot が各予算にちょうど 1 つ。snapshot が、方法の系列の最初の budget 評価の最小の J（同値は先の点）と同じ試行・J。
- 状態：不整合（hash・j_beta の長さの違い、または記録数が期待どおりで連続・snapshot・選択の照合が合わない）、不足（記録数が期待より少ない）、余剰（多い）、完全。
```
state           完全
series  method    
current sobol   60
        tpe     60
wide    sobol   60
        tpe     60
```

## イベント（events.csv）
- 合計：events.jsonl の行 0、FAIL にした試行（failed_without_record）0、記録から完了させた試行（completed_from_record）0、除去した journal のロック 0。
- TPE の記録のうち optuna_trial_number ≠ logical_evaluation − 1 の記録：0 件（max_trial_shift は stream ごと。Sobol は空欄）。

## 表（行数と定義）
- selections.csv（480 行）：系列 × 方法 × 構造 × 反復 × fold × 予算の h*（params・z）、J(h*)、β*、beta_index、beta_at_edge（beta_index が 0 か最後 34）。
- current_vs_wide.csv（240 行）：同じ（方法・構造・反復・fold・予算）での J(h*)_wide − J(h*)_current。
- budget_improvement.csv（240 行）：方法の系列の best-so-far の J（n_init・予算の低い方・高い方）と、relative_improvement = (J_low − J_high) / J_low。
- boundary.csv（1440 行）：方法の系列の最初の budget 点のうち J の小さい上位 10 点（同値は先の点）の、変数ごとの z > 0.95（n_upper）・z < 0.05（n_lower）の数。
- wide_regions.csv（480 行）：wide の上位 10 点（top10）と h*（h_star）が各領域にある数。領域：漏れ率のどれかが < 0.01、input_scale < 0.01・> 1・> 3、inter_scale < 0.03・> 1・> 3（S 構造は inter_scale が無く空欄）。
- posthoc_subset.csv（240 行）：wide の方法の系列の最初の budget 点のうち、現行の範囲の箱（RANGES[current]、端を含む）に入る点の数とその中の最良の J。同じ予算の直接の比較ではない。
- beta_edges.csv（60 行）：系列・方法・構造ごとの beta_index = 0（n_first）・最後（n_last）の数。target = evaluations は各 stream の自分の評価記録（TPE は共有の最初の n_init 点を含まない）、target = selection は h*（予算ごと）。
- structure_pairs.csv（960 行）：構造の対（a は簡潔な方）ごとの J(h*)_b − J(h*)_a と符号。structure_pair_signs.csv（80 行）：反復 × fold のセルの符号の数。n_sign_agree = max(正の数, 負の数)。統計的な検定はしない。

## 数えた合計（解釈は書かない）
- β が格子の端の評価：番号 0 が 761 / 107520、最後が 406 / 107520。
- β* が格子の端の h*：番号 0 が 0 / 480、最後が 0 / 480（予算の分を合わせて）。
