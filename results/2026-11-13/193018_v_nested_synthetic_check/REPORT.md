# 入れ子の比較の合成データでの通しの確認

- 合成の観測（実データ・10⁻⁷ は使わない）、n_init 4・予算 4・8・選択用 seed 2 個、wide だけ。
- 数値は実装の確認用で、モデルの比較の結果ではない。

```
{
 "n_seed_rows": 2560,
 "seed_rows_finite": true,
 "n_comparisons": 76,
 "comparisons_expected": 76,
 "comparisons_finite": true,
 "q2_rows": 4,
 "q2_choices": [
  "T128-both",
  "P128",
  "T128-both",
  "P128"
 ],
 "model_fold_rows": 80,
 "model_fold_finite": true,
 "parameter_rows": 24,
 "budget_rows": 96,
 "rep_rows": 48,
 "n_predictions": 83,
 "sec_search": 364.88558003900107,
 "sec_outer": 163.30371084203944,
 "inner_and_outer_unchanged": true
}
```
