# 外側の評価の完了後の確認

- 外側の結果フォルダ：results/2026-11-12/011325_outer_evaluation_128。manifest：results/2026-11-12/005716_outer_freeze_manifest/manifest.csv。

```
{
 "manifest_sha256_in_config": "7da67a384c92549ce351836c75f3eac70a8bff6b4632c104e76db235a1da0c90",
 "manifest_sha256_now": "7da67a384c92549ce351836c75f3eac70a8bff6b4632c104e76db235a1da0c90",
 "manifest_match": true,
 "readme_row": "| 01:13:25 | [011325_outer_evaluation_128](011325_outer_evaluation_128/) | 外側の評価（探索 results/2026-11-11/153312_structure_search_128 の 480 snapshot、凍結 results/2026-11-12/005716_outer_freeze_manifest/manifest.csv） | 完了 |",
 "n_rows": 2400,
 "n_rows_ok": true,
 "n_duplicate_keys": 0,
 "n_unmatched": 0,
 "n_snapshots_in_rows": 480,
 "trial_beta_match": false,
 "seeds_ok": true,
 "interval_ok": true,
 "prediction_order_ok": true,
 "prestimulus_prediction_zero": true,
 "prediction_shape": [
  480,
  5,
  600
 ],
 "baselines_unique": true,
 "n_relative_undefined": 0,
 "n_search_files": 1126,
 "n_search_changed": 0,
 "output_sha256_csv": "0619dcf4b631631fa5b4cf25c97707a16c6b3845da0af12405d6b444e778a242"
}
```

- NaN・Inf（列ごと、nonfinite.csv）：NaN の合計 0、Inf の合計 0。相対差の NaN は relative_undefined の数（上）と照合する。
- 出力の hash：output_sha256.csv（14 ファイル）。
