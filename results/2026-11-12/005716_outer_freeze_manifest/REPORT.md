# 外側の評価の前の凍結 manifest

- 探索：results/2026-11-11/153312_structure_search_128（streams/ を含む全ファイル）。派生：results/2026-11-11/184526_range_budget_diagnostics, results/2026-11-11/184605_conditional_sections, results/2026-11-11/185250_search_inner_summary, results/2026-11-12/002327_small_beta_check, results/2026-11-12/002826_scale_record_diagnostics, results/2026-11-12/003511_inner_report_addendum, results/2026-11-12/004131_outer_freeze_manifest, results/2026-11-12/005226_inner_fold_deltas, results/2026-11-12/005314_outer_prep_addendum。
- 種類ごとのファイル数：{'code': 32, 'config': 1, 'data': 10, 'derived': 50, 'docs': 3, 'environment': 2, 'search': 1126, 'test': 5}。合計 1229 ファイル、1.66 GB。
- selections.jsonl：240 本（外側の評価が読むもの。outer_evaluation_128.verify_manifest がこの表と照合する）。
- テストの log：logs/2026-11-12/pytest_before_outer_freeze_v2.log の写し（pytest.log）。
- 既存の `results/2026-11-11/185250_search_inner_summary/frozen_sha256.csv` は上書きしていない。
- manifest.csv の sha256 は、日付フォルダの README と利用者への報告に書く。
