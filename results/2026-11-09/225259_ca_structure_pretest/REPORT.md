# Ca 構造比較の本実行前の確認

- 短い確認（`223831_ca_structure_smoke`）は、T100・S200 × 探索 1 × fresh seed 2 つ × 4 fold = 16 回の推定と、B1 の照合 1 回だった。
- 短い確認で hash を記録した 14 ファイルは、すべて一致した（14/14）。コードは変更せずに本実行する。
- 短い確認で hash を記録していなかった 6 ファイル（`awa_vca/data.py`・`evaluate.py`・`output.py`・`plot.py`、`run.py`、テスト）は、いまの hash だけを残した（短い確認のときとの一致は確かめられない）。
- 単体テスト（`tests/test_ca_structure.py`、`tests/test_structures.py`）：7 passed in 4.27s
