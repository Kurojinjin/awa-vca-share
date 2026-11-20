# Ca の重みの比較：本実行前の確認

- hash：31/31 一致（短い確認 results/2026-11-10/160117_ca_weight_smoke）
- 単体テスト：63 passed in 12.26s
- numpy・scipy の版が短い確認と同じ：True（numpy 1.26.4、scipy 1.13.1、pandas 2.2.3）
- Python：/home/kuroki/mambaforge/envs/py311_ts213/bin/python（3.9.20）。BLAS とスレッドの設定は environment.json
- 判定：合格（本実行を起動してよい）
