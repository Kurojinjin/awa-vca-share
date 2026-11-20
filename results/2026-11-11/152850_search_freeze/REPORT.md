# 本探索の開始前の凍結（2026-11-11）

- コード 40・計画と格子 3・入力 9 ファイル（recordings.csv と train の V・Ca の実測ファイル）の sha256（`sha256.csv`）、コードと文書の写し（`code_snapshot.tar.gz`）、複製環境の pip freeze（`pip_freeze.txt`、`environment.json`）。
- 正式な β の格子：`configs/beta_grid_search_35.json`（35 点、格子の sha256 3ac9abbb2da8cf046a467bb88e383f4022ee583f428a2abe667dbe6abde74567）。
- テスト：複製環境で tests/ の 221 件が合格。
- 本探索の結果フォルダには、prepare が plan.json・beta_grid.json・code_sha256.csv・data_sha256.csv・environment.json を別に書く。
