# 実行前の hash（2026-11-11）

状態診断（`state_diagnostics.py`）と数値解法の全確認（`solver_accuracy_check.py`）を利用者が実行する前の、コード・計画・入力・環境の hash。`sha256.csv`、`pip_freeze.txt`、`environment.json`。

- 診断点、β の格子の規則、許容誤差、ケースはこの版で固定する（計画 3〜5・12〜14 節）。
- テストは複製環境で 174 件合格。
