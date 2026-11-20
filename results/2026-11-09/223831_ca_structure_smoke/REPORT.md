# Ca 構造比較の短い確認（T100・S200、探索 1、fresh seed 2 つ、4 fold = 16 回の推定 ＋ B1 の照合 1 回）

- スクリプト：`ca_structure_compare.py --models T100 S200 --searches 1 --seeds 0 1 --name ca_structure_smoke`。計画は `docs/ca_structure_plan.md` 第 2 版（critic の反映を含む）。
- 実時間 32 s、CPU 時間 31 s（1 スレッド）。推定 1 回（16 開始点）は 1.3〜1.9 s。
- 照合
  - B1 search_selected の推定し直し：開始点ごとの loss と Ca の予測波形（train 4 濃度）は、保存値と相対差 0 で一致した。係数も一致した（`b1_check.csv`）。
  - held の V の MSE：16 回すべてで、構造比較の `fresh_scores.csv` と一致した（相対差 ≤ 1e−10。一致しなければ止まる設定）。
- 記録
  - 開始点ごとの表（256 行。初期値、cost、MSE、残差数、status、message、nfev、njev、optimality、active_mask、解、時間、その解での held の Ca の MSE）
  - 採用解の train の濃度ごとの SSE・between・within、V̂ の範囲、status の内訳
  - fold ごとの指標（MSE、10〜30 s の NMSE と分母、特徴量、局面別、個体 RMSE の中央値、held の V の MSE）
  - 参照（最近傍・内挿・濃度に依らない参照。端の fold は「外挿の fold」と表示）、差、図
- 開始点の status：253 が 2（ftol）、3 が 1（gtol）。採用解の G0 は 16 回すべてで上限に張り付いた。
- 予算の小さい動作確認なので、数値は比較の結論に使わない。
