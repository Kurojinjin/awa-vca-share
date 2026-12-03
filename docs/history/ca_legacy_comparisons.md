# 旧来の Ca 比較（濃度 LOCO、2026-11-09〜10）の記録とハッシュ

2026-11-28 に作成した。比較スクリプトは git の削除予定（ステージ済み）に入っているため、削除の前に、計画書（`docs/ca_record_cv_plan.md`）から参照できるよう、所在とハッシュを残す。
ファイル自体はコミット `9474286`（現状のスナップショット）に残っており、`git show 9474286:<パス>` で取り出せる。結果フォルダは動かしていない。

## スクリプト（コミット 9474286 の版）

| パス | git blob | sha256 |
|---|---|---|
| ca_structure_compare.py | 2b5b606f643239b291bb57114c6825a2c673b7e1 | 439f5af627dd55197e392909fafe3c96491242ded36442e28d19728b714d0438 |
| ca_pathway_compare.py | 18b5a7a715068494e7990d917cc0d64253316b57 | 3f3c2d4dc2198d15f1be1a43ad33ca2d432f7dd0eafb9e7c733c00257dddd9bc |
| ca_pathway_summary.py | b42a4488093bfd01287d6495a6cbf705eb1f24d3 | 2f06eb170876529995ff5cbe80549f8d9d802d228f56d445fdc61da71c1da265 |
| gate_range_summary.py | 02385b1e741876ec04f6b3d60e685a6d73c69cb9 | 557d9bf71ee11e85faa4c34b9f3898338a81e94d8080482e34d15f95664fc843 |
| ca_weight_compare.py | 158b77379e2454b11289e2744848736b8f38b439 | b80c35276012b4572888774d224f2a75022908cdca8818a2b0b4320b617acaf0 |
| weight_summary.py | 40122b8972ee3fd1fc25606dd97203319d2f497c | b919d6c5ab58e6c05fb52fc954c91d3346182dded56f66eb3978fe5fe77c5cc8 |
| weight_interpretation_check.py | 23a466735cafdff1140dc299fb002217cedfec4a | e2965615a8bdb9e32d2b632d30c9846ed3c863e5980695e735a3bc4876538113 |
| tests/test_ca_structure.py | a9272a5abcb68c1cc664064dad43cc3ca7b492dd | e127b3fbe526369ff75ec6dc7f2e7016e0fcad67e2b1aa4340e375f75c187e42 |
| tests/test_ca_pathways.py | 5dc35b5884e2038ae3aca424c796c02931a093bb | 17c0e899a2031c5b38d8f8ea51d98efc481d9870d969e89553301a98decaac14 |
| tests/test_ca_weights.py | 5a2e507e35067ee06c5df5a1afbe7da52739c3a7 | 15a85132434d7a70e3e536518db8a5ea0a9d2bb34d4f8312c1acb4b0db3f8360 |

モデル本体（`awa_vca/calcium.py`、`direct_ca.py`、`linear_drive.py`、`exp_drive.py`、`model.py`）は削除予定に入っておらず、作業ツリーに残っている。

## 結果フォルダ（移動・変更していない）

| 結果 | 計画 | ファイル数 | REPORT.md の sha256 |
|---|---|---|---|
| `results/2026-11-09/225309_ca_structure_compare/`（共通の Ca 変換を付けた V 構造の比較） | `docs/ca_structure_plan.md` | 13 | c5fbbbfc31596540bea9c243bff8026a09032cd65959dd8ac36ae5b31cb35737 |
| `results/2026-11-10/030740_ca_pathway_compare/`（固定状態での Ca 経路の比較） | `docs/ca_pathway_plan.md` | 24 | da77e1d1ca2cd86ff5f74cc0261054f2ea82ea31aa2b192948a9f320ee26d789 |
| `results/2026-11-10/162034_ca_weight_compare/`（Ca の学習の濃度の重み） | `docs/ca_weight_plan.md` | 38 | cc3a8e351eea28ed7359a964f50e292b08ec032f1026c5db9bba6618870f2be7 |

各結果フォルダの `code_sha256.csv`・`data_sha256.csv` に、実行時のコードとデータのハッシュがある。

## 要点（`docs/handoff.md` 2026-11-09〜10 の記録から。新しい計算はしていない）

- 枠組みは濃度 LOCO（外した濃度への外挿）で、記録単位 CV とは違う。数値はそのまま比べない。
- V の構造を変えても、V での改善は Ca へ一貫して引き継がれなかった。10⁻⁶ では全 75 設定が内挿の参照（0.85）より大きかった。
- 経路の比較：direct（K 付き）は 10⁻⁶・10⁻⁵ と 4 fold の平均で gated より小さく、10⁻⁹・10⁻⁸ で大きかった。linear は 10⁻⁶ を除いて gated より大きかった。exp と gated の差は 10⁻⁶ を除いて小さかった。
- 10⁻⁶ の gated・exp は、σ の下限の別解（train の損失の差は 1 % 以内、held 約 16〜21）と内部の解（held 約 2〜4）のどちらを採るかで値が決まっていた。
- 重みを濃度等重みに変えても、経路の差の向きと、10⁻⁶ で内挿の参照を下回る候補が無いことは同じだった。
- direct の自由度と h の選択の非独立性のため、「V の段は要らない」とは言わない。
