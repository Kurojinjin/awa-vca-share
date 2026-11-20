# N0 の計算の流れの図（説明用）

- 実行：`/data/opt/conda_envs/awa_vca_tpe/bin/python n0_illustration.py`（2026-11-17 04:31、終了コード 0、ログ `logs/2026-11-17/n0_illustration_glyph_fix.log`）。
- 目的：N0 の計算の手順を図で示す。新しい探索・選択・調整・予測はしていない。
- 入力：021459_v_stage_a_waveforms の observed.csv・predictions.csv・reproduction.csv・candidates_ledger.csv（sha256 は config.json）、探索の plan.json の a_floor。
- 例：current S128 の代表候補、β*、seed 20261109。主な例は 10⁻⁸ を外した LOCO 予測、下限の例は 10⁻⁹。

## 図の各段（n0_illustration.png / .pdf）

1. 観測 y′（個体平均、基準補正済み）と予測 ŷ を重ねる。評価窓 W は刺激開始から 0〜20 s。
2. (ŷ − y′)² を W で平均して E、その平方根 √E。10⁻⁸ では E = 0.0300、√E = 0.173。
3. y′² を W で平均して a²、その平方根 a = 0.314。
4. d = max(a, a_floor) = 0.314、N0 = 0.173 ÷ 0.314 = 0.550。予測 0 なら N0 = a ÷ d = 1.000。
5. 10⁻⁹：a = 0.097 < a_floor = 0.103 なので d = a_floor。N0 = 0.135 ÷ 0.103 = 1.314。予測 0 なら 0.946。
6. 10 seed × 4 濃度の 40 個の N0 → 平均が J = 0.6372。
7. 濃度ごとの seed 平均：10⁻⁹ 1.206（J の 47%）、10⁻⁸ 0.596（23%）、10⁻⁶ 0.425（17%）、10⁻⁵ 0.322（13%）。

## 照合

図に使った 4 濃度の N0（seed 20261109）と J を、記録の値と照合し、一致した（相対 1e-12）。数値は n0_parts.csv。

## 支持すること・しないこと

- 計算の定義を図で示しただけで、性能の評価や構造の比較の主張はしていない。
- 10⁻⁹ が J の約半分を占めることは、既存の内訳（233202_v_stage_a_breakdown）と同じ内容。
