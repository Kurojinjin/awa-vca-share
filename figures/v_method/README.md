# V の記録単位 CV の方法図

論文向けの方法図（図 1〜3、図 2 補）と、その図注案・根拠の対応表です。数値結果の図ではありません。2026-11-25 に作りました。

- 実データ・config・分割表・既存の結果は読みません。ただし作成時に、分割の数を確かめるため `data/record_cv/splits.csv` の ID の表だけを別に照合しています。波形は読んでいません。
- 図 3 の波形と棒は、スクリプトの中で作る模式データ（合成例）で、実験の結果ではありません。

## ファイル

| ファイル | 内容 |
|---|---|
| `make_method_figures.py` | 図の生成コード（matplotlib。図ごとの関数） |
| `captions_ja.md` | 日本語の図注案 |
| `sources.md` | 図中の構造・式と、根拠の文書・実装の対応表 |
| `output/fig1_models.{svg,pdf,png}` | 図 1：比較モデルの概念図 |
| `output/fig2_framework.{svg,pdf,png}` | 図 2：学習・モデル選択・外側評価の枠組み |
| `output/fig2_supplement_nonlinear_fit.{svg,pdf,png}` | 図 2 補：D1・D2 の非線形推定の手順 |
| `output/fig3_error_metric.{svg,pdf,png}` | 図 3：波形から評価指標を計算する手順（模式） |
| `output/fig3_synthetic_waveforms.csv`、`fig3_synthetic_scores.csv` | 図 3 の模式データと、そこからの計算値（実験の値ではない） |
| `make_overview_figure.py` | 図 1 の新版の生成コード（2026-11-25 追加。make_method_figures.py の部品を使い、元の図 1 は変えない） |
| `output_overview/fig1_models_overview.{svg,pdf,png}` | 図 1 の新版：比較の 2 軸（下流の動態 A→C→D1→D2、上流の表現 B・E）と構造以外の比較（aux・sens）の概観パネルを上に足した版 |

## 再生成

```
cd /data/Users/kuroki/awa-vca
/home/kuroki/mambaforge/envs/RC/bin/python figures/v_method/make_method_figures.py figures/v_method/output_<日付など>
```

- 出力先のフォルダが既にあれば止まります（上書きしません）。新しいフォルダ名を指定してください。
- 動作確認した環境：matplotlib 3.9.2。
- 日本語のフォントは Noto Sans CJK JP を使います。無い環境では文字が置き換わります。
- 実行は数秒で終わります。模式データの乱数は seed 20261125 のローカルの Generator で作るので、毎回同じになります。

## 編集のしかた

- SVG は、文字を文字のまま書き出しています（`svg.fonttype = none`）。Inkscape や Illustrator で文字を直せます。
- PDF は、フォントを埋め込んでいます（Type 42）。poppler が「Mismatch between font type and embedded font file」という警告を出しますが、表示には問題がないことを確かめました（Noto CJK が CFF 形式のため）。
- 図はすべて mm 単位の座標で描いています。幅は約 180 mm で、A4 幅に縮小して使う想定です。

## 色と線（図 1〜3 で共通）

| 色・線 | 意味 |
|---|---|
| 灰 | 固定の計算 |
| 橙 | 学習集合だけから推定する量 |
| 桃 | 内側 CV で選ぶ設定 φ と、検証集合 |
| 青 | 明示の電位状態 v と、モデルの予測 |
| 緑 | その他の動的状態 |
| 黒・斜線 | 外側評価 |
| 実線の矢印 | 同じフレームの値への依存 |
| 破線の矢印 | 1 フレーム前の値への依存 |
