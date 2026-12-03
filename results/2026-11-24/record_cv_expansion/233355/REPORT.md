# 記録単位 CV の展開（内側選択・外側の再学習・凍結）

結果：完了。fold の状態：{'完了': 20}。この実行は採点していない（外側評価の列を読む経路は、採点のサブコマンドだけにある）。

## 条件
- 追加 19 fold を順に実行。分割 seed = 2026112310 + 分割セット。プロセス 4（各 1 スレッド）。
- 予算（管理処理の壁時計。準備・起動・待機・検査・凍結を含む稼働中の累計。停止中は含まず、再開で引き継ぐ）：fold ごと 14400 秒（内側＋再学習）、全体 108000 秒。これまでの累計：全体 43895 秒（うち各段の試行の累計 43656 秒）。残り 64105 秒。自動では延長しない。
- (1,1) のコード版から変わったファイル：['record_cv_outer_refit.py']（許可：['record_cv_outer_refit.py']）。科学的な処理を変えていないことを確かめたテスト：['tests/test_record_cv_expansion.py::test_refit_freeze_is_byte_identical_before_and_after_the_change_when_all_models_are_selected', 'tests/test_record_cv_expansion.py::test_existing_fold_is_checked_against_the_recorded_hashes_and_code_differences_are_listed', 'tests/test_record_cv_expansion.py::test_fold_configs_differ_only_in_split_and_stage_items', 'tests/test_record_cv_inner.py', 'tests/test_record_cv_outer.py', 'tests/test_record_cv_scoring.py', 'tests/test_record_cv_splits.py']。

## fold ごとの状態（freeze_ledger.json）

| fold | state | reason | opened | wall_seconds | attempt_seconds | inner | refit | selection_sha256 | freeze_manifest_sha256 | selection_failures |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-1 | 完了 |  | 開封済み | 0 | 0 | results/2026-11-23/record_cv_inner/031609 | results/2026-11-23/record_cv_outer_refit/085605 | a2881d2a25f2587bfe21d19da3d9143feca04d434d7343aed97999bda8f2ea85 | 7f15839d2e2c4f2841474d7aa22a7bba7eb6910efcf1a4dfb5f5f60a5b5dfd25 |  |
| 1-2 | 完了 |  | 未開封 | 2573 | 2561 | results/2026-11-24/record_cv_inner/233356 | results/2026-11-25/record_cv_outer_refit/001116 | 538aa4cf366c678a64570200da49a2d02ebabf492f3eee0ca260038f2072820e | fee516a4395e4cf6492774969477a3289c252346bc02c7a6ab983f64051bc103 |  |
| 1-3 | 完了 |  | 未開封 | 2305 | 2292 | results/2026-11-25/record_cv_inner/001649 | results/2026-11-25/record_cv_outer_refit/005248 | d31be88b2450fd83b46bff597b16f6c7ef709631fb5b07ade30335d32ca9076e | 6fe8df56b0d27a1f0ac37d4654612a3dfd78a684c1906d53999b7e5c43a26b5b |  |
| 1-4 | 完了 |  | 未開封 | 1953 | 1940 | results/2026-11-25/record_cv_inner/005514 | results/2026-11-25/record_cv_outer_refit/012637 | e0050c7555e3f737e407d428c33f875164a44a5c29b48e31c6a52c87ea4a5577 | 885b430b6f1916bf8f53b990fb6c7420aa6e9423739027dd2c6f857401025e64 |  |
| 2-1 | 完了 |  | 未開封 | 2516 | 2503 | results/2026-11-25/record_cv_inner/012747 | results/2026-11-25/record_cv_outer_refit/020418 | 2cd77458372105fc7ab0d6c2108a8c9c4518af418c9651b939888941a07f7fed | 8826ba3bd133ae5143343333831cdab2e3c1df276d171033363fe0c8f41ffa20 |  |
| 2-2 | 完了 |  | 未開封 | 2080 | 2067 | results/2026-11-25/record_cv_inner/020942 | results/2026-11-25/record_cv_outer_refit/024125 | 6bf737726168ee728e4202d7af8eeec243d249f0aefc38954e788066efc8d769 | bd95f15dc3618e9954365450a8aeacca450dbdc0f488225ec2457ba548ebfd38 |  |
| 2-3 | 完了 |  | 未開封 | 1989 | 1976 | results/2026-11-25/record_cv_inner/024422 | results/2026-11-25/record_cv_outer_refit/031548 | fcafe3e5df1312e50b5e35cccc29c05d92c9e770402e450f2d95237141fba6c7 | 12cb368a9e19b60b1fd72e232a307c0866d0516d559424340526d5bc4de237cd |  |
| 2-4 | 完了 |  | 未開封 | 2552 | 2540 | results/2026-11-25/record_cv_inner/031731 | results/2026-11-25/record_cv_outer_refit/035455 | 5da058192362c19cb0fef82f972ed01be7de4e8c7e712d78775b4b4233facea7 | 87e9c46a7d8909fc8634d1589a5fd46fc7f954e4f9a7156d1a8ba817d0ccb91e |  |
| 3-1 | 完了 |  | 未開封 | 1996 | 1984 | results/2026-11-25/record_cv_inner/040003 | results/2026-11-25/record_cv_outer_refit/043125 | fd51db2cded036c0e55e6262f53f58d934e7d1683b51b5b3ea42a3a37291fcb7 | b406012c9b74bad6d25008b47bf33cd9c3403eadd745cc7d7f4829e3d88181a4 |  |
| 3-2 | 完了 |  | 未開封 | 2264 | 2252 | results/2026-11-25/record_cv_inner/043319 | results/2026-11-25/record_cv_outer_refit/050827 | 48ccfd7cc850ae676f9646ed3d8f7cfb00a832e9d7160583371130086d98bb73 | d5f25286322918f0d23000fd9127514126767b9c42ed236ef152032936aaf7bb |  |
| 3-3 | 完了 |  | 未開封 | 2003 | 1991 | results/2026-11-25/record_cv_inner/051103 | results/2026-11-25/record_cv_outer_refit/054154 | 25b83b4af4771a7cc4a1d3d8016915cce2fa6b6859523253ce1288028732aaad | e677fe2885181f75dd9cc41e26c246f72b2e8d9a17d0e912d2b49885c2669b24 |  |
| 3-4 | 完了 |  | 未開封 | 2805 | 2793 | results/2026-11-25/record_cv_inner/054426 | results/2026-11-25/record_cv_outer_refit/062631 | 828ec599daeebf82fe8254734a64d031e7078d6c2eb4a202ee3edd2bef6c093f | fd0df9a3b175f0cd9c66af397eeb7df2389b204f5f356501bf6a3e957371d18b |  |
| 4-1 | 完了 |  | 未開封 | 2782 | 2770 | results/2026-11-25/record_cv_inner/063111 | results/2026-11-25/record_cv_outer_refit/071252 | e6bfc2409480a09a7adb36f28a64e95eecaa8554accb323f646f1fcd30261a82 | 0b62960046298ce3274827c8c5eb7563c7d642465e40359547947379ca735127 |  |
| 4-2 | 完了 |  | 未開封 | 2134 | 2122 | results/2026-11-25/record_cv_inner/071733 | results/2026-11-25/record_cv_outer_refit/075138 | 37be5161e9941a7730403c4855e463664c5e4ed1930b5d98c55b823312742fef | 0ef12438e29e3364b8ed0ce8d8d127899fc329bf981325978376deddffcf8af8 |  |
| 4-3 | 完了 |  | 未開封 | 2196 | 2184 | results/2026-11-25/record_cv_inner/075307 | results/2026-11-25/record_cv_outer_refit/082731 | 7ab1144181c0efce14198fbd6258486f07e81432a9dc60632b18fad09d05e9d4 | 47cf2dcf640c2d761abf823a230b0f1f5ed720f0161710451e18d420a814fea6 |  |
| 4-4 | 完了 |  | 未開封 | 2052 | 2040 | results/2026-11-25/record_cv_inner/082944 | results/2026-11-25/record_cv_outer_refit/090146 | bde70a407154fcdb0ed99feb5469efd6383ae896a5b375456c3266cc11b72ef8 | aa0e4c5df9d5784fffdcbd567a302eae8513f7a135a9c6b63e0e76f056073fec |  |
| 5-1 | 完了 |  | 未開封 | 2881 | 2869 | results/2026-11-25/record_cv_inner/090356 | results/2026-11-25/record_cv_outer_refit/094659 | cc4a06da1e353832d3204ef25990587a78cccd8f6946921e88e2d8a37b105a07 | 23f98b7fa1b5562ffc4894df77a95892114c04f4d1dcf64742cbb6a5b03270ca |  |
| 5-2 | 完了 |  | 未開封 | 2478 | 2466 | results/2026-11-25/record_cv_inner/095158 | results/2026-11-25/record_cv_outer_refit/103023 | 48c7b1ae5c9e452571f5a3bec6e5055a882f6dfe4445d901951cc2f41bf8e146 | 638320b0b12e1addbbcb7b2b515d389f16c506ffe8c5bc0cc8ff7068fd932cf1 |  |
| 5-3 | 完了 |  | 未開封 | 2152 | 2139 | results/2026-11-25/record_cv_inner/103316 | results/2026-11-25/record_cv_outer_refit/110703 | 85f60a5bfe1756fa4550129333ee93af71713f1f666f4de350f6fe6296730928 | 79a916a66989d8162bfcdb96f17a8af20d247c353e068dce52e3c9f4ba2cafcb |  |
| 5-4 | 完了 |  | 未開封 | 2182 | 2170 | results/2026-11-25/record_cv_inner/110908 | results/2026-11-25/record_cv_outer_refit/114358 | 13a2572ebe68ca9064ba77042d4b5f0eeb412827a3e0dbaa1afc1031ded033c5 | 775079994e662557f795228a9bd889f82969ccc6f8242f697833f4b165b4b100 |  |

## 何を支持し、何を支持しないか
- 内側の選択・外側の再学習・凍結が、順に実行されたことと、そのハッシュ。得点には触れていない。
- 止めた fold は「未完了」で、推定の未達とは別。選択失敗（内側の選択が選択不能のモデル）は models.json に記録され、他のモデルは進む。
- 採点は、台帳が最終のときに、台帳の sha256 を引数にして別に行う（別の承認）。
