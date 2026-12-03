# 展開の凍結台帳の報告（採点の前）

展開の結果フォルダ：results/2026-11-24/record_cv_expansion/233355。台帳の sha256：50b17b34e59dccc673683eb982e228dd093f88528a56ea893ca2edbf9b14f313。外側評価の列・採点・得点は読んでいない。

## 予算（管理処理の壁時計）
- 全体：43895 秒 ／ 108000 秒（残り 64105 秒）。うち各段の試行の累計 43656 秒。
- fold ごと：最大 2881 秒 ／ 14400 秒。

## fold ごとの状態

| fold | split_set | outer_fold | state | reason | opened | reused | inner_folder | selection_sha256 | refit_folder | freeze_manifest_sha256 | selection_failures | wall_seconds | attempt_seconds | launches | max_vm_hwm_mb | solver_warnings | log_warning_lines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-1 | 1 | 1 | 完了 |  | 開封済み | True | results/2026-11-23/record_cv_inner/031609 | a2881d2a25f2587bfe21d19da3d9143feca04d434d7343aed97999bda8f2ea85 | results/2026-11-23/record_cv_outer_refit/085605 | 7f15839d2e2c4f2841474d7aa22a7bba7eb6910efcf1a4dfb5f5f60a5b5dfd25 |  |  |  |  | 197.2 | 0 |  |
| 1-2 | 1 | 2 | 完了 |  | 未開封 | False | results/2026-11-24/record_cv_inner/233356 | 538aa4cf366c678a64570200da49a2d02ebabf492f3eee0ca260038f2072820e | results/2026-11-25/record_cv_outer_refit/001116 | fee516a4395e4cf6492774969477a3289c252346bc02c7a6ab983f64051bc103 |  | 2573 | 2561 | 2 | 197.5 | 0 | 0 |
| 1-3 | 1 | 3 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/001649 | d31be88b2450fd83b46bff597b16f6c7ef709631fb5b07ade30335d32ca9076e | results/2026-11-25/record_cv_outer_refit/005248 | 6fe8df56b0d27a1f0ac37d4654612a3dfd78a684c1906d53999b7e5c43a26b5b |  | 2305 | 2292 | 2 | 197.6 | 0 | 0 |
| 1-4 | 1 | 4 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/005514 | e0050c7555e3f737e407d428c33f875164a44a5c29b48e31c6a52c87ea4a5577 | results/2026-11-25/record_cv_outer_refit/012637 | 885b430b6f1916bf8f53b990fb6c7420aa6e9423739027dd2c6f857401025e64 |  | 1953 | 1940 | 2 | 197.2 | 0 | 0 |
| 2-1 | 2 | 1 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/012747 | 2cd77458372105fc7ab0d6c2108a8c9c4518af418c9651b939888941a07f7fed | results/2026-11-25/record_cv_outer_refit/020418 | 8826ba3bd133ae5143343333831cdab2e3c1df276d171033363fe0c8f41ffa20 |  | 2516 | 2503 | 2 | 196.9 | 0 | 0 |
| 2-2 | 2 | 2 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/020942 | 6bf737726168ee728e4202d7af8eeec243d249f0aefc38954e788066efc8d769 | results/2026-11-25/record_cv_outer_refit/024125 | bd95f15dc3618e9954365450a8aeacca450dbdc0f488225ec2457ba548ebfd38 |  | 2080 | 2067 | 2 | 197.4 | 0 | 0 |
| 2-3 | 2 | 3 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/024422 | fcafe3e5df1312e50b5e35cccc29c05d92c9e770402e450f2d95237141fba6c7 | results/2026-11-25/record_cv_outer_refit/031548 | 12cb368a9e19b60b1fd72e232a307c0866d0516d559424340526d5bc4de237cd |  | 1989 | 1976 | 2 | 196.1 | 0 | 0 |
| 2-4 | 2 | 4 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/031731 | 5da058192362c19cb0fef82f972ed01be7de4e8c7e712d78775b4b4233facea7 | results/2026-11-25/record_cv_outer_refit/035455 | 87e9c46a7d8909fc8634d1589a5fd46fc7f954e4f9a7156d1a8ba817d0ccb91e |  | 2552 | 2540 | 2 | 197.2 | 0 | 0 |
| 3-1 | 3 | 1 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/040003 | fd51db2cded036c0e55e6262f53f58d934e7d1683b51b5b3ea42a3a37291fcb7 | results/2026-11-25/record_cv_outer_refit/043125 | b406012c9b74bad6d25008b47bf33cd9c3403eadd745cc7d7f4829e3d88181a4 |  | 1996 | 1984 | 2 | 197.3 | 0 | 0 |
| 3-2 | 3 | 2 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/043319 | 48ccfd7cc850ae676f9646ed3d8f7cfb00a832e9d7160583371130086d98bb73 | results/2026-11-25/record_cv_outer_refit/050827 | d5f25286322918f0d23000fd9127514126767b9c42ed236ef152032936aaf7bb |  | 2264 | 2252 | 2 | 199.3 | 0 | 0 |
| 3-3 | 3 | 3 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/051103 | 25b83b4af4771a7cc4a1d3d8016915cce2fa6b6859523253ce1288028732aaad | results/2026-11-25/record_cv_outer_refit/054154 | e677fe2885181f75dd9cc41e26c246f72b2e8d9a17d0e912d2b49885c2669b24 |  | 2003 | 1991 | 2 | 196.5 | 0 | 0 |
| 3-4 | 3 | 4 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/054426 | 828ec599daeebf82fe8254734a64d031e7078d6c2eb4a202ee3edd2bef6c093f | results/2026-11-25/record_cv_outer_refit/062631 | fd0df9a3b175f0cd9c66af397eeb7df2389b204f5f356501bf6a3e957371d18b |  | 2805 | 2793 | 2 | 197.7 | 16 | 0 |
| 4-1 | 4 | 1 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/063111 | e6bfc2409480a09a7adb36f28a64e95eecaa8554accb323f646f1fcd30261a82 | results/2026-11-25/record_cv_outer_refit/071252 | 0b62960046298ce3274827c8c5eb7563c7d642465e40359547947379ca735127 |  | 2782 | 2770 | 2 | 195.9 | 39 | 0 |
| 4-2 | 4 | 2 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/071733 | 37be5161e9941a7730403c4855e463664c5e4ed1930b5d98c55b823312742fef | results/2026-11-25/record_cv_outer_refit/075138 | 0ef12438e29e3364b8ed0ce8d8d127899fc329bf981325978376deddffcf8af8 |  | 2134 | 2122 | 2 | 196.9 | 0 | 0 |
| 4-3 | 4 | 3 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/075307 | 7ab1144181c0efce14198fbd6258486f07e81432a9dc60632b18fad09d05e9d4 | results/2026-11-25/record_cv_outer_refit/082731 | 47cf2dcf640c2d761abf823a230b0f1f5ed720f0161710451e18d420a814fea6 |  | 2196 | 2184 | 2 | 200.3 | 0 | 0 |
| 4-4 | 4 | 4 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/082944 | bde70a407154fcdb0ed99feb5469efd6383ae896a5b375456c3266cc11b72ef8 | results/2026-11-25/record_cv_outer_refit/090146 | aa0e4c5df9d5784fffdcbd567a302eae8513f7a135a9c6b63e0e76f056073fec |  | 2052 | 2040 | 2 | 197.5 | 0 | 0 |
| 5-1 | 5 | 1 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/090356 | cc4a06da1e353832d3204ef25990587a78cccd8f6946921e88e2d8a37b105a07 | results/2026-11-25/record_cv_outer_refit/094659 | 23f98b7fa1b5562ffc4894df77a95892114c04f4d1dcf64742cbb6a5b03270ca |  | 2881 | 2869 | 2 | 196.7 | 0 | 0 |
| 5-2 | 5 | 2 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/095158 | 48c7b1ae5c9e452571f5a3bec6e5055a882f6dfe4445d901951cc2f41bf8e146 | results/2026-11-25/record_cv_outer_refit/103023 | 638320b0b12e1addbbcb7b2b515d389f16c506ffe8c5bc0cc8ff7068fd932cf1 |  | 2478 | 2466 | 2 | 196.7 | 0 | 0 |
| 5-3 | 5 | 3 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/103316 | 85f60a5bfe1756fa4550129333ee93af71713f1f666f4de350f6fe6296730928 | results/2026-11-25/record_cv_outer_refit/110703 | 79a916a66989d8162bfcdb96f17a8af20d247c353e068dce52e3c9f4ba2cafcb |  | 2152 | 2139 | 2 | 197.3 | 0 | 0 |
| 5-4 | 5 | 4 | 完了 |  | 未開封 | False | results/2026-11-25/record_cv_inner/110908 | 13a2572ebe68ca9064ba77042d4b5f0eeb412827a3e0dbaa1afc1031ded033c5 | results/2026-11-25/record_cv_outer_refit/114358 | 775079994e662557f795228a9bd889f82969ccc6f8242f697833f4b165b4b100 |  | 2182 | 2170 | 2 | 197.9 | 0 | 0 |

## 採点できないモデル（凍結の models.json）

無し

## D の代表解

| fold | chain | label | representative | sensitivity_representative | special_main | special_sensitivity | not_reaching |
|---|---|---|---|---|---|---|---|
| 1-1 | d1_select:h1:b0 | 最適化解 | D1-b+cont | D1-b | False | False | False |
| 1-1 | d1_select:h0:b0 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 1-1 | d1_select:h0:b2 | 最適化解 | D1-b+cont | D1-b+cont | False | False | False |
| 1-1 | d2_select:h0:b2 | 最適化解 | D2-a+cont | D2-a+cont | False | False | False |
| 1-2 | d1_select:h1:b1 | 特殊解 | S_C | D1-c+cont | True | False |  |
| 1-2 | d1_select:h1:b3 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 1-2 | d2_select:h1:b3 | 特殊解 | S_D1 | D2-a+cont | True | False |  |
| 1-2 | d1_select:h1:b2 | 最適化解 | D1-c+cont | D1-c+cont | False | False | False |
| 1-2 | d2_select:h1:b2 | 最適化解 | D2-a+cont | D2-a+cont | False | False | False |
| 1-3 | d1_select:h1:b2 | 最適化解 | D1-b+cont | D1-b+cont | False | False | False |
| 1-3 | d1_select:h0:b4 | 最適化解 | D1-c+cont | D1-c+cont | False | False | False |
| 1-3 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 1-4 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 1-4 | d2_select:h1:b2 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 2-1 | d1_select:h0:b0 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 2-1 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 2-1 | d2_select:h1:b2 | 特殊解 | S_D1 | D2-a+cont | True | False |  |
| 2-1 | d1_select:h0:b2 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 2-1 | d2_select:h0:b2 | 最適化解 | D2-c+cont | D2-a+cont | False | False | False |
| 2-2 | d1_select:h1:b2 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 2-2 | d2_select:h1:b2 | 最適化解 | D2-c+cont | D2-c+cont | False | False | False |
| 2-3 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 2-3 | d1_select:h1:b4 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 2-3 | d1_select:h0:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 2-3 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 2-4 | d1_select:h1:b0 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 2-4 | d1_select:h1:b2 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 2-4 | d1_select:h0:b2 | 最適化解 | D1-c+cont | D1-c+cont | False | False | False |
| 2-4 | d2_select:h0:b2 | 最適化解 | D2-a+cont | D2-a+cont | False | False | False |
| 2-4 | d1_select:h1:b3 | 特殊解 | S_C | D1-c+cont | True | False |  |
| 2-4 | d2_select:h1:b3 | 特殊解 | S_C | D2-b+cont | True | False |  |
| 3-1 | d1_select:h1:b2 | 最適化解 | D1-b+cont | D1-b+cont | False | False | False |
| 3-1 | d2_select:h1:b2 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 3-1 | d1_select:h1:b1 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 3-1 | d2_select:h1:b1 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 3-2 | d1_select:h1:b2 | 最適化解 | D1-b+cont | D1-b+cont | False | False | False |
| 3-2 | d1_select:h1:b4 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 3-2 | d1_select:h0:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 3-2 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 3-3 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 3-3 | d1_select:h1:b4 | 最適化解 | D1-b+cont | D1-b | False | False | False |
| 3-3 | d1_select:h0:b2 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 3-3 | d2_select:h0:b2 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 3-4 | d1_select:h1:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 3-4 | d1_select:h1:b3 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 3-4 | d2_select:h1:b3 | 最適化解 | D2-a+cont | D2-a+cont | False | False | False |
| 3-4 | d1_select:h1:b2 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 3-4 | d2_select:h1:b2 | 最適化解 | D2-b+cont | D2-b+cont | False | False | False |
| 4-1 | d1_select:h1:b0 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 4-1 | d2_select:h1:b0 | 特殊解 | S_D1 | S_D1 | True | True | False |
| 4-1 | d1_select:h1:b4 | 特殊解 | S_C | D1-a+cont | True | False |  |
| 4-1 | d1_select:h1:b3 | 特殊解 | S_C | D1-c+cont | True | False |  |
| 4-1 | d2_select:h1:b3 | 特殊解 | S_C | D2-b+cont | True | False |  |
| 4-2 | d1_select:h1:b3 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 4-2 | d1_select:h0:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 4-2 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 4-3 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 4-3 | d2_select:h1:b2 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 4-3 | d1_select:h1:b4 | 最適化解 | D1-c+cont | D1-c+cont | False | False | False |
| 4-3 | d1_select:h0:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 4-3 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 4-4 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 4-4 | d1_select:h0:b2 | 最適化解 | D1-b+cont | D1-b+cont | False | False | False |
| 4-4 | d2_select:h0:b2 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 5-1 | d1_select:h0:b0 | 最適化解 | D1-c+cont | D1-b+cont | False | False | False |
| 5-1 | d1_select:h1:b3 | 特殊解 | S_C | D1-a+cont | True | False |  |
| 5-1 | d1_select:h0:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 5-1 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 5-1 | d1_select:h1:b4 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 5-1 | d2_select:h1:b4 | 特殊解 | S_C | D2-a+cont | True | False |  |
| 5-2 | d1_select:h1:b3 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 5-2 | d1_select:h1:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 5-2 | d1_select:h0:b4 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 5-2 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 5-2 | d1_select:h0:b3 | 最適化解 | D1-b+cont | D1-a+cont | False | False | False |
| 5-2 | d2_select:h0:b3 | 最適化解 | D2-a+cont | D2-a+cont | False | False | False |
| 5-3 | d1_select:h1:b2 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 5-3 | d1_select:h1:b4 | 特殊解 | S_C | D1-c+cont | True | False |  |
| 5-3 | d1_select:h0:b2 | 最適化解 | D1-a+cont | D1-a+cont | False | False | False |
| 5-3 | d2_select:h0:b2 | 最適化解 | D2-a+cont | D2-a+cont | False | False | False |
| 5-4 | d1_select:h1:b3 | 最適化解 | D1-a+cont | D1-a | False | False | False |
| 5-4 | d2_select:h1:b3 | 最適化解 | D2-a+cont | D2-a | False | False | False |
| 5-4 | d1_select:h0:b4 | 特殊解 | S_C | D1-b+cont | True | False |  |
| 5-4 | d2_select:h0:b4 | 最適化解 | D2-a+cont | D2-a | False | False | False |

## データ分離と共有状態

| fold | inner_separation_passed | inner_n_read | inner_eval_id_overlap | inner_eval_column_overlap | refit_separation_passed | refit_n_read | refit_eval_id_overlap | refit_eval_column_overlap | inner_states_identical | states_match_fold_1_1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-1 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 1-2 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 1-3 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 1-4 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 2-1 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 2-2 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 2-3 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 2-4 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 3-1 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 3-2 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 3-3 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 3-4 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 4-1 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 4-2 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 4-3 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 4-4 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 5-1 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 5-2 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 5-3 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
| 5-4 | True | 48 | [] | [] | True | 48 | [] | [] | True | True |
