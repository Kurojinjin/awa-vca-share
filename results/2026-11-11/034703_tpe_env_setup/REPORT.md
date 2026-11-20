# 複製環境 awa_vca_tpe の構築（2026-11-11）

- 元：py311_ts213（/home/kuroki/mambaforge/envs/py311_ts213）。変更していない（導入の後の pip freeze が導入の前と同一）。
- 複製：`conda create --name awa_vca_tpe --clone py311_ts213`。conda の既定の場所 **/data/opt/conda_envs/awa_vca_tpe** に作られた（同名の環境は無かった）。
- 追加：`pip install optuna==4.3.0 SQLAlchemy==2.0.41 alembic==1.16.1`
- 版：Python 3.9.20、numpy 1.26.4、scipy 1.13.1、pandas 2.2.3、scikit-learn 1.5.2、optuna 4.3.0（旧 SMO-ESN の環境 RC と同じ版）
- 差分（freeze_diff.txt）：追加 alembic・colorlog・greenlet・Mako・optuna・SQLAlchemy、更新 typing_extensions（conda 版 → 4.16.0）。numpy・scipy・pandas は変わらない
- 注意：複製の中の tensorflow 2.13.1 は typing_extensions < 4.6 を要求し、pip が非互換を警告した。この解析では tensorflow を使わない。元の環境には影響しない
- 複製の環境での既存の単体テスト：pytest_awa_vca_tpe.txt
