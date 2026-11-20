#!/usr/bin/env bash
# 4 濃度 LOCO での V の探索の本実行（並列）。docs/v_search_plan.md。数時間かかるので、Claude の Bash では走らせず、利用者の端末で実行する。
# フェーズ 1：Sobol ジョブ（範囲 2 × 構造 5 × 反復 3 = 30 本）→ フェーズ 2：TPE ジョブ（30 本）→ 集約（v_search_collect.py）。
# 同じ stream を 2 つのプロセスが扱うことは、stream ごとの flock が防ぐ（2 つ目は何も書かずに止まる）。
#
# 開始（リポジトリの根から。背景で動かす）:
#   nohup bash run_v_search.sh v_search 10 > v_search_run.log 2>&1 &
#   第 2 引数は並列数。結果フォルダは v_search_run.log の先頭に出る。β の格子は configs/beta_grid_search_35.json に固定。
# 監視:
#   tail -f v_search_run.log ; tail -n 3 <結果フォルダ>/logs/*.log
#   wc -l <結果フォルダ>/streams/*/evaluations.jsonl | tail -1        # 全体は 57,600 行（Sobol 30,720 ＋ TPE 26,880）
#   ps -o pid,pgid,etime,cmd -g $(cat <結果フォルダ>/run.pgid)
# 停止（この run のプロセスグループだけ。いつ止めてもよい）:
#   kill -TERM -- -$(cat <結果フォルダ>/run.pgid)
# 再開（済んだ評価は飛ばす。コード・設定が作成の後に変わっていれば、ジョブは何も書かずに止まる）:
#   RESUME_FOLDER=<結果フォルダ> nohup bash run_v_search.sh v_search 10 >> v_search_run.log 2>&1 &
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # BLAS を 1 スレッドに固定（v_search.py も import の前に設定する）
SCRIPT=$(readlink -f "$0")
cd "$(dirname "$SCRIPT")"
if [ -z "${V_SEARCH_SETSID:-}" ]; then
    export V_SEARCH_SETSID=1
    exec setsid bash "$SCRIPT" "$@"
fi
if [ "$(ps -o pgid= -p $$ | tr -d ' ')" != "$$" ]; then
    echo "プロセスグループのリーダーになっていない（setsid に失敗）" >&2
    exit 1
fi

PY=/data/opt/conda_envs/awa_vca_tpe/bin/python
NAME=${1:?"名前を指定する"}
WORKERS=${2:-10}
STRUCTURES="S256 T128-both T128 T128-tied S128"          # 重いものを先に流す
REPS="1 2 3"

if [ -n "${RESUME_FOLDER:-}" ]; then
    FOLDER="$RESUME_FOLDER"
else
    FOLDER=$($PY v_search.py --prepare --name "$NAME" --beta-grid configs/beta_grid_search_35.json | tail -n 1) || exit 1
fi
mkdir -p "$FOLDER/logs"
echo $$ > "$FOLDER/run.pgid"
echo "結果フォルダ: $FOLDER（並列 $WORKERS、プロセスグループ $$）  開始 $(date '+%H:%M:%S')"

stop_group() {
    trap - TERM INT HUP
    echo "停止の信号を受けた。プロセスグループ $$ を止める  $(date '+%H:%M:%S')"
    rm -f "$FOLDER/run.pgid"
    kill -TERM -- "-$$"
    exit 143
}
trap stop_group TERM INT HUP

: > "$FOLDER/jobs_sobol.txt"
: > "$FOLDER/jobs_tpe.txt"
for series in current wide; do
    for structure in $STRUCTURES; do
        for rep in $REPS; do
            for method in sobol tpe; do
                echo "$PY v_search.py --resume $FOLDER --series $series --structures $structure --reps $rep --method $method > $FOLDER/logs/${method}_${series}_${structure}_rep${rep}.log 2>&1" >> "$FOLDER/jobs_${method}.txt"
            done
        done
    done
done

failed=0
echo "フェーズ 1：Sobol ジョブ $(wc -l < "$FOLDER/jobs_sobol.txt") 本  $(date '+%H:%M:%S')"
xargs -P "$WORKERS" -I{} bash -c '{}' < "$FOLDER/jobs_sobol.txt" &
wait $! || failed=1
if [ "$failed" -ne 0 ]; then
    echo "Sobol ジョブに失敗がある。TPE ジョブは始めない（logs/ を確認）"
else
    echo "フェーズ 2：TPE ジョブ $(wc -l < "$FOLDER/jobs_tpe.txt") 本  $(date '+%H:%M:%S')"
    xargs -P "$WORKERS" -I{} bash -c '{}' < "$FOLDER/jobs_tpe.txt" &
    wait $! || failed=1
fi
if [ "$failed" -eq 0 ]; then STATUS=完了; else STATUS=失敗; fi
echo "集約  $(date '+%H:%M:%S')"
$PY v_search_collect.py "$FOLDER" --status "$STATUS"
echo "終了（状態：$STATUS）  $(date '+%H:%M:%S')"
rm -f "$FOLDER/run.pgid"
[ "$failed" -eq 0 ]
