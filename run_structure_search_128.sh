#!/usr/bin/env bash
# 128 ノード基準の探索の本実行（並列）。docs/structure_search_128_revision_plan.md の系列 current・wide（予算 256・512）を固定で実行する。
# 独立なジョブを別プロセスで流す：Sobol ジョブ（系列 2 × 構造 5 × 反復 3 = 30 本）→ TPE ジョブ（系列 × 構造 × 反復 × 外側 fold = 120 本）→ 集約。
# 数時間かかるので、Claude の Bash では走らせず、利用者の端末で実行する。複製環境の Python を使い、スレッドは 1。
# 同じ stream を 2 つのプロセスが扱うことは、stream ごとの排他ロック（flock）が防ぐ（2 つ目は何も書かずに止まる）。
#
# プロセスグループ：このスクリプトは、実行のたびに setsid で新しいセッション（= run ごとのプロセスグループ）として再起動し、
#   プロセスグループ ID を <結果フォルダ>/run.pgid（と run.pid、同じ値）に書く。xargs と各 python は同じグループに入る。
#
# 開始（リポジトリの根から。名前は空白なしの短い名前。背景で動かす）:
#   BETA_GRID=<β の格子の JSON> nohup bash run_structure_search_128.sh structure_search_128 10 > structure_search_128_run.log 2>&1 &
#   BETA_GRID は新規作成のとき必須（無ければ何も作らずに止まる）。JSON は "grid" と "grid_sha256" を持つ（awa_vca/nested_selection.load_beta_grid が検査する）。
#   格子は plan.json に保存され、写しが <結果フォルダ>/beta_grid.json に置かれる。第 2 引数は並列数（20 コア中 8〜12 を想定）。結果フォルダは structure_search_128_run.log の先頭に出る。
#
# 監視:
#   tail -f structure_search_128_run.log                                       # 全体の進み（どのフェーズか）
#   ls <結果フォルダ>/logs/ ; tail -n 3 <結果フォルダ>/logs/*.log              # ジョブごとのログ（ファイル名 = ジョブ）
#   wc -l <結果フォルダ>/streams/*/evaluations.jsonl | tail -1                  # 評価の累計（全体は 107,520 行）
#   ps -o pid,pgid,etime,cmd -g $(cat <結果フォルダ>/run.pgid)                  # この run のプロセスだけ（別の run は出ない）
#
# 停止（この run のプロセスグループだけを止める。いつ止めてもよい。再開で続きから走る）:
#   kill -TERM -- -$(cat <結果フォルダ>/run.pgid)
#   親（このスクリプト）だけに TERM・INT・HUP が来たときも、trap がグループ全体（xargs と各 python）を止める。広い pkill -f は使わない。
#   止めた stream の続きは再開で拾う。停止の位置に依らず（評価の途中でも、記録の追記の直後・tell の前でも）、再開すると止めずに走らせた場合と同じ結果に戻る
#   （記録のある RUNNING の試行は記録の J で tell し、記録の無い RUNNING の試行は FAIL にして同じ提案をやり直す）。
#
# 再開（止めた後。済んだ評価は飛ばす。結果フォルダを RESUME_FOLDER に渡す。新しいフォルダは作らない。BETA_GRID は渡さない：plan.json の格子を使う）:
#   RESUME_FOLDER=<結果フォルダ> nohup bash run_structure_search_128.sh structure_search_128 10 >> structure_search_128_run.log 2>&1 &
#
# 終了：集約（evaluations.csv・selections.csv・diagnostics_*.csv・stream_states.csv・REPORT.md）が書かれ、日付フォルダの README.md の状態が
#   完了（失敗したジョブがあれば 失敗）になる。失敗したジョブは logs/ を見て原因を直し、再開で続ける。
#   TPE ジョブは、Sobol ジョブがすべて済んでから始める（フェーズの順で保証。Sobol の最初の n_init 点が無ければ TPE ジョブは ValueError で止まる）。
#
# 停止の確認用のダミージョブ（データも results/ も使わない）:
#   STRUCTURE_SEARCH_DRY_JOB='sleep 60' STRUCTURE_SEARCH_DRY_COUNT=4 nohup bash run_structure_search_128.sh dry_a 2 > /tmp/dry_a.log 2>&1 &
#   各ジョブの中身を STRUCTURE_SEARCH_DRY_JOB のコマンドに置き換え（既定 4 本）、準備・集約・状態の更新を行わない。作業フォルダは
#   ${TMPDIR:-/tmp}/structure_search_128_dry_<名前>。
set -u
SCRIPT=$(readlink -f "$0")
cd "$(dirname "$SCRIPT")"
if [ -z "${STRUCTURE_SEARCH_SETSID:-}" ]; then
    export STRUCTURE_SEARCH_SETSID=1
    exec setsid bash "$SCRIPT" "$@"                  # 新しいセッション = この run だけのプロセスグループ（PGID = このプロセスの PID）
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
FOLDS="0 1 2 3"
DRY_JOB=${STRUCTURE_SEARCH_DRY_JOB:-}

if [ -n "$DRY_JOB" ]; then
    FOLDER="${TMPDIR:-/tmp}/structure_search_128_dry_${NAME}"
    mkdir -p "$FOLDER"
elif [ -n "${RESUME_FOLDER:-}" ]; then
    FOLDER="$RESUME_FOLDER"
else
    BETA_GRID=${BETA_GRID:?"BETA_GRID（β の格子の JSON）を指定する"}
    FOLDER=$($PY structure_search_128.py --prepare --name "$NAME" --beta-grid "$BETA_GRID" | tail -n 1) || exit 1
fi
mkdir -p "$FOLDER/logs"
echo $$ > "$FOLDER/run.pgid"
echo $$ > "$FOLDER/run.pid"
echo "結果フォルダ: $FOLDER（並列 $WORKERS、プロセスグループ $$）  開始 $(date '+%H:%M:%S')"

stop_group() {
    trap - TERM INT HUP
    echo "停止の信号を受けた。プロセスグループ $$ の子（xargs・各ジョブ）を止める  $(date '+%H:%M:%S')"
    rm -f "$FOLDER/run.pgid" "$FOLDER/run.pid"
    kill -TERM -- "-$$"                                 # 自分を含む、この run のグループだけ
    exit 143
}
trap stop_group TERM INT HUP

: > "$FOLDER/jobs_sobol.txt"
: > "$FOLDER/jobs_tpe.txt"
if [ -n "$DRY_JOB" ]; then
    for i in $(seq 1 "${STRUCTURE_SEARCH_DRY_COUNT:-4}"); do
        echo "$DRY_JOB > $FOLDER/logs/dry_${i}.log 2>&1" >> "$FOLDER/jobs_sobol.txt"
    done
else
    for series in current wide; do
        for structure in $STRUCTURES; do
            for rep in $REPS; do
                echo "$PY structure_search_128.py --resume $FOLDER --series $series --structures $structure --reps $rep --method sobol > $FOLDER/logs/sobol_${series}_${structure}_rep${rep}.log 2>&1" >> "$FOLDER/jobs_sobol.txt"
                for fold in $FOLDS; do
                    echo "$PY structure_search_128.py --resume $FOLDER --series $series --structures $structure --reps $rep --folds $fold --method tpe > $FOLDER/logs/tpe_${series}_${structure}_rep${rep}_fold${fold}.log 2>&1" >> "$FOLDER/jobs_tpe.txt"
                done
            done
        done
    done
fi

failed=0
echo "フェーズ 1：Sobol ジョブ $(wc -l < "$FOLDER/jobs_sobol.txt") 本  $(date '+%H:%M:%S')"
xargs -P "$WORKERS" -I{} bash -c '{}' < "$FOLDER/jobs_sobol.txt" &
wait $! || failed=1                                      # xargs を背景で待つので、親への信号の trap がすぐ動く
if [ "$failed" -ne 0 ]; then
    echo "Sobol ジョブに失敗がある。TPE ジョブは始めない（logs/ を確認）"
elif [ -s "$FOLDER/jobs_tpe.txt" ]; then
    echo "フェーズ 2：TPE ジョブ $(wc -l < "$FOLDER/jobs_tpe.txt") 本  $(date '+%H:%M:%S')"
    xargs -P "$WORKERS" -I{} bash -c '{}' < "$FOLDER/jobs_tpe.txt" &
    wait $! || failed=1
fi

if [ "$failed" -eq 0 ]; then STATUS=完了; else STATUS=失敗; fi
if [ -z "$DRY_JOB" ]; then
    echo "集約  $(date '+%H:%M:%S')"
    $PY structure_search_128_collect.py "$FOLDER" --status "$STATUS"
fi
echo "終了（状態：$STATUS）  $(date '+%H:%M:%S')"
rm -f "$FOLDER/run.pgid" "$FOLDER/run.pid"
[ "$failed" -eq 0 ]
