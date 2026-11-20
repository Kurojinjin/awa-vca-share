#!/usr/bin/env bash
# 入れ子の LOCO での V の比較の本実行（並列）。docs/v_structure_extension_plan.md 第 3 版。長時間かかるので、Claude の Bash では走らせず、利用者の端末で実行する。
# フェーズ 1：Sobol ジョブ（範囲 × 構造 6 × 反復 3。外側 4 fold を共有）→ フェーズ 2：TPE ジョブ（× 外側 4 fold）→ フェーズ 3：探索の完全性の確認（--check-search）。
# 外側の評価（実データの外側の濃度の得点）は、このスクリプトでは実行しない。全ての探索と選択がそろい、完全性の確認を通った後に、
# 開始の判断を受けて別のコマンド（v_nested_compare.py --outer <結果フォルダ>）で行う。
# 36 時間の規則は開始前の規模の選択だけに使う。実行中に長引いても、縮小案へ変えない。
# 同じ stream を 2 つのプロセスが扱うことは、stream ごとの flock が防ぐ（2 つ目は何も書かずに止まる）。
#
# 開始（リポジトリの根から。背景で動かす。規模は --timing の規則で決めたもの：main か reduced）:
#   nohup bash run_v_nested_compare.sh v_nested_compare main <凍結の manifest.csv> <manifest の sha256> 10 > v_nested_run.log 2>&1 &
# 監視:
#   tail -f v_nested_run.log ; tail -n 3 <結果フォルダ>/logs/*.log
#   cat <結果フォルダ>/streams/*/evaluations.jsonl | wc -l
#   ps -o pid,pgid,etime,cmd -g $(cat <結果フォルダ>/run.pgid)
# 停止（この run のプロセスグループだけ）:
#   kill -TERM -- -$(cat <結果フォルダ>/run.pgid)
# 再開（済んだ評価は飛ばす。コード・設定が作成の後に変わっていれば、ジョブは何も書かずに止まる）:
#   RESUME_FOLDER=<結果フォルダ> nohup bash run_v_nested_compare.sh v_nested_compare main <manifest.csv> <sha256> 10 >> v_nested_run.log 2>&1 &
# 上書きを避ける仕組み：結果フォルダは開始時刻の新しいフォルダ（同名があれば作成で止まる）、記録は追記だけ（選択は書き換えない）、
#   stream ごとの排他ロック、ジョブの開始ごとに凍結の manifest とコードの sha256 を照合（変わっていれば何も書かずに止まる）。
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SCRIPT=$(readlink -f "$0")
cd "$(dirname "$SCRIPT")"
if [ -z "${V_NESTED_SETSID:-}" ]; then
    export V_NESTED_SETSID=1
    exec setsid bash "$SCRIPT" "$@"
fi
if [ "$(ps -o pgid= -p $$ | tr -d ' ')" != "$$" ]; then
    echo "プロセスグループのリーダーになっていない（setsid に失敗）" >&2
    exit 1
fi

PY=/data/opt/conda_envs/awa_vca_tpe/bin/python
NAME=${1:?"名前を指定する"}
SCALE=${2:?"規模（main か reduced）を指定する"}
MANIFEST=${3:?"凍結の manifest.csv を指定する"}
MANIFEST_SHA=${4:?"manifest の sha256 を指定する"}
WORKERS=${5:-10}
STRUCTURES="S256 T128-both P128 T128 T128-tied S128"      # 重いものを先に流す
REPS="1 2 3"
FOLDS="0 1 2 3"
if [ "$SCALE" = "main" ]; then SERIES="current wide"; elif [ "$SCALE" = "reduced" ]; then SERIES="wide"; else echo "規模は main か reduced" >&2; exit 1; fi

if [ -n "${RESUME_FOLDER:-}" ]; then
    FOLDER="$RESUME_FOLDER"
else
    FOLDER=$($PY v_nested_compare.py --prepare --name "$NAME" --scale "$SCALE" --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" | tail -n 1) || exit 1
fi
mkdir -p "$FOLDER/logs"
echo $$ > "$FOLDER/run.pgid"
echo "結果フォルダ: $FOLDER（規模 $SCALE、並列 $WORKERS、プロセスグループ $$）  開始 $(date '+%F %H:%M:%S')"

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
for series in $SERIES; do
    for structure in $STRUCTURES; do
        for rep in $REPS; do
            echo "$PY v_nested_compare.py --resume $FOLDER --series $series --structures $structure --reps $rep --method sobol > $FOLDER/logs/sobol_${series}_${structure}_rep${rep}.log 2>&1" >> "$FOLDER/jobs_sobol.txt"
            for fold in $FOLDS; do
                echo "$PY v_nested_compare.py --resume $FOLDER --series $series --structures $structure --reps $rep --method tpe --folds $fold > $FOLDER/logs/tpe_${series}_${structure}_rep${rep}_fold${fold}.log 2>&1" >> "$FOLDER/jobs_tpe.txt"
            done
        done
    done
done

failed=0
echo "フェーズ 1：Sobol ジョブ $(wc -l < "$FOLDER/jobs_sobol.txt") 本  $(date '+%F %H:%M:%S')"
xargs -P "$WORKERS" -I{} bash -c '{}' < "$FOLDER/jobs_sobol.txt" &
wait $! || failed=1
if [ "$failed" -ne 0 ]; then
    echo "Sobol ジョブに失敗がある。TPE ジョブは始めない（logs/ を確認）"
else
    echo "フェーズ 2：TPE ジョブ $(wc -l < "$FOLDER/jobs_tpe.txt") 本  $(date '+%F %H:%M:%S')"
    xargs -P "$WORKERS" -I{} bash -c '{}' < "$FOLDER/jobs_tpe.txt" &
    wait $! || failed=1
fi
if [ "$failed" -eq 0 ]; then
    echo "フェーズ 3：探索の完全性の確認（外側の得点は計算しない）  $(date '+%F %H:%M:%S')"
    $PY v_nested_compare.py --check-search "$FOLDER" > "$FOLDER/logs/check_search.log" 2>&1 || failed=1
fi
if [ "$failed" -eq 0 ]; then STATUS=完了; else STATUS=失敗; fi
$PY -c "import os,sys; from awa_vca import output; d,s=os.path.split(sys.argv[1]); output.write_status(d, dict(time=f'{s[0:2]}:{s[2:4]}:{s[4:6]}', subfolder=s, purpose='入れ子の LOCO での V の比較の探索（規模 $SCALE）'), sys.argv[2])" "$FOLDER" "$STATUS"
echo "終了（状態：$STATUS）  $(date '+%F %H:%M:%S')。外側の評価は実行していない（開始の判断の後に --outer）"
rm -f "$FOLDER/run.pgid"
[ "$failed" -eq 0 ]
