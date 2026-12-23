#!/bin/bash
# [revision] 修訂版流程（2026-12-06；第二版：g0 = 9.8、WNPSH 用 >= 5880、四種設定）
#   用法：REV_CASE=<設定> bash run_revision_pipeline.sh
#     paper    論文設定（2004 起、4 階、不加權、ref = fit[0]）
#     adj2004  2004 起、AIC 在 1–8 階中選階（5 階）、面積加權、ref = 2004 年 6–11 月觀測平均（對照版本）
#     adj1992  1992 起、固定 21 階、面積加權、ref = 1992 年 6–11 月觀測平均
#     adj1979  1979 起、固定 13 階、面積加權、ref = 1979 年 6–11 月觀測平均
#     adj1979bic  1979 起、AIC 在 1–8 階中選階（6 階）、面積加權、ref = 1979 年 6–11 月觀測平均（主要版本；代號沿用第三版）
#   四種設定可同時執行：各自用 taskset 限定 8 核（平行 6 + 單核腳本），合計 32 核，例如
#     REV_CASE=adj1992 REV_NPROC=6 taskset -c 16-23 bash run_revision_pipeline.sh
#   每支腳本的輸出在 <case>/logs/<腳本名>.log，進度與結束碼在 <case>/logs/status.txt
#   不受調整影響的圖（Figure1、8、9、10、S1、S2、S4、S5）沿用 AGU_review/ 的結果，不重跑
cd "$(dirname "$(readlink -f "$0")")" || exit 1
: "${REV_CASE:?請設定 REV_CASE=paper、adj2004、adj1992、adj1979 或 adj1979bic}"
export REV_CASE
export REV_NPROC=${REV_NPROC:-12}
PY=/Dellwork5/cwuchiu/Mambaforge/bin/python
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOG=$REV_CASE/logs
mkdir -p "$LOG"
STATUS=$LOG/status.txt

run() {
  local s=$1; shift
  echo "$(date '+%F %T') START $s $*" >> "$STATUS"
  "$PY" "$s" "$@" > "$LOG/${s%.py}.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') END   $s rc=$rc" >> "$STATUS"
  return $rc
}

echo "$(date '+%F %T') PIPELINE START case=$REV_CASE nproc=$REV_NPROC" >> "$STATUS"

# 1. 多項式擬合與每月調整量
run Tvbar_polynomial_fit.py || { echo "$(date '+%F %T') ABORT: fit failed" >> "$STATUS"; exit 1; }

# 2. 互不相依，同時執行
run calc_hourly_WNPSH.py & P_SHAI=$!
run WNPSH_ridge_lat_1979_2024.py & P_RIDGE=$!
run Tvbar_hgt_monthly.py & P_MON=$!
run TC_time_WNPSH_noET_34kt.py
RC_TCW=$?

# 3. 分群（需要 TC 時刻的調整高度場）→ Figure5–7
if [ $RC_TCW -eq 0 ]; then
  run Cluster4_WNPSH_centroid_Ridge_SHAI_noET_34kt.py && { run Figure5.py; run Figure6.py; run Figure7.py; }
fi

# 4. 需要 SHAI / 脊線 / 月平均的圖
wait $P_SHAI $P_RIDGE $P_MON
run Figure2.py
run Figure3.py
run Figure4.py
run FigureS3.py

echo "$(date '+%F %T') PIPELINE END" >> "$STATUS"
