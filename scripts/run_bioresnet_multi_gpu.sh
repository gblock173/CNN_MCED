#!/bin/bash
# ============================================================
# run_bioresnet_multi_gpu.sh
#
# 5,405 regions을 3개 GPU에 분배하여 병렬 학습.
# - 프로세스를 하나씩 점진적으로 Launch (GPU 안정화 대기)
# - OOM 시 worker 수 감소 + 재시도
# - 이미 완료된 checkpoint는 자동 스킵
#
# Usage:
#   nohup bash scripts/run_bioresnet_multi_gpu.sh > logs/bioresnet_main.log 2>&1 &
# ============================================================

BASE=/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED
SCRIPT=${BASE}/scripts/0_train_bioresnet.py
LOGDIR=${BASE}/logs/bioresnet
mkdir -p ${LOGDIR}

TOTAL_MARKERS=5405
REGIONS_PER_WORKER=50

# ── GPU별 동시 프로세스 수 (보수적 시작) ──
# GPU 0: ~47GB free → 2 workers
# GPU 1: ~96GB free → 4 workers
# GPU 2: ~32GB free → 2 workers
LAUNCH_DELAY=10  # 새 프로세스 Launch 간 대기 (초) — GPU 초기화 시간 확보

# ============================================================
# 단일 GPU 실행 함수
# ============================================================
run_gpu() {
    local GPU_ID=$1
    local MAX_W=$2
    shift 2
    local CHUNKS=("$@")

    echo "[GPU ${GPU_ID}] ${#CHUNKS[@]} chunks, max_workers=${MAX_W}"

    local pids=()
    local pid_chunks=()
    local running=0
    local failed_chunks=()

    for chunk in "${CHUNKS[@]}"; do
        local START=${chunk%_*}
        local END=${chunk#*_}

        # ── 동시 프로세스 제한: 완료된 것 정리 ──
        while [ ${running} -ge ${MAX_W} ]; do
            local new_pids=()
            local new_pid_chunks=()
            for i in "${!pids[@]}"; do
                local pid=${pids[$i]}
                local pc=${pid_chunks[$i]}
                if kill -0 $pid 2>/dev/null; then
                    new_pids+=($pid)
                    new_pid_chunks+=("$pc")
                else
                    wait $pid 2>/dev/null
                    local ec=$?
                    running=$((running - 1))
                    local fs=${pc%_*}
                    local fe=${pc#*_}
                    local logf=${LOGDIR}/gpu${GPU_ID}_${fs}_${fe}.log

                    if [ $ec -ne 0 ]; then
                        echo "  [GPU ${GPU_ID}] ❌ ${pc} failed (exit=${ec})"
                        if grep -qi "out of memory\|CUBLAS_STATUS_ALLOC_FAILED\|OOM" ${logf} 2>/dev/null; then
                            echo "  [GPU ${GPU_ID}] ⚠️  OOM! workers ${MAX_W}→$((MAX_W>1?MAX_W-1:1)), wait 60s"
                            MAX_W=$((MAX_W > 1 ? MAX_W - 1 : 1))
                            sleep 60
                        fi
                        failed_chunks+=("$pc")
                    else
                        echo "  [GPU ${GPU_ID}] ✅ ${pc} done"
                    fi
                fi
            done
            pids=("${new_pids[@]}")
            pid_chunks=("${new_pid_chunks[@]}")
            [ ${running} -ge ${MAX_W} ] && sleep 5
        done

        # ── Launch ──
        CUDA_VISIBLE_DEVICES=${GPU_ID} python3 ${SCRIPT} \
            --marker_start ${START} --marker_end ${END} \
            > ${LOGDIR}/gpu${GPU_ID}_${START}_${END}.log 2>&1 &

        pids+=($!)
        pid_chunks+=("${chunk}")
        running=$((running + 1))
        echo "  [GPU ${GPU_ID}] 🚀 ${START}-${END} (pid=$!, running=${running}/${MAX_W})"

        # GPU 초기화 시간 확보
        sleep ${LAUNCH_DELAY}
    done

    # ── 남은 프로세스 완료 대기 ──
    for i in "${!pids[@]}"; do
        local pid=${pids[$i]}
        local pc=${pid_chunks[$i]}
        wait $pid 2>/dev/null
        local ec=$?
        local fs=${pc%_*}
        local fe=${pc#*_}
        local logf=${LOGDIR}/gpu${GPU_ID}_${fs}_${fe}.log

        if [ $ec -ne 0 ]; then
            echo "  [GPU ${GPU_ID}] ❌ ${pc} failed (exit=${ec})"
            if grep -qi "out of memory\|CUBLAS_STATUS_ALLOC_FAILED\|OOM" ${logf} 2>/dev/null; then
                MAX_W=$((MAX_W > 1 ? MAX_W - 1 : 1))
            fi
            failed_chunks+=("$pc")
        else
            echo "  [GPU ${GPU_ID}] ✅ ${pc} done"
        fi
    done

    # ── 실패 chunk 재시도 (1개씩 순차) ──
    if [ ${#failed_chunks[@]} -gt 0 ]; then
        echo "[GPU ${GPU_ID}] Retrying ${#failed_chunks[@]} failed chunks (sequential)..."
        sleep 30
        for chunk in "${failed_chunks[@]}"; do
            local START=${chunk%_*}
            local END=${chunk#*_}
            echo "  [GPU ${GPU_ID}] 🔄 Retry ${START}-${END}"
            CUDA_VISIBLE_DEVICES=${GPU_ID} python3 ${SCRIPT} \
                --marker_start ${START} --marker_end ${END} \
                > ${LOGDIR}/gpu${GPU_ID}_${START}_${END}_retry.log 2>&1
            local ec=$?
            if [ $ec -eq 0 ]; then
                echo "  [GPU ${GPU_ID}] ✅ Retry ${chunk} OK"
            else
                echo "  [GPU ${GPU_ID}] ❌ Retry ${chunk} FAILED again"
            fi
        done
    fi

    echo "[GPU ${GPU_ID}] All done! (final max_workers=${MAX_W})"
}

# ============================================================
# Chunk 분배 (라운드로빈)
# ============================================================
TOTAL_CHUNKS=$(( (TOTAL_MARKERS + REGIONS_PER_WORKER - 1) / REGIONS_PER_WORKER ))

declare -a CHUNKS_0 CHUNKS_1 CHUNKS_2
for ((c=0; c<TOTAL_CHUNKS; c++)); do
    START=$((c * REGIONS_PER_WORKER))
    END=$((START + REGIONS_PER_WORKER))
    [ $END -gt $TOTAL_MARKERS ] && END=$TOTAL_MARKERS
    case $((c % 3)) in
        0) CHUNKS_0+=("${START}_${END}") ;;
        1) CHUNKS_1+=("${START}_${END}") ;;
        2) CHUNKS_2+=("${START}_${END}") ;;
    esac
done

echo "=== BioResNet Training ==="
echo "Total: ${TOTAL_MARKERS} markers, ${TOTAL_CHUNKS} chunks"
echo "GPU 0: ${#CHUNKS_0[@]} chunks (max 2 workers)"
echo "GPU 1: ${#CHUNKS_1[@]} chunks (max 4 workers)"
echo "GPU 2: ${#CHUNKS_2[@]} chunks (max 2 workers)"
echo "Launch delay: ${LAUNCH_DELAY}s between processes"
echo "Start: $(date)"
echo ""

# ============================================================
# 3개 GPU 동시 실행
# ============================================================
run_gpu 0 2 "${CHUNKS_0[@]}" &
PID0=$!

run_gpu 1 4 "${CHUNKS_1[@]}" &
PID1=$!

run_gpu 2 2 "${CHUNKS_2[@]}" &
PID2=$!

wait $PID0 $PID1 $PID2

echo ""
echo "=== Finished: $(date) ==="
CKPT=$(ls ${BASE}/models/bioresnet_regions/checkpoint_*.pt 2>/dev/null | wc -l)
echo "Checkpoints: ${CKPT} / ${TOTAL_MARKERS}"
[ ${CKPT} -lt ${TOTAL_MARKERS} ] && echo "⚠️  누락 있음. 재실행하면 누락분만 처리."
