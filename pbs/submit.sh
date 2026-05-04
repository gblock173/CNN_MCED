#!/bin/bash
# PBS array job 제출
# 3,003 samples → array index 0-3002

BASE=/imbdx/rnd/ALScreen/dev/jyj/000.PAPER/ReadPatternCNN/30.CpGI_MCED

# 로그 디렉토리 생성
mkdir -p ${BASE}/pbs/logs
mkdir -p ${BASE}/Input

echo "Submitting PBS array job: 3003 samples"
qsub -q screen ${BASE}/pbs/run_input_maker.pbs

echo "Done. Monitor with: qstat -u \$USER"
