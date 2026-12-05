#!/usr/bin/env bash
# Train the detector (cars, people, lights...) and the lane model (double yellow, dashed, curbs,
# stop lines, crosswalks) AT THE SAME TIME on the one GPU, so it stays busy.
# Both run in the background with nohup, so closing SSH does not stop them.
#
#   cd /workspace/sdviz && git pull && bash runpod/train_all.sh
#   tail -f logs/det.log logs/lanes.log        # progress
#   nvidia-smi                                  # GPU use
#   bash runpod/train_all.sh stop               # stop both
#
# Env: BATCH_DET (128), BATCH_LANES (128), plus anything pipeline.sh / pipeline_lanes.sh read.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

if [ "${1:-}" = "stop" ]; then
  for n in det lanes; do
    if [ -f logs/$n.pid ] && kill -0 "$(cat logs/$n.pid)" 2>/dev/null; then
      pkill -TERM -g "$(cat logs/$n.pid)" 2>/dev/null || kill "$(cat logs/$n.pid)"; echo "stopped $n"
    fi
  done
  exit 0
fi
for n in det lanes; do
  if [ -f logs/$n.pid ] && kill -0 "$(cat logs/$n.pid)" 2>/dev/null; then
    echo "$n is already running (pid $(cat logs/$n.pid)). Run: bash runpod/train_all.sh stop"; exit 1
  fi
done
if pgrep -f "train/train(_lanes)?\.py" >/dev/null; then
  echo "An older training run is still going (started some other way):"; pgrep -af "train/train(_lanes)?\.py"
  echo "Stop it first (kill <pid>), then rerun this."; exit 1
fi

# split the container's CPUs between the two data loaders: 2/3 detector (mosaic), 1/3 lanes
CPUS=$(python -c 'import sys; sys.path.insert(0, "data"); from common import usable_cpus; print(usable_cpus())')
DW=$(( CPUS * 2 / 3 )); [ $DW -lt 2 ] && DW=2
LW=$(( CPUS - DW - 1 )); [ $LW -lt 2 ] && LW=2
echo "CPUs $CPUS -> detector loader workers $DW, lane loader workers $LW"

WORKERS=$DW BATCH=${BATCH_DET:-128} setsid nohup bash runpod/pipeline.sh       > logs/det.log 2>&1 & echo $! > logs/det.pid
WORKERS=$LW BATCH=${BATCH_LANES:-128} setsid nohup bash runpod/pipeline_lanes.sh > logs/lanes.log 2>&1 & echo $! > logs/lanes.pid
sleep 2
echo "started: detector pid $(cat logs/det.pid), lanes pid $(cat logs/lanes.pid)"
echo "watch:   tail -f logs/det.log logs/lanes.log   |   nvidia-smi"
echo "results: runs/stageA/best.pt (+ deploy/), runs/lanes/best.pt (+ deploy_lanes/)"
