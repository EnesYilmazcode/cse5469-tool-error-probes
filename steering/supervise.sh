#!/usr/bin/env bash
set -u
cd /opt/dlami/nvme/mech-steering || exit 1
export HF_HOME="$PWD/hf"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "supervisor started $(date -u)" >> supervisor.log
(
  while true; do
    nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader >> gpu-monitor.csv
    sleep 20
  done
) &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
for attempt in 1 2 3; do
  count=$(wc -l < validation_outputs.jsonl)
  [ "$count" -ge 1040 ] && break
  echo "Resuming validation at batch size 1 attempt $attempt $(date -u)" >> supervisor.log
  .venv/bin/python -u run_steering.py validation --limit 80 --batch 4 >> validation.log 2>&1 || .venv/bin/python -u run_steering.py validation --limit 80 --batch 1 >> validation.log 2>&1 || true
done
count=$(wc -l < validation_outputs.jsonl)
if [ "$count" -ne 1040 ]; then echo "Validation incomplete: $count" >> supervisor.log; exit 1; fi
.venv/bin/python select_strength.py --minimum 80 >> supervisor.log 2>&1 || exit 1
echo "Starting held-out test $(date -u)" >> supervisor.log
.venv/bin/python -u run_steering.py test --limit 80 --batch 4 >> test.log 2>&1 || .venv/bin/python -u run_steering.py test --limit 80 --batch 1 >> test.log 2>&1
status=$?
echo "Held-out process exit $status at $(date -u)" >> supervisor.log
exit "$status"
