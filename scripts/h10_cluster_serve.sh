#!/usr/bin/env bash
# H10-D6a: поднять сервисы vLLM H10 в задании-держателе 140648 (ngpu09).
#
# Проброс (после подъёма):
#   setsid nohup ssh -i ~/nusc-nsu/nusc-nsu-key -N -o BatchMode=yes \
#     -o ExitOnForwardFailure=yes \
#     -L 127.0.0.1:18122:ngpu09:18122 -L 127.0.0.1:18123:ngpu09:18123 \
#     -l bi 11.0.1.18 &
#
# Судья Mistral-Small-4 уже обслуживается службой H9 на ngpu09:18212
# (туннель 18212), генератор Qwen3-8B H9 на 18213 имеет контекст 8192 и
# для H10 не годится (корзины до 12 288 выхода) — поднимается свой на 18122.
#
# Задание-держатель соседнего проекта явно рассчитано на совместную работу:
# «Всё на узле запускается через srun --jobid=<это задание> --overlap».
# Вмешательство согласовано с оператором; сервисы живут не дольше держателя.
set -euo pipefail
KEY=~/nusc-nsu/nusc-nsu-key
HEAD=bi@11.0.1.18
HOLDER=140648
REMOTE_DIR=/storage2/bi/h10
cd "$(dirname "$0")/.."

ssh -i "$KEY" -o BatchMode=yes "$HEAD" "mkdir -p $REMOTE_DIR"
scp -i "$KEY" -o BatchMode=yes \
  scripts/h10_serve_qwen3_8b.sh scripts/h10_serve_qwen38.sh \
  "$HEAD:$REMOTE_DIR/"

launch() {
  local script=$1 log=$2 port=$3
  ssh -i "$KEY" -o BatchMode=yes "$HEAD" \
    "setsid nohup srun --jobid=$HOLDER --overlap --time=1-12:00:00 \
       --ntasks=1 --cpus-per-task=8 \
       bash $REMOTE_DIR/$script </dev/null >$REMOTE_DIR/$log 2>&1 & exit 0"
  echo "launched $script (port $port), log $REMOTE_DIR/$log"
}

launch h10_serve_qwen3_8b.sh qwen3-8b.log 18122
launch h10_serve_qwen38.sh qwen38.log 18123
echo "verify with: curl -s --max-time 5 http://127.0.0.1:18122/v1/models (after tunnel)"
