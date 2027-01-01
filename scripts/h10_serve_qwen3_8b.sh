#!/usr/bin/env bash
# H10-D6a: генератор Qwen3-8B в задании-держателе 140648 (ngpu09):
# GPU 9, порт 18122, контекст 32 768 (вход-свидетельства до ~8 192 +
# бюджет выхода до 12 288). Рассуждения выключаются на вызове через
# chat_template_kwargs {"enable_thinking": false} (поле decoding манифеста).
# Живёт не дольше хоста-задания; самостоятельный вариант — h10_qwen3_8b_launch.sh.
set -e
[ "$SLURMD_NODENAME" = "ngpu09" ] || { echo "expected ngpu09, got $SLURMD_NODENAME" >&2; exit 1; }
. /storage2/bi/miniconda/etc/profile.d/conda.sh
conda activate /storage2/bi/miniconda/envs/actual_env
export HOME=/storage2/bi
export HF_HOME=/storage2/bi/huggingface_cached
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/storage2/bi/.triton/cache
export FLASHINFER_WORKSPACE_BASE=/storage2/bi
export VLLM_CACHE_ROOT=/storage2/bi/.cache/vllm
export VLLM_CONFIG_ROOT=/storage2/bi/.config/vllm
export PATH=/usr/local/cuda-12.6/bin${PATH:+:${PATH}}
export MKL_THREADING_LAYER=GNU
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1
echo "H10-QWEN38B start $(date -Is) on $SLURMD_NODENAME" >&2
exec env CUDA_VISIBLE_DEVICES=9 vllm serve \
  /storage2/bi/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --host 0.0.0.0 --port 18122 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16 \
  --seed 42
