#!/usr/bin/env bash
# H10-D6a: переводчик Qwen3.8-27B в задании-держателе 140648 (ngpu09):
# GPU 7, порт 18123, шаблон qwen38_nothink.jinja (рассуждения выключены).
# Живёт не дольше хоста-задания; самостоятельный вариант — h10_qwen38_launch.sh.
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
echo "H10-QWEN38 start $(date -Is) on $SLURMD_NODENAME" >&2
exec env CUDA_VISIBLE_DEVICES=7 vllm serve \
  /storage2/bi/models/Qwen3.8-27B \
  --served-model-name qwen3.8-27b \
  --chat-template /storage2/bi/qwen38_nothink.jinja \
  --host 0.0.0.0 --port 18123 \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16 \
  --seed 42
