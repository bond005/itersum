#!/usr/bin/env bash
# H9: генератор кандидатов Qwen3-8B (парафразы/антонимы) — НЕ судья.
# Свой процесс внутри задания 140648 (ngpu09): GPU 2, TP=1, порт 18213.
# Живёт не дольше задания-хозяина.
set -e
[ "$SLURMD_NODENAME" = "ngpu09" ] || { echo "expected ngpu09, got $SLURMD_NODENAME" >&2; exit 1; }
source /storage2/bi/meno_benchmarking/venv-judge/bin/activate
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
export VLLM_ENABLE_CUDA_COMPATIBILITY=1
export VLLM_CUDA_COMPATIBILITY_PATH=/storage2/bi/meno_benchmarking/cuda-compat-129/usr/local/cuda-12.9/compat
echo "H9-QWEN start $(date -Is) on $SLURMD_NODENAME" >&2
exec env CUDA_VISIBLE_DEVICES=2 vllm serve \
  /storage2/bi/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --host 0.0.0.0 --port 18213 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --seed 42 \
  --gpu-memory-utilization 0.90 \
  --max-num-batched-tokens 4096 \
  --dtype bfloat16
