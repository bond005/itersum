#!/usr/bin/env bash
# H9-D1b: сервис судьи Mistral-Small-4-119B-2603 для разметки контрольной
# выборки. Адаптация запуска соседнего проекта meno_benchmarking
# (/home/bond005/sources/gitflic/meno_benchmarking/cluster/launch_mistral_vllm.sh):
# тот же venv-judge, нативный mistral-лоадер vLLM, TP=2 на GPU 0,2 (одна
# PCIe-группа ngpu09), отдельный порт 18212 (у meno — 18112).
#
# Запуск: sbatch scripts/h9_mistral_launch.sh
# Проброс: ssh -i ~/nusc-nsu/nusc-nsu-key -N -L 127.0.0.1:18212:ngpu09:18212 bi@11.0.1.18
#SBATCH --job-name=h9-mistral-judge
#SBATCH --partition=a800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --output=/storage2/bi/h9-mistral.%j.log
#SBATCH --error=/storage2/bi/h9-mistral.%j.err
#SBATCH --chdir=/storage2/bi
set -e
case "$SLURMD_NODENAME" in ngpu02|ngpu03|ngpu04|ngpu07|ngpu08|ngpu09) ;; *) exit 1 ;; esac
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
# Записать ревизию чекпойнта и версии окружения в журнал (H9-D1b).
python - <<'PY'
import json, pathlib, subprocess
root = pathlib.Path("/storage2/bi/models/Mistral-Small-4-119B-2603")
print("mistral files:", [p.name for p in root.iterdir()][:8], flush=True)
import vllm, torch, transformers
print("vllm", vllm.__version__, "torch", torch.__version__,
      "transformers", transformers.__version__, flush=True)
PY
exec env CUDA_VISIBLE_DEVICES=0,2 vllm serve \
  /storage2/bi/models/Mistral-Small-4-119B-2603 \
  --served-model-name mistral-small-4 \
  --host 0.0.0.0 --port 18212 \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --seed 42 \
  --gpu-memory-utilization 0.90 \
  --disable-custom-all-reduce \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral
