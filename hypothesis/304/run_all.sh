#!/usr/bin/env bash
# Runs both arms (iterations=1, iterations=10) on seeds 0,1,2 with identical settings.
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD
DATA=${DATA:-$BB_THREAD_STORAGE/mnist}
for seed in 0 1 2; do
  for it in 1 10; do
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/mlp_mcdropout.py \
      --seed $seed --iterations $it --initial_pool 200 --query_size 100 --rounds 20 \
      --learning_epoch 10 --data_dir "$DATA" --extra_eval_iterations 1 10 \
      --output hypothesis/304/results/it${it}_seed${seed}.json > hypothesis/304/results/it${it}_seed${seed}.log 2>&1
    echo "done it=$it seed=$seed"
  done
done
