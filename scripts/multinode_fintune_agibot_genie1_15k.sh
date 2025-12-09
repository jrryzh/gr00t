# #! /bin/bash

# source ~/.bashrc
# source /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/apps/miniconda3/etc/profile.d/conda.sh
# conda activate gr00t            # 或 module load xxx
# cd /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t

# export ALBUMENTATIONS_DISABLE_VERSION_CHECK=1

# python scripts/gr00t_finetune.py \
#     --dataset-path /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t/data/agibot_pickplace \
#     --num-gpus 8 \
#     --data_config agibot_genie1_new \
#     --output-dir ./logs/random_pick_place \
#     --save-steps 5000 \
#     --max-steps 30000

#!/bin/bash
unset PYTHONNOUSERSITE

set -xe
set -o pipefail

CFG=$1

# Default distributed params
WORLD_SIZE=${WORLD_SIZE:-2}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-12345}
RANK=${RANK:-0}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}

export WANDB_MODE=offline
export WANDB_PROJECT=Genie1_real      # 项目名
export WANDB_NAME=1209_multinode_random_pickplace_20k    # run 名（也就是你想设置的 task name）
export WANDB_JOB_TYPE=train                  # 可选：任务类型

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export NCCL_DEBUG=INFO
export NCCL_P2P_LEVEL=NVL

LOGDIR="logs/${WANDB_NAME}"
mkdir -p $LOGDIR

python3 -m torch.distributed.run \
    --nnodes=${WORLD_SIZE} \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    --nproc-per-node=${NPROC_PER_NODE} \
    train_gr00t.py \
    --num-gpus ${NPROC_PER_NODE} \
    --num-nodes ${WORLD_SIZE} \
    --node-rank ${RANK} \
    --output-dir ./logs/bench_v7_ball_backview_random5_5_deepspeed_deltaaction \
    --data-config agibot_genie1_new \
    2>&1 | tee "${LOGDIR}/node${RANK}.log"
