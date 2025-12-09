#! /bin/bash

source ~/.bashrc
source /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/apps/miniconda3/etc/profile.d/conda.sh
conda activate gr00t            # 或 module load xxx
cd /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t

export WANDB_MODE=offline
export WANDB_PROJECT=Genie1_real      # 项目名
export WANDB_NAME=1207_random_pickplace_20k_bs192    # run 名（也就是你想设置的 task name）
export WANDB_JOB_TYPE=train                  # 可选：任务类型

export ALBUMENTATIONS_DISABLE_VERSION_CHECK=1

python scripts/gr00t_finetune.py \
    --dataset-path /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t/data/agibot_pickplace \
    --num-gpus 8 \
    --data_config agibot_genie1_new \
    --output-dir ./logs/${WANDB_NAME} \
    --batch_size 192 \
    --save-steps 4000 \
    --max-steps 20000