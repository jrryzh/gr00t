#! /bin/bash

source ~/.bashrc
source /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/apps/miniconda3/etc/profile.d/conda.sh
conda activate gr00t            # 或 module load xxx
cd /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/Isaac-GR00T/

export WANDB_MODE=offline
export WANDB_PROJECT=Genie1_real      # 项目名
export WANDB_NAME=1211_random_pickplace_30k_bs288_fulltune   # run 名（也就是你想设置的 task name）
export WANDB_JOB_TYPE=train                  # 可选：任务类型

export NO_ALBUMENTATIONS_UPDATE=1

python scripts/gr00t_finetune.py \
    --dataset-path /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t/data/agibot_pickplace \
    --base_model_path /inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/ckpts/GR00T-N1.5-3B \
    --num-gpus 8 \
    --data_config agibot_genie1_new \
    --output-dir ./logs/${WANDB_NAME} \
    --tune_visual \
    --tune_llm \
    --batch_size 36 \
    --save-steps 5000 \
    --max-steps 30000 