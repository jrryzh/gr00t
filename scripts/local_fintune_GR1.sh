#!/bin/bash


export WANDB_PROJECT=gr00t_finetune_gr1_debug      # 项目名
export WANDB_NAME=gr1_1node_8gpu_deepspeed    # run 名（也就是你想设置的 task name）
export WANDB_RUN_GROUP=lerobot_h264_gr1  # 可选：分组名，用于归类这次实验
export WANDB_JOB_TYPE=train                  # 可选：任务类型


conda init
conda activate gr00t

cd /cpfs/user/zhangjinyu/code_repo/gr00t

python scripts/gr00t_finetune.py --dataset-path ./demo_data/robot_sim.PickNPlace --num-gpus 2 --deepspeed-config ./ds_config.json