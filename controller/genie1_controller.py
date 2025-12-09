import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
print("sys add path,", os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import random
import numpy as np
import pickle
from PIL import Image as PILImage
from collections import defaultdict, deque
from scipy.spatial.transform import Rotation as R
from torch.nn.parallel import DistributedDataParallel as DDP

from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy
from gr00t.data.schema import EmbodimentTag
from gr00t.data.dataset import LeRobotSingleDataset
import torch
import cv2

import copy
import glob
import logging
import os
import site
import sys
from collections.abc import Sequence
import matplotlib.pyplot as plt
import imageio

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
print(f"project_root: {project_root}")
if project_root not in sys.path:
    sys.path.insert(0, project_root)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # 或 ":16:8"，对 cuBLAS 确定性必需
import json
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Union

# from deployment_agibot.a2d_description import A2dJoint2EefIK

# pip install --user json_numpy uvicorn fastapi -i https://pypi.tuna.tsinghua.edu.cn/simple
# Add user site packages to Python path
site.addsitedir(site.getusersitepackages())
import json_numpy
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False  # 禁掉动态算法搜索
torch.use_deterministic_algorithms(True)  # ≥1.8；早期版本用 torch.set_deterministic(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from transformers.utils import logging

torch.set_printoptions(sci_mode=False, precision=5)
logger = logging.get_logger("ModelServer")
np.set_printoptions(linewidth=400, precision=5, suppress=True)
torch.set_printoptions(linewidth=400, precision=5, sci_mode=False)
json_numpy.patch()


def denorm(action, norm_dict, space):
    action_denorm = action * np.array(norm_dict[space]["std"]) + np.array(norm_dict[space]["mean"])
    return action_denorm


def steady_gripper(gripper_values, threshold=0.03, steady_value=0.01):
    gripper_values[gripper_values < threshold] = steady_value
    return gripper_values


class ModelInfer:
    def __init__(self, model_name_or_path):
        # HACK: change later
        device = "cuda"
        model_path = model_name_or_path
        action_horizon = 16
        
        super().__init__()
        EMBODIMENT_TAG = EmbodimentTag.NEW_EMBODIMENT

        data_config = DATA_CONFIG_MAP["agibot_genie1_new"]
        modality_config = data_config.modality_config()
        modality_transform = data_config.transform()


        self.policy = Gr00tPolicy(
            model_path=model_path,
            embodiment_tag=EMBODIMENT_TAG,
            modality_config=modality_config,
            modality_transform=modality_transform,
            device=device,
        )
        
        self.action_horizon = action_horizon
        # self.action_horizon = 1

    def random_seed(self, seed=42, rank=0):
        torch.manual_seed(seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed + rank)
            torch.cuda.manual_seed_all(seed + rank)  # if you are using multi-GPU.
        np.random.seed(seed + rank)  # Numpy module.
        random.seed(seed + rank)  # Python random module.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        
    @torch.no_grad()
    def predict_action(self, payload):
        obs_dict = {}
        
        # HACK: resize image  
        payload["observation.images.head"] = cv2.resize(payload["observation.images.head"], (640, 480))
        payload["observation.images.hand_left"] = cv2.resize(payload["observation.images.hand_left"], (640, 480))
        payload["observation.images.hand_right"] = cv2.resize(payload["observation.images.hand_right"], (640, 480))
        
        print(f"resize images to shape (480, 640) ...")
           
        left_arm_joint, right_arm_joint = payload["observation.states.arm_joint_states"][:7], payload["observation.states.arm_joint_states"][7:]
        left_gripper, right_gripper = payload["observation.states.gripper_states"][0], payload["observation.states.gripper_states"][1]
        
        obs_dict["state.left_arm"] = np.array(left_arm_joint)[None]
        obs_dict["state.right_arm"] = np.array(right_arm_joint)[None]
        obs_dict["state.left_gripper"] = np.array([left_gripper, ])[None]
        obs_dict["state.right_gripper"] = np.array([right_gripper, ])[None]
        
        obs_dict["video.top_head_image"] = np.array(payload["observation.images.head"])[None]
        obs_dict["video.left_hand_image"] = np.array(payload["observation.images.hand_left"])[None]
        obs_dict["video.right_hand_image"] = np.array(payload["observation.images.hand_right"])[None]
        
        obs_dict["annotation.human.action.task_description"] = payload["sub_task_instruction"]

        # with torch.cuda.amp.autocast(enabled=True):
        ret_acts = self.policy.get_action(obs_dict)
        
        
        self.left_arm_chunk = ret_acts['action.left_arm']
        self.right_arm_chunk = ret_acts['action.right_arm']
        self.left_gripper_chunk = ret_acts['action.left_gripper']
        self.right_gripper_chunk = ret_acts['action.right_gripper']
        
        assert len(self.left_arm_chunk) == 16, "action_horizon is {}".format(len(self.left_arm_chunk))
        
        # raw_actions = np.concat([self.left_arm_chunk, self.right_arm_chunk, self.left_gripper_chunk, self.right_gripper_chunk], dim=1)
        raw_actions = np.concatenate([
                    self.left_arm_chunk,                         # (16, 7)
                    self.right_arm_chunk,                        # (16, 7)
                    self.left_gripper_chunk[:, None],            # (16,) -> (16,1)
                    self.right_gripper_chunk[:, None]            # (16,) -> (16,1)
                ], axis=1)
        
        return {"raw_action": raw_actions}


    def reset(self):
        # self.policy.reset()
        pass


# === Server Interface ===
class ModelServer:
    def __init__(
        self,
        model_name_or_path: Union[str, Path],
        post_process_gripper: bool = False,
        use_recorder: bool = False,
        model_action_mask=None,
        output_action_horizon=30,
    ) -> Path:
        """
        A simple server for Alpha1 models; exposes `/act` to predict an action for a given image + instruction.
            => Takes in {"image": np.ndarray, "instruction": str, "unnorm_key": Optional[str]}
            => Returns  {"action": np.ndarray}
        """
        self.dataset_stats = None

        self.model = ModelInfer(
            model_name_or_path=model_name_or_path,
        )

        self.post_process_gripper = post_process_gripper

        # Recorder for debugging purposes
        self.model_action_mask = model_action_mask
        self.use_recorder = use_recorder
        self.output_action_horizon = output_action_horizon
        self.recorder_idx = 0
        model_id = "-".join(model_name_or_path.split("/")[-2:])  # Get the last part of the path as model name
        self.recorder_saving_dir = os.path.join(
            os.getcwd(), "debug_records", f"{model_id}_{time.strftime('%Y%m%dT%H%M%S', time.localtime())}"
        )
        os.makedirs(self.recorder_saving_dir, exist_ok=True)

    def predict_action(self, payload: Dict[str, Any]) -> str:
        
        if self.use_recorder:
            recorder_payload = copy.deepcopy(payload)

        # payload["image_resize"] = (224, 224)
        # payload["image_resize"] = (224, 224)
        # payload["chat_sources"] = [
        #     [
        #         {
        #             "from": "human",
        #             "value": f"<image>\n<image>\n<image>\nWhat action should the robot take to {payload['sub_task_instruction']}?",
        #         },
        #         {"from": "gpt", "value": ""},
        #     ]
        # ]
        
        response = self.model.predict_action(payload)
        response = response['raw_action']
        # joint MC 部署
        # _, response = self.model.predict_action(payload)
        # response = np.concatenate([response[:, :7], response[:, 8:15], response[:, 7:8], response[:, 15:16]], axis=-1)

        if self.use_recorder:
            self.recorder_idx += 1
            save_path = os.path.join(self.recorder_saving_dir, f"{self.recorder_idx:05d}.pkl")
            with open(save_path, "wb") as fid:
                pickle.dump({"payload": recorder_payload, "response": response}, fid)
                print(f"Saved debug record to {save_path}")

        return response

    # TODO: check later
    def post_process(self, response):
        assert len(response.shape) == 2, f"Expect response shape to be 2D, got {response.shape}"
        if self.output_action_horizon < 30:
            response[self.output_action_horizon :] = response[self.output_action_horizon]
            print(f"Actually execute action horizon: {response.shape}")

        if self.post_process_gripper:
            if response.shape[-1] == 16:
                response[:, 7:8] = steady_gripper(response[:, 7:8])
                response[:, 15:16] = steady_gripper(response[:, 15:16])
            else:
                raise ValueError(f"Only support joint control for now")
        else:
            pass
        return response

    # TODO: check later
    def model_infer(self, **kwargs) -> str:
        response = self.model.model_infer(**kwargs)
        return response

    def run(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        import uvicorn
        from fastapi import FastAPI, Request

        self.app = FastAPI()

        @self.app.post("/act")
        async def act_endpoint(request: Request):
            # payload = await request.json()
            payload_bytes = await request.body()

            # print(f"payload_bytes: {payload_bytes}")

            payload = pickle.loads(payload_bytes)

            print(f"payload: {payload}")
                
            outputs = self.predict_action(payload)

            print(f"outputs: {outputs}")

            return outputs.tolist() if hasattr(outputs, "tolist") else outputs

        uvicorn.run(self.app, host=host, port=port)


def deploy(
    model_name_or_path=None,
    host=None,
    port=None,
    debug=False,
    post_process_gripper=False,
    use_recorder=False,
    model_action_mask=None,
    output_action_horizon=30,
    use_official_fast_tokenizer=False,
    is_libero=False,
    use_joint_fast_tokenizer=False,
) -> None:
    server = ModelServer(
        model_name_or_path=model_name_or_path,
        post_process_gripper=post_process_gripper,
        use_recorder=use_recorder,
        model_action_mask=model_action_mask,
        output_action_horizon=output_action_horizon
    )
    if not debug:
        server.run(host, port=port)
    else:
        # import IPython; IPython.embed()
        # DEBUG SINGLE PICKLE
        # debug_pickle = "/home/zhangjinyu/code_repo/starVLA/debug_records/checkpoint-model_bf16.pt_20251205T071803/00057.pkl"
        # payload= pickle.load(open(debug_pickle, "rb"))['payload']
        # actions = server.predict_action(payload)
        # print(f"actions:\n {actions}")

        def concat_three_views(images):
            """
            images: list of 3 numpy arrays, each (H,W,3)
            返回横向拼接后的大图
            """
            # 统一高度，以最大高度为准
            heights = [img.shape[0] for img in images]
            max_h = max(heights)

            # 如果某张图高度不足，补 pad（黑边）
            padded_images = []
            for img in images:
                h, w, c = img.shape
                if h < max_h:
                    pad = np.zeros((max_h - h, w, c), dtype=img.dtype)
                    img = np.concatenate([img, pad], axis=0)
                padded_images.append(img)

            # 横向拼接 (H, W1+W2+W3, 3)
            return np.concatenate(padded_images, axis=1)

        # DEBUG ALL PICKLES
        checkpoint_name = model_name_or_path.split("/")[-3]
        debug_pickle_dir = "/inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t/demo_data/payload_20251205T071803"
        debug_pickles = glob.glob(os.path.join(debug_pickle_dir, "*.pkl"))

        # ----------------------------------------
        # Threshold for detecting big action jumps
        # ----------------------------------------
        JUMP_THRESHOLD = 0.25
        SAVE_DIR = f"./results/{checkpoint_name}/debug_jump_frames/"
        os.makedirs(SAVE_DIR, exist_ok=True)

        all_pred_actions = []
        for idx, debug_pickle in enumerate(debug_pickles):
            payload= pickle.load(open(debug_pickle, "rb"))['payload']
            pred_actions = server.predict_action(payload)

            all_pred_actions.append(pred_actions)

            # --------------------------
            # 1. 检测 action joints jump
            # --------------------------
            pred_actions_np = np.array(pred_actions)  # (H, action_dim)
            joints = pred_actions_np[:, :14]
            diffs = np.abs(np.diff(joints, axis=0))  # (H-1, 14)

            jump_steps, jump_joints = np.where(diffs > JUMP_THRESHOLD)

            if len(jump_steps) > 0:
                print(f"[Jump Detected] sample={idx}, jumps={len(jump_steps)}")

                # --------------------------
                # 2. 准备三视角图像
                # --------------------------
                images = [
                    payload["observation.images.head"],
                    payload["observation.images.hand_left"],
                    payload["observation.images.hand_right"],
                ]
                img_names = ["head", "hand_left", "hand_right"]

                # 拼接为一张图
                concat_img = concat_three_views(images)

                # 保存文件：包含 sample、jump step、joint index
                jump_info = "_".join([f"s{int(s)}j{int(j)}" for s, j in zip(jump_steps, jump_joints)])
                save_path = os.path.join(
                    SAVE_DIR,
                    f"sample_{idx}_jump_{jump_info}.png"
                )

                imageio.imwrite(save_path, concat_img)
                print(f"Saved concatenated view image to: {save_path}")


        all_pred_actions = np.array(all_pred_actions)
        print(f"all_pred_actions:\n {all_pred_actions}")

        horizon = all_pred_actions.shape[1]
        num_samples = all_pred_actions.shape[0]

        joint_names = [f"L{i}" for i in range(7)] + [f"R{i}" for i in range(7)]
        gripper_names = ["Gripper_L", "Gripper_R"]

        pred_joints = all_pred_actions[:, :, :14]    # (N, 8, 14)
        pred_grippers = all_pred_actions[:, :, 14:]  # (N, 8, 2)

        # ----------------------------------
        # Plot each sample directly (no mean)
        # ----------------------------------
        plt.figure(figsize=(16, 12))

        for j in range(14):
            plt.subplot(4, 4, j + 1)

            # plot all samples
            for s in range(num_samples):

                # Pred = dashed
                plt.plot(
                    pred_joints[s, :, j],
                    color="orange",
                    alpha=0.3,
                    linestyle="--",
                    linewidth=1
                )

            plt.title(joint_names[j])
            plt.tight_layout()

        # create a manual legend (only once)
        import matplotlib.lines as mlines
        pred_line = mlines.Line2D([], [], color='orange', linestyle='--', label='Pred')
        plt.legend(handles=[pred_line], bbox_to_anchor=(1.0, 0.5))

        plt.suptitle("Open-loop Prediction (Multiple Samples, No Averaging)", fontsize=18)
        plt.subplots_adjust(top=0.92, right=0.88)
        plt.savefig(f"./results/{checkpoint_name}/openloop_joint_replay_prediction_all_samples.png")


if __name__ == "__main__":
    # Server Configuration
    model_name_or_path = (
        "/inspire/hdd/project/robot-learning-system/zhangjinyu-253108120325/code_repo/gr00t/logs/1207_random_pickplace_30k/checkpoint-15000"
    )
    use_joint_fast_tokenizer=False
    post_process_gripper = False  # Whether to steady the gripper action
    use_recorder = True  # Whether to save debug records
    model_action_mask = [1] * 8 + [1] * 8  # Whether to save debug records
    output_action_horizon = 30  # Whether to save debug records

    host: str = "0.0.0.0"  # Host IP Address
    port: int = 38887  # Host Port
    debug: bool = True


    deploy(
        model_name_or_path,
        host,
        port,
        debug=debug,
        post_process_gripper=post_process_gripper,
        use_recorder=use_recorder,
        model_action_mask=model_action_mask,
        output_action_horizon=output_action_horizon,
        use_joint_fast_tokenizer=use_joint_fast_tokenizer,
    )
