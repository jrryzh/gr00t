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



class Gr00TController:
    def __init__(self, args):
        device = args.device
        model_path = args.model_path
        action_horizon = args.action_horizon
        
        super().__init__()
        EMBODIMENT_TAG = EmbodimentTag.NEW_EMBODIMENT

        data_config = DATA_CONFIG_MAP["aloha_gripper_arm_state"]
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
    def forward(self, obs_dict, timestep=0):
        if timestep % self.action_horizon == 0:
            # obs_dict["state.arm_qpos"] = obs_dict["state.arm_qpos"][None]
            # obs_dict["state.left_gripper"] = obs_dict["state.left_gripper"][None]
            # obs_dict["state.right_gripper"] = obs_dict["state.right_gripper"][None]
            
            print("obs_dict", obs_dict)
                        
            obs_dict["state.left_arm_qpos"] = obs_dict["state.left_arm_qpos"][None]
            obs_dict["state.right_arm_qpos"] = obs_dict["state.right_arm_qpos"][None]
            obs_dict["state.left_gripper_qpos_state"] = obs_dict["state.left_gripper_qpos_state"][None]
            obs_dict["state.right_gripper_qpos_state"] = obs_dict["state.right_gripper_qpos_state"][None]
            obs_dict["video.top_view"] = obs_dict["video.top_camera"][None]
            obs_dict["video.left_view"] = obs_dict["video.left_camera"][None]
            obs_dict["video.right_view"] = obs_dict["video.right_camera"][None]
            obs_dict["annotation.human.action.task_description"] = [obs_dict["annotation.human.action.task_description"], ]
            
            # print("Start to get action ...")

            # with torch.cuda.amp.autocast(enabled=True):
            ret_acts = self.policy.get_action(obs_dict)
            
            # print("Finished to get action ...")
            
            # DEBUG
            # for k,v in ret_acts.items():
            #     print(k, v.shape)
            
            self.left_arm_delta_qpos = ret_acts['action.left_arm_delta_qpos']
            self.right_arm_delta_qpos = ret_acts['action.right_arm_delta_qpos']
            self.left_gripper_close = ret_acts['action.left_gripper_close']
            self.right_gripper_close = ret_acts['action.right_gripper_close']
            assert len(self.left_arm_delta_qpos) == 16, "action_horizon is {}".format(len(self.left_arm_delta_qpos))

        left_arm_delta_qpos = self.left_arm_delta_qpos[timestep % self.action_horizon]
        right_arm_delta_qpos = self.right_arm_delta_qpos[timestep % self.action_horizon]
        left_gripper_close = self.left_gripper_close[timestep % self.action_horizon]
        right_gripper_close = self.right_gripper_close[timestep % self.action_horizon]
        return left_arm_delta_qpos, right_arm_delta_qpos, left_gripper_close, right_gripper_close, -1.0

    def reset(self):
        # self.policy.reset()
        pass

import pickle
import struct
import socket
import time

def send_message(send_socket: socket.socket, data: dict):
    serialized_data = pickle.dumps(data)
    message_size = struct.pack("Q", len(serialized_data))
    send_socket.sendall(message_size + serialized_data)

def _recv_all(conn: socket.socket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        packet = conn.recv(size - len(data))
        if not packet:
            raise ConnectionError("Socket connection closed unexpectedly")
        data.extend(packet)
    return bytes(data)

def wait_message(conn: socket.socket):
    payload_size = struct.calcsize("Q")
    packed_size = _recv_all(conn, payload_size)
    msg_size = struct.unpack("Q", packed_size)[0]
    frame_data = _recv_all(conn, msg_size)
    return pickle.loads(frame_data)

def create_send_port_and_wait(port: int):
    serial = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    serial.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    serial.bind(("localhost", port))
    serial.listen(1)
    print("Waiting for a connection...")
    conn, addr = serial.accept()
    print("Connected by", addr)
    return conn

def create_receive_port_and_attach(port: int):
    serial = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    serial.connect(("localhost", port))
    print("connected port ", port)
    return serial

def generate_action(data, agent: Gr00TController):

    print("Start to generate action ...")
    
    # import ipdb; ipdb.set_trace()
    
    obs = {}
    # obs["state.arm_qpos"] = np.array(data["joint_position_state"][12:28])
    # obs["state.arm_qpos"] = np.array(data["joint_position_state"])
    # obs["state.left_gripper"] = np.array(data["ee_pose_state"][0:7])
    # obs["state.right_gripper"] = np.array(data["ee_pose_state"][7:14])
    
    # Crazy code, out of date
    # obs["state.left_arm_qpos"] = np.array(data["joint_position_state"])[[0, 2, 4, 6, 8, 10]]
    # obs["state.right_arm_qpos"] = np.array(data["joint_position_state"])[[12, 13]]
    # obs["state.left_gripper_qpos_state"] = np.array(data["joint_position_state"])[[1, 3, 5, 7, 9, 11]]
    # obs["state.right_gripper_qpos_state"] = np.array(data["joint_position_state"])[[14, 15]]
    
    # Correction there's a small bug, but its correct from before
    obs["state.left_arm_qpos"] = np.array(data["joint_position_state"])[[0,1,2,3,4,5]]
    # JINYU: This is a mistake from history, use this for now
    obs["state.right_arm_qpos"] = np.array(data["joint_position_state"])[[6,7]]
    obs["state.left_gripper_qpos_state"] = np.array(data["joint_position_state"])[[8,9,10,11,12,13]]
    # qinyu version
    # print("use qinyu version.....")
    # obs["state.right_arm_qpos"] = np.array(data["joint_position_state"])[[8,9,10,11,12,13]]
    # obs["state.left_gripper_qpos_state"] = np.array(data["joint_position_state"])[[6,7]]
    obs["state.right_gripper_qpos_state"] = np.array(data["joint_position_state"])[[14,15]]
    
    
    obs["video.top_camera"] = np.array(data['camera_data']['top_camera']['rgb'])
    obs["video.left_camera"] = np.array(data['camera_data']['left_camera']['rgb'])
    obs["video.right_camera"] = np.array(data['camera_data']['right_camera']['rgb'])
    obs['annotation.human.action.task_description'] = data["instruction"]
    # obs['annotation.human.action.task_description'] = "What is the key object to finish the task: put the banana on the top of the basket. Ouput the bbox to localize the banana."
    timestep = data["timestep"]
    reset = data["reset"]
    if reset:
        agent.reset()
        
    print("Finished to generate action ...")
    
    # # DEBUG
    # for k, v in obs.items():
    #     print(k, v.shape)

    left_arm_delta_qpos, right_arm_delta_qpos, left_gripper_close, right_gripper_close, _ = agent.forward(obs, timestep)
    left_arm_delta_qpos = np.array(left_arm_delta_qpos)
    right_arm_delta_qpos = np.array(right_arm_delta_qpos)
    print("left_arm_delta_qpos", left_arm_delta_qpos)
    print("right_arm_delta_qpos", right_arm_delta_qpos)
    left_gripper_close = np.array(left_gripper_close)
    right_gripper_close = np.array(right_gripper_close)
    print("left_gripper_close", left_gripper_close)
    print("right_gripper_close", right_gripper_close)
    print("--------------------------------")
    return left_arm_delta_qpos, right_arm_delta_qpos, left_gripper_close, right_gripper_close, -1.0


def process_data(data, agent):
    left_arm_delta_qpos, right_arm_delta_qpos, left_gripper_close, right_gripper_close, _ = generate_action(data, agent)
    return {"action": left_arm_delta_qpos.tolist() + ([0.05, -0.05] if left_gripper_close < 0.5 else [0.0, 0.0]) + right_arm_delta_qpos.tolist() + ([0.05, -0.05] if right_gripper_close < 0.5 else [0.0, 0.0])}

def get_parser():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--save_action', action='store_true')
    parser.add_argument('--action_horizon', type=int, default=16)
    parser.add_argument("--receive_port", type=int, default=10000)
    parser.add_argument("--send_port", type=int, default=10001)

    return parser

if __name__ == "__main__":
    args = get_parser().parse_args()
    agent = Gr00TController(args=args)
    send_socket = create_send_port_and_wait(port=args.send_port)
    time.sleep(1)
    receive_socket = create_receive_port_and_attach(port=args.receive_port)

    if args.save_action:
        action_list = []
        
    while True:
        data = wait_message(receive_socket)
        actions = process_data(data, agent)
        if args.save_action:
            action_list.append(actions['action'])
            if len(action_list) > 1000:
                with open("action_list.pkl", "wb") as f:
                    pickle.dump(action_list, f)
                action_list = []
                
        send_message(send_socket, actions)


