import numpy as np
from pathlib import Path
import json
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

raw_root = Path("/home/cauthor/transfer_learning/data/peg_task")
repo_id = "local/peg_task_v3"
out_root = Path("~/.cache/huggingface/lerobot").expanduser()
fps = 60
# Avoid big in-memory stacks by chunking long episodes
MAX_FRAMES_PER_EPISODE = 400
features = {
    # Store RGB as images (PNG); no video encoding to avoid heavy ffmpeg workload
    "observation.images.camera_1": {"dtype": "image", "shape": (480, 640, 3), "names": ["h", "w", "c"]},
    "observation.images.camera_2": {"dtype": "image", "shape": (480, 640, 3), "names": ["h", "w", "c"]},
    "observation.images.camera_3": {"dtype": "image", "shape": (480, 640, 3), "names": ["h", "w", "c"]},
    # Depth files are 480/n * 640/n in the provided dataset
    "observation.depths.camera_1": {"dtype": "float32", "shape": (120, 160), "names": ["h", "w"]},
    "observation.depths.camera_2": {"dtype": "float32", "shape": (120, 160), "names": ["h", "w"]},
    "observation.depths.camera_3": {"dtype": "float32", "shape": (120, 160), "names": ["h", "w"]},
    # Pointcloud files are stored flattened as (51200, 3)
    "observation.pointclouds.camera_1": {"dtype": "float32", "shape": (51200, 3), "names": ["points", "xyz"]},
    "observation.pointclouds.camera_2": {"dtype": "float32", "shape": (51200, 3), "names": ["points", "xyz"]},
    "observation.pointclouds.camera_3": {"dtype": "float32", "shape": (51200, 3), "names": ["points", "xyz"]},
    "observation.block_pose.position": {"dtype": "float32", "shape": (3,), "names": ["x","y","z"]},
    "observation.block_pose.orientation": {"dtype": "float32", "shape": (4,), "names": ["w","x","y","z"]},
    "observation.ee_pose.position": {"dtype": "float32", "shape": (3,), "names": ["x","y","z"]},
    "observation.ee_pose.orientation": {"dtype": "float32", "shape": (4,), "names": ["w","x","y","z"]},
    "observation.gripper_angle": {"dtype": "float32", "shape": (1,), "names": ["angle"]},
    "action.dpos": {"dtype": "float32", "shape": (3,), "names": ["dx","dy","dz"]},
    "action.dquat": {"dtype": "float32", "shape": (4,), "names": ["w","x","y","z"]},
    "action.gripper_angle": {"dtype": "float32", "shape": (1,), "names": ["angle"]},
}


ds = LeRobotDataset.create(
    repo_id=repo_id,
    fps=fps,
    features=features,
    root=out_root / repo_id,
    use_videos=False,  # 先关视频编码
    batch_encoding_size=1,
)


ep_idx = 0
for ep_dir in sorted(raw_root.glob("episode_*")):
    meta = json.loads((ep_dir / "data.json").read_text())
    task_text = meta["text"]["goal"]

    frames = meta["data"]
    # Chunk the long recording into smaller episodes to avoid keeping too many big arrays in RAM
    for start in range(0, len(frames), MAX_FRAMES_PER_EPISODE):
        chunk = frames[start : start + MAX_FRAMES_PER_EPISODE]
        ds.episode_buffer = ds.create_episode_buffer(episode_index=ep_idx)

        for frame in chunk:
            obs, state, action = frame["observation"], frame["state"], frame["action"]
            cam = obs["cameras"]

            with Image.open(ep_dir / cam["camera_1"]["rgb"]) as img1, \
                 Image.open(ep_dir / cam["camera_2"]["rgb"]) as img2, \
                 Image.open(ep_dir / cam["camera_3"]["rgb"]) as img3:
                depth1 = np.nan_to_num(
                    np.load(ep_dir / cam["camera_1"]["depth"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                depth2 = np.nan_to_num(
                    np.load(ep_dir / cam["camera_2"]["depth"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                depth3 = np.nan_to_num(
                    np.load(ep_dir / cam["camera_3"]["depth"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                pc1 = np.nan_to_num(
                    np.load(ep_dir / cam["camera_1"]["pointcloud"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                pc2 = np.nan_to_num(
                    np.load(ep_dir / cam["camera_2"]["pointcloud"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                pc3 = np.nan_to_num(
                    np.load(ep_dir / cam["camera_3"]["pointcloud"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )

                frame_dict = {
                    "task": task_text,
                    "observation.images.camera_1": img1.convert("RGB").copy(),
                    "observation.images.camera_2": img2.convert("RGB").copy(),
                    "observation.images.camera_3": img3.convert("RGB").copy(),
                    "observation.depths.camera_1": depth1,
                    "observation.depths.camera_2": depth2,
                    "observation.depths.camera_3": depth3,
                    "observation.pointclouds.camera_1": pc1,
                    "observation.pointclouds.camera_2": pc2,
                    "observation.pointclouds.camera_3": pc3,
                    "observation.block_pose.position": np.array(obs["block_pose"]["position"], dtype=np.float32),
                    "observation.block_pose.orientation": np.array(obs["block_pose"]["orientation"], dtype=np.float32),
                    "observation.ee_pose.position": np.array(state["ee_pose"]["position"], dtype=np.float32),
                    "observation.ee_pose.orientation": np.array(state["ee_pose"]["orientation"], dtype=np.float32),
                    "observation.gripper_angle": np.array([state["gripper_angle"]], dtype=np.float32),
                    "action.dpos": np.array(action["dpos"], dtype=np.float32),
                    "action.dquat": np.array(action["dquat"], dtype=np.float32),
                    "action.gripper_angle": np.array([action["gripper_angle"]], dtype=np.float32),
                }
            ds.add_frame(frame_dict)

        ds.save_episode()
        ep_idx += 1

ds.finalize()
