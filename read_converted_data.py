from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/peg_task_v3")
print(ds[0].keys())
sample = ds[0]
print(sample["observation.images.camera_1"].shape)
print(sample["observation.depths.camera_1"].shape)
print(sample["observation.pointclouds.camera_1"].shape)

