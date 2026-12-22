
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class MidAirVAMDataset(Dataset):

    """
    Mid-Air dataset loader for Vision-Action Models.

    Retained modalities:
        1. Camera RGB (left/right)
        2. Position
        3. Linear velocity
        4. Attitude quaternion

    Excluded:
        Depth, disparity, segmentation, normals,
        optical flow, IMU, GPS, LiDAR and other labels.

    Camera frequency: 25 Hz
    Ground-truth frequency: 100 Hz
    """

    def __init__(
        self,
        hdf5_path,
        image_root,
        trajectories=None,
        camera_mode="stereo",
        image_size=(224, 224),
        normalize=True
    ):

        self.hdf5_path = Path(hdf5_path)
        self.image_root = Path(image_root)

        self.camera_mode = camera_mode
        self.image_size = image_size

        if camera_mode not in ("stereo", "left"):
            raise ValueError(
                "camera_mode must be 'stereo' or 'left'"
            )

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ) if normalize else transforms.Lambda(lambda x: x)
        ])

        self.samples = []

        with h5py.File(self.hdf5_path, "r") as f:

            available = list(f.keys())

            if trajectories is None:
                trajectories = available

            for trajectory in trajectories:

                if trajectory not in f:
                    raise KeyError(
                        f"Trajectory {trajectory} not found"
                    )

                group = f[trajectory]

                left_paths = group[
                    "camera_data/color_left"
                ]

                right_paths = None

                if camera_mode == "stereo":
                    right_paths = group[
                        "camera_data/color_right"
                    ]

                num_frames = len(left_paths)

                for frame_idx in range(num_frames):

                    self.samples.append({
                        "trajectory": trajectory,
                        "frame_idx": frame_idx,
                        "left_path": self._decode_path(
                            left_paths[frame_idx]
                        ),
                        "right_path": (
                            self._decode_path(
                                right_paths[frame_idx]
                            )
                            if right_paths is not None
                            else None
                        )
                    })

    @staticmethod
    def _decode_path(value):

        if isinstance(value, bytes):
            return value.decode("utf-8")

        return str(value)

    def __len__(self):
        return len(self.samples)

    def _resolve_image_path(
        self,
        stored_path,
        camera,
        trajectory,
        frame_idx
    ):

        stored = Path(stored_path)

        candidates = [
            stored,
            self.image_root / stored,
            self.image_root / camera / trajectory / stored.name,
            self.image_root / camera / trajectory /
                f"{frame_idx}.jpg",
            self.image_root / camera / trajectory /
                f"{frame_idx:06d}.jpg"
        ]

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(
            f"Image not found: {stored_path}\n"
            f"Camera: {camera}\n"
            f"Trajectory: {trajectory}\n"
            f"Frame: {frame_idx}"
        )

    def _load_camera(
        self,
        path,
        camera,
        trajectory,
        frame_idx
    ):

        image_path = self._resolve_image_path(
            path,
            camera,
            trajectory,
            frame_idx
        )

        image = Image.open(image_path).convert("RGB")

        return self.transform(image)

    def __getitem__(self, index):

        sample = self.samples[index]

        trajectory = sample["trajectory"]
        frame_idx = sample["frame_idx"]

        # Camera: 25 Hz
        # Ground truth: 100 Hz
        # Four GT samples per camera frame.
        gt_idx = frame_idx * 4

        with h5py.File(self.hdf5_path, "r") as f:

            group = f[trajectory]

            # Physical state: ground truth only.
            position = np.asarray(
                group["groundtruth/position"][gt_idx],
                dtype=np.float32
            )

            velocity = np.asarray(
                group["groundtruth/velocity"][gt_idx],
                dtype=np.float32
            )

            attitude = np.asarray(
                group["groundtruth/attitude"][gt_idx],
                dtype=np.float32
            )

        # Camera observations
        left = self._load_camera(
            sample["left_path"],
            "color_left",
            trajectory,
            frame_idx
        )

        if self.camera_mode == "stereo":

            right = self._load_camera(
                sample["right_path"],
                "color_right",
                trajectory,
                frame_idx
            )

            # [2, C, H, W]
            camera = torch.stack([left, right], dim=0)

        else:

            # [C, H, W]
            camera = left

        return {
            "camera": camera,
            "position": torch.from_numpy(position),
            "velocity": torch.from_numpy(velocity),
            "attitude": torch.from_numpy(attitude)
        }


def create_dataloader(
    hdf5_path,
    image_root,
    trajectories=None,
    batch_size=32,
    num_workers=4,
    shuffle=True,
    camera_mode="stereo",
    image_size=(224, 224)
):

    dataset = MidAirVAMDataset(
        hdf5_path=hdf5_path,
        image_root=image_root,
        trajectories=trajectories,
        camera_mode=camera_mode,
        image_size=image_size
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(num_workers > 0)
    )

    return dataset, loader
