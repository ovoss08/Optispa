
import os
import time
import random
import argparse

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_loader import MidAirVAMDataset
from vam_model import MidAirVAM


# --------------------------------------------------
# Distributed setup
# --------------------------------------------------

def setup_distributed():

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1

    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if torch.cuda.is_available():

        torch.cuda.set_device(local_rank)

        device = torch.device(
            "cuda", local_rank
        )

    else:
        device = torch.device("cpu")

    if distributed:

        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo"
        )

    return distributed, local_rank, device


def cleanup():

    if dist.is_initialized():
        dist.destroy_process_group()


def is_main():

    return (
        not dist.is_initialized()
        or dist.get_rank() == 0
    )


def reduce_metric(value):

    if dist.is_initialized():

        dist.all_reduce(
            value,
            op=dist.ReduceOp.SUM
        )

        value /= dist.get_world_size()

    return value.item()


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# Trajectory-level split
# --------------------------------------------------

def split_trajectories(
    hdf5_path,
    val_fraction=0.2,
    seed=42
):

    with h5py.File(hdf5_path, "r") as f:

        trajectories = sorted(
            list(f.keys())
        )

    rng = random.Random(seed)

    rng.shuffle(trajectories)

    val_count = max(
        1,
        int(len(trajectories) * val_fraction)
    )

    val_trajectories = trajectories[:val_count]

    train_trajectories = trajectories[val_count:]

    return train_trajectories, val_trajectories


# --------------------------------------------------
# Losses
# --------------------------------------------------

def position_loss(pred, target):

    return F.smooth_l1_loss(
        pred.float(),
        target.float()
    )


def velocity_loss(pred, target):

    return F.smooth_l1_loss(
        pred.float(),
        target.float()
    )


def attitude_loss(pred, target):

    pred = F.normalize(
        pred.float(),
        dim=-1
    )

    target = F.normalize(
        target.float(),
        dim=-1
    )

    # Quaternion q and -q encode same attitude.
    dot = torch.sum(
        pred * target,
        dim=-1
    ).abs().clamp(max=1.0)

    return (1.0 - dot).mean()


def compute_loss(outputs, batch, args):

    lp = position_loss(
        outputs["position"],
        batch["position"]
    )

    lv = velocity_loss(
        outputs["velocity"],
        batch["velocity"]
    )

    la = attitude_loss(
        outputs["attitude"],
        batch["attitude"]
    )

    total = (
        args.lambda_position * lp
        + args.lambda_velocity * lv
        + args.lambda_attitude * la
    )

    return total


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    args,
    epoch
):

    model.train()

    if isinstance(
        loader.sampler,
        DistributedSampler
    ):

        loader.sampler.set_epoch(epoch)

    running_loss = 0.0

    optimizer.zero_grad(
        set_to_none=True
    )

    for step, batch in enumerate(loader):

        camera = batch["camera"].to(
            device,
            non_blocking=True
        )

        targets = {
            "position": batch["position"].to(
                device,
                non_blocking=True
            ),

            "velocity": batch["velocity"].to(
                device,
                non_blocking=True
            ),

            "attitude": batch["attitude"].to(
                device,
                non_blocking=True
            )
        }

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=args.amp and device.type == "cuda"
        ):

            # VISION ONLY input.
            outputs = model(camera)

            loss = compute_loss(
                outputs,
                targets,
                args
            )

            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        update = (
            (step + 1) % args.accumulation_steps == 0
            or step + 1 == len(loader)
        )

        if update:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.grad_clip
            )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

        running_loss += (
            loss.item() * args.accumulation_steps
        )

    metric = torch.tensor(
        running_loss / max(len(loader), 1),
        device=device
    )

    return reduce_metric(metric)


# --------------------------------------------------
# Validation
# --------------------------------------------------

@torch.no_grad()
def validate(
    model,
    loader,
    device,
    args
):

    model.eval()

    running_loss = 0.0

    for batch in loader:

        camera = batch["camera"].to(
            device,
            non_blocking=True
        )

        targets = {
            "position": batch["position"].to(
                device,
                non_blocking=True
            ),

            "velocity": batch["velocity"].to(
                device,
                non_blocking=True
            ),

            "attitude": batch["attitude"].to(
                device,
                non_blocking=True
            )
        }

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=args.amp and device.type == "cuda"
        ):

            outputs = model(camera)

            loss = compute_loss(
                outputs,
                targets,
                args
            )

        running_loss += loss.item()

    metric = torch.tensor(
        running_loss / max(len(loader), 1),
        device=device
    )

    return reduce_metric(metric)


# --------------------------------------------------
# Checkpoint
# --------------------------------------------------

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_loss
):

    torch.save({

        "epoch": epoch,

        "model": (
            model.module.state_dict()
            if hasattr(model, "module")
            else model.state_dict()
        ),

        "optimizer": optimizer.state_dict(),

        "scheduler": scheduler.state_dict(),

        "scaler": scaler.state_dict(),

        "best_loss": best_loss

    }, path)


def resume_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    device
):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    target_model = (
        model.module
        if hasattr(model, "module")
        else model
    )

    target_model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler"]
    )

    scaler.load_state_dict(
        checkpoint["scaler"]
    )

    return (
        checkpoint["epoch"] + 1,
        checkpoint["best_loss"]
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--hdf5", required=True)

    parser.add_argument("--image-root", required=True)

    parser.add_argument("--output-dir", default="checkpoints")

    parser.add_argument("--resume", default=None)

    parser.add_argument("--camera-mode", default="stereo")

    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--epochs", type=int, default=50)

    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--accumulation-steps", type=int, default=1)

    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--val-fraction", type=float, default=0.2)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--amp", action="store_true")

    parser.add_argument("--lambda-position", type=float, default=1.0)

    parser.add_argument("--lambda-velocity", type=float, default=1.0)

    parser.add_argument("--lambda-attitude", type=float, default=1.0)

    args = parser.parse_args()

    distributed, local_rank, device = setup_distributed()

    seed_everything(args.seed)

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    # Prevent leakage of adjacent frames.
    train_traj, val_traj = split_trajectories(
        args.hdf5,
        args.val_fraction,
        args.seed
    )

    train_dataset = MidAirVAMDataset(
        hdf5_path=args.hdf5,
        image_root=args.image_root,
        trajectories=train_traj,
        camera_mode=args.camera_mode,
        image_size=(
            args.image_size,
            args.image_size
        )
    )

    val_dataset = MidAirVAMDataset(
        hdf5_path=args.hdf5,
        image_root=args.image_root,
        trajectories=val_traj,
        camera_mode=args.camera_mode,
        image_size=(
            args.image_size,
            args.image_size
        )
    )

    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True)
        if distributed
        else None
    )

    val_sampler = (
        DistributedSampler(val_dataset, shuffle=False)
        if distributed
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        drop_last=False
    )

    model = MidAirVAM(
        camera_mode=args.camera_mode
    ).to(device)

    if distributed:

        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=(
                [local_rank]
                if device.type == "cuda"
                else None
            )
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp and device.type == "cuda"
    )

    start_epoch = 0

    best_loss = float("inf")

    if args.resume:

        start_epoch, best_loss = resume_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            scaler,
            device
        )

    for epoch in range(start_epoch, args.epochs):

        start = time.time()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            args,
            epoch
        )

        val_loss = validate(
            model,
            val_loader,
            device,
            args
        )

        scheduler.step()

        if is_main():

            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"Train {train_loss:.5f} | "
                f"Val {val_loss:.5f} | "
                f"LR {scheduler.get_last_lr()[0]:.2e} | "
                f"Time {time.time() - start:.1f}s"
            )

            save_checkpoint(
                os.path.join(args.output_dir, "latest.pt"),
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_loss
            )

            if val_loss < best_loss:

                best_loss = val_loss

                save_checkpoint(
                    os.path.join(args.output_dir, "best.pt"),
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_loss
                )

    cleanup()


if __name__ == "__main__":
    main()
