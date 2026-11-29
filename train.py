import argparse
import json
import math
from dataclasses import asdict, dataclass, fields
from itertools import islice
from pathlib import Path
import time

import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.hdf5 import HDF5Dataset
from losses import SIGReg
from models.lewm import LeWM
from models.predictor import Predictor
from models.vit import ViT


@dataclass
class Config:
    dataset_path: str = "data/pusht_expert_train.h5"
    output_dir: str = "runs/lewm"
    seed: int = 3072
    epochs: int = 10  # as in the paper; upstream's config says 100
    batch_size: int = 128
    num_workers: int = 6
    train_split: float = 0.9  # of the demonstrations, each with all its replays
    history_size: int = 3
    num_preds: int = 1
    frameskip: int = 5
    image_size: int = 224
    patch_size: int = 14
    model_dim: int = 192
    encoder_depth: int = 12
    encoder_heads: int = 3
    predictor_depth: int = 6
    predictor_heads: int = 16
    head_dim: int = 64
    mlp_dim: int = 2048
    proj_hidden_dim: int = 2048
    dropout_p: float = 0.1
    post_modulation_norm: bool = False
    lr: float = 5e-5
    weight_decay: float = 1e-3
    warmup_fraction: float = 0.01
    grad_clip: float = 1.0
    sigreg_weight: float = 0.09
    knots: int = 17
    num_proj: int = 1024
    max_batches: int = 0  # nonzero for smoke test
    log_every: int = 200

    @property
    def num_frames(self) -> int:
        return self.history_size + self.num_preds


LOSS_NAMES = ("total_loss", "pred_loss", "sigreg_loss")


def split_episodes(config):
    """Holds out whole demonstrations. The dataset replays each one 101 times from the same start state."""
    with h5py.File(config.dataset_path, "r") as file:
        ep_lengths = torch.from_numpy(file["ep_len"][:])
        start_states = torch.from_numpy(file["state"][file["ep_offset"][:]])
    window_span = config.num_frames * config.frameskip
    eligible_ep_ids = torch.where(ep_lengths >= window_span)[0]
    demo_start_states, ep_demo_ids = torch.unique(start_states[eligible_ep_ids], dim=0, return_inverse=True)
    num_demos = len(demo_start_states)
    shuffled_demo_ids = torch.randperm(num_demos)
    train_demo_ids = shuffled_demo_ids[:int(num_demos * config.train_split)]
    is_train = torch.isin(ep_demo_ids, train_demo_ids)
    return eligible_ep_ids[is_train].tolist(), eligible_ep_ids[~is_train].tolist()


def build_loaders(config, checkpoint=None):
    if checkpoint:
        train_ep_ids, val_ep_ids = checkpoint["train_ep_ids"], checkpoint["val_ep_ids"]
        action_stats = checkpoint["action_stats"]
    else:
        train_ep_ids, val_ep_ids = split_episodes(config)
        action_stats = None

    dataset_options = dict(path=config.dataset_path, num_frames=config.num_frames, frameskip=config.frameskip)
    train_dataset = HDF5Dataset(**dataset_options, episode_ids=train_ep_ids, action_stats=action_stats)
    val_dataset = HDF5Dataset(
        **dataset_options,
        episode_ids=val_ep_ids,
        action_stats=(train_dataset.action_mean, train_dataset.action_std),
    )
    loader_options = dict(
        batch_size=config.batch_size,
        # Validation too: SIGReg judges each batch, and consecutive windows of one replay never look Gaussian.
        # validate() reseeds the RNG, so every epoch validates on the same batches.
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        multiprocessing_context="spawn" if config.num_workers else None,
    )
    train_loader = DataLoader(train_dataset, **loader_options)
    val_loader = DataLoader(val_dataset, **loader_options)
    return train_loader, val_loader


def build_model(config, action_dim):
    encoder = ViT(
        image_size=config.image_size,
        patch_size=config.patch_size,
        model_dim=config.model_dim, 
        depth=config.encoder_depth, 
        num_heads=config.encoder_heads,
    )
    predictor = Predictor(
        num_frames=config.history_size, 
        model_dim=config.model_dim,
        depth=config.predictor_depth, 
        num_heads=config.predictor_heads,
        head_dim=config.head_dim, 
        mlp_dim=config.mlp_dim, 
        dropout_p=config.dropout_p,
        post_modulation_norm=config.post_modulation_norm,
    )
    return LeWM(
        encoder, 
        predictor, 
        action_dim, 
        model_dim=config.model_dim,
        proj_hidden_dim=config.proj_hidden_dim,
        num_preds=config.num_preds,
    )


def build_scheduler(optimizer, total_steps, warmup_fraction):
    warmup_steps = int(total_steps * warmup_fraction)
    decay_steps = total_steps - warmup_steps

    def multiplier(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = (step - warmup_steps) / decay_steps
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def run_epoch(model, sigreg, loader, config, device, optimizer=None, scheduler=None):
    is_training = optimizer is not None
    model.train(is_training)
    num_batches = config.max_batches or len(loader)
    # Summed on the device: reading the losses with .item() every step would make the CPU wait for the GPU each time.
    epoch_sums = torch.zeros(len(LOSS_NAMES), dtype=torch.float64, device=device)
    interval_sums = torch.zeros_like(epoch_sums)
    interval_start = wait_start = time.perf_counter()
    data_wait = 0.0
    for step, batch in enumerate(islice(loader, num_batches), start=1):
        data_wait += time.perf_counter() - wait_start
        images = batch["image"].to(device, non_blocking=True)
        actions = batch["action"].to(device, non_blocking=True)
        if is_training:
            optimizer.zero_grad()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(images, actions)
            target = output["emb"][:, config.num_preds:]
            pred_loss = F.mse_loss(output["pred"], target)
            sigreg_loss = sigreg(output["emb"]) * config.sigreg_weight
            total_loss = pred_loss + sigreg_loss
        if is_training:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
        losses = torch.stack((total_loss, pred_loss, sigreg_loss)).detach().double()
        epoch_sums += losses
        interval_sums += losses
        if is_training and step % config.log_every == 0:
            loss_means = (interval_sums / config.log_every).tolist()  # waits for the GPU, so the time below is real
            seconds = time.perf_counter() - interval_start
            record = dict(step=scheduler.last_epoch, lr=scheduler.get_last_lr()[0])
            record.update(zip(LOSS_NAMES, loss_means))
            record.update(
                windows_per_s=round(config.log_every * config.batch_size / seconds),
                data_wait=round(data_wait / seconds, 3),  # the share of the time spent waiting for batches
            )
            log(Path(config.output_dir) / "steps.jsonl", record)
            interval_sums.zero_()
            interval_start, data_wait = time.perf_counter(), 0.0
        wait_start = time.perf_counter()
    return dict(zip(LOSS_NAMES, (epoch_sums / num_batches).tolist()))


def log(path, record):
    line = json.dumps(record)
    print(line, flush=True)
    with open(path, "a") as file:
        file.write(line + "\n")


@torch.no_grad()
def validate(model, sigreg, loader, config, device):
    cuda_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(config.seed + 3)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(config.seed + 3)
        return run_epoch(model, sigreg, loader, config, device)


def save_checkpoint(
        path, 
        model, 
        optimizer, 
        scheduler, 
        config, 
        epoch,
        train_dataset,
        val_dataset,
    ):
    checkpoint = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        config=asdict(config),
        epoch=epoch,
        train_ep_ids=train_dataset.episode_ids.tolist(),
        val_ep_ids=val_dataset.episode_ids.tolist(),
        action_stats=(train_dataset.action_mean, train_dataset.action_std),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    torch.save(checkpoint, path)
    # For eval.py: the weights and what planning needs, without the optimizer's state, which is twice their size.
    weights = {key: checkpoint[key] for key in ("model", "config", "epoch", "action_stats", "val_ep_ids")}
    torch.save(weights, path.with_name(f"epoch_{epoch:02d}.pt"))


def run(config, checkpoint=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    train_loader, val_loader = build_loaders(config, checkpoint)
    model = build_model(config, train_loader.dataset.action_dim).to(device)
    sigreg = SIGReg(config.knots, config.num_proj).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    steps_per_epoch = config.max_batches or len(train_loader)
    scheduler = build_scheduler(optimizer, config.epochs * steps_per_epoch, config.warmup_fraction)
    print(
        f"{len(train_loader.dataset):,} training windows, {len(val_loader.dataset):,} validation windows, "
        f"{steps_per_epoch:,} steps per epoch",
        flush=True,
    )
    start_epoch = 0

    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, config.epochs):
        train_metrics = run_epoch(
            model,
            sigreg,
            train_loader, 
            config,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        val_metrics = validate(model, sigreg, val_loader, config, device)
        
        record = dict(epoch=epoch + 1, train=train_metrics, val=val_metrics)
        log(output_dir / "metrics.jsonl", record)

        save_checkpoint(
            output_dir / "latest.pt",
            model,
            optimizer,
            scheduler,
            config,
            epoch + 1,
            train_loader.dataset,
            val_loader.dataset,
        )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Resume an epoch checkpoint using its saved config")
    for field in fields(Config):
        flag = "--" + field.name.replace("_", "-")
        if isinstance(field.default, bool):  # type=bool would parse "False" as True
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        else:
            parser.add_argument(flag, type=type(field.default), default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    if resume_path := args.pop("resume"):
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        config_values = checkpoint["config"].copy()
    else:
        checkpoint = None
        config_values = {}
    config_values.update(args)
    run(Config(**config_values), checkpoint)


if __name__ == "__main__":
    main()
