import argparse
import json
import math
from dataclasses import asdict, dataclass, fields
from itertools import islice
from pathlib import Path
import shutil

import h5py
import torch
from torch.utils.data import DataLoader, RandomSampler

from datasets.hdf5 import HDF5Dataset
from losses import SIGReg
from models.lewm import LeWM
from models.predictor import Predictor
from models.vit import ViT


@dataclass
class Config:
    dataset: str = "data/pusht_expert_train.h5"
    output_dir: str = "runs/lewm"
    seed: int = 3072
    epochs: int = 100
    batch_size: int = 128
    num_workers: int = 6
    train_split: float = 0.9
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
    projector_dim: int = 2048
    dropout_p: float = 0.1
    lr: float = 5e-5
    weight_decay: float = 1e-3
    warmup_fraction: float = 0.01
    grad_clip: float = 1.0
    sigreg_weight: float = 0.09
    knots: int = 17
    num_proj: int = 1024
    max_batches: int = 0  # Nonzero limits both train and validation for smoke tests.
    log_every: int = 50

    @property
    def num_steps(self) -> int:
        return self.history_size + self.num_preds


def split_episodes(config, shuffle_generator):
    with h5py.File(config.dataset, "r") as file:
        episode_lengths = torch.from_numpy(file["ep_len"][:])
    window_span = config.num_steps * config.frameskip
    eligible_episodes = torch.where(episode_lengths >= window_span)[0]
    order = torch.randperm(len(eligible_episodes), generator=shuffle_generator)
    shuffled_episodes = eligible_episodes[order]
    train_count = int(len(shuffled_episodes) * config.train_split)
    return shuffled_episodes[:train_count].tolist(), shuffled_episodes[train_count:].tolist()


def build_loaders(config, checkpoint=None):
    shuffle_generator = torch.Generator().manual_seed(config.seed)
    if checkpoint is None:
        train_episodes, val_episodes = split_episodes(config, shuffle_generator)
        action_stats = None
    else:
        train_episodes, val_episodes = checkpoint["train_episodes"], checkpoint["val_episodes"]
        action_stats = checkpoint["action_stats"]
    dataset_options = dict(path=config.dataset, num_steps=config.num_steps, frameskip=config.frameskip)
    train_dataset = HDF5Dataset(**dataset_options, episode_ids=train_episodes, action_stats=action_stats)
    val_dataset = HDF5Dataset(
        **dataset_options, episode_ids=val_episodes,
        action_stats=(train_dataset.action_mean, train_dataset.action_std),
    )
    # Keep shuffle RNG separate from worker seeding so resume doesn't depend on
    # whether persistent workers have already been started.
    sampler = RandomSampler(train_dataset, generator=shuffle_generator)
    loader_options = dict(
        batch_size=config.batch_size, num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    if config.num_workers:
        loader_options.update(persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")
    train_loader = DataLoader(
        train_dataset, sampler=sampler, drop_last=True,
        generator=torch.Generator().manual_seed(config.seed + 1), **loader_options,
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, drop_last=False,
        generator=torch.Generator().manual_seed(config.seed + 2), **loader_options,
    )
    return train_loader, val_loader, shuffle_generator


def build_model(config, action_dim):
    encoder = ViT(
        image_size=config.image_size,
        patch_size=config.patch_size,
        model_dim=config.model_dim, 
        depth=config.encoder_depth, 
        heads_num=config.encoder_heads,
    )
    predictor = Predictor(
        num_frames=config.history_size, 
        model_dim=config.model_dim,
        depth=config.predictor_depth, 
        heads_num=config.predictor_heads,
        head_dim=config.head_dim, 
        mlp_dim=config.mlp_dim, 
        dropout_p=config.dropout_p,
    )
    return LeWM(
        encoder, 
        predictor, 
        action_dim, 
        model_dim=config.model_dim,
        projector_dim=config.projector_dim, 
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
    training = optimizer is not None
    model.train(training)
    metric_totals = dict(loss=0.0, pred_loss=0.0, sigreg_loss=0.0)
    sample_count = 0
    batches = islice(loader, config.max_batches) if config.max_batches else loader
    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(batches, 1):
            images = batch["image"].to(device, non_blocking=True)
            actions = batch["action"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(images, actions)
                target = output["emb"][:, config.num_preds:]
                prediction_loss = (output["pred"].float() - target.float()).square().mean()
                regularization_loss = sigreg(output["emb"])
                loss = prediction_loss + config.sigreg_weight * regularization_loss
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()
            batch_size = images.shape[0]
            sample_count += batch_size
            batch_metrics = {
                "loss": loss, "pred_loss": prediction_loss, "sigreg_loss": regularization_loss,
            }
            for name, value in batch_metrics.items():
                metric_totals[name] += value.detach().item() * batch_size
            if training and config.log_every and batch_index % config.log_every == 0:
                print(f"  batch {batch_index}: loss={metric_totals['loss'] / sample_count:.5f}", flush=True)
    return {name: total / sample_count for name, total in metric_totals.items()}


def evaluate(model, sigreg, loader, config, device):
    # Fix validation projections without advancing training's random stream.
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(config.seed + 3)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(config.seed + 3)
        return run_epoch(model, sigreg, loader, config, device)


def save_checkpoint(
        path, 
        model, 
        sigreg, 
        optimizer, 
        scheduler, 
        config, 
        epoch, 
        best_val_loss,
        train_dataset,
        val_dataset, 
        shuffle_generator,
        is_best_epoch,
    ):
    checkpoint = dict(
        model=model.state_dict(),
        sigreg=sigreg.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        config=asdict(config),
        epoch=epoch,
        best_val=best_val_loss,
        train_episodes=train_dataset.episode_ids.tolist(),
        val_episodes=val_dataset.episode_ids.tolist(),
        action_stats=(train_dataset.action_mean, train_dataset.action_std),
        sampler_rng=shuffle_generator.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    torch.save(checkpoint, path)
    if is_best_epoch:
        shutil.copy2(path, path.with_name('best.pt'))


def run(config, checkpoint=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    train_loader, val_loader, shuffle_generator = build_loaders(config, checkpoint)
    model = build_model(config, train_loader.dataset.action_dim).to(device)
    sigreg = SIGReg(config.knots, config.num_proj).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    steps_per_epoch = config.max_batches or len(train_loader)
    scheduler = build_scheduler(optimizer, config.epochs * steps_per_epoch, config.warmup_fraction)
    start_epoch, best_val_loss = 0, float("inf")

    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        sigreg.load_state_dict(checkpoint["sigreg"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, best_val_loss = checkpoint["epoch"], checkpoint["best_val"]
        shuffle_generator.set_state(checkpoint["sampler_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")

    for epoch in range(start_epoch, config.epochs):
        epoch_start_lr = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(
            model,
            sigreg,
            train_loader, 
            config,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        val_metrics = evaluate(model, sigreg, val_loader, config, device)
        record = dict(epoch=epoch + 1, lr=epoch_start_lr, train=train_metrics, val=val_metrics)
        with (output_dir / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        is_best_epoch = val_metrics["loss"] < best_val_loss
        best_val_loss = min(best_val_loss, val_metrics["loss"])

        save_checkpoint(
            output_dir / "latest.pt", 
            model, 
            sigreg, 
            optimizer, 
            scheduler,
            config,
            epoch + 1, 
            best_val_loss, 
            train_loader.dataset, 
            val_loader.dataset, 
            shuffle_generator,
            is_best_epoch,
        )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Resume an epoch checkpoint using its saved config")
    for field in fields(Config):
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=argparse.SUPPRESS)
    args = vars(parser.parse_args())

    if resume_path := args.pop("resume"):
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        values = checkpoint["config"].copy()
    else:
        checkpoint = None
        values = {}
    values.update(args)
    run(Config(**values), checkpoint)


if __name__ == "__main__":
    main()
