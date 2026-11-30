import argparse
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import torch

from datasets.hdf5 import IMAGENET_MEAN, IMAGENET_STD
from pusht import PushT
from train import Config, build_model
from upstream import WEIGHTS_PATH, load_official_model


@dataclass
class EvalConfig:
    checkpoint: str = "runs/lewm/epoch_10.pt"  # a train.py checkpoint, or "official"
    dataset_path: str = "data/pusht_expert_train.h5"
    output_path: str = ""  # defaults to eval_<checkpoint name>_seed<seed>.json next to the checkpoint
    seed: int = 42
    num_episodes: int = 50
    goal_offset: int = 25  # the goal is the dataset state this many steps after the start
    budget: int = 50  # environment steps per episode
    horizon: int = 5  # action blocks per plan; one block is `frameskip` environment steps
    num_samples: int = 300  # candidate plans per iteration of the cross-entropy method
    num_iterations: int = 30
    num_elites: int = 30  # the lowest-cost candidates, which the next iteration's Gaussian is fit to
    held_out_episodes_path: str = ""  # a train.py checkpoint: plan only the episodes its run held out
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def load_checkpoint(config):
    if config.checkpoint == "official":
        model, train_config = load_official_model(), Config(post_modulation_norm=True)
        with h5py.File(config.dataset_path, "r") as file:  # upstream normalizes with the whole dataset
            actions = torch.from_numpy(file["action"][:])
        action_stats = actions.mean(dim=0), actions.std(dim=0)
        val_ep_ids = []  # upstream validates on random windows, so it trains on every demonstration
    else:
        checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
        train_config = Config(**checkpoint["config"])
        action_stats = checkpoint["action_stats"]
        model = build_model(train_config, action_dim=len(action_stats[0]) * train_config.frameskip)
        model.load_state_dict(checkpoint["model"])
        val_ep_ids = checkpoint["val_ep_ids"]
    return model.eval(), train_config, action_stats, val_ep_ids


def sample_episodes(dataset_path, num_episodes, goal_offset, seed, episode_ids=None):
    with h5py.File(dataset_path, "r") as file:
        episode_idx, step_idx = file["episode_idx"][:], file["step_idx"][:]
        max_start_step = file["ep_len"][:] - goal_offset - 1
    valid_rows = np.flatnonzero(step_idx <= max_start_step[episode_idx])
    if episode_ids:
        valid_rows = valid_rows[np.isin(episode_idx[valid_rows], episode_ids)]
    # Upstream's `- 1` never picks the last valid row
    # unsorted, the official weights score 46/50 instead of 48/50
    picks = np.random.default_rng(seed).choice(len(valid_rows) - 1, size=num_episodes, replace=False)
    start_rows = np.sort(valid_rows[picks])
    return episode_idx[start_rows], step_idx[start_rows]


def load_episode(file, episode_id, start_step, goal_offset):
    start_row = int(file["ep_offset"][episode_id]) + int(start_step)
    goal_row = start_row + goal_offset
    return dict(
        start_state=file["state"][start_row],
        start_frame=file["pixels"][start_row],
        goal_state=file["state"][goal_row],
        goal_frame=file["pixels"][goal_row],
    )


def encode_frames(model, frames, device):
    """uint8 frames (B, H, W, 3), normalized as in training -> embeddings (B, D)."""
    pixels = torch.as_tensor(np.asarray(frames)).movedim(-1, -3).float() / 255
    images = (pixels - torch.tensor(IMAGENET_MEAN)[:, None, None]) / torch.tensor(IMAGENET_STD)[:, None, None]
    return model.encode(images[:, None].to(device))[:, 0]  # encode takes (B, T, 3, H, W); here T = 1


def to_env_actions(action_blocks, action_stats):
    """Normalized action blocks (T, frameskip * 2) -> environment actions (T * frameskip, 2)."""
    action_mean, action_std = action_stats
    return (action_blocks.cpu().reshape(-1, len(action_mean)) * action_std + action_mean).numpy()


def rollout(model, emb, actions, history_size):
    """Embeddings (B, D) and action blocks (B, T, action_dim) -> embeddings predicted after each block (B, T, D)."""
    embs = [emb]
    for curr_frame_idx in range(actions.shape[1]):
        first_frame_idx = max(0, curr_frame_idx + 1 - history_size)  # as upstream: at most `history_size` frames
        context = torch.stack(embs[first_frame_idx:], dim=1)
        embs.append(model.predict(context, actions[:, first_frame_idx:curr_frame_idx + 1])[:, -1])
    return torch.stack(embs[1:], dim=1)


def plan(model, frame, goal_emb, action_stats, config, train_config, generator, device):
    """Frame (H, W, 3) -> environment actions (horizon * frameskip, 2) towards the goal embedding."""
    emb = encode_frames(model, [frame], device).expand(config.num_samples, -1)
    action_dim = len(action_stats[0]) * train_config.frameskip  # the model's: one block of `frameskip` actions
    action_seq_shape = (config.horizon, action_dim)
    mean, std = torch.zeros(action_seq_shape, device=device), torch.ones(action_seq_shape, device=device)
    for _ in range(config.num_iterations):
        noise = torch.randn(config.num_samples, *action_seq_shape, generator=generator).to(device)
        candidate_actions = noise * std + mean
        candidate_actions[0] = mean  # the current answer competes too; once CEM converges it beats nearly every sample
        final_emb = rollout(model, emb, candidate_actions, train_config.history_size)[:, -1]
        cost = (final_emb - goal_emb).square().sum(dim=-1)
        elites = candidate_actions[cost.topk(config.num_elites, largest=False).indices]
        mean, std = elites.mean(dim=0), elites.std(dim=0)
    # CEM's answer is the mean of the last elites, which is itself a sequence of action blocks
    return to_env_actions(mean, action_stats)


@torch.no_grad()
def evaluate(model, train_config, action_stats, config, episodes):
    device = torch.device(config.device)
    model.to(device)
    generator = torch.Generator().manual_seed(config.seed)
    envs = [PushT(train_config.image_size) for _ in episodes]
    for env, episode in zip(envs, episodes):
        env.set_state(episode["start_state"])
    goal_emb = encode_frames(model, [episode["goal_frame"] for episode in episodes], device)
    plan_len = config.horizon * train_config.frameskip
    plans = [None] * len(episodes)
    success = np.zeros(len(episodes), dtype=bool)
    for step in range(config.budget):
        step_in_plan = step % plan_len
        for idx, env in enumerate(envs):
            if success[idx]:  # upstream freezes finished episodes, which also keeps `generator` in step with it
                continue
            if step_in_plan == 0:  # at the start, and whenever the last plan is used up
                # The start frame is the dataset's, as upstream; later ones are rendered from the current state.
                frame = episodes[idx]["start_frame"] if step == 0 else env.render()
                plans[idx] = plan(model, frame, goal_emb[idx], action_stats, config, train_config, generator, device)
            state = env.step(plans[idx][step_in_plan])
            success[idx] = PushT.is_success(episodes[idx]["goal_state"], state)
        if (step + 1) % plan_len == 0 and step + 1 < config.budget:  # main() prints the final count
            print(f"step {step + 1}/{config.budget}: {success.sum()}/{len(success)} succeeded", flush=True)
    return success


def get_default_results_path(checkpoint, seed, is_held_out):
    checkpoint_path = WEIGHTS_PATH if checkpoint == "official" else Path(checkpoint)
    sampled_from = "_held_out" if is_held_out else ""
    return checkpoint_path.with_name(f"eval_{checkpoint_path.stem}{sampled_from}_seed{seed}.json")


def main():
    parser = argparse.ArgumentParser()
    for field in fields(EvalConfig):
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    config = EvalConfig(**vars(parser.parse_args()))
    model, train_config, action_stats, val_ep_ids = load_checkpoint(config)
    if config.held_out_episodes_path:
        pool_ep_ids = torch.load(config.held_out_episodes_path, map_location="cpu", weights_only=True)["val_ep_ids"]
    else:
        pool_ep_ids = None  # upstream's episodes, from the whole file
    episode_ids, start_steps = sample_episodes(
        config.dataset_path,
        config.num_episodes,
        config.goal_offset,
        config.seed,
        episode_ids=pool_ep_ids,
    )
    with h5py.File(config.dataset_path, "r") as file:
        episodes = [
            load_episode(file, episode_id, start_step, config.goal_offset)
            for episode_id, start_step in zip(episode_ids, start_steps)
        ]
    start_time = time.time()
    success = evaluate(model, train_config, action_stats, config, episodes)
    held_out = np.isin(episode_ids, val_ep_ids)  # replays of demonstrations the model never trained on
    results = dict(
        config=asdict(config),
        success_rate=100 * float(success.mean()),
        episodes=episode_ids.tolist(),
        starts=start_steps.tolist(),
        successes=success.tolist(),
        held_out=held_out.tolist(),
        seconds=time.time() - start_time,
    )
    default_path = get_default_results_path(config.checkpoint, config.seed, is_held_out=bool(config.held_out_episodes_path))
    output_path = Path(config.output_path) if config.output_path else default_path
    output_path.write_text(json.dumps(results, indent=1))
    print(f"success rate {results['success_rate']:.1f}% over {len(success)} episodes; written to {output_path}")
    if held_out.any() and not held_out.all():
        print(
            f"{success[~held_out].sum()}/{(~held_out).sum()} from trained demonstrations, "
            f"{success[held_out].sum()}/{held_out.sum()} from held-out ones"
        )


if __name__ == "__main__":
    main()
