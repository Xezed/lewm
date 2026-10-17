import h5py
import hdf5plugin
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class HDF5Dataset(Dataset):
    def __init__(self, path, episode_ids, num_steps=4, frameskip=5, action_stats=None):
        self.path = str(path)
        self.num_steps = num_steps
        self.frameskip = frameskip
        self.window_span = num_steps * frameskip
        self.file = None
        self.image_transform = v2.Compose([
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        with h5py.File(self.path, "r") as file:
            self.all_episode_lengths = file["ep_len"][:]
            self.all_episode_offsets = file["ep_offset"][:]
            self.episode_ids = np.asarray(episode_ids, dtype=np.int64)
            selected_episode_lengths = self.all_episode_lengths[self.episode_ids]
            windows_per_episode = np.maximum(selected_episode_lengths - self.window_span + 1, 0)
            self.cumulative_window_counts = np.cumsum(windows_per_episode, dtype=np.int64)
            self.action_mean, self.action_std = (
                self._calculate_action_stats(file) if action_stats is None else action_stats
            )
            self.action_dim = file["action"].shape[-1] * frameskip

    def _calculate_action_stats(self, file):
        selected_rows = torch.zeros(len(file["action"]), dtype=torch.bool)
        for episode_id in self.episode_ids:
            start_frame = int(self.all_episode_offsets[episode_id])
            stop_frame = start_frame + int(self.all_episode_lengths[episode_id])
            selected_rows[start_frame:stop_frame] = True
        actions = torch.from_numpy(file["action"][:])[selected_rows].float()
        rows_with_nan = torch.isnan(actions).any(dim=1)
        valid_actions = actions[~rows_with_nan]
        mean, std = valid_actions.mean(0), valid_actions.std(0)
        return mean, std.masked_fill(std == 0, 1)

    def _open(self):
        if self.file is None:
            self.file = h5py.File(self.path, "r")

    def __len__(self):
        return self.cumulative_window_counts[-1]

    def _get_window_bounds(self, index):
        episode_position = int(np.searchsorted(self.cumulative_window_counts, index, side="right"))
        previous_window_count = (
            int(self.cumulative_window_counts[episode_position - 1]) if episode_position else 0
        )
        window_offset = index - previous_window_count
        episode_id = self.episode_ids[episode_position]
        start_frame = int(self.all_episode_offsets[episode_id]) + window_offset
        return start_frame, start_frame + self.window_span

    def __getitem__(self, index):
        start_frame, stop_frame = self._get_window_bounds(index)
        self._open()
        pixels = torch.from_numpy(self.file["pixels"][start_frame:stop_frame:self.frameskip])
        images = self.image_transform(pixels.permute(0, 3, 1, 2))
        actions = torch.from_numpy(self.file["action"][start_frame:stop_frame])
        actions = ((actions - self.action_mean) / self.action_std).float()
        return {"image": images, "action": actions.reshape(self.num_steps, -1)}

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["file"] = None
        return state
