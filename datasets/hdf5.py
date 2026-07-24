import h5py
import hdf5plugin
import torch

from torch.utils.data import Dataset


# <KeysViewHDF5 ['action', 'ep_len', 'ep_offset', 'episode_idx', 'pixels', 'proprio', 'state', 'step_idx']>
class HDF5Dataset(Dataset):
    def __init__(self, path):
        self.path = path
        self.file = None
        with h5py.File(self.path, "r") as f:
            self._len = len(f["pixels"])

    def _open(self):
        if self.file is None:
            self.file = h5py.File(self.path, "r")

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        self._open()
        pixels = self.file["pixels"][idx]
        action = self.file["actions"][idx]

        return {
            "image": torch.from_numpy(pixels),
            "action": torch.from_numpy(action),
        }
