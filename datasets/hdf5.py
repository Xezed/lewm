import h5py
import hdf5plugin
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class HDF5Dataset(Dataset):
    def __init__(self, path, columns):
        self.path = path
        self.columns = tuple(columns)
        self.file = None
        self.image_transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self._len, self.column_stats = self._load_metadata()

    def _load_metadata(self):
        column_stats = {}
        with h5py.File(self.path, "r") as f:
            for column in self.columns:
                data = torch.from_numpy(f[column][:])
                rows_with_nan = torch.isnan(data).any(dim=1)
                valid_data = data[~rows_with_nan]
                column_stats[column] = (valid_data.mean(0), valid_data.std(0))

            return len(f["pixels"]), column_stats

    def _open(self):
        if self.file is None:
            self.file = h5py.File(self.path, "r")

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        self._open()
        pixels = self.file["pixels"][idx]
        image = self.image_transform(pixels)

        sample = {"image": image}
        for column, (mean, std) in self.column_stats.items():
            value = torch.from_numpy(self.file[column][idx])
            sample[column] = ((value - mean) / std).float()
        return sample

    def __getstate__(self):
        # Spawned DataLoader workers must open their own HDF5 handle.
        state = self.__dict__.copy()
        state["file"] = None
        return state
