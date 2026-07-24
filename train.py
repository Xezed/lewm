from torch.utils.data import DataLoader
from datasets.hdf5 import HDF5Dataset

dataset = HDF5Dataset("pusht.h5")
loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
)

for batch in loader:
    pass