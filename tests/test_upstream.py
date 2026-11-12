import unittest
from pathlib import Path

import torch

from datasets.hdf5 import IMAGENET_MEAN, IMAGENET_STD
from train import Config, build_model
from upstream import WEIGHTS_PATH, convert_state_dict, load_official_model


# Made by fixtures/make_upstream_fixture.py, which runs the upstream code on the official weights.
FIXTURE = torch.load(Path(__file__).parent / "fixtures" / "upstream_pusht.pt", weights_only=True)


class UpstreamTests(unittest.TestCase):
    def test_every_official_tensor_maps_onto_lewm(self):
        # Runs without the download: the fixture records the official names and shapes.
        official = {name: torch.zeros(shape) for name, shape in FIXTURE["shapes"].items()}
        model = build_model(Config(post_modulation_norm=True), action_dim=10)
        # Strict loading raises on any missing, unexpected, or misshapen tensor.
        model.load_state_dict(convert_state_dict(official))

    @unittest.skipUnless(WEIGHTS_PATH.is_file(), "run `python upstream.py` to download the official weights")
    def test_official_weights_reproduce_upstream_outputs(self):
        model = load_official_model().eval()
        mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
        std = torch.tensor(IMAGENET_STD)[:, None, None]
        images = (FIXTURE["pixels"].permute(0, 1, 4, 2, 3).float() / 255 - mean) / std
        with torch.no_grad():
            output = model(images, FIXTURE["actions"])
        torch.testing.assert_close(output["emb"], FIXTURE["emb"])
        torch.testing.assert_close(output["pred"], FIXTURE["pred"])


if __name__ == "__main__":
    unittest.main()
