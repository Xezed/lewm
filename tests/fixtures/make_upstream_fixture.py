"""Record the official LeWM model's outputs on two real PushT windows, for tests/test_upstream.py.

This runs the upstream code, so it needs its own environment: torch, einops, h5py, hdf5plugin
and transformers<5 (the official weights use its ViT tensor names), plus a clone of
github.com/lucas-maes/le-wm. Use the weights downloaded by `python upstream.py`:

    python tests/fixtures/make_upstream_fixture.py ../le-wm checkpoints/lewm-pusht/weights.pt data/pusht_expert_train.h5
"""
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the dataset's compression filter)
import torch
from torch import nn
from transformers import ViTConfig, ViTModel

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
WINDOWS = [(0, 0), (9000, 30)]  # (episode, first frame); 4 frames, 5 steps apart


def main(le_wm, weights, data):
    sys.path.insert(0, le_wm)
    from jepa import JEPA
    from module import ARPredictor, Embedder, MLP

    # The official config.json, with stable-pretraining's vit_hf("tiny") spelled out.
    encoder = ViTModel(
        ViTConfig(
            hidden_size=192, 
            num_hidden_layers=12, 
            num_attention_heads=3,
            intermediate_size=768, 
            image_size=224, 
            patch_size=14,
        ),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    predictor = ARPredictor(
        num_frames=3, 
        input_dim=192, 
        hidden_dim=192, 
        output_dim=192, 
        depth=6,
        heads=16, 
        mlp_dim=2048, 
        dim_head=64, 
        dropout=0.1, 
        emb_dropout=0.0,
    )
    model = JEPA(
        encoder,
        predictor,
        Embedder(input_dim=10, emb_dim=192),
        MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
    )
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    with h5py.File(data, "r") as file:
        all_actions = torch.from_numpy(file["action"][:])
        mean, std = all_actions.mean(dim=0), all_actions.std(dim=0)
        pixels, actions = [], []
        for episode, frame in WINDOWS:
            start = int(file["ep_offset"][episode]) + frame
            assert frame + 20 <= file["ep_len"][episode]
            pixels.append(torch.from_numpy(file["pixels"][start:start + 20][::5]))
            actions.append(((all_actions[start:start + 20] - mean) / std).reshape(4, 10))
    pixels, actions = torch.stack(pixels), torch.stack(actions)
    images = (pixels.permute(0, 1, 4, 2, 3).float() / 255 - IMAGENET_MEAN) / IMAGENET_STD

    with torch.no_grad():
        info = model.encode({"pixels": images, "action": actions})
        pred = model.predict(info["emb"][:, :3], info["act_emb"][:, :3])
    torch.save(
        dict(
            pixels=pixels,
            actions=actions,
            emb=info["emb"],
            pred=pred,
            shapes={name: list(tensor.shape) for name, tensor in state_dict.items()},
        ),
        Path(__file__).with_name("upstream_pusht.pt"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
