"""Load the official LeWM PushT weights (huggingface.co/quentinll/lewm-pusht) into this implementation.

    python upstream.py   # downloads the weights to checkpoints/lewm-pusht/
"""
import re
import urllib.request
from pathlib import Path

import torch

from train import Config, build_model


WEIGHTS_URL = (
    "https://huggingface.co/quentinll/lewm-pusht/resolve/"
    "22b330c28c27ead4bfd1888615af1340e3fe9052/weights.pt"
)
WEIGHTS_PATH = Path(__file__).parent / "checkpoints" / "lewm-pusht" / "weights.pt"

ENCODER_LAYER = r"encoder\.encoder\.layer\.(\d+)\."
PREDICTOR_LAYER = r"predictor\.transformer\.layers\.(\d+)\."
# Upstream name -> name here. The last group is the tensor: weight, bias, or a BatchNorm buffer.
RENAMES = [(re.compile(pattern), name) for pattern, name in (
    (r"encoder\.embeddings\.cls_token", "encoder.cls_token"),
    (r"encoder\.embeddings\.position_embeddings", "encoder.pos_embed"),
    (r"encoder\.embeddings\.patch_embeddings\.projection\.(\w+)", r"encoder.patch_embed.\1"),
    (ENCODER_LAYER + r"layernorm_before\.(\w+)", r"encoder.blocks.\1.norm1.\2"),
    (ENCODER_LAYER + r"attention\.output\.dense\.(\w+)", r"encoder.blocks.\1.attention.out_proj.\2"),
    (ENCODER_LAYER + r"layernorm_after\.(\w+)", r"encoder.blocks.\1.norm2.\2"),
    (ENCODER_LAYER + r"intermediate\.dense\.(\w+)", r"encoder.blocks.\1.mlp.mlp.0.\2"),
    (ENCODER_LAYER + r"output\.dense\.(\w+)", r"encoder.blocks.\1.mlp.mlp.4.\2"),
    (r"encoder\.layernorm\.(\w+)", r"encoder.norm.\1"),
    (r"predictor\.pos_embedding", "predictor.pos_embed"),
    (PREDICTOR_LAYER + r"adaLN_modulation\.1\.(\w+)", r"predictor.blocks.\1.modulation.1.\2"),
    (PREDICTOR_LAYER + r"attn\.norm\.(\w+)", r"predictor.blocks.\1.attention_norm.\2"),
    (PREDICTOR_LAYER + r"attn\.to_qkv\.(\w+)", r"predictor.blocks.\1.attention.qkv_proj.\2"),
    (PREDICTOR_LAYER + r"attn\.to_out\.0\.(\w+)", r"predictor.blocks.\1.attention.out_proj.\2"),
    (PREDICTOR_LAYER + r"mlp\.net\.0\.(\w+)", r"predictor.blocks.\1.mlp_norm.\2"),
    (PREDICTOR_LAYER + r"mlp\.net\.1\.(\w+)", r"predictor.blocks.\1.mlp.mlp.0.\2"),
    (PREDICTOR_LAYER + r"mlp\.net\.4\.(\w+)", r"predictor.blocks.\1.mlp.mlp.4.\2"),
    (r"predictor\.transformer\.norm\.(\w+)", r"predictor.norm.\1"),
    (r"action_encoder\.patch_embed\.(\w+)", r"action_encoder.input_proj.\1"),
    (r"action_encoder\.embed\.0\.(\w+)", r"action_encoder.mlp.mlp.0.\1"),
    (r"action_encoder\.embed\.2\.(\w+)", r"action_encoder.mlp.mlp.4.\1"),
    (r"projector\.net\.0\.(\w+)", r"emb_projector.mlp.0.\1"),
    (r"projector\.net\.1\.(\w+)", r"emb_projector.mlp.1.\1"),
    (r"projector\.net\.3\.(\w+)", r"emb_projector.mlp.4.\1"),
    (r"pred_proj\.net\.0\.(\w+)", r"pred_projector.mlp.0.\1"),
    (r"pred_proj\.net\.1\.(\w+)", r"pred_projector.mlp.1.\1"),
    (r"pred_proj\.net\.3\.(\w+)", r"pred_projector.mlp.4.\1"),
)]
# Hugging Face keeps query, key and value separate; here they are one fused projection.
QKV = re.compile(ENCODER_LAYER + r"attention\.attention\.(query|key|value)\.(\w+)")


def convert_state_dict(upstream):
    """Rename an upstream LeWM state dict for this implementation with post_modulation_norm=True."""
    converted, qkv = {}, {}
    for name, tensor in upstream.items():
        if match := QKV.fullmatch(name):
            layer, part, kind = match.groups()
            qkv.setdefault((layer, kind), {})[part] = tensor
            continue
        for pattern, new_name in RENAMES:
            if match := pattern.fullmatch(name):
                converted[match.expand(new_name)] = tensor
                break
        else:
            raise KeyError(f"no mapping for upstream tensor {name}")
    for (layer, kind), parts in qkv.items():
        fused = torch.cat([parts["query"], parts["key"], parts["value"]])
        converted[f"encoder.blocks.{layer}.attention.qkv_proj.{kind}"] = fused
    # Upstream embeds actions with a kernel-size-1 Conv1d; the Linear here is equivalent.
    converted["action_encoder.input_proj.weight"] = converted["action_encoder.input_proj.weight"].squeeze(-1)
    return converted


def load_official_model(path=WEIGHTS_PATH):
    model = build_model(Config(post_modulation_norm=True), action_dim=10)
    model.load_state_dict(convert_state_dict(torch.load(path, map_location="cpu", weights_only=True)))
    return model


if __name__ == "__main__":
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    load_official_model()
    print(f"downloaded {WEIGHTS_PATH} and loaded it into LeWM")
