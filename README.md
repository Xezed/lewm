# LeWM from scratch

[LeWorldModel](https://arxiv.org/abs/2603.19312) (Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026) is a JEPA
world model trained end to end from pixels with two losses: next-embedding prediction, and SIGReg, which keeps the
embeddings Gaussian so they cannot collapse. The [official code](https://github.com/lucas-maes/le-wm) ("upstream"
below) builds on stable-worldmodel, stable-pretraining and Hugging Face. This repo reimplements the model, loss,
training loop, planner and the PushT environment in about 1,100 lines of PyTorch, checks itself against the official
checkpoint and, trained from scratch, plans as well as it. It also measures what upstream's evaluation doesn't:
planning on [demonstrations the model never trained on](#on-demonstrations-it-never-trained-on).

## Results

PushT planning with upstream's protocol: 50 episodes, each starting at a state from the dataset, with the image of
the state 25 steps later as the goal and 50 steps to reach it. Upstream draws its 50 episodes with seed 42; seeds
43–45 draw 150 more. The paper's row is its published result; every other row comes from planning exactly these
episodes, so they can be compared episode by episode.

| | seed 42 | seeds 42–45 |
|---|---|---|
| official weights, this repo's `eval.py` | 96.0% (48/50) | 91.0% (182/200) |
| official weights, upstream's planning code | 96.0% (48/50, the same two failures) | |
| paper, 3 training runs | 96.0 ± 2.8 | |
| trained here, upstream's block (`--post-modulation-norm`) | 96.0% (48/50) | 93.0% (186/200) |
| trained here, default block | 96.0% (48/50) | 92.0% (184/200) |

Trained from scratch, the model plans as well as the official weights; the two runs' leads of 2 and 1 points are
noise. On the same 200 episodes, the model with upstream's block solves 14 that the official weights fail and fails
10 that they solve: a lead of 2.0 points, with a [95% interval](#the-intervals) from −3.6 to 7.7. One
seed of 50 episodes can't rank checkpoints: the official weights score 96, 86, 86 and 96% on seeds 42–45.

The second row is a one-off run from development with upstream's planning code in place of `eval.py`'s:
stable-worldmodel's `World` (its PushT environment and success check), `CEMSolver` and `WorldModelPolicy`, driving
upstream's model class `JEPA` and its rollout. `JEPA` was built from this repo's encoder, predictor, action encoder
and projectors, loaded with the official weights, so both planners drove the same network. The encoder needed a
10-line adapter: `jepa.py` reads its output the Hugging Face way, as `.last_hidden_state[:, 0]`, and this repo's ViT
returns that CLS embedding directly. The two planners succeeded and failed on the same episodes, and their first CEM
plans agreed to about 1e-7, so `eval.py` reproduces upstream's planner rather than approximating it. The network
itself is checked by a test: loaded with `--post-modulation-norm`, the official checkpoint produces embeddings
bit-identical to upstream's and predictions within 1.3e-6 (`tests/test_upstream.py`, against outputs recorded with
upstream's code).

### On demonstrations it never trained on

Upstream's episodes come from the training file, and the official weights trained on every demonstration in it.
`train.py` holds out 19 of the 185 demonstrations with all their replays (see below), the same 19 in both runs.
`eval.py --held-out-episodes-path` takes its episode starts and goals from those 19 only, and every model below,
the official weights included, planned the same ones:

| seeds 42–45 | from trained demonstrations | from held-out ones | drop, 95% interval |
|---|---|---|---|
| official weights, which trained on all of them | 90.3% (167/185) | 83.0% (166/200) | 7.3 (−1.2 to 15.1) |
| trained here, upstream's block | 94.6% (175/185) | 82.0% (164/200) | 12.6 (1.9 to 22.8) |
| trained here, default block | 93.0% (172/185) | 79.0% (158/200) | 14.0 (1.7 to 25.4) |

The first column is the 200 episodes of the table above minus the 15 that start in one of the 19; the second is 200
other episodes, all starting in the 19. With only 19 demonstrations behind it, the second column makes the intervals
wide. The models trained here plan worse on demonstrations they never saw. Part of that may be that these 19 are
harder: the official weights, which trained on them, still drop 7.3 points, though that could be chance. Subtracting
those 7.3 points from the drops of the models trained here leaves 5.3 and 6.7 (12.6 − 7.3 and 14.0 − 7.3), with
95% intervals from −4.2 to 14.4 and from −3.3 to 16.0, so not having seen the demonstrations may cost nothing.

### The intervals

Every `eval.py` number in Results is computed from the per-episode results committed in `runs/` and
`checkpoints/lewm-pusht/`. Episodes that start in the same demonstration tend to succeed or fail together, so the 95%
intervals resample demonstrations, not episodes. The 200 episodes of the first table, for example, start in 116
demonstrations; each of 20,000 redraws picks 116 of those with replacement, so some come twice and some not at all,
and recomputes the number from their episodes. The interval is the middle 95% of the redraws. Two models that
planned the same episodes are compared episode by episode, scoring an episode +1 if only one solves it, −1 if only
the other does, and 0 if both or neither do. A drop compares two different sets of episodes, and redraws each set
separately. The 5.3 and 6.7 above combine both: on each set, the model is scored against the official weights
episode by episode, and the two sets are redrawn separately.

## Deliberate differences from upstream

- **Validation split by demonstration.** The dataset follows each demonstration with 100 replays from the same start,
  so validation holds out 19 of the 185 demonstrations with all their replays. Upstream splits windows at random, so
  overlapping windows and near-identical replays land on both sides. Holding out single replays is not enough either:
  half of them would still have a training replay whose positions stay within 5 px of theirs on average. Holding out
  whole demonstrations is also what makes the held-out results above possible.
- **No second LayerNorm after the AdaLN modulation.** Upstream's attention and MLP branches normalize again right
  after `x * (1 + scale) + shift`, which DiT's AdaLN-Zero does not do. `--post-modulation-norm` restores upstream's
  block; the official weights need it. Trained from scratch, models with either block plan equally well, within
  noise: with upstream's block and without, 93.0% and 92.0% on upstream's episodes, and 82.0% and 79.0% on held-out
  ones, from one run each.
- **Actions normalized with the training split's mean and std** (upstream: the whole file's). The planner uses the
  ones saved in the checkpoint.
- **SIGReg in fp32.** Under Lightning's bf16 autocast, upstream projects the embeddings onto SIGReg's random
  directions in bf16; everything after the projection is fp32 in both. On random batches, bf16 changes the loss by
  0.06% on average and 0.4% at most, and the gradient by at most 0.4%. Redrawing the directions, which happens every
  step anyway, changes the loss by 1.4%.
- **10 epochs**, as in the paper. Upstream's config says 100, but the official checkpoint's BatchNorm counters record
  65,680 training steps, about 4.7 epochs of this file at batch 128.
- PushT only: no NaN handling, no other environments.

## What is here

| file | |
|---|---|
| `models/vit.py` | ViT-tiny encoder: 224 px, patch 14, width 192, 12 blocks; the CLS token is the embedding |
| `models/transformer.py` | attention, MLP, action embedder, and the AdaLN-Zero block |
| `models/predictor.py` | causal transformer over the last 3 frames, conditioned on actions: 6 AdaLN-Zero blocks, width 192, 16 heads of 64, MLP 2048; the paper's default predictor, "small" in its Table 6 |
| `models/lewm.py` | `encode` (encoder + projector), `predict` (predictor + projector), `forward` for training |
| `losses.py` | SIGReg: Epps–Pulley test of 1,024 random 1-D projections against N(0, 1) |
| `datasets/hdf5.py` | windows of 4 frames 5 steps apart, 3 of context and 1 to predict, with the 5 actions between consecutive frames as one 10-number block; actions normalized |
| `train.py` | AdamW, warm-up + cosine, bf16 autocast with SIGReg in fp32, exact resume, weights kept for every epoch |
| `pusht.py` | the PushT table: pymunk physics and pygame rendering, adapted from stable-worldmodel |
| `eval.py` | upstream's planning protocol: MPC with the cross-entropy method in embedding space, on upstream's episodes or held-out ones |
| `upstream.py` | downloads the official weights and renames their tensors for this code |
| `tests/` | 68 tests, 4 s |
| `runs/post_modulation_norm`, `runs/without_post_modulation_norm` | the two runs, with upstream's block and the default one: training logs and planning results; the weights are in the v1.0 release |
| `checkpoints/lewm-pusht/` | the official weights planning results; `upstream.py` puts the weights here |

18.0M parameters: encoder 5.5M, predictor 10.8M, action encoder 0.16M, projectors 1.6M.

## How it was checked

- End to end: trained from scratch, it plans as well as the official weights, as above.
- Against the official checkpoint: `tests/test_upstream.py`, as above.
- Against upstream's planning code: the one-off run above.
- By planting bugs one at a time during development: the tests caught 85 of 86, all 9 in the validation split, all 18
  in the planner, all 29 in `pusht.py` and 29 of 30 in the model and training code. The one they missed, a changed
  LayerNorm eps, moves outputs by only 3e-6.

The scripts behind the planner comparison, the planted bugs, the intervals in Results, and the SIGReg and dataset
measurements weren't kept as one-off. What you can rerun is `tests/` and `eval.py`.

## Usage

```bash
pip install -r requirements.txt           # Python 3.14
python upstream.py                        # official weights -> checkpoints/lewm-pusht/
python eval.py --checkpoint official      # 96.0%; about 5 min on my M1 Pro CPU
python train.py                           # 10 epochs, about 8 h on one RTX PRO 5000 Blackwell
python eval.py --checkpoint runs/lewm/epoch_10.pt
python eval.py --checkpoint runs/lewm/epoch_10.pt --held-out-episodes-path runs/lewm/epoch_10.pt
python eval.py --checkpoint official --held-out-episodes-path runs/lewm/epoch_10.pt
python -m unittest discover -b -s tests   # -b shows output only from failing tests
```

The two runs weights are in the [v1.0 release](https://github.com/Xezed/lewm/releases/tag/v1.0). To plan with them
without training, download them next to their results and pass them to the `eval.py` lines above:

```bash
curl -L -o runs/post_modulation_norm/epoch_10.pt \
  https://github.com/Xezed/lewm/releases/download/v1.0/post_modulation_norm_epoch_10.pt
curl -L -o runs/without_post_modulation_norm/epoch_10.pt \
  https://github.com/Xezed/lewm/releases/download/v1.0/without_post_modulation_norm_epoch_10.pt
```

`pusht_expert_train.h5` comes from upstream's [Hugging Face collection](https://huggingface.co/collections/quentinll/lewm)
and goes in `data/`: 18,685 episodes, 2.3M frames at 224 px, 46 GB decompressed. It is DINO-WM's dataset: 185 of
Diffusion Policy's 206 human demonstrations, each followed by 100 replays from the same start with growing action
noise, so about a third of the episodes end with the block away from its target pose. The first episode of each group
of 101 matches its demonstration in [LeRobot's copy](https://huggingface.co/datasets/lerobot/pusht) within 0.001 px.
The LeWM paper describes 20,000 episodes averaging 196 steps, which is not this file: its episodes average 125 steps,
as the demonstrations do. Replaying an episode's actions in `pusht.py` reproduces every coordinate of its stored
states within 0.001 in 97% of the episodes; in the rest, contacts make the block drift, by at most 1.2 px.

`train.py --help` lists every setting, and `--resume runs/lewm/latest.pt` continues a run exactly. Every 200 steps
`train.py` prints, and appends to `steps.jsonl`, the losses averaged over those steps, the learning rate, the windows
trained per second, and `data_wait`, the share of that time spent waiting for batches. If `data_wait` isn't near 0,
data loading is the bottleneck: raise `--num-workers`. Each epoch appends its mean training and validation losses to
`metrics.jsonl` and saves `epoch_NN.pt`, the weights and what planning needs (72 MB); `latest.pt` adds
the optimizer's state for `--resume`.

`--held-out-episodes-path` takes a `train.py` checkpoint and plans only episodes that start in the demonstrations its
run held out. `eval.py` writes `eval_<checkpoint>_seed<seed>.json` next to the checkpoint
(`eval_<checkpoint>_held_out_seed<seed>.json` with `--held-out-episodes-path`), with each episode's outcome and
whether the checkpoint never trained on its demonstration. For Results, each `eval.py` line above ran four times,
with `--seed` 42, 43, 44 and 45.

## Status

- Trained once with each block: 10 epochs, 141K steps at batch 128, 8 to 9 h each on one RTX PRO 5000 Blackwell
  rented on vast.ai, about $15 for both. That is about 600 windows/s, or 24 TFLOP/s: the step is limited by kernel
  launches (the predictor sees 3 tokens per sample) and at times by data loading, not by the GPU's arithmetic.
- Their `metrics.jsonl` logs a validation SIGReg near 3.4, against 0.08 in training. That is an artifact, fixed
  since: validation read the file in order, so each batch held windows of only one or two replays, too alike to look
  Gaussian. The official weights score 3.5 that way too, and 0.24 on shuffled batches.
- Next: more training seeds, to tell whether the two blocks differ at all; faster steps (CUDA graphs or
  `torch.compile`, and uint8 batches normalized on the GPU).
