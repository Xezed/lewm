import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.hdf5 import HDF5Dataset, IMAGENET_MEAN, IMAGENET_STD
from losses import SIGReg
from train import Config, build_loaders, build_model, build_scheduler, main, run, run_epoch, split_episodes, validate


DATASET = Path(__file__).parents[1] / 'data' / 'pusht_expert_train.h5'


def make_data(path):
    lengths = np.array([10, 12, 9, 3], dtype=np.int32)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    count = int(lengths.sum())
    rng = np.random.default_rng(7)
    with h5py.File(path, 'w') as file:
        file['ep_len'] = lengths
        file['ep_offset'] = offsets
        file['pixels'] = rng.integers(0, 256, (count, 8, 8, 3), dtype=np.uint8)
        file['action'] = np.stack((np.arange(count), np.arange(count) * 2), axis=1).astype(np.float32)
        states = rng.normal(size=(count, 7)).astype(np.float32)
        states[offsets[2]] = states[offsets[0]]  # episodes 0 and 2 replay one demonstration
        file['state'] = states


def no_regularizer(embeddings):
    return embeddings.new_zeros(())


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / 'data.h5'
        make_data(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, output='run'):
        return Config(
            dataset_path=str(self.path), 
            output_dir=str(self.root / output),
            epochs=2, 
            batch_size=2, 
            num_workers=0,
            history_size=2, 
            num_preds=1, 
            frameskip=2, 
            image_size=8, 
            patch_size=4,
            model_dim=12, 
            encoder_depth=1, 
            encoder_heads=3, 
            predictor_depth=1,
            predictor_heads=2, 
            head_dim=6, 
            mlp_dim=24, 
            proj_hidden_dim=24,
            num_proj=8, 
            knots=5, 
            max_batches=2,
        )

    def test_sequence_boundaries_and_action_order(self):
        action_stats = (torch.zeros(2), torch.ones(2))
        dataset = HDF5Dataset(
            self.path, 
            episode_ids=[0, 1, 2], 
            num_frames=3,
            frameskip=2, 
            action_stats=action_stats,
        )
        self.addCleanup(dataset.close)
        self.assertEqual(len(dataset), 5 + 7 + 4)
        mean = torch.tensor(IMAGENET_MEAN)[None, :, None, None]
        std = torch.tensor(IMAGENET_STD)[None, :, None, None]
        with h5py.File(self.path) as file:
            for idx, start in ((0, 0), (4, 4), (5, 10), (11, 16), (12, 22), (15, 25)):
                sample = dataset[idx]
                self.assertEqual(set(sample), {'image', 'action'})
                expected = torch.from_numpy(file['action'][start:start + 6]).reshape(3, 4)
                torch.testing.assert_close(sample['action'], expected)
                expected_image = torch.from_numpy(file['pixels'][start:start + 6:2]).permute(0, 3, 1, 2).float() / 255
                torch.testing.assert_close(sample['image'], (expected_image - mean) / std)

    def test_episode_exactly_fits_one_window(self):
        dataset = HDF5Dataset(
            self.path,
            episode_ids=[3],
            num_frames=3,
            frameskip=1,
            action_stats=(torch.zeros(2), torch.ones(2)),
        )
        self.addCleanup(dataset.close)
        self.assertEqual(len(dataset), 1)
        with h5py.File(self.path) as file:
            expected = torch.from_numpy(file['action'][31:34])
        torch.testing.assert_close(dataset[0]['action'], expected)

    def test_action_stats_use_training_episodes_only(self):
        with h5py.File(self.path, 'a') as file:
            file['action'][10:] = 10000  # every episode after the first
        train_set = HDF5Dataset(self.path, [0], num_frames=3, frameskip=2)
        val_set = HDF5Dataset(
            self.path, 
            [1], 
            num_frames=3,
            frameskip=2,
            action_stats=(train_set.action_mean, train_set.action_std),
        )
        self.addCleanup(train_set.close)
        self.addCleanup(val_set.close)
        expected = torch.stack((torch.arange(10), torch.arange(10) * 2), dim=1).float()
        torch.testing.assert_close(train_set.action_mean, expected.mean(0))
        torch.testing.assert_close(train_set.action_std, expected.std(0))
        self.assertIs(val_set.action_mean, train_set.action_mean)
        self.assertIs(val_set.action_std, train_set.action_std)

    def test_episode_split_is_disjoint(self):
        train, val = build_loaders(self.config())
        self.addCleanup(train.dataset.close)
        self.addCleanup(val.dataset.close)
        self.assertFalse(set(train.dataset.episode_ids) & set(val.dataset.episode_ids))
        self.assertEqual(set(train.dataset.episode_ids) | set(val.dataset.episode_ids), {0, 1, 2})
        batch = next(iter(train))
        self.assertEqual(batch['image'].shape, (2, 3, 3, 8, 8))
        self.assertEqual(batch['action'].shape, (2, 3, 4))

    def test_split_keeps_the_replays_of_a_demonstration_together(self):
        config = self.config()
        config.frameskip = 3  # windows span 9 frames: episode 2 fits exactly one, episode 3 none
        val_sets = set()
        for seed in range(10):
            torch.manual_seed(seed)
            train_ep_ids, val_ep_ids = split_episodes(config)
            self.assertEqual(sorted(train_ep_ids + val_ep_ids), [0, 1, 2])
            val_sets.add(frozenset(val_ep_ids))
        # Episodes 0 and 2 share a start state, so they always land on the same side; the seed picks the side.
        self.assertEqual(val_sets, {frozenset({0, 2}), frozenset({1})})

    @unittest.skipUnless(DATASET.is_file(), 'needs data/pusht_expert_train.h5')
    def test_pusht_validation_is_whole_blocks_of_replays(self):
        torch.manual_seed(0)
        train_ep_ids, val_ep_ids = split_episodes(Config(dataset_path=str(DATASET)))
        self.assertEqual(sorted(train_ep_ids + val_ep_ids), list(range(18685)))
        # The file stores each demonstration's 101 episodes consecutively: validation must take 19 such blocks whole.
        val_blocks = sorted({episode // 101 for episode in val_ep_ids})
        self.assertEqual(len(val_blocks), 19)
        self.assertEqual(sorted(val_ep_ids), [101 * block + replay for block in val_blocks for replay in range(101)])

    def test_both_loaders_drop_incomplete_batches(self):
        config = self.config()
        checkpoint = dict(
            train_ep_ids=[0, 2], 
            val_ep_ids=[1],
            action_stats=(torch.zeros(2), torch.ones(2)),
        )
        train, val = build_loaders(config, checkpoint)
        for loader in (train, val):
            self.addCleanup(loader.dataset.close)
            self.assertEqual(len(loader.dataset) % config.batch_size, 1)
            batches = list(loader)
            self.assertEqual(len(batches), len(loader.dataset) // config.batch_size)
            for batch in batches:
                self.assertEqual(batch['image'].shape[0], config.batch_size)
                self.assertEqual(batch['action'].shape[0], config.batch_size)

    def test_spawned_worker_after_parent_reads_sample(self):
        config = self.config()
        config.num_workers = 1
        train, val = build_loaders(config)
        self.addCleanup(train.dataset.close)
        self.addCleanup(val.dataset.close)
        windows = [val.dataset[index] for index in range(len(val.dataset))]  # opens the HDF5 file in this process
        batch = next(iter(val))
        # The loader shuffles, so find the window by its actions, which differ for every window of the synthetic data.
        matches = [window for window in windows if torch.equal(window['action'], batch['action'][0])]
        self.assertEqual(len(matches), 1)
        torch.testing.assert_close(batch['image'][0], matches[0]['image'])

    def test_warmup_cosine_schedule(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1)
        scheduler = build_scheduler(optimizer, total_steps=10, warmup_fraction=0.2)
        rates = []
        for _ in range(10):
            rates.append(optimizer.param_groups[0]['lr'])
            optimizer.step()
            scheduler.step()
        self.assertEqual(rates[:3], [0.5, 1.0, 1.0])
        self.assertTrue(all(a >= b for a, b in zip(rates[2:], rates[3:])))
        self.assertEqual(optimizer.param_groups[0]['lr'], 0)

    def test_epoch_metrics_average_actual_processed_batches(self):
        class FixedPredictions(torch.nn.Module):
            def forward(self, images, actions):
                return dict(emb=images, pred=actions)

        config = self.config()
        config.sigreg_weight = 0.5
        samples = [
            dict(image=torch.ones(3, 1), action=torch.full((2, 1), prediction))
            for prediction in (2.0, 2.0, 3.0, 3.0, 4.0, 4.0)
        ]
        loader = DataLoader(samples, batch_size=2, drop_last=True)
        model = FixedPredictions()

        def regularizer(embeddings):
            return embeddings.square().mean()

        # The three batches have prediction losses 1, 4, and 9.
        for limit, expected_pred_loss in ((0, 14 / 3), (2, 2.5)):
            with self.subTest(max_batches=limit):
                config.max_batches = limit
                metrics = run_epoch(model, regularizer, loader, config, torch.device('cpu'))
                self.assertAlmostEqual(metrics['pred_loss'], expected_pred_loss)
                self.assertAlmostEqual(metrics['sigreg_loss'], 0.5)
                self.assertAlmostEqual(metrics['total_loss'], expected_pred_loss + 0.5)

    def test_training_logs_the_mean_of_each_interval(self):
        class ZeroPredictions(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pred = torch.nn.Parameter(torch.zeros(1, 2, 1))

            def forward(self, images, actions):
                # times 0, the gradient is 0 too: the predictions stay 0 and a batch of images k has loss k^2
                return dict(emb=images, pred=0 * self.pred.expand(images.shape[0], -1, -1))

        config = self.config()
        config.max_batches = 0
        config.log_every = 2
        Path(config.output_dir).mkdir()
        model = ZeroPredictions()
        optimizer = torch.optim.SGD(model.parameters(), lr=1)
        scheduler = build_scheduler(optimizer, total_steps=8, warmup_fraction=0)
        loader = [dict(image=torch.full((2, 3, 1), float(k)), action=torch.zeros(2, 3, 1)) for k in (1, 2, 3, 4)]
        for _ in range(2):
            metrics = run_epoch(model, no_regularizer, loader, config, torch.device('cpu'), optimizer, scheduler)
        run_epoch(model, no_regularizer, loader, config, torch.device('cpu'))  # validation logs nothing
        lines = (Path(config.output_dir) / 'steps.jsonl').read_text().splitlines()
        records = [json.loads(line) for line in lines]
        self.assertEqual([record['step'] for record in records], [2, 4, 6, 8])  # counted across epochs
        self.assertEqual([record['pred_loss'] for record in records], [2.5, 12.5, 2.5, 12.5])
        self.assertEqual(metrics['pred_loss'], 7.5)  # the epoch's mean still covers all its batches
        for record in records:
            # the learning rate of the next step
            self.assertAlmostEqual(record['lr'], 0.5 * (1 + math.cos(math.pi * record['step'] / 8)))
            self.assertEqual(record['total_loss'], record['pred_loss'])
            self.assertGreater(record['windows_per_s'], 0)
            self.assertTrue(0 <= record['data_wait'] <= 1)

    def test_training_fits_a_fixed_batch(self):
        config = self.config()
        config.max_batches = 0
        torch.manual_seed(0)
        model = build_model(config, action_dim=4)
        sigreg = SIGReg(config.knots, config.num_proj)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = build_scheduler(optimizer, total_steps=50, warmup_fraction=config.warmup_fraction)
        batch = dict(image=torch.randn(8, 3, 3, 8, 8), action=torch.randn(8, 3, 4))
        epochs = [
            run_epoch(model, sigreg, [batch] * 10, config, torch.device('cpu'), optimizer, scheduler)
            for _ in range(5)
        ]
        self.assertLess(epochs[-1]['pred_loss'], 0.5 * epochs[0]['pred_loss'])
        # one LR step per optimizer step, as upstream does (it ignores its "interval: epoch" setting)
        self.assertEqual(scheduler.last_epoch, 50)

    def test_prediction_target_is_the_next_frame(self):
        class NextFramePredictor(torch.nn.Module):
            def forward(self, images, actions):
                return dict(emb=images, pred=images[:, 1:])

        config = self.config()
        config.max_batches = 0
        frames = torch.arange(3.0).expand(2, 3).unsqueeze(-1)  # frame t embeds to t
        loader = [dict(image=frames, action=torch.zeros(2, 3, 1))]
        metrics = run_epoch(NextFramePredictor(), no_regularizer, loader, config, torch.device('cpu'))
        self.assertEqual(metrics['pred_loss'], 0)

    def test_prediction_loss_trains_the_targets(self):
        class FixedOutputs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Parameter(torch.zeros(1, 3, 1))
                self.pred = torch.nn.Parameter(torch.ones(1, 2, 1))

            def forward(self, images, actions):
                batch_size = images.shape[0]
                return dict(emb=self.emb.expand(batch_size, -1, -1), pred=self.pred.expand(batch_size, -1, -1))

        config = self.config()
        config.max_batches = 0
        model = FixedOutputs()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = build_scheduler(optimizer, total_steps=1, warmup_fraction=0)
        loader = [dict(image=torch.zeros(2, 3, 1), action=torch.zeros(2, 3, 1))]
        run_epoch(model, no_regularizer, loader, config, torch.device('cpu'), optimizer, scheduler)
        self.assertTrue((model.emb[:, 1:] > 0).all())  # targets moved toward the predictions

    def test_gradient_norm_is_clipped(self):
        class Predictions(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pred = torch.nn.Parameter(torch.zeros(1, 2, 1))

            def forward(self, images, actions):
                return dict(emb=images, pred=self.pred.expand(images.shape[0], -1, -1))

        config = self.config()
        config.max_batches = 0
        model = Predictions()
        optimizer = torch.optim.SGD(model.parameters(), lr=1)
        scheduler = build_scheduler(optimizer, total_steps=1, warmup_fraction=0)
        # targets of 100 give a gradient norm of about 141, so one SGD step with
        # lr 1 moves the predictions by exactly the clipped norm.
        loader = [dict(image=torch.full((2, 3, 1), 100.0), action=torch.zeros(2, 3, 1))]
        run_epoch(model, no_regularizer, loader, config, torch.device('cpu'), optimizer, scheduler)
        self.assertAlmostEqual(model.pred.norm().item(), config.grad_clip, places=6)

    @patch('torch.cuda.is_available', return_value=False)
    def test_validation_is_repeatable_and_preserves_cpu_rng(self, _cuda_available):
        config = self.config()
        train_loader, val_loader = build_loaders(config)
        self.addCleanup(train_loader.dataset.close)
        self.addCleanup(val_loader.dataset.close)
        model = build_model(config, train_loader.dataset.action_dim)
        sigreg = SIGReg(config.knots, config.num_proj)
        device = torch.device('cpu')

        def check_evaluation_mode(module, _inputs, output):
            self.assertFalse(module.training)
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(all(value.requires_grad for value in output.values()))

        hook = model.register_forward_hook(check_evaluation_mode)
        self.addCleanup(hook.remove)
        with torch.enable_grad():
            rng_before = torch.get_rng_state().clone()
            first_metrics = validate(model, sigreg, val_loader, config, device)
            self.assertTrue(torch.is_grad_enabled())
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

            # Different surrounding RNG states must not change validation projections.
            torch.rand(11)
            rng_before = torch.get_rng_state().clone()
            second_metrics = validate(model, sigreg, val_loader, config, device)
            self.assertTrue(torch.is_grad_enabled())
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        self.assertEqual(first_metrics, second_metrics)

    @patch('torch.cuda.is_available', return_value=False)
    def test_validation_shuffles_its_windows_the_same_way_every_epoch(self, _cuda_available):
        class RecordsWindows(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.start_rows = []

            def forward(self, images, actions):
                self.start_rows += actions[:, 0, 0].tolist()  # the synthetic actions count the dataset's rows
                return dict(emb=images, pred=images[:, 1:])

        config = self.config()
        config.max_batches = 0
        checkpoint = dict(train_ep_ids=[1], val_ep_ids=[0, 2], action_stats=(torch.zeros(2), torch.ones(2)))
        train_loader, val_loader = build_loaders(config, checkpoint)
        self.addCleanup(train_loader.dataset.close)
        self.addCleanup(val_loader.dataset.close)
        epochs = []
        for _ in range(2):
            model = RecordsWindows()
            validate(model, no_regularizer, val_loader, config, torch.device('cpu'))
            epochs.append(model.start_rows)
            torch.rand(11)  # training moves the RNG between validations
        self.assertEqual(epochs[0], epochs[1])
        # In order, a batch would be consecutive windows of one replay, which SIGReg never finds Gaussian.
        self.assertEqual(len(epochs[0]), 8)
        self.assertNotEqual(epochs[0], [0, 1, 2, 3, 4, 22, 23, 24])
        self.assertTrue(set(epochs[0]) <= {0, 1, 2, 3, 4, 22, 23, 24, 25})

    @patch('torch.cuda.is_available', return_value=False)
    def test_each_epoch_saves_its_weights_for_planning(self, _cuda_available):
        epoch_end_states = []

        def record_weights_then_validate(model, *args):
            epoch_end_states.append({name: value.clone() for name, value in model.state_dict().items()})
            return validate(model, *args)

        with patch('train.validate', side_effect=record_weights_then_validate):
            run(self.config('weights'))

        run_dir = self.root / 'weights'
        latest = torch.load(run_dir / 'latest.pt', weights_only=True)
        self.assertEqual(len(epoch_end_states), 2)
        for epoch, state in enumerate(epoch_end_states, start=1):
            weights = torch.load(run_dir / f'epoch_{epoch:02d}.pt', weights_only=True)
            # what eval.py reads; the optimizer's state stays out
            self.assertEqual(set(weights), {'model', 'config', 'epoch', 'action_stats', 'val_ep_ids'})
            self.assertEqual(weights['epoch'], epoch)
            torch.testing.assert_close(weights['model'], state, rtol=0, atol=0)
            torch.testing.assert_close(weights['action_stats'], latest['action_stats'], rtol=0, atol=0)
            self.assertEqual(weights['val_ep_ids'], latest['val_ep_ids'])

    @patch('torch.cuda.is_available', return_value=False)
    def test_each_epoch_logs_its_validation_losses(self, _cuda_available):
        config = self.config('validation')
        validation_metrics = [
            dict(total_loss=1.0, pred_loss=1.0, sigreg_loss=0.0),
            dict(total_loss=2.0, pred_loss=2.0, sigreg_loss=0.0),
        ]
        with patch('train.validate', side_effect=validation_metrics):
            run(config)
        lines = (Path(config.output_dir) / 'metrics.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(line)['val'] for line in lines], validation_metrics)

    @patch('torch.cuda.is_available', return_value=False)
    def test_cpu_fallback_and_checkpoint_resume(self, _cuda_available):
        model = run(self.config('full'))
        self.assertTrue(all(parameter.device.type == 'cpu' for parameter in model.parameters()))
        calls = 0

        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError('simulated interruption after epoch one')
            return run_epoch(*args, **kwargs)

        with patch('train.run_epoch', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                run(self.config('interrupted'))
        full_dir, interrupted_dir = self.root / 'full', self.root / 'interrupted'
        self.assertEqual(torch.load(interrupted_dir / 'latest.pt', weights_only=True)['epoch'], 1)
        with patch('sys.argv', ['train.py', '--resume', str(interrupted_dir / 'latest.pt')]):
            main()
        full = torch.load(full_dir / 'latest.pt', weights_only=True)
        resumed = torch.load(interrupted_dir / 'latest.pt', weights_only=True)
        self.assertEqual(full['scheduler'], resumed['scheduler'])
        self.assertEqual(full['epoch'], resumed['epoch'])
        self.assertTrue(torch.equal(full['torch_rng'], resumed['torch_rng']))
        torch.testing.assert_close(full['model'], resumed['model'], rtol=0, atol=0)
        metrics = (interrupted_dir / 'metrics.jsonl').read_text()
        self.assertEqual(metrics, (full_dir / 'metrics.jsonl').read_text())
        self.assertEqual([json.loads(line)['epoch'] for line in metrics.splitlines()], [1, 2])

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        'requires CUDA with native bfloat16 support',
    )
    def test_cuda_bf16_training(self):
        cfg = self.config('bf16')
        cfg.epochs = 1
        cfg.max_batches = 1
        model = run(cfg)
        self.assertTrue(all(parameter.device.type == 'cuda' for parameter in model.parameters()))
        checkpoint = torch.load(self.root / 'bf16/latest.pt', map_location='cpu', weights_only=True)
        self.assertEqual(checkpoint['epoch'], 1)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
        self.assertTrue(all(torch.isfinite(value).all() for value in checkpoint['model'].values()))


if __name__ == '__main__':
    unittest.main()
