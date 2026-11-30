import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn

import eval as planning
from datasets.hdf5 import HDF5Dataset
from eval import EvalConfig, evaluate, load_checkpoint, rollout, sample_episodes
from pusht import PushT
from train import Config, build_model, run


def tiny_model(seed=0):
    torch.manual_seed(seed)
    config = Config(
        image_size=32,
        patch_size=8,
        model_dim=12,
        encoder_depth=1,
        encoder_heads=3,
        predictor_depth=1,
        predictor_heads=2,
        head_dim=6,
        mlp_dim=24,
        proj_hidden_dim=24,
        dropout_p=0,
        history_size=3,
        frameskip=2,
    )
    model = build_model(config, action_dim=4)
    for block in model.predictor.blocks:  # open the gates so that actions matter
        nn.init.normal_(block.modulation[-1].weight, std=0.1)
    return model.eval(), config


def make_data(path, lengths, image_size=32):
    """A dataset in the PushT file layout, with states the environment can be set to."""
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    count = int(lengths.sum())
    rng = np.random.default_rng(3)
    states = np.zeros((count, 7), dtype=np.float32)
    states[:, :4] = rng.uniform(100, 400, (count, 4))
    states[:, 4] = rng.uniform(0, 2 * np.pi, count)
    with h5py.File(path, "w") as file:
        file["ep_len"] = lengths
        file["ep_offset"] = offsets
        file["episode_idx"] = np.repeat(np.arange(len(lengths)), lengths)
        file["step_idx"] = np.concatenate([np.arange(length) for length in lengths])
        file["state"] = states
        file["pixels"] = rng.integers(0, 256, (count, image_size, image_size, 3), dtype=np.uint8)
        file["action"] = rng.normal(0, 0.2, (count, 2)).astype(np.float32)


class ConversionTests(unittest.TestCase):
    """The planner must see frames and unpack action blocks exactly as training packed them."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "data.h5"
        make_data(self.path, np.array([12]))
        self.dataset = HDF5Dataset(self.path, episode_ids=[0], num_frames=4, frameskip=2)

    def tearDown(self):
        self.dataset.close()
        self.temp.cleanup()

    def test_frames_are_encoded_as_in_training(self):
        model, _ = tiny_model()
        with h5py.File(self.path, "r") as file:
            frames = file["pixels"][0:8:2]  # the dataset's first window: 4 frames, 2 steps apart
        with torch.no_grad():
            expected = model.encode(self.dataset[0]["image"][None])[0]
            torch.testing.assert_close(planning.encode_frames(model, frames, torch.device("cpu")), expected)

    def test_action_blocks_unpack_into_the_dataset_actions(self):
        action_stats = self.dataset.action_mean, self.dataset.action_std
        with h5py.File(self.path, "r") as file:
            expected = file["action"][0:8]  # the 8 steps the first window's 4 blocks cover
        actions = planning.to_env_actions(self.dataset[0]["action"], action_stats)
        np.testing.assert_allclose(actions, expected, rtol=1e-5, atol=1e-6)


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.model, self.config = tiny_model()
        self.emb = torch.randn(4, 12)
        self.actions = torch.randn(4, 5, 4)

    def test_horizon_one_is_a_single_prediction(self):
        expected = self.model.predict(self.emb[:, None], self.actions[:, :1])
        torch.testing.assert_close(rollout(self.model, self.emb, self.actions[:, :1], 3), expected)

    def test_history_one_is_a_recurrence(self):
        frame, expected = self.emb, []
        for t in range(5):
            frame = self.model.predict(frame[:, None], self.actions[:, t:t + 1])[:, 0]
            expected.append(frame)
        torch.testing.assert_close(rollout(self.model, self.emb, self.actions, 1), torch.stack(expected, dim=1))

    def test_each_step_sees_the_last_three_frames_and_their_actions(self):
        predicted = rollout(self.model, self.emb, self.actions, 3)
        frames = torch.cat([self.emb[:, None], predicted], dim=1)
        for t in range(5):
            first = max(0, t - 2)
            expected = self.model.predict(frames[:, first:t + 1], self.actions[:, first:t + 1])[:, -1]
            torch.testing.assert_close(predicted[:, t], expected)
            # one frame of context less would change the prediction
            if t > 0:
                with_less = self.model.predict(frames[:, first + 1:t + 1], self.actions[:, first + 1:t + 1])[:, -1]
                self.assertFalse(torch.allclose(predicted[:, t], with_less))

    def test_predictions_depend_only_on_earlier_actions(self):
        predicted = rollout(self.model, self.emb, self.actions, 3)
        for t in range(5):
            actions = self.actions.clone()
            actions[:, t] += 1
            changed = rollout(self.model, self.emb, actions, 3)
            torch.testing.assert_close(changed[:, :t], predicted[:, :t], rtol=0, atol=0)
            self.assertFalse(torch.allclose(changed[:, t], predicted[:, t]))


class Integrator:
    """A stand-in world model with a known rollout: every action block is added to the embedding."""

    def encode(self, images):
        return torch.zeros(*images.shape[:2], 4)

    def predict(self, emb, actions):
        return emb + actions


class PlanTests(unittest.TestCase):
    goal = torch.tensor([0.5, -1.0, 2.0, 1.5])
    action_stats = (torch.tensor([0.1, -0.2]), torch.tensor([0.5, 2.0]))

    def plan(self, seed, **overrides):
        config = EvalConfig(horizon=5, device="cpu", **overrides)
        train_config = Config(history_size=3, frameskip=2)  # blocks of 2 steps x 2 numbers: the Integrator's 4
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        generator = torch.Generator().manual_seed(seed)
        return planning.plan(Integrator(), frame, self.goal, self.action_stats, config, train_config, generator, torch.device("cpu"))

    def test_finds_actions_that_reach_the_goal_of_a_known_model(self):
        actions = torch.from_numpy(self.plan(seed=0))
        self.assertEqual(actions.shape, (10, 2))
        normalized = (actions - self.action_stats[0]) / self.action_stats[1]
        # the Integrator's final embedding is the sum of the normalized action blocks
        torch.testing.assert_close(normalized.reshape(5, 4).sum(dim=0), self.goal, atol=0.05, rtol=0)

    def test_candidates_are_upstreams_draws_and_the_seed_fixes_the_plan(self):
        seen = []

        def recording_rollout(model, emb, actions, history_size):
            seen.append(actions.clone())
            return rollout(model, emb, actions, history_size)

        with patch.object(planning, "rollout", side_effect=recording_rollout):
            plans = [self.plan(seed, num_samples=16, num_iterations=3, num_elites=4) for seed in (0, 0, 1)]
        # Replays the first plan. The order of the random draws matters: it is what keeps episodes identical to upstream's.
        generator = torch.Generator().manual_seed(0)
        mean, std = torch.zeros(5, 4), torch.ones(5, 4)
        for candidates in seen[:3]:
            expected = torch.randn(16, 5, 4, generator=generator) * std + mean
            expected[0] = mean
            torch.testing.assert_close(candidates, expected)
            cost = (candidates.sum(dim=1) - self.goal).square().sum(dim=-1)
            elites = candidates[cost.topk(4, largest=False).indices]
            mean, std = elites.mean(dim=0), elites.std(dim=0)
        np.testing.assert_array_equal(plans[0], plans[1])
        self.assertFalse(np.array_equal(plans[0], plans[2]))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "data.h5"
        self.lengths = np.array([40, 30, 26, 10], dtype=np.int32)
        make_data(self.path, self.lengths)
        self.model, self.train_config = tiny_model()
        self.action_stats = (torch.zeros(2), torch.full((2,), 0.2))

    def tearDown(self):
        self.temp.cleanup()

    def config(self, **overrides):
        options = dict(
            dataset_path=str(self.path),
            num_episodes=2,
            goal_offset=25,
            budget=4,
            horizon=1,
            num_samples=8,
            num_iterations=2,
            num_elites=4,
            device="cpu",
        )
        options.update(overrides)
        return EvalConfig(**options)

    def episodes(self, config, seed=42):
        episode_ids, start_steps = sample_episodes(self.path, config.num_episodes, config.goal_offset, seed)
        with h5py.File(self.path, "r") as file:
            return [
                planning.load_episode(file, episode_id, start_step, config.goal_offset)
                for episode_id, start_step in zip(episode_ids, start_steps)
            ]

    def test_sample_episodes_keeps_the_goal_inside_the_episode(self):
        for seed in range(20):
            episode_ids, start_steps = sample_episodes(self.path, 5, 25, seed)
            self.assertEqual(len(set(zip(episode_ids.tolist(), start_steps.tolist()))), 5)
            np.testing.assert_array_less(start_steps + 25, self.lengths[episode_ids])
            self.assertNotIn(3, episode_ids)  # too short
        np.testing.assert_array_equal(sample_episodes(self.path, 5, 25, 1)[1], sample_episodes(self.path, 5, 25, 1)[1])

    def test_load_episode(self):
        with h5py.File(self.path, "r") as file:
            episode = planning.load_episode(file, 1, 3, 25)
            np.testing.assert_array_equal(episode["start_state"], file["state"][43])
            np.testing.assert_array_equal(episode["start_frame"], file["pixels"][43])
            np.testing.assert_array_equal(episode["goal_state"], file["state"][68])
            np.testing.assert_array_equal(episode["goal_frame"], file["pixels"][68])

    def test_replans_when_the_plan_runs_out_and_freezes_finished_episodes(self):
        config = self.config()
        episodes = self.episodes(config)
        with patch.object(planning, "plan", wraps=planning.plan) as plan:
            success = evaluate(self.model, self.train_config, self.action_stats, config, episodes)
        self.assertEqual(success.shape, (2,))
        self.assertEqual(success.dtype, bool)
        self.assertEqual(plan.call_count, 2 * 2)  # budget 4 / plan length 2, for each episode
        with patch.object(PushT, "is_success", return_value=True), patch.object(planning, "plan", wraps=planning.plan) as plan:
            success = evaluate(self.model, self.train_config, self.action_stats, config, episodes)
        self.assertTrue(success.all())
        self.assertEqual(plan.call_count, 2)

    def test_plans_from_the_dataset_start_frame_then_from_a_render_of_where_the_plan_led(self):
        config = self.config()  # plans of 2 steps: at steps 0 and 2
        episodes = self.episodes(config)
        fixed_plan = np.array([[0.3, 0.0], [0.3, 0.0]], dtype=np.float32)
        with (
            patch.object(planning, "plan", return_value=fixed_plan) as plan,
            patch.object(PushT, "is_success", return_value=False),
        ):
            evaluate(self.model, self.train_config, self.action_stats, config, episodes)
        frames = [call.args[1] for call in plan.call_args_list]  # both episodes at step 0, then both at step 2
        for idx, episode in enumerate(episodes):
            np.testing.assert_array_equal(frames[idx], episode["start_frame"])
            env = PushT(self.train_config.image_size)
            env.set_state(episode["start_state"])
            for action in fixed_plan:
                env.step(action)
            np.testing.assert_array_equal(frames[2 + idx], env.render())

    def test_same_seed_same_result(self):
        config = self.config(budget=2)
        episodes = self.episodes(config)
        plans, original_plan = [], planning.plan
        with patch.object(planning, "plan", side_effect=lambda *args: plans.append(original_plan(*args)) or plans[-1]):
            evaluate(self.model, self.train_config, self.action_stats, config, episodes)
            evaluate(self.model, self.train_config, self.action_stats, config, episodes)
        np.testing.assert_array_equal(plans[0], plans[2])
        np.testing.assert_array_equal(plans[1], plans[3])
        self.assertFalse(np.array_equal(plans[0], plans[1]))
        self.assertEqual(plans[0].shape, (2, 2))

    @patch("torch.cuda.is_available", return_value=False)
    def test_load_checkpoint_from_train_py(self, _cuda_available):
        train_config = replace(
            self.train_config,
            dataset_path=str(self.path),
            output_dir=str(self.root / "run"),
            epochs=1,
            batch_size=2,
            num_workers=0,
            max_batches=1,
            num_proj=8,
            knots=5,
        )
        trained = run(train_config).eval()
        weights_path = self.root / "run" / "epoch_01.pt"
        model, loaded_config, action_stats, val_ep_ids = load_checkpoint(EvalConfig(checkpoint=str(weights_path)))
        latest = torch.load(self.root / "run" / "latest.pt", weights_only=True)
        self.assertEqual(loaded_config, train_config)
        self.assertFalse(model.training)
        torch.testing.assert_close(action_stats, latest["action_stats"], rtol=0, atol=0)
        self.assertEqual(val_ep_ids, latest["val_ep_ids"])
        images, actions = torch.randn(1, 4, 3, 32, 32), torch.randn(1, 4, 4)
        with torch.no_grad():
            torch.testing.assert_close(model(images, actions)["pred"], trained(images, actions)["pred"])

    def test_results_mark_episodes_from_held_out_demonstrations(self):
        checkpoint = dict(
            model=self.model.state_dict(),
            config=self.train_config.__dict__,
            action_stats=self.action_stats,
            val_ep_ids=[1],
        )
        torch.save(checkpoint, self.root / "epoch_03.pt")
        options = dict(
            checkpoint=self.root / "epoch_03.pt",
            dataset_path=self.path,
            num_episodes=6,
            budget=2,
            horizon=1,
            num_samples=8,
            num_iterations=2,
            num_elites=4,
            device="cpu",
        )
        argv = ["eval.py"] + [f"--{name.replace('_', '-')}={value}" for name, value in options.items()]
        with patch("sys.argv", argv):
            planning.main()
        # named after the checkpoint and the seed, so evaluating another epoch or seed doesn't overwrite it
        results = json.loads((self.root / "eval_epoch_03_seed42.json").read_text())
        self.assertEqual(results["held_out"], [episode == 1 for episode in results["episodes"]])
        self.assertEqual(set(results["held_out"]), {True, False})

    def test_held_out_episodes_path_draws_every_episode_from_the_demonstrations_a_run_held_out(self):
        for stem, val_ep_ids in (("epoch_03", [1]), ("epoch_04", [0])):
            checkpoint = dict(
                model=self.model.state_dict(),
                config=self.train_config.__dict__,
                action_stats=self.action_stats,
                val_ep_ids=val_ep_ids,
            )
            torch.save(checkpoint, self.root / f"{stem}.pt")
        options = dict(
            held_out_episodes_path=self.root / "epoch_03.pt",
            dataset_path=self.path,
            num_episodes=4,  # all the starts of episode 1 that upstream's sampling can draw
            budget=2,
            horizon=1,
            num_samples=8,
            num_iterations=2,
            num_elites=4,
            device="cpu",
        )
        argv = ["eval.py"] + [f"--{name.replace('_', '-')}={value}" for name, value in options.items()]
        # that run's own model, then one that trained on episode 1, as the official weights trained on everything
        for stem, held_out in (("epoch_03", True), ("epoch_04", False)):
            with patch("sys.argv", argv + [f"--checkpoint={self.root / stem}.pt"]):
                planning.main()
            # a file of its own, so it doesn't overwrite the evaluation on upstream's episodes
            results = json.loads((self.root / f"eval_{stem}_held_out_seed42.json").read_text())
            self.assertEqual(results["episodes"], [1, 1, 1, 1])
            self.assertEqual(results["held_out"], [held_out] * 4)


if __name__ == "__main__":
    unittest.main()
