import unittest
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from pusht import DT, PushT


DATASET = Path(__file__).parents[1] / "data" / "pusht_expert_train.h5"
# Recorded with the pusht.py whose eval matched upstream's on every episode. To change the drawing on purpose, save
# the new frame of test_render_matches_recorded_frame with np.savez_compressed(FRAME, frame=frame).
FRAME = Path(__file__).parent / "fixtures" / "pusht_frame.npz"
LIGHT_GREEN = (144, 238, 144)
LIGHT_ROYAL_BLUE = (78, 126, 255)  # RoyalBlue brightened by 1.2, the fill inside the agent's outline


class PushTTests(unittest.TestCase):
    def test_set_state_round_trip(self):
        env = PushT()
        state = np.array([100.0, 120.0, 300.0, 310.0, 1.0, 0.0, 0.0])
        env.set_state(state)
        np.testing.assert_allclose(env.get_state(), state)
        # upstream steps the physics once when setting a state, so a moving agent advances by one DT
        state[5] = 50.0
        env.set_state(state)
        np.testing.assert_allclose(env.get_state()[:2], (100 + 50 * DT, 120))

    def test_step_drives_the_agent_towards_the_target(self):
        env = PushT()
        env.set_state([100.0, 100.0, 400.0, 300.0, 0.0, 0.0, 0.0])
        state = env.step(np.array([0.5, 0.0], dtype=np.float32))  # target: 50 px to the right
        self.assertGreater(state[0], 105)  # the PD controller covers about 30% of the way in one step
        self.assertLess(state[0], 150)
        self.assertEqual(state[1], 100)
        np.testing.assert_array_equal(state[2:5], (400, 300, 0))
        for _ in range(9):
            state = env.step(np.zeros(2, dtype=np.float32))
        settled = env.step(np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(settled[:2], state[:2], atol=1e-3)
        np.testing.assert_allclose(settled[5:], 0, atol=1e-6)

    def test_pushing_moves_the_block_and_it_stops_when_released(self):
        env = PushT()
        env.set_state([150.0, 115.0, 250.0, 100.0, 0.0, 0.0, 0.0])
        for _ in range(5):
            state = env.step(np.array([0.5, 0.0], dtype=np.float32))
        self.assertGreater(state[2], 300)
        self.assertGreater(state[4], 0.1)  # pushed above its centre of gravity, the T also turns
        released = env.step(np.array([-0.5, 0.0], dtype=np.float32))[2:5].copy()
        for _ in range(5):
            state = env.step(np.array([-0.5, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(state[2:5], released)  # damping 0: no velocity carries over

    @unittest.skipUnless(DATASET.is_file(), "needs data/pusht_expert_train.h5")
    def test_replaying_an_episode_reproduces_its_states(self):
        with h5py.File(DATASET, "r") as file:
            for episode in (8584, 7692):  # two episodes with a lot of pushing; in 7692 the T's angle wraps past 2pi
                start = int(file["ep_offset"][episode])
                stop = start + int(file["ep_len"][episode])
                states, actions = file["state"][start:stop], file["action"][start:stop]
                env = PushT()
                env.set_state(states[0])
                replayed = [env.step(action) for action in actions[:-1]]
                # The dataset was made with this simulator: the replay stays within 3e-4 of its float32 states.
                np.testing.assert_allclose(replayed, states[1:], rtol=0, atol=1e-3)

    def test_success_criterion(self):
        goal = np.array([100.0, 100.0, 200.0, 200.0, 0.1, 0.0, 0.0], dtype=np.float32)
        self.assertTrue(PushT.is_success(goal, goal.astype(np.float64)))
        self.assertTrue(PushT.is_success(goal, goal + np.array([10, 10, 10, 9, 0, 0, 0])))
        self.assertFalse(PushT.is_success(goal, goal + np.array([10, 10, 10, 11, 0, 0, 0])))
        self.assertTrue(PushT.is_success(goal, goal + np.array([0, 0, 0, 0, 0.34, 0, 0])))
        self.assertFalse(PushT.is_success(goal, goal + np.array([0, 0, 0, 0, 0.36, 0, 0])))
        # angles wrap around
        wrapped = goal.copy()
        wrapped[4] = 2 * np.pi - 0.1
        self.assertTrue(PushT.is_success(goal, wrapped))
        # velocities do not count
        self.assertTrue(PushT.is_success(goal, goal + np.array([0, 0, 0, 0, 0, 100, 100])))

    def test_render_layout(self):
        env = PushT()
        image = env.render()
        self.assertEqual(image.shape, (224, 224, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(tuple(image[0, 0]), (255, 255, 255))
        scale = 224 / 512
        agent_row, agent_col = round(400 * scale), round(256 * scale)
        self.assertEqual(tuple(image[agent_row, agent_col]), LIGHT_ROYAL_BLUE)
        # the goal T's stem centre, local (0, 75) rotated by 45 degrees about (256, 256)
        goal_row, goal_col = round((256 + 75 * np.cos(np.pi / 4)) * scale), round((256 - 75 * np.sin(np.pi / 4)) * scale)
        self.assertEqual(tuple(image[goal_row, goal_col]), LIGHT_GREEN)
        self.assertEqual(PushT(image_size=64).render().shape, (64, 64, 3))

    def test_render_matches_recorded_frame(self):
        # The T tilted and pushed along its crossbar: walls, target, both outlines and a contact mark in one frame.
        env = PushT()
        env.set_state([180.0, 276.0, 256.0, 300.0, 0.5, 0.0, 0.0])
        for _ in range(2):
            env.step(np.array([0.44, 0.24], dtype=np.float32))
        np.testing.assert_array_equal(env.render(), np.load(FRAME)["frame"])

    @unittest.skipUnless(DATASET.is_file(), "needs data/pusht_expert_train.h5")
    def test_render_matches_dataset_frames(self):
        env = PushT()
        with h5py.File(DATASET, "r") as file:
            for row in (0, 125, 500_000):
                env.set_state(file["state"][row])
                difference = np.abs(env.render().astype(int) - file["pixels"][row].astype(int))
                # Edges differ (sub-pixel positions, and the agent moved by one DT in set_state), and coloured areas by
                # a few levels, as the dataset's frames are noisy there.
                self.assertLess(difference.mean(), 1.0)
                self.assertGreater((difference.max(axis=-1) == 0).mean(), 0.8)


if __name__ == "__main__":
    unittest.main()
