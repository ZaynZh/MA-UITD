import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mauitd.data import TrajectoryData, build_n_step_windows, split_episodes
from mauitd.model import ActionEncoder
from mauitd.sampling import (
    ExpertActionSampler,
    UniformActionSampler,
    continuous_action_sampler,
)
from mauitd.train import (
    _expected_action_shape,
    _split_seed,
    build_model,
)
from mauitd.trainer import Trainer, TrainingConfig


def reference_config(seed: int) -> dict:
    return {
        "name": "gems_discrete",
        "seed": seed,
        "split_seed": 0,
        "model": {
            "num_agents": 2,
            "reward_input_dim": 4,
            "state_input_dim": 4,
            "feature_dim": 16,
            "shared_encoder_dims": [32, 32],
            "encoder_activation": "relu",
            "phi_hidden_dims": [64, 32],
            "psi_hidden_dims": [128, 64],
            "activation": "leaky_relu",
            "negative_slope": 0.02,
            "dropout": 0.0,
        },
        "action": {"kind": "continuous", "size": 2, "scale": 0.05},
    }


def state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class ContinuousReferenceTests(unittest.TestCase):
    def test_split_seed_defaults_to_legacy_seed(self):
        self.assertEqual(_split_seed({"seed": 7}), 7)
        self.assertEqual(_split_seed({"seed": 7, "split_seed": 0}), 0)
        self.assertEqual(_split_seed({}), 0)

    def test_fixed_split_and_distinct_model_initializations(self):
        episode_id = np.repeat(np.arange(5000), 2)
        split_ids = []
        model_digests = []
        for seed in (0, 1, 2):
            config = reference_config(seed)
            split = split_episodes(episode_id, 4000, 500, 500, _split_seed(config))
            split_ids.append(tuple(
                tuple(np.unique(episode_id[getattr(split, name)]))
                for name in ("training", "validation", "test")
            ))
            torch.manual_seed(seed)
            model_digests.append(state_digest(build_model(config)))

        self.assertEqual(split_ids[0], split_ids[1])
        self.assertEqual(split_ids[0], split_ids[2])
        self.assertEqual(len(set(model_digests)), 3)

    def test_discrete_and_continuous_action_shapes(self):
        continuous = reference_config(0)
        self.assertEqual(_expected_action_shape(continuous), (2, 2))
        discrete = copy.deepcopy(continuous)
        discrete["action"] = {"kind": "discrete", "size": 9}
        self.assertEqual(_expected_action_shape(discrete), (2,))
        invalid = copy.deepcopy(continuous)
        invalid["action"]["kind"] = "hybrid"
        with self.assertRaises(ValueError):
            _expected_action_shape(invalid)

    def test_action_scaling_and_agent_specific_marginal_negatives(self):
        encoder = ActionEncoder("continuous", 2, 0.05)
        encoded = encoder(torch.tensor([[0.05, -0.025]]))
        torch.testing.assert_close(encoded, torch.tensor([[1.0, -0.5]]))

        actions = torch.tensor([
            [[-0.05, -0.04], [0.01, 0.02]],
            [[-0.03, -0.02], [0.03, 0.04]],
            [[-0.01, 0.00], [0.05, -0.05]],
        ])
        samples = ExpertActionSampler(actions).sample(
            12, 16, torch.Generator().manual_seed(3)
        )
        self.assertEqual(samples.shape, (12, 2, 16, 2))
        for agent in range(2):
            allowed = {tuple(row.tolist()) for row in actions[:, agent]}
            observed = {
                tuple(row.tolist()) for row in samples[:, agent].reshape(-1, 2)
            }
            self.assertTrue(observed <= allowed)

    def test_uniform_negatives_cover_raw_bounds_and_normalize_to_unit_box(self):
        scale = torch.tensor([0.05, 0.025])
        sampler = UniformActionSampler(2, scale)
        samples = sampler.sample(256, 16, torch.Generator().manual_seed(7))
        self.assertEqual(samples.shape, (256, 2, 16, 2))
        self.assertTrue(torch.all(samples >= -scale))
        self.assertTrue(torch.all(samples <= scale))
        normalized = samples / scale
        self.assertTrue(torch.all(normalized >= -1))
        self.assertTrue(torch.all(normalized <= 1))
        self.assertLess(float(normalized.mean().abs()), 0.03)

    def test_uniform_and_legacy_marginal_proposals_are_explicit(self):
        actions = torch.zeros(8, 2, 2)
        scale = torch.tensor([0.05, 0.05])
        self.assertIsInstance(
            continuous_action_sampler("uniform", actions, scale),
            UniformActionSampler,
        )
        self.assertIsInstance(
            continuous_action_sampler("expert_marginal", actions, scale),
            ExpertActionSampler,
        )
        with self.assertRaises(ValueError):
            continuous_action_sampler("unknown", actions, scale)

    def test_uniform_training_draws_follow_model_seed(self):
        episodes = np.repeat(np.arange(6), 4)
        steps = np.tile(np.arange(4), 6)
        data = TrajectoryData(
            torch.zeros(24, 4), torch.zeros(24, 4), torch.zeros(24, 2, 2),
            episodes, steps, steps == 3, np.zeros(24, dtype=bool),
        )
        split = split_episodes(episodes, 4, 1, 1, seed=0)
        windows = build_n_step_windows(data, n_step=1, gamma=.99)

        def draws(seed):
            trainer = Trainer(
                build_model(reference_config(seed)), data, split, windows, TrainingConfig(), seed
            )
            self.assertIsInstance(trainer.negative_sampler, UniformActionSampler)
            return (
                trainer._sample(trainer.training_rows, trainer.bc_generator),
                trainer._sample(trainer.td_rows, trainer.td_generator),
                trainer.negative_sampler.sample(8, 4, trainer.negative_generator),
            )

        for first, repeat, other in zip(draws(0), draws(0), draws(1)):
            self.assertTrue(torch.equal(first, repeat))
            self.assertFalse(torch.equal(first, other))

    def test_checkpoint_restores_exact_reference_parameters(self):
        config = reference_config(2)
        torch.manual_seed(2)
        model = build_model(config)
        expected = state_digest(model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model": model.state_dict()}, path)
            torch.manual_seed(0)
            restored = build_model(config)
            restored.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)["model"]
            )
        self.assertEqual(state_digest(restored), expected)


if __name__ == "__main__":
    unittest.main()
