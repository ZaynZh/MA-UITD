import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mauitd_wz.data import transition_next_indices
from mauitd_wz.model import WZITD, load_checkpoint
from mauitd_wz.train import train


class PaperTest(unittest.TestCase):
    def test_shared_features(self):
        model = WZITD([-1., -1.], [1., 1.]).eval()
        p, q = torch.rand(2, 10, 2)
        self.assertIs(model.phi.p1, model.phi.p2)
        torch.testing.assert_close(model.components(p, q).sum(-1), model.rewards(p, q))
        torch.testing.assert_close(model.phi(p, q)[:, :8], model.phi(q, p)[:, 8:16])

    def test_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "tiny.npz"
            out = root / "run"
            state = np.tile([[.3, .3, 0], [.4, .5, 0]], (20, 1)).astype("f")
            arrival = np.tile([[.4, .5, 0], [.6, .4, 0]], (20, 1)).astype("f")
            done = np.arange(40) % 2 == 1
            truncated = np.arange(40) % 4 == 1
            data = dict(s1=state, s2=state, a1=arrival-state, a2=arrival-state,
                        next_s1=arrival, next_s2=arrival, done=done, truncated=truncated,
                        terminated=done & ~truncated, episode_id=np.arange(40)//2,
                        step_id=np.arange(40)%2, source_trial_no=np.arange(40)//4,
                        action_low=[-1]*3, action_high=[1]*3,
                        dynamics_model="body_frame_lateral_periodic_v3",
                        boundary_policy="true_trial_end_terminated_qc_split_truncated_v3")
            self.assertTrue((transition_next_indices(data)[done] == -1).all())
            np.savez(path, **data)
            train(path, out, "cpu", steps=2)
            model = load_checkpoint(out / "best_model.pt")
            p = torch.from_numpy(arrival[:, :2])
            saved = np.load(out / "reward_diagnostics/all_data_values.npz")
            np.testing.assert_allclose(saved["learned_reward"], model.rewards(p, p).detach().numpy())
            self.assertTrue((out / "result.json").exists())
