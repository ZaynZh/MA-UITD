"""Optional regression check with local paper data and archived runs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mauitd_wz.data import load_data, tensor_data, train_validation_source_trials
from mauitd_wz.model import WZITD, load_checkpoint
from mauitd_wz.plots import predictions
from mauitd_wz.train import PAIRS


def fingerprint(items):
    digest = hashlib.sha256()
    for name, tensor in items:
        array = tensor.detach().numpy()
        for value in (name, array.dtype, array.shape):
            digest.update(str(value).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def verify(pair, datasets, archive):
    run, = archive.glob(f"{pair}_smooth5_dt2_*_negexpert_exact_100k")
    config = json.loads((run / "config.json").read_text())
    path = datasets / f"{pair}_smooth5_dt2.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == config["dataset_sha256"]
    data = load_data(path)
    groups, rows = train_validation_source_trials(data)
    assert {k: v.tolist() for k, v in groups.items()} == json.loads((run / "splits.json").read_text())
    with np.load(run / "training_expert_action_pool.npz") as pool:
        for i in (1, 2):
            np.testing.assert_array_equal(data[f"a{i}"][rows["training"]], pool[f"agent{i}_actions"])
    torch.manual_seed(0)
    m = WZITD(data["action_low"], data["action_high"])
    for key, items in [("phi", m.phi.state_dict().items()), ("psi", m.successors.state_dict().items()),
                       ("weights", [("w", m.weights)])]:
        assert fingerprint(items) == config[f"initial_{key}_fingerprint"], (pair, key)
    model = load_checkpoint(run / "model.pt")
    values = predictions(model, tensor_data(data, "cpu"))
    with np.load(run / "reward_diagnostics/all_data_values.npz") as saved:
        actual = values["learned_reward"][saved["source_rows"]]
        expected = saved["learned_reward"]
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
        print(pair, "max absolute reward difference", np.abs(actual - expected).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for pair in PAIRS:
        verify(pair, args.datasets, args.archive)
