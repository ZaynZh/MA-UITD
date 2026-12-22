"""WZ v3 validation, neck displacements and whole-trial splits."""
from pathlib import Path

import numpy as np
import torch

REQUIRED = ("s1", "s2", "a1", "a2", "next_s1", "next_s2", "episode_id",
            "step_id", "source_trial_no", "done", "terminated", "truncated",
            "action_low", "action_high")


def validate_dataset(path: str | Path) -> tuple[dict, float]:
    """Validate WZ v3 shape, fragment continuity, flags, and body-frame dynamics."""
    with np.load(path, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    missing = sorted(set(REQUIRED) - set(data))
    if missing:
        raise ValueError(f"WZ dataset missing keys: {missing}")
    n = len(data["s1"])
    if n == 0:
        raise ValueError("Empty WZ dataset")
    for name in ("s1", "s2", "a1", "a2", "next_s1", "next_s2"):
        value = data[name]
        if value.shape != (n, 3) or not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite [N,3]")
    for name in ("episode_id", "step_id", "source_trial_no", "done", "terminated", "truncated"):
        if data[name].shape != (n,):
            raise ValueError(f"{name} must be [N]")
    terminated, truncated, done = (data[key].astype(bool) for key in ("terminated", "truncated", "done"))
    if np.any(terminated & truncated) or not np.array_equal(done, terminated | truncated):
        raise ValueError("Invalid terminated/truncated/done flags")
    low = np.asarray(data["action_low"], dtype=np.float32)
    high = np.asarray(data["action_high"], dtype=np.float32)
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all() or not np.isfinite(high).all() or not np.all(high > low):
        raise ValueError("Invalid 3D action bounds")
    if any(np.any(data[f"a{i}"] < low - 1e-6) or np.any(data[f"a{i}"] > high + 1e-6) for i in (1, 2)):
        raise ValueError("Observed action outside dataset bounds")
    if str(data.get("dynamics_model", "")) != "body_frame_lateral_periodic_v3":
        raise ValueError("Expected WZ v3 body-frame dynamics")
    if str(data.get("boundary_policy", "")) != "true_trial_end_terminated_qc_split_truncated_v3":
        raise ValueError("Expected WZ v3 boundary policy")
    if np.any(data["step_id"] < 0):
        raise ValueError("Negative step ID")

    order = np.lexsort((data["step_id"], data["episode_id"]))
    episode = data["episode_id"][order]
    step = data["step_id"][order]
    trial = data["source_trial_no"][order]
    adjacent = episode[1:] == episode[:-1]
    if np.any(step[1:][adjacent] != step[:-1][adjacent] + 1):
        raise ValueError("Nonconsecutive step IDs within a fragment")
    starts = np.r_[True, ~adjacent]
    ends = np.r_[~adjacent, True]
    if np.any(step[starts] != 0) or not np.all(done[order][ends]) or np.any(done[order][~ends]):
        raise ValueError("Each fragment must start at step 0 and end at its only boundary")
    if np.any(trial[1:][adjacent] != trial[:-1][adjacent]):
        raise ValueError("A fragment crosses source trials")
    for i in (1, 2):
        if adjacent.any() and np.max(np.abs(data[f"next_s{i}"][order[:-1][adjacent]] - data[f"s{i}"][order[1:][adjacent]])) > 2e-6:
            raise ValueError(f"Agent {i} fragment state discontinuity")

    error = 0.0
    for i in (1, 2):
        state, action, arrival = (data[key].astype(np.float64) for key in (f"s{i}", f"a{i}", f"next_s{i}"))
        theta = state[:, 2]
        expected_x = np.clip(state[:, 0] + action[:, 0] * np.cos(theta) - action[:, 1] * np.sin(theta), 0, 1)
        expected_y = np.clip(state[:, 1] + action[:, 0] * np.sin(theta) + action[:, 1] * np.cos(theta), 0, 1)
        expected_theta = (theta + action[:, 2] + np.pi) % (2 * np.pi) - np.pi
        angle_error = (expected_theta - arrival[:, 2] + np.pi) % (2 * np.pi) - np.pi
        error = max(error, float(np.max(np.abs(expected_x - arrival[:, 0]))),
                    float(np.max(np.abs(expected_y - arrival[:, 1]))),
                    float(np.max(np.abs(angle_error))))
    if error > 2e-6:
        raise ValueError(f"WZ body-frame dynamics error {error:.3g}")
    return data, error


def project_neck_point(source: dict) -> dict:
    """Express each recorded transition as an exact 2D neck displacement."""
    data = dict(source)
    for agent in (1, 2):
        state = np.asarray(source[f"s{agent}"][:, :2], dtype=np.float32).copy()
        arrival = np.asarray(source[f"next_s{agent}"][:, :2], dtype=np.float32).copy()
        action = arrival - state
        if not np.isfinite(action).all() or not np.allclose(
                np.clip(state + action, 0, 1), arrival, atol=1e-7, rtol=0):
            raise ValueError("Neck point displacement does not reproduce arrival state")
        data[f"s{agent}"], data[f"next_s{agent}"], data[f"a{agent}"] = state, arrival, action
    actions = np.concatenate((data["a1"], data["a2"]), axis=0)
    data["action_low"] = actions.min(axis=0)
    data["action_high"] = actions.max(axis=0)
    if not np.all(data["action_high"] > data["action_low"]):
        raise ValueError("Degenerate neck displacement bounds")
    data["dynamics_model"] = np.asarray("clipped_neck_point_displacement_v1")
    return data



def train_validation_source_trials(data: dict, seed: int = 0) -> tuple[dict, dict]:
    """Seeded 90/10 trial split with no test set."""
    trials = np.unique(data["source_trial_no"])
    if len(trials) < 10:
        raise ValueError("Need at least ten source trials for a 90/10 split")
    shuffled = np.random.default_rng(seed).permutation(trials)
    boundary = int(.9 * len(trials))
    groups = {"training": shuffled[:boundary], "validation": shuffled[boundary:]}
    rows = {name: np.flatnonzero(np.isin(data["source_trial_no"], ids)) for name, ids in groups.items()}
    if len(np.unique(np.concatenate(list(rows.values())))) != len(data["s1"]):
        raise AssertionError("Training/validation split is incomplete or overlapping")
    return groups, rows


def transition_next_indices(data: dict) -> np.ndarray:
    result = np.full(len(data["episode_id"]), -1, dtype=np.int64)
    order = np.lexsort((data["step_id"], data["episode_id"]))
    current, following = order[:-1], order[1:]
    same = data["episode_id"][current] == data["episode_id"][following]
    result[current[same]] = following[same]
    return result



def tensor_data(data: dict, device: str) -> dict:
    return {name: torch.as_tensor(data[name], device=device) for name in
            ("s1", "s2", "a1", "a2", "next_s1", "next_s2", "terminated")}


def load_data(path):
    source, _ = validate_dataset(path)
    return project_neck_point(source)
