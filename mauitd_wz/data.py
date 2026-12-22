"""Two-agent position transitions, optional WZ v3 poses and whole-trial splits."""
from pathlib import Path

import numpy as np
import torch

POSITIONS = ("s1", "s2", "next_s1", "next_s2")
REQUIRED = (*POSITIONS, "episode_id", "step_id", "terminated", "truncated")


def load_data(path: str | Path) -> dict:
    """Accept normalized XY or WZ v3 input, preserving physical agent order."""
    with np.load(path, allow_pickle=False) as source:
        missing = sorted(set(REQUIRED) - set(source.files))
        if missing:
            raise ValueError(f"Dataset missing keys: {missing}")
        keys = (*REQUIRED, "source_trial_no", "done", "a1", "a2", "action_low",
                "action_high", "dynamics_model", "boundary_policy")
        data = {key: source[key] for key in keys if key in source.files}
    if data["s1"].ndim != 2 or data["s1"].shape[1] not in (2, 3):
        raise ValueError("Expected [N,2] positions or [N,3] WZ poses")
    wz = data["s1"].shape[1] == 3
    n = len(data["s1"])
    if n == 0:
        raise ValueError("Empty dataset")
    for name in POSITIONS:
        value = data[name]
        if (value.shape != data["s1"].shape or value.dtype.kind not in "fiu"
                or not np.isfinite(value).all()):
            raise ValueError(f"{name} must be finite and match s1")
        if np.any((value[:, :2] < 0) | (value[:, :2] > 1)):
            raise ValueError(f"Normalize {name} XY coordinates to [0,1]")
    if wz and "source_trial_no" not in data:
        raise ValueError("WZ fragments need source_trial_no")
    data.setdefault("source_trial_no", data["episode_id"])
    validate_boundaries(data, n)
    if wz:
        validate_wz(data)
    return project_positions(data, wz)


def validate_wz(data):
    for key in ("a1", "a2", "action_low", "action_high", "done"):
        if key not in data:
            raise ValueError(f"WZ input missing {key}")
    for key in ("a1", "a2"):
        if data[key].shape != data["s1"].shape or not np.isfinite(data[key]).all():
            raise ValueError(f"{key} must be finite [N,3]")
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
    check_dynamics(data)


def validate_boundaries(data, n):
    for key in ("episode_id", "step_id", "source_trial_no"):
        if data[key].shape != (n,) or data[key].dtype.kind not in "iu":
            raise ValueError(f"{key} must be integer [N]")
    for key in ("terminated", "truncated", "done"):
        if key in data:
            if data[key].shape != (n,) or not np.isin(data[key], [0, 1]).all():
                raise ValueError(f"{key} must be binary [N]")
            data[key] = data[key].astype(bool)
    done = data["terminated"] | data["truncated"]
    if np.any(data["terminated"] & data["truncated"]) or not np.array_equal(data.get("done", done), done):
        raise ValueError("Invalid terminated/truncated/done flags")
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


def check_dynamics(data):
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


def project_positions(source, wz):
    """Express each recorded transition as a 2D displacement."""
    data = dict(source)
    for agent in (1, 2):
        state = np.asarray(source[f"s{agent}"][:, :2], dtype=np.float32).copy()
        arrival = np.asarray(source[f"next_s{agent}"][:, :2], dtype=np.float32).copy()
        action = arrival - state
        key = f"a{agent}"
        if not wz and key in source and (source[key].shape != action.shape or
                not np.allclose(source[key], action, atol=1e-6, rtol=0)):
            raise ValueError(f"{key} must equal next_s{agent} - s{agent}")
        data[f"s{agent}"], data[f"next_s{agent}"], data[f"a{agent}"] = state, arrival, action
    # Preserve historical WZ scaling. Fit new datasets on training rows only.
    rows = slice(None) if wz else train_validation_source_trials(data)[1]["training"]
    actions = np.concatenate((data["a1"][rows], data["a2"][rows]), axis=0)
    data["action_low"] = actions.min(axis=0)
    data["action_high"] = actions.max(axis=0)
    constant = data["action_high"] == data["action_low"]
    data["action_low"][constant] -= 1
    data["action_high"][constant] += 1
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
