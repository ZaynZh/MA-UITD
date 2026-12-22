"""Train MA-UITD from a single task configuration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn

from .data import build_n_step_windows, load_trajectories, split_episodes
from .model import ActionEncoder, MAUITD
from .trainer import Trainer, TrainingConfig


def build_model(config: dict) -> MAUITD:
    model = config["model"]
    action = config["action"]
    activation = model.get("activation", "silu")
    negative_slope = model.get("negative_slope", 0.01)
    dropout = model.get("dropout", 0.0)

    action_encoder = ActionEncoder(action["kind"], action["size"], action.get("scale", 1.0))
    encoder_dims = model.get("shared_encoder_dims", [])
    state_encoder = None
    encoded_state_dim = model["state_input_dim"]
    if encoder_dims:
        assert model["reward_input_dim"] == model["state_input_dim"]
        encoder_name = model.get("encoder_activation", activation)
        if encoder_name == "relu":
            encoder_activation = nn.ReLU
        elif encoder_name == "silu":
            encoder_activation = nn.SiLU
        elif encoder_name == "elu":
            encoder_activation = nn.ELU
        elif encoder_name == "leaky_relu":
            encoder_activation = lambda: nn.LeakyReLU(negative_slope)
        else:
            raise ValueError(f"Unknown encoder activation: {encoder_name}")
        encoder_hidden, encoded_state_dim = encoder_dims
        state_encoder = nn.Sequential(
            nn.Linear(model["state_input_dim"], encoder_hidden),
            encoder_activation(),
            nn.Linear(encoder_hidden, encoded_state_dim),
            encoder_activation(),
        )

    return MAUITD(
        reward_input_dim=(encoded_state_dim if state_encoder is not None else model["reward_input_dim"]),
        state_input_dim=encoded_state_dim,
        action_encoder=action_encoder,
        feature_dim=model["feature_dim"],
        num_agents=model["num_agents"],
        phi_hidden_dims=model["phi_hidden_dims"],
        psi_hidden_dims=model["psi_hidden_dims"],
        activation=activation,
        dropout=dropout,
        negative_slope=negative_slope,
        state_encoder=state_encoder,
    )


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _tensor_fingerprint(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _parameter_counts(model: MAUITD) -> dict:
    total = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "phi": sum(p.numel() for p in model.reward_features.parameters()),
        "psi_per_agent": [sum(p.numel() for p in net.parameters()) for net in model.successors],
        "w": model.reward_weights.numel(),
        "total": total,
    }


def _episode_ids(data, rows: np.ndarray) -> list[int]:
    return np.unique(data.episode_id[rows]).astype(int).tolist()


def _split_seed(config: dict) -> int:
    """Use an explicit split seed while preserving legacy seed semantics."""

    return int(config.get("split_seed", config.get("seed", 0)))


def _expected_action_shape(config: dict) -> tuple[int, ...]:
    action = config["action"]
    agents = int(config["model"]["num_agents"])
    if action["kind"] == "discrete":
        return (agents,)
    if action["kind"] == "continuous":
        return (agents, int(action["size"]))
    raise ValueError(f"Unknown action kind: {action['kind']}")


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    names = (
        "model.py",
        "losses.py",
        "trainer.py",
        "train.py",
        "data.py",
        "evaluation/diagnostics.py",
        "evaluation/rollouts.py",
        "sampling.py",
    )
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in names
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, help="Override the configured update budget")
    parser.add_argument(
        "--evaluation-episodes", type=int, help="Override the configured rollout count"
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    # Only legacy run directories lack an explicit split seed at evaluation.
    config.setdefault("split_seed", 0)
    config.setdefault("device", "cuda")
    training = TrainingConfig(**config["training"])
    if args.steps is not None:
        if args.steps < 1:
            raise ValueError("--steps must be positive")
        training.steps = args.steps
        training.evaluation_frequency = min(training.evaluation_frequency, args.steps)
    config["training"] = asdict(training)
    if args.evaluation_episodes is not None:
        if args.evaluation_episodes < 1:
            raise ValueError("--evaluation-episodes must be positive")
        config["evaluation"]["episodes"] = args.evaluation_episodes

    output = (args.output_dir or Path(config["output_dir"])).resolve()
    config["output_dir"] = str(output)
    existing = list(output.iterdir()) if output.exists() else []
    launcher_log_only = (
        len(existing) == 1
        and existing[0].name == "run.log"
        and existing[0].stat().st_size == 0
    )
    if existing and not launcher_log_only:
        raise RuntimeError(f"Refusing to overwrite nonempty run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.pid").open("x") as handle:
        handle.write(f"{os.getpid()}\n")
    started = time.monotonic()

    def status(stage: str, **extra) -> None:
        value = {
            "status": "running",
            "stage": stage,
            "pid": os.getpid(),
            "elapsed_seconds": time.monotonic() - started,
            **extra,
        }
        _write_json(output / "status.json", value)
        print(json.dumps(value), flush=True)

    stage = "initializing"
    try:
        status(stage)
        seed = config.get("seed", 0)
        split_seed = _split_seed(config)
        torch.manual_seed(seed)
        np.random.seed(seed)

        device = config["device"]
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        model = build_model(config).to(device)
        counts = _parameter_counts(model)
        expected = config["model"].get("expected_trainable_parameters")
        if expected is not None and counts["total"] != expected:
            raise ValueError(
                f"Trainable parameter mismatch: expected {expected}, got {counts['total']}"
            )
        data = load_trajectories(
            config["dataset"],
            config["action"]["kind"],
            config["action"]["size"],
            device,
        )
        split_config = config["split"]
        split = split_episodes(
            data.episode_id,
            split_config["training"],
            split_config["validation"],
            split_config["test"],
            split_seed,
        )
        split_ids = {
            name: _episode_ids(data, getattr(split, name))
            for name in ("training", "validation", "test")
        }
        pairs = (("training", "validation"), ("training", "test"), ("validation", "test"))
        if any(set(split_ids[left]) & set(split_ids[right]) for left, right in pairs):
            raise ValueError("Episode splits overlap")
        actual_split_counts = {name: len(ids) for name, ids in split_ids.items()}
        if actual_split_counts != split_config:
            raise ValueError("Episode split counts differ from the configuration")
        expected_state = (config["model"]["state_input_dim"],)
        expected_arrival = (config["model"]["reward_input_dim"],)
        expected_actions = _expected_action_shape(config)
        if data.states.shape[1:] != expected_state:
            raise ValueError(f"State inputs must have shape {expected_state}")
        if data.arrival_states.shape[1:] != expected_arrival:
            raise ValueError(f"Arrival reward inputs must have shape {expected_arrival}")
        if data.actions.shape[1:] != expected_actions:
            raise ValueError(f"Actions must have shape {expected_actions}")
        windows = build_n_step_windows(data, config["n_step"], config["gamma"])
        if not all(windows.eligible[getattr(split, name)].any() for name in split_ids):
            raise ValueError("Every split must contain eligible n-step windows")

        config["runtime"] = {
            "command": shlex.join(sys.argv),
            "pid": os.getpid(),
            "model_seed": seed,
            "split_seed": split_seed,
            "model_parameterization": "psiphi",
            "parameter_counts": counts,
            "dataset_tensor_fingerprints": {
                "state": _tensor_fingerprint(data.states),
                "arrival_state": _tensor_fingerprint(data.arrival_states),
                "actions": _tensor_fingerprint(data.actions),
            },
            "split_episode_counts": actual_split_counts,
            "reward_alignment": "arrival state",
            "reward_labels_used_for_training": False,
            "selection": "earliest checkpoint with lowest validation behavioral NLL",
            "td_target": "discounted arrival features plus detached recorded-action successor features",
            "reward_calibration": "none",
            "negative_sampling": (
                training.negative_sampling
                if config["action"]["kind"] == "continuous"
                else "exact discrete normalization"
            ),
            "uniform_action_bounds": (
                {
                    "raw_low": (-model.action_encoder.scale).detach().cpu().tolist(),
                    "raw_high": model.action_encoder.scale.detach().cpu().tolist(),
                    "normalized_low": [-1.0] * model.action_encoder.size,
                    "normalized_high": [1.0] * model.action_encoder.size,
                }
                if config["action"]["kind"] == "continuous"
                and training.negative_sampling == "uniform"
                else None
            ),
            "source_sha256": _source_hashes(),
        }
        _write_json(output / "config.json", config)
        _write_json(output / "splits.json", split_ids)

        stage = "training"
        status(stage, steps=training.steps)
        trainer = Trainer(model, data, split, windows, training, seed)
        history = trainer.fit(output)

        metrics = {}
        if config.get("evaluation"):
            stage = "evaluation"
            status(stage)
            from .evaluation import evaluate_run

            metrics = evaluate_run(model, data, split, config, history, output)
        best = min(
            history,
            key=lambda record: (record["validation_behavioral_loss"], record["step"]),
        )
        result = {
            "status": "completed",
            "pid": os.getpid(),
            "steps": training.steps,
            "best_step": best["step"],
            "best_validation_behavioral_loss": best["validation_behavioral_loss"],
            "metrics": "reward_diagnostics/metrics.json" if metrics else None,
            "elapsed_seconds": time.monotonic() - started,
        }
        _write_json(output / "result.json", result)
        _write_json(output / "status.json", result)
        print(json.dumps(result), flush=True)
    except Exception:
        _write_json(
            output / "status.json",
            {
                "status": "failed",
                "stage": stage,
                "pid": os.getpid(),
                "elapsed_seconds": time.monotonic() - started,
                "error": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
