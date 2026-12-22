"""Negative-action sampling for continuous behavioral learning."""

from __future__ import annotations

import torch


class UniformActionSampler:
    """Samples independent actions uniformly over the simulator action box."""

    def __init__(self, num_agents: int, action_scale: torch.Tensor) -> None:
        scale = torch.as_tensor(action_scale).detach().clone()
        if scale.ndim != 1 or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("action_scale must be a finite positive vector")
        self.num_agents = int(num_agents)
        self.scale = scale

    def sample(
        self,
        batch_size: int,
        negatives: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        shape = (batch_size, self.num_agents, negatives, len(self.scale))
        unit = torch.rand(
            shape,
            device=self.scale.device,
            dtype=self.scale.dtype,
            generator=generator,
        )
        return (2 * unit - 1) * self.scale


class ExpertActionSampler:
    """Samples each agent's negatives from its global training-action marginal."""

    def __init__(self, training_actions: torch.Tensor) -> None:
        self.actions = training_actions

    def sample(
        self,
        batch_size: int,
        negatives: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        samples = []
        for agent in range(self.actions.shape[1]):
            indices = torch.randint(
                len(self.actions),
                (batch_size, negatives),
                device=self.actions.device,
                generator=generator,
            )
            samples.append(self.actions[:, agent][indices])
        return torch.stack(samples, dim=1)


def continuous_action_sampler(
    proposal: str,
    training_actions: torch.Tensor,
    action_scale: torch.Tensor,
) -> UniformActionSampler | ExpertActionSampler:
    """Construct the configured continuous-action negative sampler."""

    normalized = proposal.lower().replace("-", "_")
    if normalized == "uniform":
        return UniformActionSampler(training_actions.shape[1], action_scale)
    if normalized in {"expert_marginal", "marginal"}:
        return ExpertActionSampler(training_actions)
    raise ValueError(
        "negative_sampling must be 'uniform' or 'expert_marginal', "
        f"got {proposal!r}"
    )
