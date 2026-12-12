# SPDX-License-Identifier: Apache-2.0

"""Small PPO used for the CPU smoke train and the untrained ONNX export.

The GPU run uses mjlab and rsl_rl. This module is the no-GPU path: same
observation width, same action width, normalization baked into the actor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from macrodog_sim.config import ACTION_CLIP


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = in_dim
    for size in hidden:
        layers.append(nn.Linear(width, size))
        layers.append(nn.ELU())
        width = size
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Policy mean. ``(obs - mean) / std`` is part of the exported graph."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.obs_mean = nn.Parameter(torch.zeros(obs_dim), requires_grad=False)
        self.obs_std = nn.Parameter(torch.ones(obs_dim), requires_grad=False)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.mlp = _mlp(obs_dim, hidden, act_dim)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_std.clamp_min(1e-6)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.normalize(obs))


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.mlp = _mlp(obs_dim, hidden, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs).squeeze(-1)


def smoke_train(
    env,
    *,
    iterations: int,
    steps_per_env: int,
    hidden: tuple[int, ...],
    out_dir: Path,
    seed: int = 0,
) -> dict[str, float]:
    """Run a few PPO updates. Returns finite losses and writes a checkpoint."""

    torch.manual_seed(seed)
    obs_dim = env.layout.size
    act_dim = env.actions.size
    actor = Actor(obs_dim, act_dim, hidden)
    critic = Critic(obs_dim, hidden)
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()),
        lr=1e-3,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    losses: list[float] = []
    obs = torch.as_tensor(env.observations(), dtype=torch.float32)
    for _ in range(iterations):
        obs_buf = []
        act_buf = []
        logp_buf = []
        rew_buf = []
        done_buf = []
        value_buf = []
        for _step in range(steps_per_env):
            with torch.no_grad():
                mean = actor(obs)
                std = actor.log_std.exp()
                dist = torch.distributions.Normal(mean, std)
                action = dist.sample().clamp(-ACTION_CLIP, ACTION_CLIP)
                logp = dist.log_prob(action).sum(-1)
                value = critic(obs)
            next_obs, reward, terminated, truncated, _info = env.step(action.numpy())
            obs_buf.append(obs)
            act_buf.append(action)
            logp_buf.append(logp)
            rew_buf.append(torch.as_tensor(reward, dtype=torch.float32))
            done_buf.append(torch.as_tensor(np.logical_or(terminated, truncated)))
            value_buf.append(value)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)
        loss = _update(actor, critic, optimizer, obs_buf, act_buf, logp_buf, rew_buf, done_buf, value_buf, obs)
        losses.append(float(loss))
    _update_norm(actor, obs)
    checkpoint = out_dir / "smoke.pt"
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "hidden": hidden,
        },
        checkpoint,
    )
    from macrodog_sim.export_onnx import export_actor

    export_actor(actor, out_dir / "smoke.onnx", out_dir / "golden.npz")
    return {"loss_mean": float(np.mean(losses)), "loss_last": losses[-1]}


def _update(actor, critic, optimizer, obs_buf, act_buf, logp_buf, rew_buf, done_buf, value_buf, last_obs) -> torch.Tensor:
    with torch.no_grad():
        next_value = critic(last_obs)
        advantage = torch.zeros_like(rew_buf[0])
        returns = []
        advantages = []
        for reward, done, value in zip(reversed(rew_buf), reversed(done_buf), reversed(value_buf)):
            advantage = reward + 0.99 * next_value * (~done) - value + 0.95 * 0.99 * advantage * (~done)
            next_value = value
            advantages.append(advantage)
            returns.append(advantage + value)
        advantages = torch.stack(list(reversed(advantages)))
        returns = torch.stack(list(reversed(returns)))
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    obs = torch.stack(obs_buf)
    actions = torch.stack(act_buf)
    old_logp = torch.stack(logp_buf)
    mean = actor(obs)
    dist = torch.distributions.Normal(mean, actor.log_std.exp())
    logp = dist.log_prob(actions).sum(-1)
    ratio = torch.exp(logp - old_logp)
    surr = torch.minimum(ratio * advantages, torch.clamp(ratio, 0.8, 1.2) * advantages)
    value = critic(obs)
    loss = -(surr.mean()) + 0.5 * torch.square(value - returns).mean() - 0.01 * dist.entropy().mean()
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
    optimizer.step()
    return loss.detach()


def _update_norm(actor: Actor, obs: torch.Tensor) -> None:
    if obs.ndim == 1:
        obs = obs.unsqueeze(0)
    mean = obs.mean(dim=0)
    std = obs.std(dim=0, unbiased=False).clamp_min(1e-3)
    actor.obs_mean.copy_(mean)
    actor.obs_std.copy_(std)
