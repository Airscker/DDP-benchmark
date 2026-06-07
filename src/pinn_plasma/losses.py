from __future__ import annotations

import torch
import torch.nn.functional as F


def conservation_penalty(electron_density: torch.Tensor, ion_density: torch.Tensor) -> torch.Tensor:
    net_charge = torch.sum(ion_density - electron_density, dim=-1)
    return torch.mean(net_charge**2)


def step_conservation_penalty(
    current_electron: torch.Tensor,
    current_ion: torch.Tensor,
    next_electron: torch.Tensor,
    next_ion: torch.Tensor,
) -> torch.Tensor:
    current_charge = torch.sum(current_ion - current_electron, dim=-1)
    next_charge = torch.sum(next_ion - next_electron, dim=-1)
    return torch.mean((next_charge - current_charge) ** 2)


def positivity_penalty(densities: torch.Tensor) -> torch.Tensor:
    return torch.mean(F.relu(-densities) ** 2)


def supervised_rollout_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(prediction, target)
