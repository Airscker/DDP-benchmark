from __future__ import annotations

import torch
from torch import nn


class CellwiseMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, num_layers: int):
        super().__init__()
        layers = []
        in_features = input_size
        for _ in range(max(num_layers - 1, 1)):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.Tanh())
            in_features = hidden_size
        layers.append(nn.Linear(in_features, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ConservativeFluxModel(nn.Module):
    def __init__(self, num_channels: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.encoder = CellwiseMLP(num_channels, hidden_size, hidden_size, num_layers)
        self.decoder = nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(x)
        left_pad = hidden[:, :1, :]
        right_pad = hidden[:, -1:, :]
        face_hidden = 0.5 * (torch.cat([left_pad, hidden], dim=1) + torch.cat([hidden, right_pad], dim=1))
        return self.decoder(face_hidden)


class DirectStateModel(nn.Module):
    def __init__(self, num_cells: int, num_channels: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.num_cells = num_cells
        layers = [nn.Linear(num_cells * num_channels, hidden_size), nn.Tanh()]
        for _ in range(max(num_layers - 2, 0)):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_size, num_cells * 3))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        output = self.encoder(x.reshape(batch_size, -1))
        return output.reshape(batch_size, self.num_cells, 3)
