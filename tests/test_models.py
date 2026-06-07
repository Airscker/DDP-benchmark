import torch

from pinn_plasma.models import ConservativeFluxModel, DirectStateModel


def test_conservative_flux_model_returns_face_flux_corrections():
    model = ConservativeFluxModel(num_channels=7, hidden_size=16, num_layers=2)
    x = torch.randn(2, 8, 7)
    output = model(x)
    assert output.shape == (2, 9, 2)


def test_direct_state_model_returns_state_update():
    model = DirectStateModel(num_cells=8, num_channels=7, hidden_size=16, num_layers=3)
    x = torch.randn(2, 8, 7)
    output = model(x)
    assert output.shape == (2, 8, 3)


def test_direct_state_model_respects_num_layers():
    model = DirectStateModel(num_cells=8, num_channels=7, hidden_size=16, num_layers=4)
    linear_layers = [module for module in model.encoder if isinstance(module, torch.nn.Linear)]
    assert len(linear_layers) == 4
