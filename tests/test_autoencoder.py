"""Unit tests for the PyTorch Autoencoder architecture."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from driftguard.models import Autoencoder  # noqa: E402


def test_autoencoder_initialization_and_architecture() -> None:
    model = Autoencoder()

    assert isinstance(model, torch.nn.Module)
    assert model.input_dim == 4
    assert model.hidden_dim == 8
    assert model.latent_dim == 2

    encoder_layers = list(model.encoder)
    assert len(encoder_layers) == 3
    assert isinstance(encoder_layers[0], torch.nn.Linear)
    assert (encoder_layers[0].in_features, encoder_layers[0].out_features) == (4, 8)
    assert isinstance(encoder_layers[1], torch.nn.ReLU)
    assert isinstance(encoder_layers[2], torch.nn.Linear)
    assert (encoder_layers[2].in_features, encoder_layers[2].out_features) == (8, 2)

    decoder_layers = list(model.decoder)
    assert len(decoder_layers) == 3
    assert isinstance(decoder_layers[0], torch.nn.Linear)
    assert (decoder_layers[0].in_features, decoder_layers[0].out_features) == (2, 8)
    assert isinstance(decoder_layers[1], torch.nn.ReLU)
    assert isinstance(decoder_layers[2], torch.nn.Linear)
    assert (decoder_layers[2].in_features, decoder_layers[2].out_features) == (8, 4)


@pytest.mark.parametrize("batch_size", [1, 8, 32])
def test_encode_decode_and_forward_shapes(batch_size: int) -> None:
    torch.manual_seed(42)
    model = Autoencoder()
    x = torch.randn(batch_size, 4)

    z = model.encode(x)
    assert z.shape == (batch_size, 2)

    reconstructed_from_z = model.decode(z)
    assert reconstructed_from_z.shape == (batch_size, 4)

    reconstructed = model(x)
    assert reconstructed.shape == x.shape
    assert torch.allclose(reconstructed, reconstructed_from_z)


@pytest.mark.parametrize("batch_size", [1, 16, 64])
def test_reconstruction_error_shape_finiteness_and_non_negativity(batch_size: int) -> None:
    torch.manual_seed(7)
    model = Autoencoder()
    x = torch.randn(batch_size, 4)

    errors = model.reconstruction_error(x)

    assert errors.shape == (batch_size,)
    assert torch.isfinite(errors).all()
    assert (errors >= 0.0).all()

    # Cross-check against explicit per-row MSE formula.
    with torch.no_grad():
        reconstructed = model(x)
        expected = ((x - reconstructed) ** 2).mean(dim=1)
    assert torch.allclose(errors, expected)


def test_gradients_propagate_through_network() -> None:
    torch.manual_seed(123)
    model = Autoencoder()
    x = torch.randn(10, 4)

    loss = model.reconstruction_error(x).mean()
    loss.backward()

    params = list(model.parameters())
    assert len(params) > 0
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for parameter {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for parameter {name}"
        assert param.grad.abs().sum().item() > 0.0 or "bias" in name


def test_invalid_dimensions_and_input_shapes_raise_value_error() -> None:
    with pytest.raises(ValueError, match="input_dim"):
        Autoencoder(input_dim=0)
    with pytest.raises(ValueError, match="hidden_dim"):
        Autoencoder(hidden_dim=0)
    with pytest.raises(ValueError, match="latent_dim"):
        Autoencoder(latent_dim=0)

    model = Autoencoder()
    with pytest.raises(ValueError, match="Expected input tensor"):
        model.encode(torch.randn(4))
    with pytest.raises(ValueError, match="Expected input tensor"):
        model.encode(torch.randn(5, 3))
    with pytest.raises(ValueError, match="Expected latent tensor"):
        model.decode(torch.randn(5, 3))
