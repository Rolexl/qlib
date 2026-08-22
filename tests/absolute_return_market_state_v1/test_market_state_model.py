import torch

from qlib.contrib.model.patchtst_absolute_return_market_state_v1 import (
    AbsoluteReturnMarketStateModelV1,
)


def test_market_state_model_geometry_and_finiteness():
    model = AbsoluteReturnMarketStateModelV1().eval()
    batch = {
        "market_values": torch.zeros(2, 1200, 6),
        "market_available": torch.ones(2, 1200, 6, dtype=torch.bool),
        "market_missing": torch.zeros(2, 1200, 6, dtype=torch.bool),
        "padding": torch.zeros(2, 1200, dtype=torch.bool),
        "minute_index": torch.arange(1200).remainder(240).repeat(2, 1),
        "session_index": torch.arange(1200).remainder(2).repeat(2, 1),
    }
    with torch.no_grad():
        output = model(batch)
    assert output.shape == (2, 7)
    assert torch.isfinite(output).all()
