from __future__ import annotations

import pandas as pd

from examples.absolute_return_market_residual_v1.run_evaluation import (
    _apply_canonical_market_prediction,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2


def test_stock_reconstruction_uses_unique_timestamp_market_prediction() -> None:
    timestamps = pd.to_datetime(["2026-03-02 09:32", "2026-03-02 09:37"])
    stock = pd.DataFrame(
        {
            "datetime": [timestamps[0], timestamps[0], timestamps[1]],
            **{
                f"market_prediction_{horizon}": [9.0, 8.0, 7.0]
                for horizon in HORIZONS_V2
            },
            **{
                f"alpha_prediction_{horizon}": [0.1, 0.2, 0.3]
                for horizon in HORIZONS_V2
            },
            **{f"valid_{horizon}": [True, True, True] for horizon in HORIZONS_V2},
        }
    )
    market = pd.DataFrame(
        {**{f"prediction_{horizon}": [1.0, 2.0] for horizon in HORIZONS_V2}},
        index=timestamps,
    )
    _apply_canonical_market_prediction(stock, market)
    for horizon in HORIZONS_V2:
        assert stock[f"market_prediction_{horizon}"].tolist() == [1.0, 1.0, 2.0]
        assert stock[f"raw_prediction_{horizon}"].tolist() == [1.1, 1.2, 2.3]
