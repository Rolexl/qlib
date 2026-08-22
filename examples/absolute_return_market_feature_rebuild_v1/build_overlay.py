"""Build the bounded ETF + PIT-industry market overlay."""

from pathlib import Path

from qlib.contrib.data.absolute_return_market_feature_rebuild_v1 import build_overlay


ROOT = Path(__file__).resolve().parents[2]
ETF_ROOT = Path(
    "/data1/lxl/workspace/datasets/.tmp/dataset/huggingface/neigezhu/"
    "china-etf-1min-ohlcv/4b7e48c1e8265cc7d25baee55879dd5bbb24f74d"
)


if __name__ == "__main__":
    print(
        build_overlay(
            provider_root=ROOT / "data/absolute_return_direct_v1/qlib_provider",
            etf_root=ETF_ROOT,
            output_root=ROOT / "data/absolute_return_market_feature_rebuild_v1/market_overlay",
        )
    )
