#!/usr/bin/env python3
from pathlib import Path
from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.materialization import build

if __name__ == "__main__":
    print(build(Path(__file__).with_name("materialization_config.json")))
