from dataclasses import dataclass
from pathlib import Path

@dataclass
class NiftyConfig:
    data_root: Path = Path.home() / "krishna-yahn/YUKI/NIFTY/BACKTESTS/DATA"
    spot_file: str = "SPOT_1MIN/NIFTY50_1min_2015_2026.csv"
    vix_file: str = "VIX/INDIA_VIX_1min_2015_2026.csv"
    start_time: str = "2020-01-30"
    end_time: str = "2026-04-08"
    train_end: str = "2025-01-01"   # 5 years training
    valid_end: str = "2025-10-01"   # 9 months validation
    test_end: str = "2026-04-08"    # 6 months test
    features: tuple = ("open", "high", "low", "close", "volume", "vix")
    market_open: str = "09:15"
    market_close: str = "15:30"
