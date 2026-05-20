import pytest
import pandas as pd
import torch
import os
from alphagen_nifty.nifty_data import NiftyData
from alphagen_nifty.nifty_config import NiftyConfig

@pytest.fixture
def dummy_data():
    # Setup more comprehensive dummy data for testing splits
    config = NiftyConfig()
    os.makedirs(config.data_root / "SPOT_1MIN", exist_ok=True)
    os.makedirs(config.data_root / "VIX", exist_ok=True)

    dates = pd.date_range("2020-01-01", "2020-02-01", freq="min")
    spot_df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "time": dates.strftime("%H:%M"),
        "open": 12000.0, "high": 12010.0, "low": 11990.0, "close": 12005.0, "volume": 1000
    })
    vix_df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "time": dates.strftime("%H:%M"),
        "open": 15.0, "high": 15.5, "low": 14.5, "close": 15.2
    })

    spot_df.to_csv(config.data_root / config.spot_file, index=False)
    vix_df.to_csv(config.data_root / config.vix_file, index=False)

def test_nifty_data_loading(dummy_data):
    data = NiftyData(start_time="2020-01-10", end_time="2020-01-20")
    assert data.n_features == 6
    assert data.n_stocks == 1
    # n_days should exclude backtrack
    assert data.n_days > 0

def test_vix_alignment(dummy_data):
    data = NiftyData()
    assert 'vix' in data.features
    assert data.data.shape[1] == 6
    assert data.data.shape[2] == 1

def test_lookahead_safety(dummy_data):
    # Testing that at any time T, only data < T is used.
    # In our implementation of NiftyData(start, end), we provide the whole slice.
    # The actual lookahead safety comes from how the RL engine USES this data.
    # However, we can test that slicing works correctly.
    data = NiftyData(start_time="2020-01-10", end_time="2020-01-20")

    T = "2020-01-15 12:00"
    subset = data[:T] # Slices the date range

    assert pd.Timestamp(subset.end_time) <= pd.Timestamp(T)

def test_splits_disjoint(dummy_data):
    train_data = NiftyData(start_time="2020-01-01", end_time="2020-01-10")
    valid_data = NiftyData(start_time="2020-01-11", end_time="2020-01-20")

    train_eval_timestamps = train_data._timestamps[train_data.max_backtrack_days:]
    valid_eval_timestamps = valid_data._timestamps[valid_data.max_backtrack_days:]

    assert train_eval_timestamps[-1] < valid_eval_timestamps[0]

def test_tensor_shape(dummy_data):
    data = NiftyData(max_backtrack_days=10)
    # Shape should be (T + max_backtrack_days, F, 1)
    assert data.data.shape[0] == data.n_days + data.max_backtrack_days
    assert data.data.shape[1] == data.n_features
    assert data.data.shape[2] == 1
