import pandas as pd
import numpy as np
import torch
from typing import List, Optional, Union, Tuple
from pathlib import Path
from alphagen_nifty.nifty_config import NiftyConfig

class NiftyData:
    def __init__(
        self,
        start_time: str = "2020-01-30",
        end_time: str = "2026-04-08",
        max_backtrack_days: int = 30,
        max_future_days: int = 0,
        features: List[str] = None,
        device: Union[str, torch.device] = "cpu",
        _preloaded_data: Optional[Tuple[torch.Tensor, pd.DatetimeIndex]] = None
    ):
        self.config = NiftyConfig()
        self.start_time = start_time
        self.end_time = end_time
        self.max_backtrack_days = max_backtrack_days
        self.max_future_days = max_future_days
        self.features = list(features) if features is not None else list(self.config.features)
        self.device = torch.device(device) if isinstance(device, str) else device

        if _preloaded_data is not None:
            self.data, self._timestamps = _preloaded_data
        else:
            self.data, self._timestamps = self._get_data()

    def _get_data(self) -> Tuple[torch.Tensor, pd.DatetimeIndex]:
        spot_path = self.config.data_root / self.config.spot_file
        vix_path = self.config.data_root / self.config.vix_file

        if not spot_path.exists() or not vix_path.exists():
            return torch.empty((0, len(self.features), 1), device=self.device), pd.DatetimeIndex([])

        spot_df = pd.read_csv(spot_path)
        vix_df = pd.read_csv(vix_path)

        def prepare_df(df):
            df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'])
            df = df.set_index('timestamp').sort_index()
            return df

        spot_df = prepare_df(spot_df)
        vix_df = prepare_df(vix_df)

        combined_df = spot_df.copy()
        combined_df['vix'] = vix_df['close']
        combined_df['vix'] = combined_df['vix'].ffill()

        # In AlphaGen, data is filtered based on start_time and end_time,
        # but also includes buffers for backtrack and future days.
        # Since we are working with 1-min data, max_backtrack_days is a bit ambiguous.
        # In Qlib it's usually number of days (bars).
        # We will interpret it as number of 1-min bars for consistency with the rest of the engine.

        start_ts = pd.Timestamp(self.start_time)
        end_ts = pd.Timestamp(self.end_time)

        all_timestamps = combined_df.index
        start_idx = all_timestamps.searchsorted(start_ts)
        end_idx = all_timestamps.searchsorted(end_ts, side='right')

        # Apply buffers
        real_start_idx = max(0, start_idx - self.max_backtrack_days)
        real_end_idx = min(len(all_timestamps), end_idx + self.max_future_days)

        final_df = combined_df.iloc[real_start_idx:real_end_idx]
        relevant_df = final_df[self.features]

        # AlphaGen's Feature.evaluate expects (Time, Feature, Stock) order.
        # My previous code did: values.reshape((T, F, 1)) which is (Time, Feature, Stock).
        # The code review said it expects (Feature, Time, Stock)?
        # Let's re-read Feature.evaluate:
        # return data.data[start:stop, int(self._feature), :]
        # Yes, it indexes into the second dimension with self._feature.
        # So (Time, Feature, Stock) is CORRECT.

        values = relevant_df.values.reshape((relevant_df.shape[0], relevant_df.shape[1], 1))

        return torch.tensor(values, dtype=torch.float, device=self.device), relevant_df.index

    @property
    def n_days(self) -> int:
        # Number of bars in the evaluation period (excluding buffers)
        return max(0, self.data.shape[0] - self.max_backtrack_days - self.max_future_days)

    @property
    def n_features(self) -> int:
        return len(self.features)

    @property
    def n_stocks(self) -> int:
        return 1

    def __getitem__(self, slc: slice) -> "NiftyData":
        if slc.step is not None:
            raise ValueError("Only support slice with step=None")

        if isinstance(slc.start, str) or isinstance(slc.stop, str):
            start_ts = pd.Timestamp(slc.start) if slc.start else self._timestamps[0]
            stop_ts = pd.Timestamp(slc.stop) if slc.stop else self._timestamps[-1]

            # Find the index of start_time in the evaluation period
            # In StockData, self._dates represents everything including buffers.
            # Here self._timestamps also represents everything including buffers.

            return NiftyData(
                start_time=str(start_ts),
                end_time=str(stop_ts),
                max_backtrack_days=self.max_backtrack_days,
                max_future_days=self.max_future_days,
                features=self.features,
                device=self.device
            )

        # Fallback to index-based slicing if needed, but the primary use is string-based
        # as seen in dso.py: StockData(..., '2009-01-01', '2018-12-31')
        return self

    def make_dataframe(
        self,
        data: Union[torch.Tensor, List[torch.Tensor]],
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        if isinstance(data, list):
            data = torch.stack(data, dim=2)
        if len(data.shape) == 2:
            data = data.unsqueeze(2)
        if columns is None:
            columns = [str(i) for i in range(data.shape[2])]

        n_bars, n_stocks, n_columns = data.shape
        if self.n_days != n_bars:
            raise ValueError(f"number of bars ({n_bars}) doesn't match evaluation period ({self.n_days})")

        eval_timestamps = self._timestamps[self.max_backtrack_days:len(self._timestamps)-self.max_future_days]
        index = pd.MultiIndex.from_product([eval_timestamps, ["NIFTY50"]])
        data = data.reshape(-1, n_columns)
        return pd.DataFrame(data.detach().cpu().numpy(), index=index, columns=columns)
