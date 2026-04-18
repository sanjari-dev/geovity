"""Adapters for converting Polars market data into NautilusTrader objects."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd
import polars as pl

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Symbol
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.model.objects import Currency
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler
from nautilus_trader.persistence.wranglers import QuoteTickDataWrangler

from trading_research.data.schemas import Instrument as ResearchInstrument
from trading_research.data.schemas import Timeframe


_TIMEFRAME_TO_BAR_SPEC: Mapping[Timeframe, str] = {
    Timeframe.M1: "1-MINUTE",
    Timeframe.M5: "5-MINUTE",
    Timeframe.M15: "15-MINUTE",
    Timeframe.M30: "30-MINUTE",
    Timeframe.H1: "1-HOUR",
    Timeframe.H4: "4-HOUR",
    Timeframe.D1: "1-DAY",
    Timeframe.W1: "1-WEEK",
}
_NAUTILUS_QUANTITY_MAX = 18_446_744_073.0


@dataclass(frozen=True, slots=True)
class NautilusMarketDataBundle:
    """Container holding the converted NautilusTrader market data."""

    instrument: CurrencyPair
    quote_ticks: list[QuoteTick]
    bars_by_timeframe: dict[Timeframe, list[Bar]]
    bar_types: dict[Timeframe, BarType]


class PolarsNautilusAdapter:
    """Convert normalized Polars frames into NautilusTrader-compatible objects."""

    def __init__(
        self,
        *,
        venue: str = "SIM",
        default_price_type: str = "MID",
        default_aggregation_source: str = "EXTERNAL",
        default_size_precision: int = 0,
        default_size_increment: str = "1",
    ) -> None:
        self._venue = Venue(venue)
        self._default_price_type = default_price_type
        self._default_aggregation_source = default_aggregation_source
        self._default_size_precision = default_size_precision
        self._default_size_increment = default_size_increment

    @property
    def venue(self) -> Venue:
        """Return the simulated venue used for generated instruments."""
        return self._venue

    def create_instrument(
        self,
        instrument: ResearchInstrument,
        *,
        sample_frames: Sequence[pl.DataFrame] | None = None,
    ) -> CurrencyPair:
        """Create a generic FX `CurrencyPair` definition for NautilusTrader."""
        price_precision = self._infer_price_precision(
            pip_size=instrument.pip_size,
            sample_frames=sample_frames or (),
        )
        size_precision = self._infer_size_precision(
            instrument=instrument,
            sample_frames=sample_frames or (),
        )
        price_increment = self._make_price_increment(price_precision)
        size_increment = self._make_size_increment(size_precision, instrument)

        base_currency = Currency.from_str((instrument.base_currency or instrument.symbol[:3]).upper())
        quote_currency = Currency.from_str((instrument.quote_currency or instrument.symbol[-3:]).upper())
        instrument_id = InstrumentId(symbol=Symbol(instrument.symbol), venue=self._venue)

        return CurrencyPair(
            instrument_id=instrument_id,
            raw_symbol=Symbol(instrument.symbol),
            base_currency=base_currency,
            quote_currency=quote_currency,
            price_precision=price_precision,
            size_precision=size_precision,
            price_increment=price_increment,
            size_increment=size_increment,
            ts_event=0,
            ts_init=0,
        )

    def to_quote_ticks(
        self,
        frame: pl.DataFrame,
        instrument: ResearchInstrument,
    ) -> tuple[CurrencyPair, list[QuoteTick]]:
        """Convert a normalized tick frame into Nautilus `QuoteTick` objects."""
        if frame.is_empty():
            nautilus_instrument = self.create_instrument(instrument, sample_frames=[frame])
            return nautilus_instrument, []

        nautilus_instrument = self.create_instrument(instrument, sample_frames=[frame])
        pandas_frame = self._prepare_quote_tick_frame(frame)
        wrangler = QuoteTickDataWrangler(instrument=nautilus_instrument)
        return nautilus_instrument, wrangler.process(pandas_frame)

    def to_bars(
        self,
        frame: pl.DataFrame,
        instrument: ResearchInstrument,
        timeframe: Timeframe,
        *,
        price_type: str | None = None,
    ) -> tuple[CurrencyPair, BarType, list[Bar]]:
        """Convert a normalized candle frame into Nautilus `Bar` objects."""
        nautilus_instrument = self.create_instrument(instrument, sample_frames=[frame])
        bar_type = self.create_bar_type(
            instrument=nautilus_instrument,
            timeframe=timeframe,
            price_type=price_type,
        )
        if frame.is_empty():
            return nautilus_instrument, bar_type, []

        pandas_frame = self._prepare_bar_frame(frame)
        wrangler = BarDataWrangler(bar_type=bar_type, instrument=nautilus_instrument)
        return nautilus_instrument, bar_type, wrangler.process(pandas_frame)

    def build_bundle(
        self,
        *,
        instrument: ResearchInstrument,
        ticks: pl.DataFrame | None = None,
        candles_by_timeframe: Mapping[Timeframe, pl.DataFrame] | None = None,
        price_type: str | None = None,
    ) -> NautilusMarketDataBundle:
        """Build a complete bundle of Nautilus market data for one instrument."""
        sample_frames = [frame for frame in [ticks, *(candles_by_timeframe or {}).values()] if frame is not None]
        nautilus_instrument = self.create_instrument(instrument, sample_frames=sample_frames)

        quote_ticks: list[QuoteTick] = []
        if ticks is not None:
            pandas_ticks = self._prepare_quote_tick_frame(ticks)
            quote_ticks = QuoteTickDataWrangler(instrument=nautilus_instrument).process(pandas_ticks)

        bars_by_timeframe: dict[Timeframe, list[Bar]] = {}
        bar_types: dict[Timeframe, BarType] = {}
        for timeframe, frame in (candles_by_timeframe or {}).items():
            bar_type = self.create_bar_type(
                instrument=nautilus_instrument,
                timeframe=timeframe,
                price_type=price_type,
            )
            bar_types[timeframe] = bar_type
            if frame is None or frame.is_empty():
                bars_by_timeframe[timeframe] = []
                continue
            pandas_bars = self._prepare_bar_frame(frame)
            bars_by_timeframe[timeframe] = BarDataWrangler(
                bar_type=bar_type,
                instrument=nautilus_instrument,
            ).process(pandas_bars)

        return NautilusMarketDataBundle(
            instrument=nautilus_instrument,
            quote_ticks=quote_ticks,
            bars_by_timeframe=bars_by_timeframe,
            bar_types=bar_types,
        )

    def create_bar_type(
        self,
        *,
        instrument: CurrencyPair,
        timeframe: Timeframe,
        price_type: str | None = None,
    ) -> BarType:
        """Create a Nautilus `BarType` string for external historical bars."""
        timeframe_spec = _TIMEFRAME_TO_BAR_SPEC[Timeframe.from_value(timeframe)]
        resolved_price_type = (price_type or self._default_price_type).upper()
        value = (
            f"{instrument.id}-{timeframe_spec}-{resolved_price_type}-"
            f"{self._default_aggregation_source}"
        )
        return BarType.from_str(value)

    @staticmethod
    def _prepare_quote_tick_frame(frame: pl.DataFrame) -> pd.DataFrame:
        ordered = (
            frame.sort("timestamp")
            .with_columns(
                pl.col("timestamp").dt.convert_time_zone("UTC"),
                pl.col("bid").cast(pl.Float64),
                pl.col("ask").cast(pl.Float64),
                pl.col("bid_volume").cast(pl.Float64),
                pl.col("ask_volume").cast(pl.Float64),
            )
            .rename({"bid_volume": "bid_size", "ask_volume": "ask_size"})
            .select(["timestamp", "bid", "ask", "bid_size", "ask_size"])
        )
        pandas_frame = ordered.to_pandas()
        pandas_frame["timestamp"] = pd.to_datetime(pandas_frame["timestamp"], utc=True)
        return pandas_frame.set_index("timestamp")

    @staticmethod
    def _prepare_bar_frame(frame: pl.DataFrame) -> pd.DataFrame:
        volume_expr = (
            pl.when(pl.col("tick_count").is_not_null())
            .then(pl.col("tick_count"))
            .when(pl.col("total_bid_volume").is_not_null() & pl.col("total_ask_volume").is_not_null())
            .then(pl.col("total_bid_volume") + pl.col("total_ask_volume"))
            .otherwise(pl.lit(0))
            .cast(pl.Float64)
            .clip(lower_bound=0.0, upper_bound=_NAUTILUS_QUANTITY_MAX)
            .alias("volume")
        )

        ordered = (
            frame.sort("timestamp")
            .with_columns(
                pl.col("timestamp").dt.convert_time_zone("UTC"),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                volume_expr,
            )
            .select(["timestamp", "open", "high", "low", "close", "volume"])
        )
        pandas_frame = ordered.to_pandas()
        pandas_frame["timestamp"] = pd.to_datetime(pandas_frame["timestamp"], utc=True)
        return pandas_frame.set_index("timestamp")

    def _infer_price_precision(
        self,
        *,
        pip_size: float,
        sample_frames: Sequence[pl.DataFrame],
    ) -> int:
        inferred_from_pip = self._decimal_places(pip_size)
        observed_max = inferred_from_pip

        candidate_columns = ("bid", "ask", "open", "high", "low", "close", "vwap")
        for frame in sample_frames:
            if frame is None or frame.is_empty():
                continue
            for column in candidate_columns:
                if column not in frame.columns:
                    continue
                series = frame.get_column(column).drop_nulls()
                if series.is_empty():
                    continue
                observed_max = max(observed_max, self._max_series_decimal_places(series))

        return max(observed_max, inferred_from_pip)

    def _infer_size_precision(
        self,
        *,
        instrument: ResearchInstrument,
        sample_frames: Sequence[pl.DataFrame],
    ) -> int:
        metadata_precision = instrument.metadata.get("size_precision")
        if metadata_precision is not None:
            return int(metadata_precision)

        observed_max = self._default_size_precision
        candidate_columns = ("bid_volume", "ask_volume", "tick_count", "total_bid_volume", "total_ask_volume")
        for frame in sample_frames:
            if frame is None or frame.is_empty():
                continue
            for column in candidate_columns:
                if column not in frame.columns:
                    continue
                series = frame.get_column(column).drop_nulls()
                if series.is_empty():
                    continue
                observed_max = max(observed_max, self._max_series_decimal_places(series))
        return observed_max

    def _make_size_increment(self, size_precision: int, instrument: ResearchInstrument) -> Quantity:
        if "size_increment" in instrument.metadata:
            return Quantity.from_str(str(instrument.metadata["size_increment"]))
        if size_precision == 0:
            return Quantity.from_str(self._default_size_increment)
        return Quantity.from_str(format(Decimal(1).scaleb(-size_precision), f".{size_precision}f"))

    @staticmethod
    def _make_price_increment(price_precision: int) -> Price:
        if price_precision <= 0:
            return Price.from_str("1")
        return Price.from_str(format(Decimal(1).scaleb(-price_precision), f".{price_precision}f"))

    @staticmethod
    def _max_series_decimal_places(series: pl.Series) -> int:
        max_precision = 0
        for value in series.to_list():
            if value is None:
                continue
            max_precision = max(max_precision, PolarsNautilusAdapter._decimal_places(value))
        return max_precision

    @staticmethod
    def _decimal_places(value: object) -> int:
        if isinstance(value, int):
            return 0
        decimal_value = Decimal(str(value)).normalize()
        exponent = decimal_value.as_tuple().exponent
        return abs(exponent) if exponent < 0 else 0
