"""Schema objects for the trading research data layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import re
from typing import Final, Sequence


_SYMBOL_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Z0-9_]+$")


class Timeframe(str, Enum):
    """Supported candle timeframes stored in the ClickHouse `candles` table."""

    M1 = "m1"
    M5 = "m5"
    M15 = "m15"
    M30 = "m30"
    H1 = "h1"
    H4 = "h4"
    D1 = "d1"
    W1 = "w1"

    @classmethod
    def from_value(cls, value: str | "Timeframe") -> "Timeframe":
        """Return a validated timeframe enum."""
        if isinstance(value, cls):
            return value
        return cls(value.lower())


@dataclass(frozen=True, slots=True)
class Instrument:
    """Normalized instrument metadata used across extractors and cache."""

    symbol: str
    pip_size: float = 0.0001
    asset_class: str = "FX"
    base_currency: str | None = None
    quote_currency: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_symbol = self.symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("Instrument symbol must not be empty.")
        if not _SYMBOL_PATTERN.fullmatch(normalized_symbol):
            raise ValueError(
                "Instrument symbol may contain only uppercase letters, digits, or underscores."
            )

        object.__setattr__(self, "symbol", normalized_symbol)

        if self.base_currency is None and self.quote_currency is None and len(normalized_symbol) == 6:
            object.__setattr__(self, "base_currency", normalized_symbol[:3])
            object.__setattr__(self, "quote_currency", normalized_symbol[3:])

    @classmethod
    def from_value(
        cls,
        value: str | "Instrument",
        *,
        pip_size: float = 0.0001,
        asset_class: str = "FX",
    ) -> "Instrument":
        """Create an instrument from either a raw symbol or another instance."""
        if isinstance(value, cls):
            return value
        return cls(symbol=value, pip_size=pip_size, asset_class=asset_class)

    def __str__(self) -> str:
        """Return the raw symbol used in the database."""
        return self.symbol


@dataclass(frozen=True, slots=True)
class DateRange:
    """Inclusive-start, exclusive-end date range normalized to UTC."""

    start: datetime | None = None
    end: datetime | None = None

    def __post_init__(self) -> None:
        normalized_start = self._ensure_utc(self.start)
        normalized_end = self._ensure_utc(self.end)

        if normalized_start and normalized_end and normalized_start >= normalized_end:
            raise ValueError("DateRange.start must be strictly earlier than DateRange.end.")

        object.__setattr__(self, "start", normalized_start)
        object.__setattr__(self, "end", normalized_end)

    @staticmethod
    def _ensure_utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


CANDLE_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "instrument",
    "timeframe",
    "open",
    "high",
    "low",
    "close",
    "tick_count",
    "min_spread",
    "max_spread",
    "avg_spread",
    "total_bid_volume",
    "total_ask_volume",
    "vwap",
)

TICK_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "instrument",
    "bid",
    "ask",
    "bid_volume",
    "ask_volume",
)


@dataclass(frozen=True, slots=True)
class CandleQuery:
    """Read request for the `candles` table."""

    instrument: Instrument
    timeframe: Timeframe
    date_range: DateRange = field(default_factory=DateRange)
    columns: Sequence[str] = CANDLE_COLUMNS
    table_name: str = "candles"


@dataclass(frozen=True, slots=True)
class TickQuery:
    """Read request for the `ticks` table."""

    instrument: Instrument
    date_range: DateRange = field(default_factory=DateRange)
    columns: Sequence[str] = TICK_COLUMNS
    table_name: str = "ticks"
