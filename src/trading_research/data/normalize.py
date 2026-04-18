"""Normalization utilities for ClickHouse market data."""

from __future__ import annotations

from datetime import timezone
from typing import Sequence

import polars as pl

from .schemas import CANDLE_COLUMNS, TICK_COLUMNS


class DataNormalizer:
    """Normalize raw market data into a deterministic analytics shape."""

    def __init__(self, *, timestamp_column: str = "timestamp") -> None:
        self._timestamp_column = timestamp_column

    @property
    def timestamp_column(self) -> str:
        """Return the timestamp column name used by the normalizer."""
        return self._timestamp_column

    def normalize_candles(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Normalize candle data from ClickHouse."""
        if frame.is_empty():
            return frame

        normalized = self.ensure_utc(frame, timestamp_column=self.timestamp_column)
        normalized = self._cast_utf8_columns(normalized, ("instrument", "timeframe"))
        normalized = self._select_existing_columns(normalized, CANDLE_COLUMNS)
        normalized = self.deduplicate_replacing_merge_tree(
            normalized,
            subset=("instrument", "timeframe", self.timestamp_column),
            sort_columns=("instrument", "timeframe", self.timestamp_column),
        )
        return normalized.sort(("instrument", "timeframe", self.timestamp_column))

    def normalize_ticks(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Normalize tick data from ClickHouse."""
        if frame.is_empty():
            return frame

        normalized = self.ensure_utc(frame, timestamp_column=self.timestamp_column)
        normalized = self._cast_utf8_columns(normalized, ("instrument",))
        normalized = self._select_existing_columns(normalized, TICK_COLUMNS)
        normalized = self.deduplicate_replacing_merge_tree(
            normalized,
            subset=tuple(normalized.columns),
            sort_columns=("instrument", self.timestamp_column, "bid", "ask"),
        )
        return normalized.sort(("instrument", self.timestamp_column, "bid", "ask"))

    def ensure_utc(self, frame: pl.DataFrame, *, timestamp_column: str | None = None) -> pl.DataFrame:
        """Ensure the timestamp column is timezone-aware UTC."""
        ts_col = timestamp_column or self.timestamp_column
        if ts_col not in frame.columns:
            raise KeyError(f"Missing timestamp column: {ts_col}")

        dtype = frame.schema[ts_col]
        expression = self._utc_timestamp_expression(frame, ts_col, dtype)
        return frame.with_columns(expression.alias(ts_col))

    def deduplicate_replacing_merge_tree(
        self,
        frame: pl.DataFrame,
        *,
        subset: Sequence[str],
        sort_columns: Sequence[str] | None = None,
        version_column: str | None = None,
    ) -> pl.DataFrame:
        """Collapse duplicate rows similarly to a ReplacingMergeTree merge."""
        if frame.is_empty():
            return frame

        for column in subset:
            if column not in frame.columns:
                raise KeyError(f"Missing deduplication column: {column}")

        ordered = frame.with_row_index("__row_index")

        sort_by: list[str] = list(sort_columns or subset)
        if version_column and version_column in ordered.columns:
            sort_by.append(version_column)
        sort_by.append("__row_index")

        ordered = ordered.sort(sort_by)
        deduplicated = ordered.unique(
            subset=list(subset),
            keep="last",
            maintain_order=True,
        )
        return deduplicated.drop("__row_index")

    @staticmethod
    def _cast_utf8_columns(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
        existing = [column for column in columns if column in frame.columns]
        if not existing:
            return frame
        return frame.with_columns(pl.col(existing).cast(pl.Utf8))

    @staticmethod
    def _select_existing_columns(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
        existing = [column for column in columns if column in frame.columns]
        return frame.select(existing)

    def _utc_timestamp_expression(self, frame: pl.DataFrame, column: str, dtype: pl.DataType) -> pl.Expr:
        if dtype == pl.Utf8:
            return (
                pl.col(column)
                .str.strptime(pl.Datetime(time_unit="us"), strict=False)
                .dt.replace_time_zone(str(timezone.utc))
            )

        if getattr(dtype, "base_type", lambda: None)() == pl.Datetime:
            if dtype.time_zone is None:
                return pl.col(column).dt.replace_time_zone(str(timezone.utc))
            if dtype.time_zone != str(timezone.utc):
                return pl.col(column).dt.convert_time_zone(str(timezone.utc))
            return pl.col(column)

        if dtype in (pl.Int64, pl.Int32, pl.UInt64, pl.UInt32, pl.UInt16, pl.UInt8):
            epoch_unit = self._infer_epoch_time_unit(frame, column)
            return (
                pl.from_epoch(pl.col(column).cast(pl.Int64), time_unit=epoch_unit)
                .dt.replace_time_zone(str(timezone.utc))
            )

        raise TypeError(f"Unsupported timestamp dtype for UTC normalization: {dtype!r}")

    @staticmethod
    def _infer_epoch_time_unit(frame: pl.DataFrame, column: str) -> str:
        """Infer the epoch unit for integer-backed timestamps using magnitude heuristics."""
        max_value = frame.select(pl.col(column).abs().max().alias("max_ts")).item()
        if max_value is None:
            return "s"

        if max_value < 10**11:
            return "s"
        if max_value < 10**14:
            return "ms"
        if max_value < 10**17:
            return "us"
        return "ns"
