"""Candle extraction service backed by ClickHouse."""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
from typing import Sequence

import polars as pl

from .clickhouse_client import ClickHouseClient
from .normalize import DataNormalizer
from .schemas import CANDLE_COLUMNS, CandleQuery
from .schemas import Instrument


class CandleExtractor:
    """Extract candle history using injected client and normalization services."""

    def __init__(
        self,
        clickhouse_client: ClickHouseClient,
        normalizer: DataNormalizer,
    ) -> None:
        self._clickhouse_client = clickhouse_client
        self._normalizer = normalizer

    def extract(self, request: CandleQuery) -> pl.DataFrame:
        """Load, normalize, and return candle data for a single instrument/timeframe."""
        columns = self._resolve_columns(request.columns)
        select_clause = self._build_select_clause(columns)
        quoted_table = self._clickhouse_client.quote_identifier(request.table_name)

        where_clauses = [
            "instrument = %(instrument)s",
            "timeframe = %(timeframe)s",
        ]
        parameters: dict[str, object] = {
            "instrument": str(request.instrument),
            "timeframe": request.timeframe.value,
        }

        if request.date_range.start is not None:
            where_clauses.append("timestamp >= %(start)s")
            parameters["start"] = request.date_range.start

        if request.date_range.end is not None:
            where_clauses.append("timestamp < %(end)s")
            parameters["end"] = request.date_range.end

        sql = f"""
        SELECT {select_clause}
        FROM {quoted_table}
        WHERE {' AND '.join(where_clauses)}
        ORDER BY instrument, timeframe, timestamp
        """

        frame = self._clickhouse_client.query_polars(sql, parameters=parameters)
        return self._normalizer.normalize_candles(frame)

    def get_time_bounds(
        self,
        instrument: Instrument,
        *,
        table_name: str = "candles",
    ) -> tuple[datetime | None, datetime | None]:
        """Return the earliest and latest candle timestamps for an instrument in UTC."""
        quoted_table = self._clickhouse_client.quote_identifier(table_name)
        sql = f"""
        SELECT
            min(timestamp) AS min_ts,
            max(timestamp) AS max_ts
        FROM {quoted_table}
        WHERE instrument = %(instrument)s
        """
        rows = self._clickhouse_client.query_rows(
            sql,
            parameters={"instrument": str(instrument)},
        )
        if not rows:
            return None, None

        row = rows[0]
        min_ts = self._ensure_utc(row.get("min_ts"))
        max_ts = self._ensure_utc(row.get("max_ts"))
        return min_ts, max_ts

    @staticmethod
    def _resolve_columns(columns: Sequence[str]) -> tuple[str, ...]:
        resolved = tuple(columns or CANDLE_COLUMNS)
        if not resolved:
            raise ValueError("At least one candle column must be requested.")
        return resolved

    def _build_select_clause(self, columns: Sequence[str]) -> str:
        """Build a SELECT list that normalizes Enum-backed columns to strings in ClickHouse."""
        expressions: list[str] = []
        for column in columns:
            quoted_column = self._clickhouse_client.quote_identifier(column)
            if column in {"instrument", "timeframe"}:
                expressions.append(f"CAST({quoted_column} AS String) AS {quoted_column}")
            else:
                expressions.append(quoted_column)
        return ", ".join(expressions)

    @staticmethod
    def _ensure_utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
