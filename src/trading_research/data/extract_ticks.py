"""Tick extraction service backed by ClickHouse."""

from __future__ import annotations

from typing import Sequence

import polars as pl

from .clickhouse_client import ClickHouseClient
from .normalize import DataNormalizer
from .schemas import TICK_COLUMNS, TickQuery


class TickExtractor:
    """Extract bid/ask tick history using injected services."""

    def __init__(
        self,
        clickhouse_client: ClickHouseClient,
        normalizer: DataNormalizer,
    ) -> None:
        self._clickhouse_client = clickhouse_client
        self._normalizer = normalizer

    def extract(self, request: TickQuery) -> pl.DataFrame:
        """Load, normalize, and return tick data for a single instrument."""
        columns = self._resolve_columns(request.columns)
        select_clause = self._build_select_clause(columns)
        quoted_table = self._clickhouse_client.quote_identifier(request.table_name)

        where_clauses = ["instrument = %(instrument)s"]
        parameters: dict[str, object] = {"instrument": str(request.instrument)}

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
        ORDER BY instrument, timestamp, bid, ask
        """

        frame = self._clickhouse_client.query_polars(sql, parameters=parameters)
        return self._normalizer.normalize_ticks(frame)

    @staticmethod
    def _resolve_columns(columns: Sequence[str]) -> tuple[str, ...]:
        resolved = tuple(columns or TICK_COLUMNS)
        if not resolved:
            raise ValueError("At least one tick column must be requested.")
        return resolved

    def _build_select_clause(self, columns: Sequence[str]) -> str:
        """Build a SELECT list that normalizes Enum-backed columns to strings in ClickHouse."""
        expressions: list[str] = []
        for column in columns:
            quoted_column = self._clickhouse_client.quote_identifier(column)
            if column == "instrument":
                expressions.append(f"CAST({quoted_column} AS String) AS {quoted_column}")
            else:
                expressions.append(quoted_column)
        return ", ".join(expressions)
