"""Persist optimization results back into ClickHouse."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any

import pandas as pd

from trading_research.data.clickhouse_client import ClickHouseClient
from trading_research.data.schemas import Instrument
from trading_research.data.schemas import Timeframe
from trading_research.optimization.study_runner import OptimizationResult
from trading_research.reporting.top50_export import TopResultsExporter


@dataclass(frozen=True, slots=True)
class ClickHouseTableSpec:
    """ClickHouse table configuration for optimized strategies."""

    table_name: str = "top_strategies"


class OptunaClickHouseStorage:
    """Create and populate a MergeTree table for ranked strategies."""

    def __init__(
        self,
        clickhouse_client: ClickHouseClient,
        *,
        table_spec: ClickHouseTableSpec | None = None,
    ) -> None:
        self._clickhouse_client = clickhouse_client
        self._table_spec = table_spec or ClickHouseTableSpec()

    @property
    def table_name(self) -> str:
        """Return the configured storage table name."""
        return self._table_spec.table_name

    def create_table(self) -> None:
        """Create the `top_strategies` table if it does not already exist."""
        table_name = self._clickhouse_client.quote_identifier(self.table_name)
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            instrument String,
            timeframe String,
            study_name String,
            rank UInt16,
            trial_number UInt32,
            score Float64,
            feasible Bool,
            profit_factor Float64,
            avg_monthly_net_pips Float64,
            avg_trades_per_month Float64,
            total_net_pips Float64,
            total_trades UInt32,
            positive_month_ratio Float64,
            params_json String,
            metrics_json String,
            created_at DateTime64(3, 'UTC')
        )
        ENGINE = MergeTree
        ORDER BY (instrument, timeframe, score, created_at)
        """
        self._clickhouse_client.command(ddl)

    def insert_top_results(
        self,
        result: OptimizationResult,
        *,
        instrument: Instrument,
        timeframe: Timeframe,
        top_n: int = 50,
    ) -> int:
        """Insert Top-N result rows into ClickHouse and return inserted row count."""
        records = TopResultsExporter.format_records(
            result=result,
            instrument=instrument,
            timeframe=timeframe,
            top_n=top_n,
        )
        if not records:
            return 0

        dataframe = self._to_storage_frame(records)
        self._clickhouse_client.connect().insert_df(
            table=self.table_name,
            df=dataframe,
            column_names=list(dataframe.columns),
        )
        return len(dataframe.index)

    @staticmethod
    def _to_storage_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for record in records:
            rows.append(
                {
                    "instrument": record["instrument"],
                    "timeframe": record["timeframe"],
                    "study_name": record["study_name"],
                    "rank": int(record["rank"]),
                    "trial_number": int(record["trial_number"]),
                    "score": float(record["score"]),
                    "feasible": bool(record["feasible"]),
                    "profit_factor": float(record["profit_factor"]),
                    "avg_monthly_net_pips": float(record["avg_monthly_net_pips"]),
                    "avg_trades_per_month": float(record["avg_trades_per_month"]),
                    "total_net_pips": float(record["total_net_pips"]),
                    "total_trades": int(record["total_trades"]),
                    "positive_month_ratio": float(record["positive_month_ratio"]),
                    "params_json": json.dumps(record["params"], sort_keys=True, separators=(",", ":")),
                    "metrics_json": json.dumps(record["metrics"], sort_keys=True, separators=(",", ":")),
                    "created_at": pd.Timestamp(record.get("exported_at") or datetime.now(timezone.utc)),
                }
            )
        return pd.DataFrame(rows)
