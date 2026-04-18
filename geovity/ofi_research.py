"""ClickHouse research and OFI signal utilities for Geovity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import clickhouse_connect
import polars as pl
import pyarrow as pa


@dataclass(frozen=True)
class ClickHouseConfig:
    """Connection settings for ClickHouse over HTTP."""

    host: str = "192.168.100.17"
    port: int = 8123
    database: str = "geonera"
    username: str = "admin"
    password: str = "sans"


class GeovityClickHouseClient:
    """Thin ClickHouse client wrapper for research data access."""

    def __init__(self, config: Optional[ClickHouseConfig] = None) -> None:
        self.config = config or ClickHouseConfig()
        self._client = None

    def connect(self):
        """Create and cache a ClickHouse HTTP client instance."""
        try:
            if self._client is None:
                self._client = clickhouse_connect.get_client(
                    host=self.config.host,
                    port=self.config.port,
                    database=self.config.database,
                    username=self.config.username,
                    password=self.config.password,
                )
            return self._client
        except Exception as exc:
            raise ConnectionError(f"Failed to connect to ClickHouse: {exc}") from exc

    def fetch_data_for_research(
        self,
        instrument: str = "XAUUSD",
        timeframe: str = "m1",
        start: Optional[str] = None,
        end: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pl.DataFrame:
        """Fetch candle research data directly into a Polars DataFrame."""
        try:
            client = self.connect()

            filters = [
                "instrument = %(instrument)s",
                "timeframe = %(timeframe)s",
            ]
            parameters: dict[str, object] = {
                "instrument": instrument,
                "timeframe": timeframe,
            }

            if start is not None:
                filters.append("timestamp >= %(start)s")
                parameters["start"] = start

            if end is not None:
                filters.append("timestamp <= %(end)s")
                parameters["end"] = end

            limit_clause = ""
            if limit is not None:
                limit_clause = "\nLIMIT %(limit)s"
                parameters["limit"] = int(limit)

            # Build a parameterized query to keep filters explicit and reusable.
            query = f"""
                SELECT
                    timestamp,
                    close,
                    total_bid_volume,
                    total_ask_volume
                FROM candles
                WHERE {' AND '.join(filters)}
                ORDER BY timestamp ASC{limit_clause}
            """

            # Fetch as Arrow first, then materialize as Polars for efficient columnar processing.
            arrow_table: pa.Table = client.query_arrow(query=query, parameters=parameters)
            if arrow_table.num_rows == 0:
                return pl.DataFrame(
                    schema={
                        "timestamp": pl.Datetime(time_unit="us", time_zone="UTC"),
                        "close": pl.Decimal(precision=9, scale=5),
                        "total_bid_volume": pl.UInt64,
                        "total_ask_volume": pl.UInt64,
                    }
                )

            return (
                pl.from_arrow(arrow_table)
                .with_columns(
                    pl.from_epoch(pl.col("timestamp").cast(pl.Int64), time_unit="s")
                    .dt.replace_time_zone("UTC")
                    .alias("timestamp")
                )
                .rechunk()
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to fetch research data: {exc}") from exc


def fetch_data_for_research(
    instrument: str = "XAUUSD",
    timeframe: str = "m1",
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: Optional[int] = None,
    client: Optional[GeovityClickHouseClient] = None,
) -> pl.DataFrame:
    """Functional wrapper around the Geovity ClickHouse client."""
    try:
        research_client = client or GeovityClickHouseClient()
        return research_client.fetch_data_for_research(
            instrument=instrument,
            timeframe=timeframe,
            start=start,
            end=end,
            limit=limit,
        )
    except Exception as exc:
        raise RuntimeError(f"fetch_data_for_research failed: {exc}") from exc


def calculate_ofi_signals(
    df: pl.DataFrame,
    imb_threshold: float = 0.7,
    vol_percentile: float = 0.8,
) -> pl.DataFrame:
    """Calculate OFI-based long and short entry signals using Polars."""
    try:
        if not 0.0 <= vol_percentile <= 1.0:
            raise ValueError("vol_percentile must be between 0.0 and 1.0.")

        required_columns = {
            "timestamp",
            "close",
            "total_bid_volume",
            "total_ask_volume",
        }
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns: {missing}")

        if df.is_empty():
            return df.with_columns(
                pl.Series("total_volume", [], dtype=pl.Float64),
                pl.Series("imbalance_ratio", [], dtype=pl.Float64),
                pl.Series("entry_long", [], dtype=pl.Int8),
                pl.Series("entry_short", [], dtype=pl.Int8),
            )

        # Compute total volume once so it can be reused by the ratio and entry rules.
        enriched_df = df.with_columns(
            [
                (
                    pl.col("total_ask_volume").cast(pl.Float64)
                    + pl.col("total_bid_volume").cast(pl.Float64)
                ).alias("total_volume"),
            ]
        ).with_columns(
            [
                pl.when(pl.col("total_volume") > 0.0)
                .then(
                    (
                        pl.col("total_ask_volume").cast(pl.Float64)
                        - pl.col("total_bid_volume").cast(pl.Float64)
                    )
                    / pl.col("total_volume")
                )
                .otherwise(None)
                .alias("imbalance_ratio")
            ]
        )

        # Derive the dynamic volume threshold from the requested percentile.
        vol_thresh_val = (
            enriched_df.select(
                pl.col("total_volume")
                .quantile(vol_percentile, interpolation="nearest")
                .alias("vol_thresh_val")
            )
            .item()
        )

        return enriched_df.with_columns(
            [
                pl.when(
                    (pl.col("imbalance_ratio") > imb_threshold)
                    & (pl.col("total_volume") > pl.lit(vol_thresh_val))
                )
                .then(pl.lit(1, dtype=pl.Int8))
                .otherwise(pl.lit(0, dtype=pl.Int8))
                .alias("entry_long"),
                pl.when(
                    (pl.col("imbalance_ratio") < -imb_threshold)
                    & (pl.col("total_volume") > pl.lit(vol_thresh_val))
                )
                .then(pl.lit(-1, dtype=pl.Int8))
                .otherwise(pl.lit(0, dtype=pl.Int8))
                .alias("entry_short"),
            ]
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to calculate OFI signals: {exc}") from exc




if __name__ == "__main__":
    import polars as pl
    
    print("Mencoba koneksi dan menarik data dari ClickHouse...")
    # Menarik sedikit data saja untuk test (misal 5000 baris)
    df_raw = fetch_data_for_research(instrument="XAUUSD", timeframe="m1", limit=5000)
    
    print("\nData mentah berhasil ditarik!")
    print(df_raw.head(3)) # Tampilkan 3 baris pertama
    
    print("\nMenghitung sinyal OFI (Order Flow Imbalance)...")
    df_signals = calculate_ofi_signals(df_raw, imb_threshold=0.7, vol_percentile=0.8)
    
    # Memfilter hanya untuk melihat baris yang menghasilkan sinyal Beli (1) atau Jual (-1)
    triggered_signals = df_signals.filter(
        (pl.col("entry_long") == 1) | (pl.col("entry_short") == -1)
    )
    
    print(f"\nSelesai! Ditemukan {len(triggered_signals)} sinyal dari {len(df_signals)} baris data.")
    
    if len(triggered_signals) > 0:
        print("\nContoh baris yang menghasilkan sinyal:")
        print(triggered_signals.head(5))
    else:
        print("\nTidak ada sinyal yang menembus threshold (0.7) pada sampel data ini. Coba turunkan thresholdnya.")