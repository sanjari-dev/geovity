"""Pure price-action feature engineering from ClickHouse candle data."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd
import polars as pl

from trading_research.data.schemas import Instrument


@dataclass(frozen=True, slots=True)
class PriceActionFeatureConfig:
    """Configuration for price-action feature extraction."""

    volatility_window: int = 12
    anomaly_window: int = 24
    pressure_window: int = 8

    @property
    def warmup_period(self) -> int:
        """Return the minimum number of bars required before signals are valid."""
        return max(self.volatility_window, self.anomaly_window, self.pressure_window)


class PriceActionFeatures:
    """Derive raw candle, spread, and volume features without technical indicators."""

    def __init__(
        self,
        instrument: Instrument,
        *,
        epsilon: float = 1e-9,
    ) -> None:
        self._instrument = instrument
        self._epsilon = epsilon

    @property
    def instrument(self) -> Instrument:
        """Return the instrument whose pip size is used for feature normalization."""
        return self._instrument

    def build(
        self,
        candles: pl.DataFrame,
        config: PriceActionFeatureConfig,
    ) -> pl.DataFrame:
        """Build a feature table from normalized candle data."""
        if candles.is_empty():
            return candles

        eps = self._epsilon
        pip_size = self._instrument.pip_size

        sorted_frame = candles.sort("timestamp").with_row_index("__row_nr")

        candle_top = (
            pl.when(pl.col("close") >= pl.col("open"))
            .then(pl.col("close"))
            .otherwise(pl.col("open"))
        )
        candle_bottom = (
            pl.when(pl.col("close") <= pl.col("open"))
            .then(pl.col("close"))
            .otherwise(pl.col("open"))
        )

        base = sorted_frame.with_columns(
            [
                (pl.col("high") - pl.col("low")).alias("range_points"),
                (pl.col("close") - pl.col("open")).alias("body_points"),
                (pl.col("high") - candle_top).alias("upper_wick_points"),
                (candle_bottom - pl.col("low")).alias("lower_wick_points"),
                (pl.col("total_bid_volume").fill_null(0.0) + pl.col("total_ask_volume").fill_null(0.0)).alias("total_volume"),
                (pl.col("max_spread").fill_null(0.0) - pl.col("min_spread").fill_null(0.0)).alias("spread_volatility_points"),
                (pl.col("avg_spread").fill_null(0.0)).alias("avg_spread_points"),
                (pl.col("close") - pl.col("vwap").fill_null(pl.col("close"))).alias("vwap_distance_points"),
            ],
        )

        base = base.with_columns(
            [
                (pl.col("range_points") / pip_size).alias("range_pips"),
                (pl.col("body_points") / pip_size).alias("body_pips"),
                (pl.col("upper_wick_points") / pip_size).alias("upper_wick_pips"),
                (pl.col("lower_wick_points") / pip_size).alias("lower_wick_pips"),
                (pl.col("spread_volatility_points") / pip_size).alias("spread_volatility_pips"),
                (pl.col("avg_spread_points") / pip_size).alias("avg_spread_pips"),
                (pl.col("vwap_distance_points") / pip_size).alias("vwap_distance_pips"),
                pl.col("body_points").abs().alias("abs_body_points"),
            ],
        )

        base = base.with_columns(
            [
                pl.col("body_pips").abs().alias("abs_body_pips"),
                (
                    (pl.col("total_bid_volume").fill_null(0.0) - pl.col("total_ask_volume").fill_null(0.0))
                    / (pl.col("total_volume") + eps)
                ).alias("volume_imbalance"),
                (
                    pl.col("total_bid_volume").fill_null(0.0)
                    / (pl.col("total_ask_volume").fill_null(0.0) + eps)
                ).alias("bid_ask_volume_ratio"),
                (
                    pl.col("tick_count").fill_null(0.0)
                    / (pl.col("range_pips").abs() + 1.0)
                ).alias("tick_density"),
                (
                    (pl.col("close") - pl.col("low"))
                    / (pl.col("range_points") + eps)
                ).alias("close_location"),
                (
                    pl.col("abs_body_points")
                    / (pl.col("range_points") + eps)
                ).alias("body_to_range_ratio"),
                (
                    pl.col("upper_wick_points")
                    / (pl.col("range_points") + eps)
                ).alias("upper_wick_ratio"),
                (
                    pl.col("lower_wick_points")
                    / (pl.col("range_points") + eps)
                ).alias("lower_wick_ratio"),
                (
                    pl.col("spread_volatility_pips")
                    / (pl.col("range_pips").abs() + 1.0)
                ).alias("spread_to_range_ratio"),
            ],
        )

        enriched = base.with_columns(
            [
                pl.col("range_pips").rolling_mean(
                    window_size=config.volatility_window,
                    min_samples=config.volatility_window,
                ).alias("rolling_range_pips"),
                pl.col("range_pips").rolling_std(
                    window_size=config.volatility_window,
                    min_samples=config.volatility_window,
                ).alias("rolling_range_pips_std"),
                pl.col("total_volume").rolling_mean(
                    window_size=config.anomaly_window,
                    min_samples=config.anomaly_window,
                ).alias("rolling_total_volume"),
                pl.col("total_volume").rolling_std(
                    window_size=config.anomaly_window,
                    min_samples=config.anomaly_window,
                ).alias("rolling_total_volume_std"),
                pl.col("spread_volatility_pips").rolling_mean(
                    window_size=config.anomaly_window,
                    min_samples=config.anomaly_window,
                ).alias("rolling_spread_volatility_pips"),
                pl.col("spread_volatility_pips").rolling_std(
                    window_size=config.anomaly_window,
                    min_samples=config.anomaly_window,
                ).alias("rolling_spread_volatility_pips_std"),
                pl.col("tick_density").rolling_mean(
                    window_size=config.anomaly_window,
                    min_samples=config.anomaly_window,
                ).alias("rolling_tick_density"),
                pl.col("tick_density").rolling_std(
                    window_size=config.anomaly_window,
                    min_samples=config.anomaly_window,
                ).alias("rolling_tick_density_std"),
                pl.col("volume_imbalance").rolling_mean(
                    window_size=config.pressure_window,
                    min_samples=config.pressure_window,
                ).alias("rolling_volume_imbalance"),
                pl.col("close_location").rolling_mean(
                    window_size=config.pressure_window,
                    min_samples=config.pressure_window,
                ).alias("rolling_close_location"),
            ],
        ).with_columns(
            [
                (
                    (pl.col("total_volume") - pl.col("rolling_total_volume"))
                    / (pl.col("rolling_total_volume_std") + eps)
                ).alias("volume_zscore"),
                (
                    (pl.col("spread_volatility_pips") - pl.col("rolling_spread_volatility_pips"))
                    / (pl.col("rolling_spread_volatility_pips_std") + eps)
                ).alias("spread_zscore"),
                (
                    (pl.col("tick_density") - pl.col("rolling_tick_density"))
                    / (pl.col("rolling_tick_density_std") + eps)
                ).alias("tick_density_zscore"),
                (
                    (pl.col("range_pips") - pl.col("rolling_range_pips"))
                    / (pl.col("rolling_range_pips_std") + eps)
                ).alias("range_zscore"),
                (
                    (pl.col("body_pips") > 0).cast(pl.Int8)
                    * (
                        pl.col("body_to_range_ratio")
                        + pl.col("close_location")
                        + pl.col("rolling_volume_imbalance").fill_null(0.0).clip(-1.0, 1.0)
                    )
                ).alias("bullish_pressure_score"),
                (
                    (pl.col("body_pips") < 0).cast(pl.Int8)
                    * (
                        pl.col("body_to_range_ratio")
                        + (1.0 - pl.col("close_location"))
                        + (-pl.col("rolling_volume_imbalance").fill_null(0.0)).clip(-1.0, 1.0)
                    )
                ).alias("bearish_pressure_score"),
            ],
        ).with_columns(
            [
                (pl.col("__row_nr") + 1 >= config.warmup_period).alias("history_ready"),
            ],
        )

        return enriched.drop("__row_nr")

    def build_lookup(
        self,
        feature_frame: pl.DataFrame,
    ) -> dict[int, dict[str, object]]:
        """Build an integer-nanoseconds lookup keyed by candle timestamp."""
        if feature_frame.is_empty():
            return {}

        lookup: dict[int, dict[str, object]] = {}
        for row in feature_frame.iter_rows(named=True):
            timestamp_ns = pd.Timestamp(row["timestamp"]).value
            lookup[timestamp_ns] = row
        return lookup

    @staticmethod
    def infer_rr_values() -> tuple[float, ...]:
        """Return the allowed discrete RR matrix."""
        return (1.0, 1.5, 2.0, 2.5, 3.0)
