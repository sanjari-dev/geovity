"""Optuna objective for pure price-action strategy optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import optuna
import pandas as pd
import polars as pl

from trading_research.backtest.data_adapter import PolarsNautilusAdapter
from trading_research.backtest.nautilus_runner import BacktestRunOutput
from trading_research.backtest.nautilus_runner import NautilusBacktestRunner
from trading_research.backtest.nautilus_runner import NautilusRunnerConfig
from trading_research.data.cache import ParquetCacheManager
from trading_research.data.schemas import Instrument
from trading_research.data.schemas import Timeframe
from trading_research.features.price_action import PriceActionFeatureConfig
from trading_research.features.price_action import PriceActionFeatures
from trading_research.strategies.signal_logic import EntryStyle
from trading_research.strategies.signal_logic import PriceActionStrategy
from trading_research.strategies.signal_logic import PriceActionStrategyConfig


@dataclass(frozen=True, slots=True)
class OptimizationDataConfig:
    """Defines the cached dataset slice used by the Optuna objective."""

    instrument: Instrument
    timeframe: Timeframe
    candles_dataset: str = "candles"
    ticks_dataset: str = "ticks"
    start: datetime | None = None
    end: datetime | None = None


@dataclass(frozen=True, slots=True)
class ObjectivePenaltyConfig:
    """Scoring and feasibility thresholds."""

    min_profit_factor: float = 2.0
    min_avg_monthly_net_pips: float = 100.0
    min_avg_trades_per_month: float = 10.0
    max_avg_trades_per_month: float = 15.0
    failure_score: float = -1_000_000.0
    hard_penalty_weight: float = 1_000.0
    trade_count_target: float = 12.5


@dataclass(frozen=True, slots=True)
class ObjectiveEvaluation:
    """Serializable evaluation result stored on each trial."""

    score: float
    feasible: bool
    profit_factor: float
    avg_monthly_net_pips: float
    avg_trades_per_month: float
    total_net_pips: float
    total_trades: int
    positive_month_ratio: float

    def to_dict(self) -> dict[str, float | bool | int]:
        """Return a JSON-serializable representation."""
        return {
            "score": float(self.score),
            "feasible": bool(self.feasible),
            "profit_factor": float(self.profit_factor),
            "avg_monthly_net_pips": float(self.avg_monthly_net_pips),
            "avg_trades_per_month": float(self.avg_trades_per_month),
            "total_net_pips": float(self.total_net_pips),
            "total_trades": int(self.total_trades),
            "positive_month_ratio": float(self.positive_month_ratio),
        }


class OptunaObjective:
    """Callable Optuna objective integrating cache, features, and Nautilus backtests."""

    def __init__(
        self,
        cache_manager: ParquetCacheManager,
        data_config: OptimizationDataConfig,
        *,
        runner_config: NautilusRunnerConfig | None = None,
        adapter: PolarsNautilusAdapter | None = None,
        penalty_config: ObjectivePenaltyConfig | None = None,
    ) -> None:
        self._cache_manager = cache_manager
        self._data_config = data_config
        self._runner_config = runner_config or NautilusRunnerConfig(primary_timeframe=data_config.timeframe)
        self._adapter = adapter or PolarsNautilusAdapter()
        self._penalty_config = penalty_config or ObjectivePenaltyConfig()
        self._candles: pl.DataFrame | None = None
        self._ticks: pl.DataFrame | None = None

    def __call__(self, trial: optuna.Trial) -> float:
        """Execute one full backtest trial and return a maximization score."""
        candles, ticks = self._load_data()
        if candles.is_empty() or ticks.is_empty():
            raise ValueError("Optimization data is empty. Populate parquet cache before running Optuna.")

        strategy_config = self._sample_strategy_config(trial)
        feature_frame = PriceActionFeatures(self._data_config.instrument).build(
            candles,
            strategy_config.feature_config,
        )

        event_handler = PriceActionStrategy(
            config=strategy_config,
            feature_frame=feature_frame,
        )
        runner = NautilusBacktestRunner(
            self._adapter,
            config=self._runner_config,
            event_handler=event_handler,
        )

        output = runner.run(
            instrument=self._data_config.instrument,
            ticks=ticks,
            candles_by_timeframe={self._data_config.timeframe: candles},
        )

        evaluation = self._evaluate_output(output, candles)
        trial.set_user_attr("metrics", evaluation.to_dict())
        trial.set_user_attr("strategy_config", self._serialize_strategy_config(strategy_config))

        if not evaluation.feasible:
            return evaluation.score
        return evaluation.score

    def _load_data(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        if self._candles is None:
            candles = self._cache_manager.load(
                self._data_config.candles_dataset,
                instrument=self._data_config.instrument,
                start=self._data_config.start,
                end=self._data_config.end,
            )
            if "timeframe" in candles.columns:
                candles = candles.filter(pl.col("timeframe") == self._data_config.timeframe.value)
            self._candles = candles.sort("timestamp")

        if self._ticks is None:
            self._ticks = self._cache_manager.load(
                self._data_config.ticks_dataset,
                instrument=self._data_config.instrument,
                start=self._data_config.start,
                end=self._data_config.end,
            ).sort("timestamp")

        return self._candles, self._ticks

    def _sample_strategy_config(self, trial: optuna.Trial) -> PriceActionStrategyConfig:
        feature_config = PriceActionFeatureConfig(
            volatility_window=trial.suggest_int("volatility_window", 4, 24),
            anomaly_window=trial.suggest_int("anomaly_window", 8, 40),
            pressure_window=trial.suggest_int("pressure_window", 4, 16),
        )
        return PriceActionStrategyConfig(
            instrument=self._data_config.instrument,
            entry_style=EntryStyle(trial.suggest_categorical("entry_style", [item.value for item in EntryStyle])),
            feature_config=feature_config,
            max_risk_pips=trial.suggest_int("max_risk_pips", 10, 50),
            risk_scale=trial.suggest_float("risk_scale", 0.50, 1.75),
            rr=float(trial.suggest_categorical("rr", [1.0, 1.5, 2.0, 2.5, 3.0])),
            order_expiry_hours=trial.suggest_int("order_expiry_hours", 4, 48),
            cooldown_bars=trial.suggest_int("cooldown_bars", 1, 12),
            breakout_buffer_pips=trial.suggest_int("breakout_buffer_pips", 1, 8),
            pullback_fraction=trial.suggest_float("pullback_fraction", 0.15, 0.80),
            body_ratio_threshold=trial.suggest_float("body_ratio_threshold", 0.20, 0.85),
            wick_ratio_threshold=trial.suggest_float("wick_ratio_threshold", 0.10, 0.80),
            close_location_threshold=trial.suggest_float("close_location_threshold", 0.55, 0.95),
            volume_imbalance_threshold=trial.suggest_float("volume_imbalance_threshold", 0.02, 0.50),
            volume_zscore_threshold=trial.suggest_float("volume_zscore_threshold", 0.10, 2.50),
            spread_zscore_ceiling=trial.suggest_float("spread_zscore_ceiling", 0.25, 2.50),
            tick_density_zscore_threshold=trial.suggest_float("tick_density_zscore_threshold", -0.25, 2.50),
            range_zscore_threshold=trial.suggest_float("range_zscore_threshold", -0.25, 2.50),
            min_signal_score=trial.suggest_float("min_signal_score", 1.25, 4.00),
        )

    def _evaluate_output(
        self,
        output: BacktestRunOutput,
        candles: pl.DataFrame,
    ) -> ObjectiveEvaluation:
        monthly = self._build_monthly_trade_summary(
            positions_report=output.positions_report,
            candles=candles,
        )

        gross_win = monthly["gross_win_pips"].sum()
        gross_loss = monthly["gross_loss_pips"].sum()
        total_net_pips = monthly["net_pips"].sum()
        total_trades = int(monthly["trades"].sum())
        avg_monthly_net_pips = float(monthly["net_pips"].mean())
        avg_trades_per_month = float(monthly["trades"].mean())
        positive_month_ratio = float((monthly["net_pips"] > 0).mean()) if not monthly.empty else 0.0

        if gross_loss > 0:
            profit_factor = gross_win / gross_loss
        elif gross_win > 0:
            profit_factor = 10.0
        else:
            profit_factor = 0.0

        feasible = (
            profit_factor > self._penalty_config.min_profit_factor
            and avg_monthly_net_pips >= self._penalty_config.min_avg_monthly_net_pips
            and self._penalty_config.min_avg_trades_per_month <= avg_trades_per_month <= self._penalty_config.max_avg_trades_per_month
        )

        if feasible:
            score = (
                avg_monthly_net_pips * 4.0
                + min(profit_factor, 5.0) * 150.0
                + positive_month_ratio * 100.0
                - abs(avg_trades_per_month - self._penalty_config.trade_count_target) * 15.0
            )
        else:
            constraints_gap = (
                max(0.0, self._penalty_config.min_profit_factor - profit_factor)
                + max(0.0, self._penalty_config.min_avg_monthly_net_pips - avg_monthly_net_pips) / 25.0
                + max(0.0, self._penalty_config.min_avg_trades_per_month - avg_trades_per_month)
                + max(0.0, avg_trades_per_month - self._penalty_config.max_avg_trades_per_month)
            )
            score = self._penalty_config.failure_score - constraints_gap * self._penalty_config.hard_penalty_weight

        return ObjectiveEvaluation(
            score=score,
            feasible=feasible,
            profit_factor=float(profit_factor),
            avg_monthly_net_pips=avg_monthly_net_pips,
            avg_trades_per_month=avg_trades_per_month,
            total_net_pips=float(total_net_pips),
            total_trades=total_trades,
            positive_month_ratio=positive_month_ratio,
        )

    def _build_monthly_trade_summary(
        self,
        *,
        positions_report: pd.DataFrame,
        candles: pl.DataFrame,
    ) -> pd.DataFrame:
        timeline = candles.select("timestamp").to_pandas()["timestamp"]
        timeline = pd.to_datetime(timeline, utc=True)
        if timeline.empty:
            return pd.DataFrame(columns=["month", "net_pips", "trades", "gross_win_pips", "gross_loss_pips"])

        naive_timeline = timeline.dt.tz_localize(None)
        full_month_index = pd.period_range(
            naive_timeline.min().to_period("M"),
            naive_timeline.max().to_period("M"),
            freq="M",
        )

        if positions_report.empty:
            empty = pd.DataFrame(index=full_month_index)
            empty["net_pips"] = 0.0
            empty["trades"] = 0
            empty["gross_win_pips"] = 0.0
            empty["gross_loss_pips"] = 0.0
            return empty

        report = positions_report.copy()
        report = report[(~report["is_snapshot"]) & report["ts_closed"].notna()].copy()
        if report.empty:
            empty = pd.DataFrame(index=full_month_index)
            empty["net_pips"] = 0.0
            empty["trades"] = 0
            empty["gross_win_pips"] = 0.0
            empty["gross_loss_pips"] = 0.0
            return empty

        pip_size = self._data_config.instrument.pip_size
        report["pips"] = report.apply(
            lambda row: ((row["avg_px_close"] - row["avg_px_open"]) / pip_size)
            if row["entry"] == "BUY"
            else ((row["avg_px_open"] - row["avg_px_close"]) / pip_size),
            axis=1,
        )
        report["month"] = pd.to_datetime(report["ts_closed"], utc=True).dt.to_period("M")

        grouped = report.groupby("month").agg(
            net_pips=("pips", "sum"),
            trades=("pips", "size"),
            gross_win_pips=("pips", lambda values: values[values > 0].sum()),
            gross_loss_pips=("pips", lambda values: abs(values[values < 0].sum())),
        )
        grouped = grouped.reindex(full_month_index, fill_value=0.0)
        grouped["trades"] = grouped["trades"].astype(int)
        return grouped

    @staticmethod
    def _serialize_strategy_config(config: PriceActionStrategyConfig) -> dict[str, Any]:
        return {
            "entry_style": config.entry_style.value,
            "volatility_window": config.feature_config.volatility_window,
            "anomaly_window": config.feature_config.anomaly_window,
            "pressure_window": config.feature_config.pressure_window,
            "max_risk_pips": config.max_risk_pips,
            "risk_scale": config.risk_scale,
            "rr": config.rr,
            "order_expiry_hours": config.order_expiry_hours,
            "cooldown_bars": config.cooldown_bars,
            "breakout_buffer_pips": config.breakout_buffer_pips,
            "pullback_fraction": config.pullback_fraction,
            "body_ratio_threshold": config.body_ratio_threshold,
            "wick_ratio_threshold": config.wick_ratio_threshold,
            "close_location_threshold": config.close_location_threshold,
            "volume_imbalance_threshold": config.volume_imbalance_threshold,
            "volume_zscore_threshold": config.volume_zscore_threshold,
            "spread_zscore_ceiling": config.spread_zscore_ceiling,
            "tick_density_zscore_threshold": config.tick_density_zscore_threshold,
            "range_zscore_threshold": config.range_zscore_threshold,
            "min_signal_score": config.min_signal_score,
        }
