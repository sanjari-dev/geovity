"""Pure price-action strategy logic powered by candle microstructure features."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from enum import Enum

import pandas as pd
import polars as pl

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.enums import OrderSide

from trading_research.backtest.circuit_breaker import MonthlyRiskGuard
from trading_research.backtest.execution_model import LimitOrderRequest
from trading_research.backtest.execution_model import OrderExecutionManager
from trading_research.backtest.execution_model import StopLimitOrderRequest
from trading_research.backtest.nautilus_runner import StrategyEventHandler
from trading_research.data.schemas import Instrument
from trading_research.features.price_action import PriceActionFeatureConfig
from trading_research.features.price_action import PriceActionFeatures


class EntryStyle(str, Enum):
    """Allowed entry styles for the strategy."""

    LIMIT = "limit"
    STOP_LIMIT = "stop_limit"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class PriceActionStrategyConfig:
    """Parameter set optimized by Optuna for the price-action strategy."""

    instrument: Instrument
    trade_size: Decimal = Decimal("100000")
    entry_style: EntryStyle = EntryStyle.HYBRID
    feature_config: PriceActionFeatureConfig = PriceActionFeatureConfig()
    max_risk_pips: int = 30
    risk_scale: float = 1.0
    rr: float = 2.0
    order_expiry_hours: int = 24
    cooldown_bars: int = 3
    breakout_buffer_pips: int = 2
    pullback_fraction: float = 0.35
    body_ratio_threshold: float = 0.45
    wick_ratio_threshold: float = 0.30
    close_location_threshold: float = 0.65
    volume_imbalance_threshold: float = 0.10
    volume_zscore_threshold: float = 0.75
    spread_zscore_ceiling: float = 1.50
    tick_density_zscore_threshold: float = 0.25
    range_zscore_threshold: float = 0.35
    min_signal_score: float = 2.10


@dataclass(slots=True)
class ActiveTradePlan:
    """Tracks the active entry or position lifecycle."""

    side: OrderSide
    order_style: EntryStyle
    entry_price: float
    stop_price: float
    target_price: float
    risk_pips: float
    signal_timestamp_ns: int
    order_client_id: str | None = None
    position_open: bool = False
    exit_requested: bool = False


class PriceActionStrategy(StrategyEventHandler):
    """Implements a no-indicator strategy from pure candle/volume/spread features."""

    def __init__(
        self,
        config: PriceActionStrategyConfig,
        feature_frame: pl.DataFrame,
    ) -> None:
        self._config = config
        self._feature_engine = PriceActionFeatures(config.instrument)
        self._feature_lookup = self._feature_engine.build_lookup(feature_frame)
        self._active_trade: ActiveTradePlan | None = None
        self._cooldown_remaining = 0

    @property
    def config(self) -> PriceActionStrategyConfig:
        """Return the immutable strategy config."""
        return self._config

    def on_start(
        self,
        strategy,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Initialize transient state at strategy start."""
        self._active_trade = None
        self._cooldown_remaining = 0

    def on_stop(
        self,
        strategy,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Reset strategy state when the run stops."""
        self._active_trade = None
        self._cooldown_remaining = 0

    def on_quote_tick(
        self,
        strategy,
        tick: QuoteTick,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Monitor pending entries and open positions on each fresh quote."""
        self._sync_trade_state(strategy, execution_manager)
        if self._active_trade is None:
            return

        bid = float(tick.bid_price)
        ask = float(tick.ask_price)

        if self._active_trade.position_open:
            if self._should_exit_long(bid, ask):
                self._request_exit(strategy, execution_manager)
            elif self._should_exit_short(bid, ask):
                self._request_exit(strategy, execution_manager)

    def on_bar(
        self,
        strategy,
        bar: Bar,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Generate new entry orders from completed bar-close information only."""
        self._sync_trade_state(strategy, execution_manager)
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        feature_row = self._feature_lookup.get(int(bar.ts_event))
        if feature_row is None or not bool(feature_row.get("history_ready", False)):
            return
        if self._active_trade is not None:
            return
        if self._cooldown_remaining > 0:
            return
        if not risk_guard.can_trade():
            return

        signal = self._select_signal(feature_row)
        if signal is None:
            return

        side, style, strength = signal
        if strength < self._config.min_signal_score:
            return

        risk_pips = self._calculate_dynamic_risk_pips(feature_row)
        plan = self._build_trade_plan(
            side=side,
            style=style,
            feature_row=feature_row,
            risk_pips=risk_pips,
        )
        self._submit_trade_plan(strategy, execution_manager, plan)

    def _select_signal(
        self,
        feature_row: dict[str, object],
    ) -> tuple[OrderSide, EntryStyle, float] | None:
        bullish_breakout = self._is_bullish_breakout(feature_row)
        bearish_breakout = self._is_bearish_breakout(feature_row)
        bullish_pullback = self._is_bullish_pullback(feature_row)
        bearish_pullback = self._is_bearish_pullback(feature_row)

        bullish_score = 0.0
        bearish_score = 0.0
        if bullish_breakout:
            bullish_score = max(bullish_score, float(feature_row["bullish_pressure_score"]) + float(feature_row["range_zscore"]))
        if bullish_pullback:
            bullish_score = max(
                bullish_score,
                float(feature_row["lower_wick_ratio"]) + float(feature_row["volume_imbalance"]) + abs(float(feature_row["vwap_distance_pips"])) / max(self._config.max_risk_pips, 1),
            )
        if bearish_breakout:
            bearish_score = max(bearish_score, float(feature_row["bearish_pressure_score"]) + float(feature_row["range_zscore"]))
        if bearish_pullback:
            bearish_score = max(
                bearish_score,
                float(feature_row["upper_wick_ratio"]) + abs(float(feature_row["volume_imbalance"])) + abs(float(feature_row["vwap_distance_pips"])) / max(self._config.max_risk_pips, 1),
            )

        if bullish_score <= 0 and bearish_score <= 0:
            return None
        if bullish_score > bearish_score * 1.02:
            style = self._resolve_entry_style(prefer_breakout=bullish_breakout, prefer_pullback=bullish_pullback)
            return OrderSide.BUY, style, bullish_score
        if bearish_score > bullish_score * 1.02:
            style = self._resolve_entry_style(prefer_breakout=bearish_breakout, prefer_pullback=bearish_pullback)
            return OrderSide.SELL, style, bearish_score
        return None

    def _resolve_entry_style(
        self,
        *,
        prefer_breakout: bool,
        prefer_pullback: bool,
    ) -> EntryStyle:
        if self._config.entry_style != EntryStyle.HYBRID:
            return self._config.entry_style
        if prefer_breakout and not prefer_pullback:
            return EntryStyle.STOP_LIMIT
        if prefer_pullback and not prefer_breakout:
            return EntryStyle.LIMIT
        if prefer_breakout:
            return EntryStyle.STOP_LIMIT
        return EntryStyle.LIMIT

    def _calculate_dynamic_risk_pips(self, feature_row: dict[str, object]) -> float:
        rolling_range_pips = float(feature_row.get("rolling_range_pips") or 0.0)
        instantaneous_range = float(feature_row.get("range_pips") or 0.0)
        volatility_pips = max(rolling_range_pips, instantaneous_range, 1.0)
        dynamic_risk = volatility_pips * self._config.risk_scale
        return float(min(max(dynamic_risk, 10.0), float(self._config.max_risk_pips)))

    def _build_trade_plan(
        self,
        *,
        side: OrderSide,
        style: EntryStyle,
        feature_row: dict[str, object],
        risk_pips: float,
    ) -> ActiveTradePlan:
        pip = self._config.instrument.pip_size
        current_close = float(feature_row["close"])
        current_high = float(feature_row["high"])
        current_low = float(feature_row["low"])
        current_range = float(feature_row["range_points"])
        vwap_raw = feature_row.get("vwap")
        vwap = current_close if vwap_raw is None else float(vwap_raw)

        if style == EntryStyle.STOP_LIMIT:
            buffer_points = self._config.breakout_buffer_pips * pip
            if side == OrderSide.BUY:
                entry_price = current_high + buffer_points
                stop_price = entry_price - risk_pips * pip
                target_price = entry_price + risk_pips * self._config.rr * pip
            else:
                entry_price = current_low - buffer_points
                stop_price = entry_price + risk_pips * pip
                target_price = entry_price - risk_pips * self._config.rr * pip
        else:
            pullback_points = max(current_range * self._config.pullback_fraction, pip)
            if side == OrderSide.BUY:
                entry_price = min(current_close, vwap) - pullback_points * 0.25
                stop_price = entry_price - risk_pips * pip
                target_price = entry_price + risk_pips * self._config.rr * pip
            else:
                entry_price = max(current_close, vwap) + pullback_points * 0.25
                stop_price = entry_price + risk_pips * pip
                target_price = entry_price - risk_pips * self._config.rr * pip

        return ActiveTradePlan(
            side=side,
            order_style=style,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            risk_pips=risk_pips,
            signal_timestamp_ns=pd.Timestamp(feature_row["timestamp"]).value,
        )

    def _submit_trade_plan(
        self,
        strategy,
        execution_manager: OrderExecutionManager,
        plan: ActiveTradePlan,
    ) -> None:
        expire_after = timedelta(hours=self._config.order_expiry_hours)
        if plan.order_style == EntryStyle.STOP_LIMIT:
            request = StopLimitOrderRequest(
                order_side=plan.side,
                quantity=self._config.trade_size,
                price=plan.entry_price,
                trigger_price=plan.entry_price,
                expire_after=expire_after,
            )
            order = execution_manager.submit_stop_limit_order(strategy, request)
        else:
            request = LimitOrderRequest(
                order_side=plan.side,
                quantity=self._config.trade_size,
                price=plan.entry_price,
                expire_after=expire_after,
            )
            order = execution_manager.submit_limit_order(strategy, request)

        plan.order_client_id = str(order.client_order_id)
        self._active_trade = plan

    def _sync_trade_state(self, strategy, execution_manager: OrderExecutionManager) -> None:
        open_positions = list(
            strategy.cache.positions_open(
                instrument_id=strategy.config.instrument_id,
                strategy_id=strategy.id,
            ),
        )
        open_orders = list(
            strategy.cache.orders_open(
                instrument_id=strategy.config.instrument_id,
                strategy_id=strategy.id,
            ),
        ) + list(
            strategy.cache.orders_inflight(
                instrument_id=strategy.config.instrument_id,
                strategy_id=strategy.id,
            ),
        )

        if self._active_trade is None:
            return

        self._active_trade.position_open = bool(open_positions)
        if self._active_trade.position_open:
            self._active_trade.exit_requested = False
            return

        if not open_orders:
            self._active_trade = None
            self._cooldown_remaining = self._config.cooldown_bars

    def _should_exit_long(self, bid: float, ask: float) -> bool:
        if self._active_trade is None or self._active_trade.side != OrderSide.BUY:
            return False
        return bid <= self._active_trade.stop_price or bid >= self._active_trade.target_price

    def _should_exit_short(self, bid: float, ask: float) -> bool:
        if self._active_trade is None or self._active_trade.side != OrderSide.SELL:
            return False
        return ask >= self._active_trade.stop_price or ask <= self._active_trade.target_price

    def _request_exit(self, strategy, execution_manager: OrderExecutionManager) -> None:
        if self._active_trade is None or self._active_trade.exit_requested:
            return
        self._active_trade.exit_requested = True
        execution_manager.cancel_all(strategy)
        strategy.close_all_positions(strategy.config.instrument_id)

    def _is_bullish_breakout(self, row: dict[str, object]) -> bool:
        return (
            float(row["body_pips"]) > 0.0
            and float(row["body_to_range_ratio"]) >= self._config.body_ratio_threshold
            and float(row["close_location"]) >= self._config.close_location_threshold
            and float(row["volume_imbalance"]) >= self._config.volume_imbalance_threshold
            and float(row["volume_zscore"]) >= self._config.volume_zscore_threshold
            and float(row["spread_zscore"]) <= self._config.spread_zscore_ceiling
            and float(row["tick_density_zscore"]) >= self._config.tick_density_zscore_threshold
            and float(row["range_zscore"]) >= self._config.range_zscore_threshold
        )

    def _is_bearish_breakout(self, row: dict[str, object]) -> bool:
        return (
            float(row["body_pips"]) < 0.0
            and float(row["body_to_range_ratio"]) >= self._config.body_ratio_threshold
            and float(row["close_location"]) <= (1.0 - self._config.close_location_threshold)
            and float(row["volume_imbalance"]) <= -self._config.volume_imbalance_threshold
            and float(row["volume_zscore"]) >= self._config.volume_zscore_threshold
            and float(row["spread_zscore"]) <= self._config.spread_zscore_ceiling
            and float(row["tick_density_zscore"]) >= self._config.tick_density_zscore_threshold
            and float(row["range_zscore"]) >= self._config.range_zscore_threshold
        )

    def _is_bullish_pullback(self, row: dict[str, object]) -> bool:
        return (
            float(row["lower_wick_ratio"]) >= self._config.wick_ratio_threshold
            and float(row["close_location"]) > 0.50
            and float(row["volume_imbalance"]) > 0.0
            and float(row["spread_zscore"]) <= self._config.spread_zscore_ceiling
            and float(row["vwap_distance_pips"]) >= -float(self._config.max_risk_pips) * 0.25
        )

    def _is_bearish_pullback(self, row: dict[str, object]) -> bool:
        return (
            float(row["upper_wick_ratio"]) >= self._config.wick_ratio_threshold
            and float(row["close_location"]) < 0.50
            and float(row["volume_imbalance"]) < 0.0
            and float(row["spread_zscore"]) <= self._config.spread_zscore_ceiling
            and float(row["vwap_distance_pips"]) <= float(self._config.max_risk_pips) * 0.25
        )
