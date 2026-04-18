"""High-level NautilusTrader backtest runner with injectable execution services."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timezone
from typing import Protocol

import pandas as pd
import polars as pl

from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.results import BacktestResult
from nautilus_trader.config import LoggingConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import BookType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Currency
from nautilus_trader.model.objects import Money
from nautilus_trader.model.orders import Order
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderExpired
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.trading.strategy import Strategy

from trading_research.backtest.circuit_breaker import MonthlyRiskGuard
from trading_research.backtest.circuit_breaker import MonthlyRiskSnapshot
from trading_research.backtest.circuit_breaker import RiskGuardState
from trading_research.backtest.data_adapter import NautilusMarketDataBundle
from trading_research.backtest.data_adapter import PolarsNautilusAdapter
from trading_research.backtest.execution_model import OrderExecutionManager
from trading_research.data.schemas import Instrument as ResearchInstrument
from trading_research.data.schemas import Timeframe


class StrategyEventHandler(Protocol):
    """Protocol for strategy logic injected into the managed Nautilus strategy."""

    def on_start(
        self,
        strategy: "_ManagedExecutionStrategy",
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Handle strategy startup."""

    def on_bar(
        self,
        strategy: "_ManagedExecutionStrategy",
        bar: Bar,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Handle an incoming bar event."""

    def on_quote_tick(
        self,
        strategy: "_ManagedExecutionStrategy",
        tick: QuoteTick,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Handle an incoming quote tick."""

    def on_stop(
        self,
        strategy: "_ManagedExecutionStrategy",
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        """Handle strategy shutdown."""


class NullStrategyEventHandler:
    """Default no-op strategy logic used by the runner."""

    def on_start(
        self,
        strategy: "_ManagedExecutionStrategy",
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        return

    def on_bar(
        self,
        strategy: "_ManagedExecutionStrategy",
        bar: Bar,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        return

    def on_quote_tick(
        self,
        strategy: "_ManagedExecutionStrategy",
        tick: QuoteTick,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        return

    def on_stop(
        self,
        strategy: "_ManagedExecutionStrategy",
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        return


@dataclass(frozen=True, slots=True)
class NautilusVenueConfig:
    """Static venue settings for the simulated exchange."""

    venue: str = "SIM"
    oms_type: OmsType = OmsType.NETTING
    account_type: AccountType = AccountType.CASH
    starting_balances: tuple[str, ...] = ("1_000_000 USD",)
    base_currency: str | None = None
    book_type: BookType = BookType.L1_MBP
    reject_stop_orders: bool = True
    support_gtd_orders: bool = True
    support_contingent_orders: bool = True
    use_reduce_only: bool = True
    bar_execution: bool = True
    trade_execution: bool = True
    liquidity_consumption: bool = False


@dataclass(frozen=True, slots=True)
class NautilusRunnerConfig:
    """Top-level configuration for one backtest run."""

    trader_id: str = "BACKTESTER-001"
    log_level: str = "INFO"
    venue: NautilusVenueConfig = field(default_factory=NautilusVenueConfig)
    primary_timeframe: Timeframe | None = None
    run_analysis: bool = True


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    """Basic metrics returned after a completed Nautilus run."""

    instrument_id: str
    total_orders: int
    total_positions: int
    total_events: int
    elapsed_time: float
    iterations: int
    stats_pnls: dict[str, dict[str, float]]
    stats_returns: dict[str, float]
    risk_guard: MonthlyRiskSnapshot


@dataclass(frozen=True, slots=True)
class BacktestRunOutput:
    """Full output bundle from the backtest runner."""

    result: BacktestResult
    metrics: BacktestMetrics
    account_report: pd.DataFrame
    fills_report: pd.DataFrame
    positions_report: pd.DataFrame


class ManagedStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for the internal strategy wrapper."""

    instrument_id: InstrumentId
    bar_type: BarType | None = None
    subscribe_quote_ticks: bool = True
    subscribe_bars: bool = True


class _ManagedExecutionStrategy(Strategy):
    """Internal strategy that wires strategy logic, order expiry, and circuit breaker."""

    def __init__(
        self,
        config: ManagedStrategyConfig,
        event_handler: StrategyEventHandler,
        execution_manager: OrderExecutionManager,
        risk_guard: MonthlyRiskGuard,
    ) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._event_handler = event_handler
        self._execution_manager = execution_manager
        self._risk_guard = risk_guard

    def on_start(self) -> None:
        """Subscribe to the requested market data streams."""
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Could not find instrument for {self.config.instrument_id}")
            self.stop()
            return

        if self.config.subscribe_quote_ticks:
            self.subscribe_quote_ticks(self.config.instrument_id)

        if self.config.subscribe_bars and self.config.bar_type is not None:
            self.subscribe_bars(self.config.bar_type)

        self._event_handler.on_start(self, self._execution_manager, self._risk_guard)

    def on_stop(self) -> None:
        """Cancel orders, flatten positions, and unsubscribe on stop."""
        self._execution_manager.cancel_all(self)
        self.close_all_positions(self.config.instrument_id)

        if self.config.subscribe_quote_ticks:
            self.unsubscribe_quote_ticks(self.config.instrument_id)
        if self.config.subscribe_bars and self.config.bar_type is not None:
            self.unsubscribe_bars(self.config.bar_type)

        self._event_handler.on_stop(self, self._execution_manager, self._risk_guard)

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """Process quote events without look-ahead: only current tick is observed."""
        self._execution_manager.cancel_expired_orders(self)
        mark_price = (float(tick.bid_price) + float(tick.ask_price)) / 2.0
        self._update_risk_guard(mark_price=mark_price, timestamp=self.clock.utc_now())
        if not self._risk_guard.can_trade():
            return
        self._event_handler.on_quote_tick(self, tick, self._execution_manager, self._risk_guard)

    def on_bar(self, bar: Bar) -> None:
        """Process bar-close events without peeking into future bars."""
        self._execution_manager.cancel_expired_orders(self)
        self._update_risk_guard(mark_price=float(bar.close), timestamp=self.clock.utc_now())
        if not self._risk_guard.can_trade():
            return
        self._event_handler.on_bar(self, bar, self._execution_manager, self._risk_guard)

    def on_order_filled(self, event: OrderFilled) -> None:
        """Synchronize tracked orders after fills."""
        self._execution_manager.sync_order_state(self, event.client_order_id)

    def on_order_expired(self, event: OrderExpired) -> None:
        """Synchronize tracked orders after native GTD expiry."""
        self._execution_manager.sync_order_state(self, event.client_order_id)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        """Synchronize tracked orders after cancellations."""
        self._execution_manager.sync_order_state(self, event.client_order_id)

    def on_position_closed(self, event: PositionClosed) -> None:
        """Accumulate realized pips when positions close."""
        self._risk_guard.record_position_closed_event(event)

    def on_reset(self) -> None:
        """Reset transient references when the engine resets the strategy."""
        self.instrument = None

    def on_dispose(self) -> None:
        """Release references on strategy disposal."""
        self.instrument = None

    def _update_risk_guard(self, *, mark_price: float, timestamp: pd.Timestamp) -> None:
        floating_pips = 0.0
        for position in self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            floating_pips += self._risk_guard.calculate_open_position_pips(
                entry_side=position.entry,
                avg_px_open=float(position.avg_px_open),
                mark_price=mark_price,
            )
        self._risk_guard.update_floating_pips(timestamp, floating_pips)


class NautilusBacktestRunner:
    """Production-oriented wrapper around NautilusTrader's low-level backtest engine."""

    def __init__(
        self,
        adapter: PolarsNautilusAdapter,
        *,
        config: NautilusRunnerConfig | None = None,
        event_handler: StrategyEventHandler | None = None,
    ) -> None:
        self._adapter = adapter
        self._config = config or NautilusRunnerConfig()
        self._event_handler = event_handler or NullStrategyEventHandler()

    @property
    def config(self) -> NautilusRunnerConfig:
        """Return the runner configuration."""
        return self._config

    def run(
        self,
        *,
        instrument: ResearchInstrument,
        ticks: pl.DataFrame | None = None,
        candles_by_timeframe: dict[Timeframe, pl.DataFrame] | None = None,
    ) -> BacktestRunOutput:
        """Run a Nautilus backtest and return basic reports and metrics."""
        bundle = self._adapter.build_bundle(
            instrument=instrument,
            ticks=ticks,
            candles_by_timeframe=candles_by_timeframe,
        )
        primary_timeframe = self._resolve_primary_timeframe(candles_by_timeframe)
        primary_bar_type = bundle.bar_types.get(primary_timeframe) if primary_timeframe else None

        engine = BacktestEngine(config=self._build_engine_config())
        venue = Venue(self._config.venue.venue)
        engine.add_venue(
            venue=venue,
            oms_type=self._config.venue.oms_type,
            account_type=self._config.venue.account_type,
            base_currency=Currency.from_str(self._config.venue.base_currency) if self._config.venue.base_currency else None,
            starting_balances=[Money.from_str(balance) for balance in self._config.venue.starting_balances],
            book_type=self._config.venue.book_type,
            reject_stop_orders=self._config.venue.reject_stop_orders,
            support_gtd_orders=self._config.venue.support_gtd_orders,
            support_contingent_orders=self._config.venue.support_contingent_orders,
            use_reduce_only=self._config.venue.use_reduce_only,
            bar_execution=self._config.venue.bar_execution,
            trade_execution=self._config.venue.trade_execution,
            liquidity_consumption=self._config.venue.liquidity_consumption,
        )
        engine.add_instrument(bundle.instrument)

        if bundle.quote_ticks:
            engine.add_data(bundle.quote_ticks, sort=False)
        for timeframe in sorted(bundle.bars_by_timeframe, key=lambda item: item.value):
            bars = bundle.bars_by_timeframe[timeframe]
            if bars:
                engine.add_data(bars, sort=False)
        engine.sort_data()

        execution_manager = OrderExecutionManager(bundle.instrument.id)
        risk_guard = MonthlyRiskGuard(instrument)
        strategy = _ManagedExecutionStrategy(
            ManagedStrategyConfig(
                instrument_id=bundle.instrument.id,
                bar_type=primary_bar_type,
                subscribe_quote_ticks=bool(bundle.quote_ticks),
                subscribe_bars=primary_bar_type is not None,
            ),
            event_handler=self._event_handler,
            execution_manager=execution_manager,
            risk_guard=risk_guard,
        )
        risk_guard.set_trip_callback(lambda snapshot: execution_manager.flatten(strategy))
        engine.add_strategy(strategy)

        engine.run()
        result = engine.get_result()
        account_report = engine.trader.generate_account_report(venue)
        fills_report = engine.trader.generate_order_fills_report()
        positions_report = engine.trader.generate_positions_report()

        metrics = BacktestMetrics(
            instrument_id=str(bundle.instrument.id),
            total_orders=result.total_orders,
            total_positions=result.total_positions,
            total_events=result.total_events,
            elapsed_time=result.elapsed_time,
            iterations=result.iterations,
            stats_pnls=result.stats_pnls,
            stats_returns=result.stats_returns,
            risk_guard=risk_guard.snapshot,
        )

        engine.reset()
        engine.dispose()

        return BacktestRunOutput(
            result=result,
            metrics=metrics,
            account_report=account_report,
            fills_report=fills_report,
            positions_report=positions_report,
        )

    def _build_engine_config(self) -> BacktestEngineConfig:
        return BacktestEngineConfig(
            trader_id=TraderId(self._config.trader_id),
            logging=LoggingConfig(
                log_level=self._config.log_level,
                bypass_logging=True,
                log_colors=False,
            ),
            run_analysis=self._config.run_analysis,
        )

    def _resolve_primary_timeframe(
        self,
        candles_by_timeframe: dict[Timeframe, pl.DataFrame] | None,
    ) -> Timeframe | None:
        if self._config.primary_timeframe is not None:
            return self._config.primary_timeframe
        if not candles_by_timeframe:
            return None
        return sorted(candles_by_timeframe.keys(), key=lambda item: item.value)[0]
