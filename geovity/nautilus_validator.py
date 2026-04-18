"""Nautilus Trader tick-level validator for Geovity OFI parameters.

This module provides an event-driven validation scaffold using raw ClickHouse tick data.
It intentionally keeps the data engineering path explicit: ClickHouse -> Polars ->
Nautilus QuoteTick objects -> ParquetDataCatalog -> BacktestNode.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import pandas as pd
import polars as pl

from nautilus_trader.backtest.node import BacktestNode
from nautilus_trader.config import BacktestDataConfig
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import BacktestRunConfig
from nautilus_trader.config import BacktestVenueConfig
from nautilus_trader.config import FillModelConfig
from nautilus_trader.config import ImportableFillModelConfig
from nautilus_trader.config import ImportableLatencyModelConfig
from nautilus_trader.config import ImportableStrategyConfig
from nautilus_trader.config import LatencyModelConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.config import RiskEngineConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.orders import MarketOrder
from nautilus_trader.persistence.catalog.parquet import ParquetDataCatalog
from nautilus_trader.persistence.catalog.singleton import clear_singleton_instances
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.trading.strategy import Strategy

try:
    # Support direct execution from the same directory.
    from ofi_research import GeovityClickHouseClient
except ImportError:  # pragma: no cover
    # Support package-style imports when loaded as a module.
    from .ofi_research import GeovityClickHouseClient


VENUE_NAME = "SIM"
DEFAULT_INSTRUMENT = "XAUUSD"
DEFAULT_TRADE_SIZE = Decimal("1000")
DEFAULT_IMB_THRESHOLD = 0.0015
DEFAULT_SL_STOP = 0.0046
DEFAULT_TP_STOP = 0.0010
DEFAULT_WINDOW_SECONDS = 60
DEFAULT_LATENCY_NANOS = 50_000_000  # 50 milliseconds.


class OrderFlowTickStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for the tick-level OFI validation strategy."""

    instrument_id: InstrumentId
    trade_size: Decimal = DEFAULT_TRADE_SIZE
    imb_threshold: float = DEFAULT_IMB_THRESHOLD
    sl_stop: float = DEFAULT_SL_STOP
    tp_stop: float = DEFAULT_TP_STOP
    window_seconds: int = DEFAULT_WINDOW_SECONDS
    log_data: bool = False
    close_positions_on_stop: bool = True


class OrderFlowTickStrategy(Strategy):
    """Event-driven tick strategy that validates OFI parameters on QuoteTick data."""

    def __init__(self, config: OrderFlowTickStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._trade_qty: Quantity | None = None
        self._window_start_ns: int | None = None
        self._bid_volume: float = 0.0
        self._ask_volume: float = 0.0
        self._entry_price: float | None = None

    def on_start(self) -> None:
        """Subscribe to quote ticks when the strategy starts."""
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Could not find instrument for {self.config.instrument_id}")
            self.stop()
            return

        self._trade_qty = self.instrument.make_qty(self.config.trade_size)
        self.subscribe_quote_ticks(self.config.instrument_id)

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """Accumulate tick volumes, manage risk, and submit market orders."""
        if self.instrument is None or self._trade_qty is None:
            return

        mid_price = self._mid_price(tick)
        self._manage_open_position(mid_price)

        if self._window_start_ns is None:
            self._window_start_ns = tick.ts_event

        self._bid_volume += float(tick.bid_size)
        self._ask_volume += float(tick.ask_size)

        elapsed_ns = tick.ts_event - self._window_start_ns
        if elapsed_ns < self.config.window_seconds * 1_000_000_000:
            return

        total_volume = self._bid_volume + self._ask_volume
        if total_volume <= 0.0:
            self._reset_window(tick.ts_event)
            return

        imbalance_ratio = (self._ask_volume - self._bid_volume) / total_volume

        if imbalance_ratio > self.config.imb_threshold:
            self._enter_long(mid_price)
        elif imbalance_ratio < -self.config.imb_threshold:
            self._enter_short(mid_price)

        self._reset_window(tick.ts_event)

    def _enter_long(self, reference_price: float) -> None:
        """Submit a market buy order when the strategy is flat or short."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id)

        order = self._market_order(OrderSide.BUY)
        self.submit_order(order)
        self._entry_price = reference_price

    def _enter_short(self, reference_price: float) -> None:
        """Submit a market sell order when the strategy is flat or long."""
        if self.portfolio.is_net_short(self.config.instrument_id):
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id)

        order = self._market_order(OrderSide.SELL)
        self.submit_order(order)
        self._entry_price = reference_price

    def _market_order(self, side: OrderSide) -> MarketOrder:
        """Create a market order using the configured validation trade size."""
        if self._trade_qty is None:
            raise RuntimeError("Trade quantity is not initialized.")

        return self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=self._trade_qty,
            time_in_force=TimeInForce.GTC,
        )

    def _manage_open_position(self, mid_price: float) -> None:
        """Apply simple stop-loss and take-profit protection to open positions."""
        if self._entry_price is None:
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            stop_price = self._entry_price * (1.0 - self.config.sl_stop)
            take_profit_price = self._entry_price * (1.0 + self.config.tp_stop)
            if mid_price <= stop_price or mid_price >= take_profit_price:
                self.close_all_positions(self.config.instrument_id)
                self._entry_price = None
        elif self.portfolio.is_net_short(self.config.instrument_id):
            stop_price = self._entry_price * (1.0 + self.config.sl_stop)
            take_profit_price = self._entry_price * (1.0 - self.config.tp_stop)
            if mid_price >= stop_price or mid_price <= take_profit_price:
                self.close_all_positions(self.config.instrument_id)
                self._entry_price = None
        else:
            self._entry_price = None

    def _mid_price(self, tick: QuoteTick) -> float:
        """Return the current top-of-book midpoint."""
        bid = float(tick.bid_price)
        ask = float(tick.ask_price)
        return (bid + ask) / 2.0

    def _reset_window(self, ts_event: int) -> None:
        """Reset rolling OFI volume accumulators after a completed window."""
        self._window_start_ns = ts_event
        self._bid_volume = 0.0
        self._ask_volume = 0.0

    def on_stop(self) -> None:
        """Cancel working orders and optionally flatten positions on stop."""
        self.cancel_all_orders(self.config.instrument_id)
        if self.config.close_positions_on_stop:
            self.close_all_positions(self.config.instrument_id)
        self.unsubscribe_quote_ticks(self.config.instrument_id)


def normalize_instrument_symbol(symbol: str) -> str:
    """Convert database symbols such as XAUUSD into Nautilus-friendly XAU/USD."""
    clean_symbol = symbol.replace("/", "").upper()
    if len(clean_symbol) != 6:
        return symbol.upper()
    return f"{clean_symbol[:3]}/{clean_symbol[3:]}"


def create_validation_instrument(symbol: str = DEFAULT_INSTRUMENT) -> Instrument:
    """Create a simulated FX/metal instrument for the Nautilus venue."""
    return TestInstrumentProvider.default_fx_ccy(
        normalize_instrument_symbol(symbol),
        venue=Venue(VENUE_NAME),
    )


def fetch_tick_sample(
    instrument: str = DEFAULT_INSTRUMENT,
    start: datetime | str | None = None,
    duration_days: int = 1,
    limit: Optional[int] = None,
    client: Optional[GeovityClickHouseClient] = None,
) -> pl.DataFrame:
    """Fetch a raw ClickHouse tick sample as a Polars DataFrame."""
    try:
        db_client = client or GeovityClickHouseClient()
        ch = db_client.connect()

        if start is None:
            result = ch.query(
                "SELECT min(timestamp) FROM ticks WHERE instrument={instrument:String}",
                parameters={"instrument": instrument},
            )
            start = result.result_rows[0][0]
            if start is None:
                raise ValueError(f"No ticks found for instrument={instrument}")

        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        else:
            start_ts = start_ts.tz_convert("UTC")
        end_ts = start_ts + pd.Timedelta(days=duration_days)

        parameters: dict[str, object] = {
            "instrument": instrument,
            "start": start_ts.to_pydatetime(),
            "end": end_ts.to_pydatetime(),
        }
        limit_clause = ""
        if limit is not None:
            limit_clause = "\nLIMIT {limit:UInt64}"
            parameters["limit"] = int(limit)

        query = f"""
            SELECT
                timestamp,
                toString(instrument) AS instrument,
                bid,
                ask,
                bid_volume,
                ask_volume
            FROM ticks
            WHERE instrument = {{instrument:String}}
              AND timestamp >= {{start:DateTime64(6, 'UTC')}}
              AND timestamp < {{end:DateTime64(6, 'UTC')}}
            ORDER BY timestamp ASC{limit_clause}
        """

        arrow_table = ch.query_arrow(query=query, parameters=parameters)
        return pl.from_arrow(arrow_table).rechunk()
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch tick sample: {exc}") from exc


def ticks_to_quote_ticks(df: pl.DataFrame, instrument: Instrument) -> list[QuoteTick]:
    """Convert raw tick rows into Nautilus QuoteTick objects."""
    try:
        required_columns = {"timestamp", "bid", "ask", "bid_volume", "ask_volume"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required tick columns: {missing}")

        quote_ticks: list[QuoteTick] = []
        for row in df.iter_rows(named=True):
            ts = pd.Timestamp(row["timestamp"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            ts_ns = int(ts.value)

            quote_ticks.append(
                QuoteTick(
                    instrument_id=instrument.id,
                    bid_price=instrument.make_price(row["bid"]),
                    ask_price=instrument.make_price(row["ask"]),
                    bid_size=instrument.make_qty(row["bid_volume"]),
                    ask_size=instrument.make_qty(row["ask_volume"]),
                    ts_event=ts_ns,
                    ts_init=ts_ns,
                )
            )

        quote_ticks.sort(key=lambda tick: tick.ts_event)
        return quote_ticks
    except Exception as exc:
        raise RuntimeError(f"Failed to convert ticks to QuoteTick objects: {exc}") from exc


def build_data_catalog(
    df: pl.DataFrame,
    instrument: Instrument,
    catalog_path: Path,
) -> ParquetDataCatalog:
    """Write the instrument and QuoteTick data into a Nautilus ParquetDataCatalog."""
    try:
        clear_singleton_instances(ParquetDataCatalog)
        catalog = ParquetDataCatalog(path=catalog_path.as_posix(), fs_protocol="file")
        if not catalog.fs.isdir(catalog.path):
            catalog.fs.mkdir(catalog.path, create_parents=True)

        quote_ticks = ticks_to_quote_ticks(df, instrument)
        if not quote_ticks:
            raise ValueError("No QuoteTick objects were created from the input tick sample.")

        catalog.write_data([instrument])
        catalog.write_data(quote_ticks)
        return catalog
    except Exception as exc:
        raise RuntimeError(f"Failed to build Nautilus DataCatalog: {exc}") from exc


def strategy_import_path() -> str:
    """Return the import path for strategy classes in direct or package execution."""
    if __name__ == "__main__" and __package__:
        return f"{__package__}.nautilus_validator"
    if __name__ == "__main__":
        return Path(__file__).stem
    return __name__


def build_backtest_config(
    catalog: ParquetDataCatalog,
    instrument: Instrument,
    imb_threshold: float = DEFAULT_IMB_THRESHOLD,
    sl_stop: float = DEFAULT_SL_STOP,
    tp_stop: float = DEFAULT_TP_STOP,
) -> BacktestRunConfig:
    """Build a Nautilus BacktestRunConfig with latency and slippage simulation."""
    try:
        module_path = strategy_import_path()
        strategy_config = ImportableStrategyConfig(
            strategy_path=f"{module_path}:OrderFlowTickStrategy",
            config_path=f"{module_path}:OrderFlowTickStrategyConfig",
            config={
                "instrument_id": str(instrument.id),
                "trade_size": str(DEFAULT_TRADE_SIZE),
                "imb_threshold": imb_threshold,
                "sl_stop": sl_stop,
                "tp_stop": tp_stop,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "log_data": False,
            },
        )

        venue_config = BacktestVenueConfig(
            name=VENUE_NAME,
            oms_type="NETTING",
            account_type="MARGIN",
            base_currency="USD",
            starting_balances=["1000000 USD"],
            book_type="L1_MBP",
            fill_model=ImportableFillModelConfig(
                fill_model_path="nautilus_trader.backtest.models.fill:FillModel",
                config_path="nautilus_trader.config:FillModelConfig",
                config={
                    "prob_fill_on_limit": FillModelConfig().prob_fill_on_limit,
                    "prob_slippage": 1.0,
                    "random_seed": 42,
                },
            ),
            latency_model=ImportableLatencyModelConfig(
                latency_model_path="nautilus_trader.backtest.models.latency:LatencyModel",
                config_path="nautilus_trader.config:LatencyModelConfig",
                config={
                    "base_latency_nanos": DEFAULT_LATENCY_NANOS,
                    "insert_latency_nanos": DEFAULT_LATENCY_NANOS,
                    "update_latency_nanos": DEFAULT_LATENCY_NANOS,
                    "cancel_latency_nanos": DEFAULT_LATENCY_NANOS,
                },
            ),
        )

        engine_config = BacktestEngineConfig(
            trader_id="GEOVITY-001",
            logging=LoggingConfig(log_level="INFO"),
            risk_engine=RiskEngineConfig(bypass=True),
            strategies=[strategy_config],
        )

        data_config = BacktestDataConfig(
            catalog_path=str(catalog.path),
            catalog_fs_protocol=catalog.fs_protocol,
            data_cls=QuoteTick.fully_qualified_name(),
            instrument_id=str(instrument.id),
        )

        return BacktestRunConfig(
            engine=engine_config,
            venues=[venue_config],
            data=[data_config],
            chunk_size=50_000,
            raise_exception=True,
            dispose_on_completion=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to build Nautilus backtest config: {exc}") from exc


def run_tick_validation(
    instrument_symbol: str = DEFAULT_INSTRUMENT,
    start: datetime | str | None = None,
    duration_days: int = 1,
    limit: Optional[int] = 250_000,
) -> list:
    """Fetch ticks, build a Nautilus catalog, run BacktestNode, and return results."""
    try:
        raw_ticks = fetch_tick_sample(
            instrument=instrument_symbol,
            start=start,
            duration_days=duration_days,
            limit=limit,
        )
        if raw_ticks.is_empty():
            raise ValueError("The tick sample is empty; cannot run validation.")

        instrument = create_validation_instrument(instrument_symbol)
        with TemporaryDirectory(prefix="geovity_nautilus_") as tmp_dir:
            catalog = build_data_catalog(
                df=raw_ticks,
                instrument=instrument,
                catalog_path=Path(tmp_dir),
            )
            config = build_backtest_config(catalog=catalog, instrument=instrument)
            node = BacktestNode(configs=[config])
            return node.run()
    except Exception as exc:
        raise RuntimeError(f"Tick validation failed: {exc}") from exc


def print_backtest_report(results: list) -> None:
    """Print a compact final performance report from Nautilus BacktestResult objects."""
    for idx, result in enumerate(results, start=1):
        result_dict = asdict(result)
        print(f"\n=== Geovity Nautilus Tick Validation Result #{idx} ===")
        print(f"Trader ID: {result.trader_id}")
        print(f"Run ID: {result.run_id}")
        print(f"Elapsed seconds: {result.elapsed_time}")
        print(f"Iterations: {result.iterations}")
        print(f"Total events: {result.total_events}")
        print(f"Total orders: {result.total_orders}")
        print(f"Total positions: {result.total_positions}")
        print("PnL statistics:")
        print(result_dict.get("stats_pnls", {}))
        print("Return statistics:")
        print(result_dict.get("stats_returns", {}))


if __name__ == "__main__":
    # Fetch one tick-data sample once, then validate the optimized OFI parameters.
    results = run_tick_validation(
        instrument_symbol=DEFAULT_INSTRUMENT,
        start=None,
        duration_days=1,
        limit=250_000,
    )
    print_backtest_report(results)
