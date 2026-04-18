"""Execution manager for limit and stop-limit orders with expiry enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta, timezone
from decimal import Decimal
from typing import Any, Protocol

import pandas as pd

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.orders import LimitOrder
from nautilus_trader.model.orders import Order
from nautilus_trader.model.orders import StopLimitOrder


class StrategyExecutionContext(Protocol):
    """Small protocol describing the strategy methods used by the manager."""

    instrument: Instrument | None
    order_factory: Any
    clock: Any
    cache: Any

    def submit_order(self, order: Order, position_id: Any = None, client_id: Any = None, params: Any = None) -> None:
        """Submit an order to NautilusTrader."""

    def cancel_order(self, order: Order, client_id: Any = None, params: Any = None) -> None:
        """Cancel an existing order."""

    def cancel_all_orders(self, instrument_id: InstrumentId, order_side: OrderSide = OrderSide.NO_ORDER_SIDE, client_id: Any = None, params: Any = None) -> None:
        """Cancel all open orders for the instrument."""

    def close_all_positions(
        self,
        instrument_id: InstrumentId,
        position_side: Any = None,
        client_id: Any = None,
        tags: list[str] | None = None,
        time_in_force: TimeInForce = TimeInForce.GTC,
        reduce_only: bool = True,
        quote_quantity: bool = False,
        params: Any = None,
    ) -> None:
        """Flatten open positions."""


@dataclass(frozen=True, slots=True)
class LimitOrderRequest:
    """Parameters for a limit-order submission."""

    order_side: OrderSide
    quantity: Decimal | float | int | Quantity
    price: Decimal | float | str | Price
    expire_after: timedelta | None = None
    expire_time: pd.Timestamp | None = None
    time_in_force: TimeInForce | None = None
    post_only: bool = False
    reduce_only: bool = False
    quote_quantity: bool = False
    display_qty: Decimal | float | int | Quantity | None = None
    emulation_trigger: TriggerType = TriggerType.NO_TRIGGER
    tags: list[str] | None = None


@dataclass(frozen=True, slots=True)
class StopLimitOrderRequest:
    """Parameters for a stop-limit order submission."""

    order_side: OrderSide
    quantity: Decimal | float | int | Quantity
    price: Decimal | float | str | Price
    trigger_price: Decimal | float | str | Price
    trigger_type: TriggerType = TriggerType.DEFAULT
    expire_after: timedelta | None = None
    expire_time: pd.Timestamp | None = None
    time_in_force: TimeInForce | None = None
    post_only: bool = False
    reduce_only: bool = False
    quote_quantity: bool = False
    display_qty: Decimal | float | int | Quantity | None = None
    emulation_trigger: TriggerType = TriggerType.NO_TRIGGER
    tags: list[str] | None = None


@dataclass(slots=True)
class TrackedOrder:
    """Internal state for one order monitored by the execution manager."""

    order: Order
    submitted_at: pd.Timestamp
    expire_time: pd.Timestamp | None
    tags: list[str] = field(default_factory=list)

    @property
    def client_order_id(self) -> ClientOrderId:
        """Return the tracked order ID."""
        return self.order.client_order_id


class OrderExecutionManager:
    """Creates and tracks expiring limit and stop-limit orders."""

    def __init__(
        self,
        instrument_id: InstrumentId,
        *,
        max_expiry: timedelta = timedelta(hours=48),
        default_time_in_force: TimeInForce = TimeInForce.GTD,
    ) -> None:
        self._instrument_id = instrument_id
        self._max_expiry = max_expiry
        self._default_time_in_force = default_time_in_force
        self._tracked_orders: dict[str, TrackedOrder] = {}

    @property
    def instrument_id(self) -> InstrumentId:
        """Return the instrument ID managed by this execution model."""
        return self._instrument_id

    @property
    def tracked_orders(self) -> tuple[TrackedOrder, ...]:
        """Return all currently tracked orders."""
        return tuple(self._tracked_orders.values())

    def submit_limit_order(
        self,
        context: StrategyExecutionContext,
        request: LimitOrderRequest,
    ) -> LimitOrder:
        """Create and submit a limit order with GTD expiry protection."""
        instrument = self._require_instrument(context)
        submitted_at = self._resolve_now(context)
        expire_time, tif = self._resolve_expiry(
            submitted_at=submitted_at,
            expire_after=request.expire_after,
            expire_time=request.expire_time,
            time_in_force=request.time_in_force,
        )

        order = context.order_factory.limit(
            instrument_id=self._instrument_id,
            order_side=request.order_side,
            quantity=self._coerce_quantity(instrument, request.quantity),
            price=self._coerce_price(instrument, request.price),
            time_in_force=tif,
            expire_time=expire_time,
            post_only=request.post_only,
            reduce_only=request.reduce_only,
            quote_quantity=request.quote_quantity,
            display_qty=self._coerce_display_qty(instrument, request.display_qty),
            emulation_trigger=request.emulation_trigger,
            tags=request.tags,
        )
        context.submit_order(order)
        self._tracked_orders[str(order.client_order_id)] = TrackedOrder(
            order=order,
            submitted_at=submitted_at,
            expire_time=expire_time,
            tags=list(request.tags or []),
        )
        return order

    def submit_stop_limit_order(
        self,
        context: StrategyExecutionContext,
        request: StopLimitOrderRequest,
    ) -> StopLimitOrder:
        """Create and submit a stop-limit order with GTD expiry protection."""
        instrument = self._require_instrument(context)
        submitted_at = self._resolve_now(context)
        expire_time, tif = self._resolve_expiry(
            submitted_at=submitted_at,
            expire_after=request.expire_after,
            expire_time=request.expire_time,
            time_in_force=request.time_in_force,
        )

        order = context.order_factory.stop_limit(
            instrument_id=self._instrument_id,
            order_side=request.order_side,
            quantity=self._coerce_quantity(instrument, request.quantity),
            price=self._coerce_price(instrument, request.price),
            trigger_price=self._coerce_price(instrument, request.trigger_price),
            trigger_type=request.trigger_type,
            time_in_force=tif,
            expire_time=expire_time,
            post_only=request.post_only,
            reduce_only=request.reduce_only,
            quote_quantity=request.quote_quantity,
            display_qty=self._coerce_display_qty(instrument, request.display_qty),
            emulation_trigger=request.emulation_trigger,
            tags=request.tags,
        )
        context.submit_order(order)
        self._tracked_orders[str(order.client_order_id)] = TrackedOrder(
            order=order,
            submitted_at=submitted_at,
            expire_time=expire_time,
            tags=list(request.tags or []),
        )
        return order

    def cancel_expired_orders(
        self,
        context: StrategyExecutionContext,
        *,
        as_of: pd.Timestamp | None = None,
    ) -> list[ClientOrderId]:
        """Cancel all still-open tracked orders that exceeded their expiry."""
        now = self._normalize_timestamp(as_of or self._resolve_now(context))
        canceled: list[ClientOrderId] = []
        expired_keys: list[str] = []

        for key, tracked in tuple(self._tracked_orders.items()):
            live_order = self._resolve_cached_order(context, tracked.order)
            if live_order is not None:
                tracked.order = live_order

            if self._is_terminal(tracked.order):
                expired_keys.append(key)
                continue

            if tracked.order.is_pending_cancel:
                continue

            if tracked.expire_time is None or now < tracked.expire_time:
                continue

            context.cancel_order(tracked.order)
            canceled.append(tracked.client_order_id)

        for key in expired_keys:
            self._tracked_orders.pop(key, None)
        return canceled

    def cancel_all(self, context: StrategyExecutionContext) -> None:
        """Cancel all orders on the instrument and clear local tracking state."""
        context.cancel_all_orders(self._instrument_id)
        self._tracked_orders.clear()

    def flatten(self, context: StrategyExecutionContext) -> None:
        """Cancel pending orders and flatten all open positions for the instrument."""
        self.cancel_all(context)
        context.close_all_positions(
            self._instrument_id,
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )

    def sync_order_state(self, context: StrategyExecutionContext, client_order_id: ClientOrderId) -> None:
        """Remove closed orders from local tracking after receiving Nautilus events."""
        key = str(client_order_id)
        tracked = self._tracked_orders.get(key)
        if tracked is None:
            return
        live_order = self._resolve_cached_order(context, tracked.order)
        if live_order is not None:
            tracked.order = live_order
        if tracked.order is not None and self._is_terminal(tracked.order):
            self._tracked_orders.pop(key, None)

    def _resolve_expiry(
        self,
        *,
        submitted_at: pd.Timestamp,
        expire_after: timedelta | None,
        expire_time: pd.Timestamp | None,
        time_in_force: TimeInForce | None,
    ) -> tuple[pd.Timestamp | None, TimeInForce]:
        requested_tif = time_in_force or self._default_time_in_force
        requested_expiry = self._normalize_timestamp(expire_time) if expire_time is not None else None
        if expire_after is not None:
            requested_expiry = submitted_at + expire_after
        if requested_expiry is not None:
            requested_expiry = min(requested_expiry, submitted_at + self._max_expiry)
            return requested_expiry, TimeInForce.GTD
        if requested_tif == TimeInForce.GTD:
            return submitted_at + self._max_expiry, TimeInForce.GTD
        return None, requested_tif

    @staticmethod
    def _require_instrument(context: StrategyExecutionContext) -> Instrument:
        if context.instrument is None:
            raise RuntimeError("Strategy instrument is not initialized.")
        return context.instrument

    @staticmethod
    def _coerce_quantity(instrument: Instrument, value: Decimal | float | int | Quantity) -> Quantity:
        if isinstance(value, Quantity):
            return value
        return instrument.make_qty(value)

    @staticmethod
    def _coerce_display_qty(
        instrument: Instrument,
        value: Decimal | float | int | Quantity | None,
    ) -> Quantity | None:
        if value is None:
            return None
        if isinstance(value, Quantity):
            return value
        return instrument.make_qty(value)

    @staticmethod
    def _coerce_price(instrument: Instrument, value: Decimal | float | str | Price) -> Price:
        if isinstance(value, Price):
            return value
        return instrument.make_price(value)

    @staticmethod
    def _is_terminal(order: Order) -> bool:
        return bool(order.is_closed or order.is_pending_cancel is False and order.status_string in {"CANCELED", "EXPIRED", "FILLED", "REJECTED"})

    @staticmethod
    def _resolve_cached_order(context: StrategyExecutionContext, order: Order) -> Order | None:
        try:
            return context.cache.order(order.client_order_id)
        except Exception:
            return order

    @staticmethod
    def _resolve_now(context: StrategyExecutionContext) -> pd.Timestamp:
        return OrderExecutionManager._normalize_timestamp(context.clock.utc_now())

    @staticmethod
    def _normalize_timestamp(value: pd.Timestamp | None) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(timezone.utc)
        return timestamp.tz_convert(timezone.utc)
