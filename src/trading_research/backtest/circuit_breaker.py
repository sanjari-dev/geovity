"""Monthly drawdown circuit breaker for event-driven backtests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Callable

import pandas as pd

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed

from trading_research.data.schemas import Instrument


class RiskGuardState(str, Enum):
    """Operational state for the monthly risk guard."""

    ACTIVE = "ACTIVE"
    TRIPPED = "TRIPPED"


@dataclass(frozen=True, slots=True)
class MonthlyRiskSnapshot:
    """Immutable view of the guard state for the active month."""

    month: str
    realized_pips: float
    floating_pips: float
    equity_pips: float
    high_watermark_pips: float
    drawdown_pips: float
    max_drawdown_pips: float
    state: RiskGuardState
    tripped_at: pd.Timestamp | None = None


class MonthlyRiskGuard:
    """Tracks monthly drawdown in pips and trips a flatten callback when breached."""

    def __init__(
        self,
        instrument: Instrument,
        *,
        max_drawdown_pips: float = 400.0,
        on_trip: Callable[[MonthlyRiskSnapshot], None] | None = None,
    ) -> None:
        self._instrument = instrument
        self._max_drawdown_pips = float(max_drawdown_pips)
        self._on_trip = on_trip
        self._history: list[MonthlyRiskSnapshot] = []
        self._snapshot: MonthlyRiskSnapshot | None = None

    @property
    def instrument(self) -> Instrument:
        """Return the instrument whose pip definition is used by the guard."""
        return self._instrument

    @property
    def state(self) -> RiskGuardState:
        """Return the current state."""
        return self.snapshot.state

    @property
    def snapshot(self) -> MonthlyRiskSnapshot:
        """Return the current monthly snapshot, creating one lazily if needed."""
        if self._snapshot is None:
            self._snapshot = self._create_snapshot(pd.Timestamp.utcnow())
        return self._snapshot

    @property
    def history(self) -> tuple[MonthlyRiskSnapshot, ...]:
        """Return archived monthly snapshots."""
        return tuple(self._history)

    def set_trip_callback(self, callback: Callable[[MonthlyRiskSnapshot], None] | None) -> None:
        """Replace the callback executed when the guard trips."""
        self._on_trip = callback

    def can_trade(self, timestamp: datetime | pd.Timestamp | None = None) -> bool:
        """Return whether the strategy may continue opening new trades."""
        if timestamp is not None:
            self._roll_month(self._normalize_timestamp(timestamp))
        return self.snapshot.state == RiskGuardState.ACTIVE

    def reset(self, timestamp: datetime | pd.Timestamp | None = None) -> None:
        """Reset the guard to a new active month."""
        normalized = self._normalize_timestamp(timestamp or pd.Timestamp.utcnow())
        self._snapshot = self._create_snapshot(normalized)

    def update_floating_pips(
        self,
        timestamp: datetime | pd.Timestamp,
        floating_pips: float,
    ) -> MonthlyRiskSnapshot:
        """Update mark-to-market floating pips and re-evaluate drawdown."""
        normalized = self._normalize_timestamp(timestamp)
        self._roll_month(normalized)

        updated = replace(self.snapshot, floating_pips=float(floating_pips))
        return self._commit(updated, normalized)

    def add_realized_pips(
        self,
        timestamp: datetime | pd.Timestamp,
        realized_pips: float,
    ) -> MonthlyRiskSnapshot:
        """Accumulate realized pips for the current month."""
        normalized = self._normalize_timestamp(timestamp)
        self._roll_month(normalized)

        updated = replace(
            self.snapshot,
            realized_pips=self.snapshot.realized_pips + float(realized_pips),
        )
        return self._commit(updated, normalized)

    def record_position_closed_event(self, event: PositionClosed) -> MonthlyRiskSnapshot:
        """Translate a Nautilus `PositionClosed` event into realized pips."""
        timestamp = pd.Timestamp(event.ts_closed, tz=timezone.utc, unit="ns")
        realized_pips = self.calculate_pips_from_close(
            entry_side=event.entry,
            avg_px_open=float(event.avg_px_open),
            avg_px_close=float(event.avg_px_close),
        )
        return self.add_realized_pips(timestamp, realized_pips)

    def calculate_open_position_pips(
        self,
        *,
        entry_side: OrderSide | str,
        avg_px_open: float,
        mark_price: float,
    ) -> float:
        """Calculate floating pips for an open position."""
        if self._is_buy_side(entry_side):
            return (mark_price - avg_px_open) / self._instrument.pip_size
        return (avg_px_open - mark_price) / self._instrument.pip_size

    def calculate_pips_from_close(
        self,
        *,
        entry_side: OrderSide | str,
        avg_px_open: float,
        avg_px_close: float,
    ) -> float:
        """Calculate realized pips from an opened and closed average price."""
        return self.calculate_open_position_pips(
            entry_side=entry_side,
            avg_px_open=avg_px_open,
            mark_price=avg_px_close,
        )

    def _commit(
        self,
        snapshot: MonthlyRiskSnapshot,
        timestamp: pd.Timestamp,
    ) -> MonthlyRiskSnapshot:
        equity_pips = snapshot.realized_pips + snapshot.floating_pips
        high_watermark = max(snapshot.high_watermark_pips, equity_pips, 0.0)
        drawdown = max(0.0, high_watermark - equity_pips)
        state = snapshot.state
        tripped_at = snapshot.tripped_at

        if drawdown > self._max_drawdown_pips and state != RiskGuardState.TRIPPED:
            state = RiskGuardState.TRIPPED
            tripped_at = timestamp

        self._snapshot = replace(
            snapshot,
            equity_pips=equity_pips,
            high_watermark_pips=high_watermark,
            drawdown_pips=drawdown,
            state=state,
            tripped_at=tripped_at,
        )

        if state == RiskGuardState.TRIPPED and snapshot.state != RiskGuardState.TRIPPED and self._on_trip:
            self._on_trip(self._snapshot)

        return self._snapshot

    def _roll_month(self, timestamp: pd.Timestamp) -> None:
        current_month = timestamp.strftime("%Y-%m")
        if self._snapshot is None:
            self._snapshot = self._create_snapshot(timestamp)
            return
        if self._snapshot.month == current_month:
            return
        self._history.append(self._snapshot)
        self._snapshot = self._create_snapshot(timestamp)

    def _create_snapshot(self, timestamp: pd.Timestamp) -> MonthlyRiskSnapshot:
        return MonthlyRiskSnapshot(
            month=timestamp.strftime("%Y-%m"),
            realized_pips=0.0,
            floating_pips=0.0,
            equity_pips=0.0,
            high_watermark_pips=0.0,
            drawdown_pips=0.0,
            max_drawdown_pips=self._max_drawdown_pips,
            state=RiskGuardState.ACTIVE,
            tripped_at=None,
        )

    @staticmethod
    def _normalize_timestamp(value: datetime | pd.Timestamp) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize(timezone.utc)
        return timestamp.tz_convert(timezone.utc)

    @staticmethod
    def _is_buy_side(side: OrderSide | str) -> bool:
        normalized = side.name if isinstance(side, OrderSide) else str(side)
        return normalized.upper() == "BUY"
