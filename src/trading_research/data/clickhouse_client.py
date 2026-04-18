"""ClickHouse client wrapper for safe, typed data access."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from threading import Lock
from typing import Any, Callable, Mapping, Sequence

import clickhouse_connect
from clickhouse_connect.driver.binding import quote_identifier
from clickhouse_connect.driver.client import Client as NativeClickHouseClient
import polars as pl
import pyarrow as pa


LOGGER = logging.getLogger(__name__)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class ClickHouseConnectionConfig:
    """Configuration object for creating a ClickHouse client."""

    host: str
    username: str
    password: str = ""
    database: str = "__default__"
    port: int = 8123
    secure: bool = False
    interface: str | None = None
    settings: Mapping[str, Any] = field(default_factory=dict)
    connect_timeout: int = 10
    send_receive_timeout: int = 120
    extra_params: Mapping[str, Any] = field(default_factory=dict)

    def to_client_kwargs(self) -> dict[str, Any]:
        """Convert configuration into `clickhouse_connect.get_client` kwargs."""
        kwargs: dict[str, Any] = {
            "host": self.host,
            "username": self.username,
            "password": self.password,
            "database": self.database,
            "port": self.port,
            "secure": self.secure,
            "settings": dict(self.settings),
            "connect_timeout": self.connect_timeout,
            "send_receive_timeout": self.send_receive_timeout,
        }
        if self.interface:
            kwargs["interface"] = self.interface
        kwargs.update(dict(self.extra_params))
        return kwargs


class ClickHouseClient:
    """Thin OOP wrapper around `clickhouse-connect` with safe query helpers."""

    def __init__(
        self,
        config: ClickHouseConnectionConfig,
        *,
        client_factory: Callable[..., NativeClickHouseClient] = clickhouse_connect.get_client,
    ) -> None:
        self._config = config
        self._client_factory = client_factory
        self._client: NativeClickHouseClient | None = None
        self._lock = Lock()

    @property
    def config(self) -> ClickHouseConnectionConfig:
        """Return the immutable connection config."""
        return self._config

    def connect(self) -> NativeClickHouseClient:
        """Create the underlying client lazily and return it."""
        with self._lock:
            if self._client is None:
                LOGGER.debug("Opening ClickHouse connection to %s", self._config.host)
                self._client = self._client_factory(**self._config.to_client_kwargs())
            return self._client

    def close(self) -> None:
        """Close the underlying ClickHouse client if it exists."""
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def __enter__(self) -> "ClickHouseClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def ping(self) -> bool:
        """Check connectivity with a lightweight `SELECT 1`."""
        result = self.query_rows("SELECT 1 AS ok")
        return bool(result and result[0]["ok"] == 1)

    def command(self, sql: str, parameters: Mapping[str, Any] | Sequence[Any] | None = None) -> Any:
        """Execute a command and return the raw driver response."""
        self._validate_query(sql)
        return self.connect().command(sql, parameters=parameters)

    def query_arrow(
        self,
        sql: str,
        *,
        parameters: Mapping[str, Any] | Sequence[Any] | None = None,
        settings: Mapping[str, Any] | None = None,
    ) -> pa.Table:
        """Execute a parameterized query and return a PyArrow table."""
        self._validate_query(sql)
        return self.connect().query_arrow(
            sql,
            parameters=parameters,
            settings=dict(settings or {}),
        )

    def query_polars(
        self,
        sql: str,
        *,
        parameters: Mapping[str, Any] | Sequence[Any] | None = None,
        settings: Mapping[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Execute a query and materialize the result as `polars.DataFrame`."""
        table = self.query_arrow(sql, parameters=parameters, settings=settings)
        return pl.from_arrow(table)

    def query_rows(
        self,
        sql: str,
        *,
        parameters: Mapping[str, Any] | Sequence[Any] | None = None,
        settings: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a query and return named rows."""
        self._validate_query(sql)
        result = self.connect().query(
            sql,
            parameters=parameters,
            settings=dict(settings or {}),
        )
        return list(result.named_results())

    @staticmethod
    def validate_identifier(identifier: str) -> str:
        """Validate a SQL identifier and return it unchanged if safe."""
        stripped = identifier.strip()
        if not stripped:
            raise ValueError("SQL identifier must not be empty.")

        for part in stripped.split("."):
            if not _IDENTIFIER_RE.fullmatch(part):
                raise ValueError(f"Unsafe SQL identifier: {identifier!r}")
        return stripped

    @classmethod
    def quote_identifier(cls, identifier: str) -> str:
        """Quote a validated identifier for inclusion in a SQL query."""
        validated = cls.validate_identifier(identifier)
        return ".".join(quote_identifier(part) for part in validated.split("."))

    @classmethod
    def quote_identifiers(cls, identifiers: Sequence[str]) -> str:
        """Quote and join multiple identifiers for a SELECT clause."""
        return ", ".join(cls.quote_identifier(identifier) for identifier in identifiers)

    @staticmethod
    def ensure_parent_dir(path: str | Path) -> Path:
        """Create a parent directory when it does not exist."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def _validate_query(sql: str) -> None:
        cleaned = sql.strip()
        if not cleaned:
            raise ValueError("SQL query must not be empty.")
        if "\x00" in cleaned:
            raise ValueError("SQL query contains a null byte.")
        if ";" in cleaned.rstrip(";"):
            raise ValueError("Only a single SQL statement is allowed.")
