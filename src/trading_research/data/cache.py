"""Parquet cache manager for normalized market data frames."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import shutil
from typing import Iterable, Sequence

import polars as pl

from .schemas import Instrument


@dataclass(frozen=True, slots=True)
class CachePartition:
    """Metadata describing a single cache partition write."""

    dataset: str
    instrument: str
    year_month: str
    path: Path
    row_count: int


class ParquetCacheManager:
    """Persist and load partitioned Parquet datasets for research workflows."""

    _PARTITION_MONTH_COLUMN = "__year_month"

    def __init__(self, root_directory: str | Path, *, compression: str = "zstd") -> None:
        self._root_directory = Path(root_directory)
        self._compression = compression
        self._root_directory.mkdir(parents=True, exist_ok=True)

    @property
    def root_directory(self) -> Path:
        """Return the cache root directory."""
        return self._root_directory

    def dataset_path(self, dataset: str) -> Path:
        """Return the root path for a logical dataset."""
        return self._root_directory / dataset

    def save(
        self,
        dataset: str,
        frame: pl.DataFrame,
        *,
        instrument_column: str = "instrument",
        timestamp_column: str = "timestamp",
        overwrite_partitions: bool = True,
    ) -> list[CachePartition]:
        """Save a frame into instrument/year-month partitioned Parquet files."""
        if frame.is_empty():
            return []

        self._validate_partition_columns(frame, instrument_column, timestamp_column)

        materialized = frame.with_columns(
            pl.col(instrument_column).cast(pl.Utf8),
            self._year_month_expr(timestamp_column).alias(self._PARTITION_MONTH_COLUMN),
        )

        dataset_path = self.dataset_path(dataset)
        dataset_path.mkdir(parents=True, exist_ok=True)

        partitions: list[CachePartition] = []
        partitioned = materialized.partition_by(
            [instrument_column, self._PARTITION_MONTH_COLUMN],
            maintain_order=True,
            include_key=True,
            as_dict=True,
        )

        for (instrument, year_month), partition_frame in partitioned.items():
            partition_path = (
                dataset_path
                / f"instrument={instrument}"
                / f"year_month={year_month}"
            )

            if overwrite_partitions and partition_path.exists():
                shutil.rmtree(partition_path)

            partition_path.mkdir(parents=True, exist_ok=True)
            file_path = partition_path / f"{dataset}.parquet"

            partition_frame = partition_frame.drop(self._PARTITION_MONTH_COLUMN)
            partition_frame.write_parquet(
                file_path,
                compression=self._compression,
                statistics=True,
            )
            partitions.append(
                CachePartition(
                    dataset=dataset,
                    instrument=str(instrument),
                    year_month=str(year_month),
                    path=file_path,
                    row_count=partition_frame.height,
                )
            )

        return partitions

    def load(
        self,
        dataset: str,
        *,
        instrument: str | Instrument | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        columns: Sequence[str] | None = None,
        timestamp_column: str = "timestamp",
    ) -> pl.DataFrame:
        """Load cached partitions into a `polars.DataFrame`."""
        file_paths = self._resolve_partition_files(dataset, instrument=instrument, start=start, end=end)
        if not file_paths:
            return pl.DataFrame()

        lazy_frame = pl.scan_parquet([str(path) for path in file_paths])

        start_utc = self._ensure_utc(start)
        end_utc = self._ensure_utc(end)
        if start_utc is not None:
            lazy_frame = lazy_frame.filter(pl.col(timestamp_column) >= pl.lit(start_utc))
        if end_utc is not None:
            lazy_frame = lazy_frame.filter(pl.col(timestamp_column) < pl.lit(end_utc))
        if columns:
            lazy_frame = lazy_frame.select(list(columns))

        return lazy_frame.collect()

    def exists(self, dataset: str, *, instrument: str | Instrument | None = None) -> bool:
        """Return whether cache files exist for a dataset or instrument subset."""
        return bool(self._resolve_partition_files(dataset, instrument=instrument))

    def _resolve_partition_files(
        self,
        dataset: str,
        *,
        instrument: str | Instrument | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Path]:
        dataset_path = self.dataset_path(dataset)
        if not dataset_path.exists():
            return []

        instrument_name = self._normalize_instrument(instrument)
        base_path = dataset_path if instrument_name is None else dataset_path / f"instrument={instrument_name}"
        if not base_path.exists():
            return []

        month_filters = self._month_partitions_between(start, end)
        if month_filters is None:
            return sorted(base_path.rglob("*.parquet"))

        file_paths: list[Path] = []
        for year_month in month_filters:
            file_paths.extend(base_path.glob(f"year_month={year_month}/*.parquet"))
        return sorted(file_paths)

    @staticmethod
    def _validate_partition_columns(
        frame: pl.DataFrame,
        instrument_column: str,
        timestamp_column: str,
    ) -> None:
        if instrument_column not in frame.columns:
            raise KeyError(f"Missing instrument partition column: {instrument_column}")
        if timestamp_column not in frame.columns:
            raise KeyError(f"Missing timestamp partition column: {timestamp_column}")

    @staticmethod
    def _year_month_expr(timestamp_column: str) -> pl.Expr:
        return pl.col(timestamp_column).dt.strftime("%Y-%m")

    @staticmethod
    def _normalize_instrument(instrument: str | Instrument | None) -> str | None:
        if instrument is None:
            return None
        if isinstance(instrument, Instrument):
            return instrument.symbol
        return Instrument.from_value(instrument).symbol

    @staticmethod
    def _ensure_utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _month_partitions_between(
        self,
        start: datetime | None,
        end: datetime | None,
    ) -> list[str] | None:
        start_utc = self._ensure_utc(start)
        end_utc = self._ensure_utc(end)

        if start_utc is None and end_utc is None:
            return None

        if start_utc is None:
            start_utc = end_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if end_utc is None:
            end_utc = start_utc

        cursor = start_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        terminal = end_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

        months: list[str] = []
        while cursor <= terminal:
            months.append(cursor.strftime("%Y-%m"))
            if cursor.month == 12:
                cursor = cursor.replace(year=cursor.year + 1, month=1)
            else:
                cursor = cursor.replace(month=cursor.month + 1)
        return months
