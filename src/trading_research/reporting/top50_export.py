"""Export Top-N optimization results to interoperable file formats."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import polars as pl

from trading_research.data.clickhouse_client import ClickHouseClient
from trading_research.data.schemas import Instrument
from trading_research.data.schemas import Timeframe
from trading_research.optimization.study_runner import OptimizationResult
from trading_research.optimization.study_runner import RankedTrial


@dataclass(frozen=True, slots=True)
class ExportPaths:
    """Materialized export file paths."""

    parquet_path: Path
    json_path: Path


class TopResultsExporter:
    """Format and export Top-N Optuna results to Parquet and JSON."""

    def __init__(self, output_directory: str | Path) -> None:
        self._output_directory = Path(output_directory)
        self._output_directory.mkdir(parents=True, exist_ok=True)

    @property
    def output_directory(self) -> Path:
        """Return the root output directory."""
        return self._output_directory

    def export(
        self,
        result: OptimizationResult,
        *,
        instrument: Instrument,
        timeframe: Timeframe,
        top_n: int = 50,
        file_stem: str | None = None,
    ) -> ExportPaths:
        """Export ranked trials to both Parquet and JSON."""
        records = self.format_records(
            result=result,
            instrument=instrument,
            timeframe=timeframe,
            top_n=top_n,
        )
        dataset = pl.DataFrame(self._to_parquet_records(records))
        export_name = file_stem or self._default_file_stem(
            instrument=instrument,
            timeframe=timeframe,
            study_name=result.study.study_name,
        )
        parquet_path = ClickHouseClient.ensure_parent_dir(self._output_directory / f"{export_name}.parquet")
        json_path = ClickHouseClient.ensure_parent_dir(self._output_directory / f"{export_name}.json")

        dataset.write_parquet(parquet_path, compression="zstd", statistics=True)
        json_path.write_text(
            json.dumps(records, indent=2, sort_keys=True, default=self._json_default),
            encoding="utf-8",
        )
        return ExportPaths(parquet_path=parquet_path, json_path=json_path)

    @staticmethod
    def format_records(
        *,
        result: OptimizationResult,
        instrument: Instrument,
        timeframe: Timeframe,
        top_n: int = 50,
    ) -> list[dict[str, Any]]:
        """Transform Top-N trials into a serializable record list."""
        now = datetime.now(timezone.utc).isoformat()
        study_name = result.study.study_name or "unnamed-study"
        trials = result.top_trials[:top_n]
        records: list[dict[str, Any]] = []
        for rank, trial in enumerate(trials, start=1):
            records.append(
                {
                    "rank": rank,
                    "study_name": study_name,
                    "instrument": instrument.symbol,
                    "timeframe": timeframe.value,
                    "trial_number": trial.number,
                    "score": float(trial.value),
                    "profit_factor": float(trial.metrics.get("profit_factor", 0.0)),
                    "avg_monthly_net_pips": float(trial.metrics.get("avg_monthly_net_pips", 0.0)),
                    "avg_trades_per_month": float(trial.metrics.get("avg_trades_per_month", 0.0)),
                    "total_net_pips": float(trial.metrics.get("total_net_pips", 0.0)),
                    "total_trades": int(trial.metrics.get("total_trades", 0)),
                    "positive_month_ratio": float(trial.metrics.get("positive_month_ratio", 0.0)),
                    "feasible": bool(trial.metrics.get("feasible", False)),
                    "params": dict(trial.params),
                    "metrics": dict(trial.metrics),
                    "exported_at": now,
                }
            )
        return records

    @staticmethod
    def _to_parquet_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        flattened: list[dict[str, Any]] = []
        for record in records:
            row = dict(record)
            row["params_json"] = json.dumps(record["params"], sort_keys=True, separators=(",", ":"))
            row["metrics_json"] = json.dumps(record["metrics"], sort_keys=True, separators=(",", ":"))
            row.pop("params", None)
            row.pop("metrics", None)
            flattened.append(row)
        return flattened

    @staticmethod
    def _default_file_stem(
        *,
        instrument: Instrument,
        timeframe: Timeframe,
        study_name: str | None,
    ) -> str:
        normalized_study = (study_name or "unnamed-study").replace(" ", "_")
        return f"top50_{instrument.symbol.lower()}_{timeframe.value}_{normalized_study}"

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Object of type {type(value)!r} is not JSON serializable.")
