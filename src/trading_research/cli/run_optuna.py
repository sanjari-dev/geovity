"""CLI entrypoint for extraction, optimization, reporting, and ClickHouse storage."""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from trading_research.backtest.nautilus_runner import NautilusRunnerConfig
from trading_research.data.cache import ParquetCacheManager
from trading_research.data.clickhouse_client import ClickHouseClient
from trading_research.data.clickhouse_client import ClickHouseConnectionConfig
from trading_research.data.extract_candles import CandleExtractor
from trading_research.data.extract_ticks import TickExtractor
from trading_research.data.normalize import DataNormalizer
from trading_research.data.schemas import CandleQuery
from trading_research.data.schemas import DateRange
from trading_research.data.schemas import Instrument
from trading_research.data.schemas import TickQuery
from trading_research.data.schemas import Timeframe
from trading_research.optimization.objective import OptimizationDataConfig
from trading_research.optimization.objective import OptunaObjective
from trading_research.optimization.study_runner import OptimizationRunner
from trading_research.reporting.db_storage import OptunaClickHouseStorage
from trading_research.reporting.top50_export import TopResultsExporter


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="Run pure price-action Optuna optimization pipeline.")
    parser.add_argument("--instrument", required=True, help="Instrument symbol, e.g. AUDUSD")
    parser.add_argument("--timeframe", required=True, help="Timeframe, e.g. m15")
    parser.add_argument("--trials", required=True, type=int, help="Number of Optuna trials to execute")
    parser.add_argument("--start", help="Optional UTC start timestamp (ISO-8601)")
    parser.add_argument("--end", help="Optional UTC end timestamp (ISO-8601)")
    parser.add_argument("--study-name", help="Optional Optuna study name")
    parser.add_argument("--storage", help="Optional Optuna storage URL, e.g. sqlite:///optuna.db")
    parser.add_argument("--cache-root", default="./cache", help="Parquet cache root directory")
    parser.add_argument("--export-dir", default="./exports", help="Directory for Parquet/JSON exports")
    parser.add_argument("--top-n", type=int, default=50, help="Number of top trials to export/store")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for TPESampler")
    parser.add_argument("--timeout", type=float, help="Optional Optuna timeout in seconds")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel Optuna jobs")
    parser.add_argument("--log-level", default="INFO", help="NautilusTrader log level")
    parser.add_argument("--skip-extract", action="store_true", help="Skip ClickHouse extraction and use existing cache")
    parser.add_argument("--show-progress", action="store_true", help="Show Optuna progress bar")
    parser.add_argument("--clickhouse-host", default=os.getenv("CLICKHOUSE_HOST", "localhost"))
    parser.add_argument("--clickhouse-port", type=int, default=int(os.getenv("CLICKHOUSE_PORT", "8123")))
    parser.add_argument("--clickhouse-user", default=os.getenv("CLICKHOUSE_USER", "default"))
    parser.add_argument("--clickhouse-password", default=os.getenv("CLICKHOUSE_PASSWORD", ""))
    parser.add_argument("--clickhouse-database", default=os.getenv("CLICKHOUSE_DATABASE", "__default__"))
    parser.add_argument("--clickhouse-secure", action="store_true", default=_env_to_bool(os.getenv("CLICKHOUSE_SECURE")))
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI main function."""
    load_dotenv()
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    instrument = Instrument.from_value(args.instrument)
    timeframe = Timeframe.from_value(args.timeframe)

    cache_manager = ParquetCacheManager(Path(args.cache_root))
    clickhouse_client = ClickHouseClient(
        ClickHouseConnectionConfig(
            host=args.clickhouse_host,
            port=args.clickhouse_port,
            username=args.clickhouse_user,
            password=args.clickhouse_password,
            database=args.clickhouse_database,
            secure=bool(args.clickhouse_secure),
        ),
    )

    try:
        normalizer = DataNormalizer()
        candle_extractor = CandleExtractor(clickhouse_client, normalizer)
        tick_extractor = TickExtractor(clickhouse_client, normalizer)

        resolved_start = _parse_datetime(args.start)
        resolved_end = _parse_datetime(args.end)
        end_from_database = False
        if resolved_start is None or resolved_end is None:
            min_ts, max_ts = candle_extractor.get_time_bounds(instrument)
            if resolved_start is None:
                resolved_start = min_ts
            if resolved_end is None:
                resolved_end = max_ts
                end_from_database = max_ts is not None

        if resolved_start is None or resolved_end is None:
            raise ValueError(
                f"No candle data time bounds found in ClickHouse for instrument {instrument.symbol}. "
                "Provide --start/--end explicitly or load data into the candles table first."
            )

        if end_from_database:
            resolved_end = _to_exclusive_end_bound(resolved_end)

        date_range = DateRange(
            start=resolved_start,
            end=resolved_end,
        )

        data_source_mode = "ClickHouse extraction" if not args.skip_extract else "Parquet cache"
        print(
            "[INFO] Optimization date range resolved: "
            f"instrument={instrument.symbol}, "
            f"timeframe={timeframe.value}, "
            f"start={date_range.start.isoformat()}, "
            f"end={date_range.end.isoformat()}, "
            f"source={data_source_mode}"
        )

        if not args.skip_extract:
            _refresh_cache_from_clickhouse(
                candle_extractor=candle_extractor,
                cache_manager=cache_manager,
                instrument=instrument,
                timeframe=timeframe,
                date_range=date_range,
                tick_extractor=tick_extractor,
            )

        objective = OptunaObjective(
            cache_manager=cache_manager,
            data_config=OptimizationDataConfig(
                instrument=instrument,
                timeframe=timeframe,
                start=date_range.start,
                end=date_range.end,
            ),
            runner_config=NautilusRunnerConfig(
                primary_timeframe=timeframe,
                log_level=args.log_level,
            ),
        )
        optimization_runner = OptimizationRunner(
            objective,
            study_name=args.study_name,
            storage=args.storage,
            seed=args.seed,
        )
        optimization_result = optimization_runner.run(
            n_trials=args.trials,
            timeout=args.timeout,
            n_jobs=args.n_jobs,
            top_n=args.top_n,
            show_progress_bar=args.show_progress,
        )

        exporter = TopResultsExporter(args.export_dir)
        export_paths = exporter.export(
            optimization_result,
            instrument=instrument,
            timeframe=timeframe,
            top_n=args.top_n,
        )

        storage = OptunaClickHouseStorage(clickhouse_client)
        storage.create_table()
        inserted_rows = storage.insert_top_results(
            optimization_result,
            instrument=instrument,
            timeframe=timeframe,
            top_n=args.top_n,
        )

        print(f"Exported Parquet: {export_paths.parquet_path}")
        print(f"Exported JSON: {export_paths.json_path}")
        print(f"Inserted rows into ClickHouse: {inserted_rows}")
        return 0
    finally:
        clickhouse_client.close()


def _refresh_cache_from_clickhouse(
    *,
    candle_extractor: CandleExtractor,
    cache_manager: ParquetCacheManager,
    instrument: Instrument,
    timeframe: Timeframe,
    date_range: DateRange,
    tick_extractor: TickExtractor,
) -> None:
    candles = candle_extractor.extract(
        CandleQuery(
            instrument=instrument,
            timeframe=timeframe,
            date_range=date_range,
        ),
    )
    ticks = tick_extractor.extract(
        TickQuery(
            instrument=instrument,
            date_range=date_range,
        ),
    )

    if not candles.is_empty():
        cache_manager.save("candles", candles)
    if not ticks.is_empty():
        cache_manager.save("ticks", ticks)


def _parse_datetime(value: str | None) -> datetime | None:
    if value is None:
        return None
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _to_exclusive_end_bound(value: datetime) -> datetime:
    """Shift an inclusive DB max timestamp into the exclusive upper bound used by DateRange."""
    return value + timedelta(microseconds=1)


def _env_to_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
