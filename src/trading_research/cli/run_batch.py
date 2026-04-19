"""Batch CLI for month-by-month Optuna optimization runs with resume and logging."""

from __future__ import annotations

import argparse
import calendar
from datetime import datetime
from datetime import timezone
import os
from pathlib import Path
import subprocess
import sys

import optuna
from dotenv import load_dotenv


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for walk-forward monthly batch execution."""
    parser = argparse.ArgumentParser(
        description="Run sequential monthly Optuna optimizations for a given year.",
    )
    parser.add_argument("--instrument", default="AUDUSD", help="Instrument symbol, e.g. AUDUSD")
    parser.add_argument("--timeframe", default="m15", help="Timeframe, e.g. m15")
    parser.add_argument("--trials", type=int, default=1000, help="Number of Optuna trials per month")
    parser.add_argument("--year", type=int, required=True, help="Target year, e.g. 2003")
    parser.add_argument("--n-jobs", type=int, default=8, help="Parallel Optuna jobs per monthly run")
    parser.add_argument("--month-from", type=int, default=1, help="Starting month for the batch range (1-12)")
    parser.add_argument("--month-to", type=int, default=12, help="Ending month for the batch range (1-12)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run monthly optimization jobs sequentially for the requested year."""
    load_dotenv()
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    _validate_month_range(args.month_from, args.month_to)

    instrument = args.instrument.upper()
    timeframe = args.timeframe.lower()
    storage = os.getenv("OPTUNA_STORAGE_URL")
    if storage is None or not storage.strip():
        raise ValueError("OPTUNA_STORAGE_URL tidak ditemukan di file .env")

    run_optuna_path = Path(__file__).with_name("run_optuna.py")
    project_root = run_optuna_path.parents[3]
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    subprocess_env = _build_subprocess_env(project_root)

    completed_months: list[str] = []
    skipped_months: list[str] = []
    failed_months: list[str] = []

    for month in range(args.month_from, args.month_to + 1):
        start_utc = datetime(args.year, month, 1, tzinfo=timezone.utc)
        if month == 12:
            end_utc = datetime(args.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            end_utc = datetime(args.year, month + 1, 1, tzinfo=timezone.utc)

        study_name = f"{instrument.lower()}_{args.year}_{month:02d}"
        start_iso = _to_iso8601_z(start_utc)
        end_iso = _to_iso8601_z(end_utc)
        month_label = f"{args.year}-{month:02d}"
        days_in_month = calendar.monthrange(args.year, month)[1]
        log_path = logs_dir / f"{study_name}.log"

        skip_reason = _resolve_skip_reason(
            storage=storage,
            study_name=study_name,
            target_trials=args.trials,
        )
        if skip_reason is not None:
            print(f"Skip {month_label}: {skip_reason}")
            _append_log_message(
                log_path,
                f"[{_now_utc_iso()}] SKIPPED {month_label} | reason={skip_reason}",
            )
            skipped_months.append(month_label)
            continue

        print(
            f"Memulai optimasi untuk {month_label} "
            f"({days_in_month} hari) | study={study_name} | storage={storage}"
        )

        command = [
            sys.executable,
            str(run_optuna_path),
            "--instrument",
            instrument,
            "--timeframe",
            timeframe,
            "--trials",
            str(args.trials),
            "--start",
            start_iso,
            "--end",
            end_iso,
            "--study-name",
            study_name,
            "--storage",
            storage,
            "--n-jobs",
            str(args.n_jobs),
        ]

        started_at = _now_utc_iso()
        _append_log_message(
            log_path,
            "\n".join(
                [
                    "=" * 120,
                    f"[{started_at}] START {month_label}",
                    f"COMMAND: {' '.join(command)}",
                    "",
                ]
            ),
        )

        try:
            completed_process = subprocess.run(
                command,
                check=True,
                cwd=project_root,
                env=subprocess_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            if completed_process.stdout:
                log_path.write_text(
                    log_path.read_text(encoding="utf-8") + completed_process.stdout,
                    encoding="utf-8",
                )

            _append_log_message(log_path, f"\n[{_now_utc_iso()}] SUCCESS {month_label}\n")
            print(f"Selesai optimasi untuk {month_label}. Log: {log_path}")
            completed_months.append(month_label)
        except subprocess.CalledProcessError as exc:
            output = exc.stdout or ""
            if output:
                log_path.write_text(
                    log_path.read_text(encoding="utf-8") + output,
                    encoding="utf-8",
                )

            _append_log_message(
                log_path,
                f"\n[{_now_utc_iso()}] ERROR {month_label} | returncode={exc.returncode}\n",
            )
            print(
                f"[ERROR] Optimasi gagal untuk {month_label} "
                f"(return code {exc.returncode}). Lanjut ke bulan berikutnya. Log: {log_path}"
            )
            failed_months.append(month_label)
        except Exception as exc:  # noqa: BLE001
            _append_log_message(
                log_path,
                f"\n[{_now_utc_iso()}] ERROR {month_label} | unexpected={type(exc).__name__}: {exc}\n",
            )
            print(
                f"[ERROR] Terjadi exception tak terduga untuk {month_label}: {exc}. "
                f"Lanjut ke bulan berikutnya. Log: {log_path}"
            )
            failed_months.append(month_label)

    print("=" * 120)
    print(f"Batch selesai untuk {instrument} tahun {args.year}.")
    print(f"Completed: {', '.join(completed_months) if completed_months else '-'}")
    print(f"Skipped: {', '.join(skipped_months) if skipped_months else '-'}")
    print(f"Failed: {', '.join(failed_months) if failed_months else '-'}")
    return 1 if failed_months else 0


def _build_subprocess_env(project_root: Path) -> dict[str, str]:
    """Build subprocess environment while preserving and normalizing PYTHONPATH."""
    env = os.environ.copy()
    src_path = str(project_root / "src")
    existing_pythonpath = env.get("PYTHONPATH", "").strip()

    if existing_pythonpath:
        pythonpath_parts = existing_pythonpath.split(os.pathsep)
        if src_path not in pythonpath_parts:
            env["PYTHONPATH"] = os.pathsep.join([src_path, *pythonpath_parts])
    else:
        env["PYTHONPATH"] = src_path

    return env


def _resolve_skip_reason(*, storage: str, study_name: str, target_trials: int) -> str | None:
    """
    Resolve whether a study should be skipped.

    Returns a human-readable reason if the study already satisfies the resume condition.
    """
    try:
        summary = _find_study_summary(storage=storage, study_name=study_name)
    except Exception as exc:  # noqa: BLE001
        return None if _is_missing_sqlite_storage(storage) else f"resume check warning ignored: {exc}"

    if summary is None:
        return None

    if summary.n_trials >= target_trials:
        return f"study '{study_name}' sudah memiliki {summary.n_trials} trial (target {target_trials})"

    return None


def _find_study_summary(
    *,
    storage: str,
    study_name: str,
) -> optuna.study.StudySummary | None:
    """Return the Optuna study summary for the target study if it exists."""
    for summary in optuna.study.get_all_study_summaries(storage=storage):
        if summary.study_name == study_name:
            return summary
    return None


def _is_missing_sqlite_storage(storage: str) -> bool:
    """Return whether the SQLite storage file does not yet exist."""
    if not storage.startswith("sqlite:///"):
        return False
    sqlite_path = storage.removeprefix("sqlite:///")
    return not Path(sqlite_path).exists()


def _validate_month_range(month_from: int, month_to: int) -> None:
    """Validate the inclusive month range."""
    if not 1 <= month_from <= 12:
        raise ValueError("--month-from harus berada dalam rentang 1..12.")
    if not 1 <= month_to <= 12:
        raise ValueError("--month-to harus berada dalam rentang 1..12.")
    if month_from > month_to:
        raise ValueError("--month-from tidak boleh lebih besar dari --month-to.")


def _append_log_message(log_path: Path, message: str) -> None:
    """Append a UTF-8 message to a monthly log file."""
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message)


def _to_iso8601_z(value: datetime) -> str:
    """Convert a UTC-aware datetime into ISO 8601 format with trailing `Z`."""
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_utc_iso() -> str:
    """Return current UTC time in ISO 8601 string format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
