from __future__ import annotations

"""Streamlit admin panel for monitoring Walk-Forward Optimization backtests.

This dashboard focuses on three operational concerns:
1. PostgreSQL / Optuna study progress.
2. Machine resource usage while multiprocessing jobs are running.
3. Tail view of the active batch log file.

Run with:
    streamlit run app.py
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import os
from typing import Final

import pandas as pd
import psutil
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:  # pragma: no cover - optional dependency
    st_autorefresh = None


# -----------------------------------------------------------------------------
# Application constants
# -----------------------------------------------------------------------------
ROOT_DIR: Final[Path] = Path(__file__).resolve().parent
ENV_PATH: Final[Path] = ROOT_DIR / ".env"
DEFAULT_LOG_FILE: Final[Path] = ROOT_DIR / "logs" / "batch_run.log"
DEFAULT_REFRESH_SECONDS: Final[int] = 10
DEFAULT_LOG_LINES: Final[int] = 50


# -----------------------------------------------------------------------------
# Data models
# -----------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DatabaseConfig:
    """Configuration required to connect to the Optuna PostgreSQL backend."""

    username: str
    password: str
    host: str
    port: int
    database: str

    @property
    def safe_label(self) -> str:
        """Safe-to-display database label without the password."""
        return f"{self.username}@{self.host}:{self.port}/{self.database}"

    def sqlalchemy_url(self) -> str:
        """Build a SQLAlchemy-compatible PostgreSQL connection string."""
        url = URL.create(
            drivername="postgresql+psycopg2",
            username=self.username,
            password=self.password,
            host=self.host,
            port=self.port,
            database=self.database,
        )
        return url.render_as_string(hide_password=False)


@dataclass(frozen=True, slots=True)
class SystemSnapshot:
    """Point-in-time machine resource usage for dashboard display."""

    cpu_percent: float
    logical_cores: int
    ram_percent: float
    ram_used_bytes: int
    ram_total_bytes: int


# -----------------------------------------------------------------------------
# Environment and database helpers
# -----------------------------------------------------------------------------
def load_database_config(env_path: Path = ENV_PATH) -> DatabaseConfig:
    """Load database settings from `.env` and validate required values.

    Expected keys:
    - DB_USER
    - DB_PASS
    - DB_HOST
    - DB_PORT
    - DB_NAME
    """
    load_dotenv(dotenv_path=env_path, override=False)

    values = {
        "DB_USER": os.getenv("DB_USER", "").strip(),
        "DB_PASS": os.getenv("DB_PASS", "").strip(),
        "DB_HOST": os.getenv("DB_HOST", "").strip(),
        "DB_PORT": os.getenv("DB_PORT", "").strip(),
        "DB_NAME": os.getenv("DB_NAME", "").strip(),
    }

    missing = [key for key, value in values.items() if not value]
    if missing:
        missing_vars = ", ".join(missing)
        raise ValueError(
            f"Missing required environment variables in {env_path}: {missing_vars}."
        )

    try:
        port = int(values["DB_PORT"])
    except ValueError as exc:
        raise ValueError("DB_PORT must be a valid integer.") from exc

    return DatabaseConfig(
        username=values["DB_USER"],
        password=values["DB_PASS"],
        host=values["DB_HOST"],
        port=port,
        database=values["DB_NAME"],
    )


@st.cache_resource(show_spinner=False)
def get_database_engine(connection_url: str) -> Engine:
    """Create and validate a reusable SQLAlchemy engine.

    `pool_pre_ping` helps recover from stale connections in long-running Streamlit
    sessions, which is useful for internal monitoring dashboards.
    """
    engine = create_engine(
        connection_url,
        future=True,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={"connect_timeout": 5},
    )

    # Validate the connection immediately so the UI can surface a clear error.
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return engine


# -----------------------------------------------------------------------------
# Optuna data access
# -----------------------------------------------------------------------------
def fetch_optuna_study_overview(engine: Engine) -> pd.DataFrame:
    """Query Optuna RDB tables and return a study-level monitoring DataFrame."""
    query = text(
        """
        WITH direction_summary AS (
            SELECT
                sd.study_id,
                STRING_AGG(CAST(sd.direction AS TEXT), ', ' ORDER BY sd.objective) AS directions
            FROM study_directions sd
            GROUP BY sd.study_id
        ),
        trial_summary AS (
            SELECT
                t.study_id,
                COUNT(*) AS total_trials,
                COUNT(*) FILTER (WHERE t.state = 'COMPLETE') AS completed_trials,
                COUNT(*) FILTER (WHERE t.state = 'RUNNING') AS running_trials,
                COUNT(*) FILTER (WHERE t.state = 'WAITING') AS waiting_trials,
                COUNT(*) FILTER (WHERE t.state = 'PRUNED') AS pruned_trials,
                COUNT(*) FILTER (WHERE t.state = 'FAIL') AS failed_trials,
                MAX(t.datetime_start) AS last_started_at,
                MAX(t.datetime_complete) AS last_completed_at
            FROM trials t
            GROUP BY t.study_id
        )
        SELECT
            s.study_id,
            s.study_name,
            COALESCE(ds.directions, 'UNKNOWN') AS directions,
            COALESCE(ts.total_trials, 0) AS total_trials,
            COALESCE(ts.completed_trials, 0) AS completed_trials,
            COALESCE(ts.running_trials, 0) AS running_trials,
            COALESCE(ts.waiting_trials, 0) AS waiting_trials,
            COALESCE(ts.pruned_trials, 0) AS pruned_trials,
            COALESCE(ts.failed_trials, 0) AS failed_trials,
            COALESCE(ts.running_trials, 0) + COALESCE(ts.waiting_trials, 0) AS active_trials,
            ts.last_started_at,
            ts.last_completed_at
        FROM studies s
        LEFT JOIN direction_summary ds ON ds.study_id = s.study_id
        LEFT JOIN trial_summary ts ON ts.study_id = s.study_id
        ORDER BY active_trials DESC, completed_trials DESC, s.study_name ASC
        """
    )

    with engine.connect() as connection:
        dataframe = pd.read_sql_query(query, connection)

    if dataframe.empty:
        return dataframe

    for column in ("last_started_at", "last_completed_at"):
        dataframe[column] = pd.to_datetime(dataframe[column], errors="coerce")

    display_df = dataframe.rename(
        columns={
            "study_id": "Study ID",
            "study_name": "Study Name",
            "directions": "Direction(s)",
            "total_trials": "Total Trials",
            "completed_trials": "Completed Trials",
            "running_trials": "Running Trials",
            "waiting_trials": "Waiting Trials",
            "pruned_trials": "Pruned Trials",
            "failed_trials": "Failed Trials",
            "active_trials": "Active Trials",
            "last_started_at": "Last Started At",
            "last_completed_at": "Last Completed At",
        }
    )

    return display_df


# -----------------------------------------------------------------------------
# System and log helpers
# -----------------------------------------------------------------------------
def capture_system_snapshot() -> SystemSnapshot:
    """Collect CPU and memory usage for the current machine."""
    memory = psutil.virtual_memory()
    return SystemSnapshot(
        cpu_percent=psutil.cpu_percent(interval=0.25),
        logical_cores=psutil.cpu_count(logical=True) or 0,
        ram_percent=memory.percent,
        ram_used_bytes=memory.used,
        ram_total_bytes=memory.total,
    )


def tail_log_file(log_path: Path, line_count: int = DEFAULT_LOG_LINES) -> tuple[str | None, str]:
    """Return the last `line_count` lines and a friendly status message."""
    if not log_path.exists():
        return None, f"Log file not found yet: {log_path}"

    if not log_path.is_file():
        return None, f"Configured log path is not a file: {log_path}"

    with log_path.open("r", encoding="utf-8", errors="replace") as file_handle:
        tail = deque(file_handle, maxlen=line_count)

    content = "".join(tail).strip()
    if not content:
        return "", f"Log file exists but is currently empty: {log_path}"

    return content, f"Showing last {line_count} lines from {log_path}"


# -----------------------------------------------------------------------------
# UI helpers
# -----------------------------------------------------------------------------
def format_bytes(num_bytes: int) -> str:
    """Convert bytes into a compact human-readable string."""
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PB"


def configure_page() -> None:
    """Apply global Streamlit page configuration."""
    st.set_page_config(
        page_title="WFO Admin Panel",
        page_icon="📊",
        layout="wide",
    )


def render_refresh_controls() -> None:
    """Render sidebar refresh controls and wire up optional auto-refresh."""
    st.sidebar.header("Refresh Controls")
    refresh_seconds = st.sidebar.slider(
        "Auto-refresh interval (seconds)",
        min_value=5,
        max_value=120,
        value=DEFAULT_REFRESH_SECONDS,
        step=5,
    )
    auto_refresh_enabled = st.sidebar.toggle(
        "Enable auto-refresh",
        value=st_autorefresh is not None,
    )

    if st.sidebar.button("Refresh now", width="stretch"):
        st.rerun()

    if auto_refresh_enabled:
        if st_autorefresh is None:
            st.sidebar.info(
                "Optional package `streamlit-autorefresh` is not installed. "
                "Use the manual refresh button or add the package to enable live refresh."
            )
        else:
            st_autorefresh(interval=refresh_seconds * 1000, key="wfo-dashboard-refresh")
            st.sidebar.success(f"Auto-refresh active every {refresh_seconds} seconds.")


def render_database_section() -> None:
    """Render database health and Optuna progress overview."""
    st.subheader("Optuna Progress Overview")

    try:
        db_config = load_database_config()
    except ValueError as exc:
        st.error(f"Environment configuration error: {exc}")
        return

    st.caption(f"Target database: `{db_config.safe_label}`")

    try:
        engine = get_database_engine(db_config.sqlalchemy_url())
    except SQLAlchemyError as exc:
        st.error("Failed to connect to the PostgreSQL Optuna backend.")
        st.exception(exc)
        return

    try:
        studies_df = fetch_optuna_study_overview(engine)
    except SQLAlchemyError as exc:
        st.error("Connected to PostgreSQL, but querying Optuna tables failed.")
        st.exception(exc)
        return

    st.success("Database connection OK")

    if studies_df.empty:
        st.info("No Optuna studies were found in the configured database.")
        return

    active_only = st.toggle("Show active studies only", value=True, key="show_active_only")
    filtered_df = studies_df[studies_df["Active Trials"] > 0].copy() if active_only else studies_df.copy()

    # Fallback to all studies so the table remains useful even when nothing is running.
    if filtered_df.empty:
        filtered_df = studies_df.copy()
        st.info("No currently active studies detected, so all studies are shown instead.")

    metrics_row = st.columns(3)
    metrics_row[0].metric(
        "Active Studies",
        int((studies_df["Active Trials"] > 0).sum()),
    )
    metrics_row[1].metric(
        "Running Trials",
        int(studies_df["Running Trials"].sum()),
    )
    metrics_row[2].metric(
        "Completed Trials",
        int(studies_df["Completed Trials"].sum()),
    )

    st.dataframe(filtered_df, width="stretch", hide_index=True)


def render_system_resource_section() -> None:
    """Render CPU and memory metrics using metrics plus progress bars."""
    st.subheader("System Resource Monitoring")

    snapshot = capture_system_snapshot()
    cpu_col, ram_col = st.columns(2)

    cpu_col.metric(
        label="CPU Usage",
        value=f"{snapshot.cpu_percent:.1f}%",
        delta=f"{snapshot.logical_cores} logical cores",
    )
    cpu_col.progress(min(max(snapshot.cpu_percent / 100.0, 0.0), 1.0))
    cpu_col.caption("Useful for checking how heavily your 8-job Optuna run is saturating the machine.")

    ram_col.metric(
        label="RAM Usage",
        value=f"{snapshot.ram_percent:.1f}%",
        delta=f"{format_bytes(snapshot.ram_used_bytes)} / {format_bytes(snapshot.ram_total_bytes)}",
    )
    ram_col.progress(min(max(snapshot.ram_percent / 100.0, 0.0), 1.0))
    ram_col.caption("Tracks overall memory pressure while backtests and workers are active.")


def render_log_section() -> None:
    """Render a tail view of the configured batch log."""
    st.subheader("Real-time Log Viewer")

    log_path_input = st.text_input(
        "Log file",
        value=str(DEFAULT_LOG_FILE),
        help="Absolute or relative path to the log file you want to tail.",
    )
    resolved_log_path = Path(log_path_input)
    if not resolved_log_path.is_absolute():
        resolved_log_path = (ROOT_DIR / resolved_log_path).resolve()

    log_text, status_message = tail_log_file(resolved_log_path, line_count=DEFAULT_LOG_LINES)

    if log_text is None:
        st.info(status_message)
        return

    st.caption(status_message)

    if log_text == "":
        st.info("The file exists, but no log lines have been written yet.")
        return

    st.code(log_text, language="log", line_numbers=False)


def render_sidebar_environment_summary() -> None:
    """Show a compact operational summary in the sidebar."""
    st.sidebar.header("Runtime Context")
    st.sidebar.write(f"App root: `{ROOT_DIR}`")
    st.sidebar.write(f"Env file: `{ENV_PATH}`")
    st.sidebar.write(f"Default log: `{DEFAULT_LOG_FILE}`")


def main() -> None:
    """Main Streamlit entrypoint."""
    configure_page()

    st.title("📊 WFO Admin Panel")
    st.caption(
        "Monitor NautilusTrader + Polars walk-forward optimization runs, "
        "Optuna trial progress, machine health, and live execution logs."
    )

    render_sidebar_environment_summary()
    render_refresh_controls()

    left_col, right_col = st.columns([2.1, 1.0], gap="large")

    with left_col:
        render_database_section()
        st.divider()
        render_log_section()

    with right_col:
        render_system_resource_section()


if __name__ == "__main__":
    main()
