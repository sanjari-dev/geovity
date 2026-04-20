from __future__ import annotations

"""Compact Streamlit dashboard for monitoring Optuna optimization runs."""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import os
from typing import Any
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
DEFAULT_RECENT_TRIAL_LIMIT: Final[int] = 150
MAIN_PANEL_HEIGHT: Final[int] = 760
TABLE_HEIGHT_LARGE: Final[int] = 300
TABLE_HEIGHT_MEDIUM: Final[int] = 220
TABLE_HEIGHT_SMALL: Final[int] = 160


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
class MonitoringTargets:
    """Display-only target thresholds aligned with the Optuna objective."""

    min_profit_factor: float = 2.0
    min_avg_monthly_net_pips: float = 100.0
    min_avg_trades_per_month: float = 10.0
    max_avg_trades_per_month: float = 15.0


@dataclass(frozen=True, slots=True)
class SystemSnapshot:
    """Point-in-time machine resource usage for dashboard display."""

    cpu_percent: float
    logical_cores: int
    ram_percent: float
    ram_used_bytes: int
    ram_total_bytes: int


DEFAULT_TARGETS: Final[MonitoringTargets] = MonitoringTargets()


# -----------------------------------------------------------------------------
# Environment and database helpers
# -----------------------------------------------------------------------------
def load_database_config(env_path: Path = ENV_PATH) -> DatabaseConfig:
    """Load database settings from `.env` and validate required values."""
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
    """Create and validate a reusable SQLAlchemy engine."""
    engine = create_engine(
        connection_url,
        future=True,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={"connect_timeout": 5},
    )

    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return engine


# -----------------------------------------------------------------------------
# Optuna data access
# -----------------------------------------------------------------------------
def _safe_json_loads(raw_value: Any) -> dict[str, Any]:
    """Parse JSON payloads stored by Optuna in trial user attributes."""
    if raw_value in (None, "", b""):
        return {}
    if isinstance(raw_value, dict):
        return raw_value
    try:
        parsed = json.loads(raw_value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _ensure_numeric_column(
    dataframe: pd.DataFrame,
    column_name: str,
    default: float = 0.0,
) -> None:
    if column_name not in dataframe.columns:
        dataframe[column_name] = default
    dataframe[column_name] = pd.to_numeric(
        dataframe[column_name],
        errors="coerce",
    ).fillna(default)


def _ensure_boolean_column(
    dataframe: pd.DataFrame,
    column_name: str,
    default: bool = False,
) -> None:
    if column_name not in dataframe.columns:
        dataframe[column_name] = default
    dataframe[column_name] = dataframe[column_name].map(
        lambda value: default if pd.isna(value) else bool(value)
    ).astype(bool)


def fetch_optuna_trial_details(engine: Engine) -> pd.DataFrame:
    """Return detailed Optuna trial rows enriched with metrics and configs."""
    query = text(
        """
        WITH trial_payloads AS (
            SELECT
                s.study_id,
                s.study_name,
                t.trial_id,
                t.number AS trial_number,
                CAST(t.state AS TEXT) AS state,
                t.datetime_start,
                t.datetime_complete,
                tv.value AS objective_value,
                MAX(CASE WHEN tua.key = 'metrics' THEN tua.value_json END) AS metrics_json,
                MAX(CASE WHEN tua.key = 'strategy_config' THEN tua.value_json END) AS strategy_config_json
            FROM studies s
            JOIN trials t ON t.study_id = s.study_id
            LEFT JOIN trial_values tv
                ON tv.trial_id = t.trial_id
               AND tv.objective = 0
            LEFT JOIN trial_user_attributes tua
                ON tua.trial_id = t.trial_id
            GROUP BY
                s.study_id,
                s.study_name,
                t.trial_id,
                t.number,
                t.state,
                t.datetime_start,
                t.datetime_complete,
                tv.value
        )
        SELECT
            study_id,
            study_name,
            trial_id,
            trial_number,
            state,
            datetime_start,
            datetime_complete,
            objective_value,
            metrics_json,
            strategy_config_json
        FROM trial_payloads
        ORDER BY study_id ASC, trial_number ASC
        """
    )

    with engine.connect() as connection:
        dataframe = pd.read_sql_query(query, connection)

    if dataframe.empty:
        return dataframe

    metrics_df = pd.json_normalize(
        dataframe["metrics_json"].map(_safe_json_loads)
    ).add_prefix("metric_")
    config_df = pd.json_normalize(
        dataframe["strategy_config_json"].map(_safe_json_loads)
    ).add_prefix("config_")

    dataframe = pd.concat(
        [
            dataframe.drop(columns=["metrics_json", "strategy_config_json"]),
            metrics_df,
            config_df,
        ],
        axis=1,
    )

    for column in ("datetime_start", "datetime_complete"):
        dataframe[column] = pd.to_datetime(dataframe[column], errors="coerce")

    _ensure_boolean_column(dataframe, "metric_feasible", default=False)
    for numeric_column in (
        "objective_value",
        "metric_score",
        "metric_profit_factor",
        "metric_avg_monthly_net_pips",
        "metric_avg_trades_per_month",
        "metric_total_net_pips",
        "metric_total_trades",
        "metric_positive_month_ratio",
        "config_rr",
        "config_risk_scale",
        "config_min_signal_score",
        "config_max_risk_pips",
    ):
        _ensure_numeric_column(dataframe, numeric_column, default=0.0)

    now_naive = pd.Timestamp.utcnow().tz_localize(None)
    duration_end = dataframe["datetime_complete"].fillna(now_naive)
    dataframe["duration_minutes"] = (
        (duration_end - dataframe["datetime_start"])
        .dt.total_seconds()
        .div(60.0)
        .round(1)
        .fillna(0.0)
    )

    return dataframe


def _build_trial_target_status(row: pd.Series, targets: MonitoringTargets) -> str:
    if bool(row.get("metric_feasible", False)):
        return "TARGET HIT"

    checks: list[str] = []
    if float(row.get("metric_profit_factor", 0.0)) >= targets.min_profit_factor:
        checks.append("PF")
    if (
        float(row.get("metric_avg_monthly_net_pips", 0.0))
        >= targets.min_avg_monthly_net_pips
    ):
        checks.append("PIPS")
    trades_per_month = float(row.get("metric_avg_trades_per_month", 0.0))
    if targets.min_avg_trades_per_month <= trades_per_month <= targets.max_avg_trades_per_month:
        checks.append("TRADES")

    if not checks:
        return "SEARCHING"
    return "PARTIAL: " + ", ".join(checks)


def _candidate_sort_frame(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe
    return dataframe.sort_values(
        by=[
            "metric_feasible",
            "metric_profit_factor",
            "metric_avg_monthly_net_pips",
            "metric_positive_month_ratio",
            "objective_value",
            "trial_number",
        ],
        ascending=[False, False, False, False, False, False],
        na_position="last",
    )


def build_study_overview(
    trials_df: pd.DataFrame,
    targets: MonitoringTargets,
) -> pd.DataFrame:
    """Aggregate trial-level rows into a study monitoring table."""
    if trials_df.empty:
        return pd.DataFrame()

    overview_rows: list[dict[str, Any]] = []

    for (study_id, study_name), study_df in trials_df.groupby(
        ["study_id", "study_name"],
        sort=True,
    ):
        state_counts = study_df["state"].value_counts()
        complete_df = study_df[study_df["state"] == "COMPLETE"].copy()
        best_candidate_df = _candidate_sort_frame(complete_df).head(1)
        best_candidate = best_candidate_df.iloc[0] if not best_candidate_df.empty else None

        best_pf = float(complete_df["metric_profit_factor"].max()) if not complete_df.empty else 0.0
        best_pips = float(complete_df["metric_avg_monthly_net_pips"].max()) if not complete_df.empty else 0.0
        feasible_trials = int(complete_df["metric_feasible"].sum()) if not complete_df.empty else 0
        pf_target_hits = (
            int((complete_df["metric_profit_factor"] >= targets.min_profit_factor).sum())
            if not complete_df.empty
            else 0
        )

        best_trial_number = int(best_candidate["trial_number"]) if best_candidate is not None else -1
        best_objective = float(best_candidate["objective_value"]) if best_candidate is not None else 0.0
        candidate_pf = float(best_candidate["metric_profit_factor"]) if best_candidate is not None else 0.0
        candidate_pips = (
            float(best_candidate["metric_avg_monthly_net_pips"])
            if best_candidate is not None
            else 0.0
        )
        candidate_trades = (
            float(best_candidate["metric_avg_trades_per_month"])
            if best_candidate is not None
            else 0.0
        )
        target_status = (
            _build_trial_target_status(best_candidate, targets)
            if best_candidate is not None
            else "SEARCHING"
        )

        overview_rows.append(
            {
                "Study ID": int(study_id),
                "Study Name": study_name,
                "Total Trials": int(len(study_df)),
                "Completed Trials": int(state_counts.get("COMPLETE", 0)),
                "Running Trials": int(state_counts.get("RUNNING", 0)),
                "Waiting Trials": int(state_counts.get("WAITING", 0)),
                "Pruned Trials": int(state_counts.get("PRUNED", 0)),
                "Failed Trials": int(state_counts.get("FAIL", 0)),
                "Best Candidate Trial": best_trial_number if best_trial_number >= 0 else None,
                "Best Objective": best_objective,
                "Best PF": best_pf,
                "Best Candidate PF": candidate_pf,
                "Best Avg Monthly Net Pips": best_pips,
                "Best Candidate Pips": candidate_pips,
                "Best Candidate Trades/Month": candidate_trades,
                "Feasible Trials": feasible_trials,
                "PF >= Target Hits": pf_target_hits,
                "PF Progress %": min(
                    max(best_pf / max(targets.min_profit_factor, 1e-9) * 100.0, 0.0),
                    100.0,
                ),
                "Pips Progress %": min(
                    max(
                        best_pips / max(targets.min_avg_monthly_net_pips, 1e-9) * 100.0,
                        0.0,
                    ),
                    100.0,
                ),
                "Last Started At": study_df["datetime_start"].max(),
                "Last Completed At": study_df["datetime_complete"].max(),
                "Target Status": target_status,
            }
        )

    overview_df = pd.DataFrame(overview_rows)
    return overview_df.sort_values(
        by=[
            "Feasible Trials",
            "PF >= Target Hits",
            "Best PF",
            "Completed Trials",
            "Study Name",
        ],
        ascending=[False, False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)


def build_candidate_trials(
    trials_df: pd.DataFrame,
    targets: MonitoringTargets,
) -> pd.DataFrame:
    """Return ranked completed trials for cross-study monitoring."""
    complete_df = trials_df[trials_df["state"] == "COMPLETE"].copy()
    if complete_df.empty:
        return complete_df

    complete_df["Target Status"] = complete_df.apply(
        _build_trial_target_status,
        axis=1,
        targets=targets,
    )
    complete_df["Trial Label"] = complete_df.apply(
        lambda row: f"{row['study_name']} :: trial #{int(row['trial_number'])}",
        axis=1,
    )

    ordered = _candidate_sort_frame(complete_df)
    return ordered.reset_index(drop=True)


def filter_candidate_trials(
    candidate_df: pd.DataFrame,
    *,
    filter_mode: str,
    targets: MonitoringTargets,
) -> pd.DataFrame:
    """Filter ranked candidate trials by qualification state."""
    if candidate_df.empty:
        return candidate_df

    if filter_mode == "Feasible only":
        return candidate_df[candidate_df["metric_feasible"]].copy()
    if filter_mode == "PF target hits":
        return candidate_df[
            candidate_df["metric_profit_factor"] >= targets.min_profit_factor
        ].copy()
    return candidate_df.copy()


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


def apply_compact_styles() -> None:
    """Apply a compact full-screen dashboard style."""
    st.markdown(
        """
        <style>
        html, body, [data-testid="stApp"] {
            height: 100%;
        }

        [data-testid="stAppViewContainer"] {
            overflow: hidden;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 100%;
            padding-top: 0.45rem;
            padding-bottom: 0.45rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }

        h1 {
            font-size: 1.45rem !important;
            margin: 0 0 0.2rem 0 !important;
        }

        h2, h3 {
            font-size: 1.0rem !important;
            margin: 0.2rem 0 !important;
        }

        p, div[data-testid="stCaptionContainer"] {
            font-size: 0.82rem !important;
        }

        div[data-testid="metric-container"] {
            padding: 0.35rem 0.45rem !important;
        }

        div[data-testid="stTabs"] button {
            padding-top: 0.25rem !important;
            padding-bottom: 0.25rem !important;
        }

        .stSelectbox label, .stSlider label, .stTextInput label {
            font-size: 0.8rem !important;
        }

        [data-testid="stVerticalBlock"] {
            gap: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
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


def render_monitoring_target_controls() -> MonitoringTargets:
    """Expose monitoring thresholds in the sidebar without changing the optimizer."""
    st.sidebar.header("Monitoring Targets")
    pf_target = st.sidebar.number_input(
        "Min Profit Factor",
        min_value=0.0,
        value=DEFAULT_TARGETS.min_profit_factor,
        step=0.1,
    )
    monthly_pips_target = st.sidebar.number_input(
        "Min Avg Monthly Net Pips",
        min_value=0.0,
        value=DEFAULT_TARGETS.min_avg_monthly_net_pips,
        step=5.0,
    )
    min_trades_target = st.sidebar.number_input(
        "Min Avg Trades / Month",
        min_value=0.0,
        value=DEFAULT_TARGETS.min_avg_trades_per_month,
        step=1.0,
    )
    max_trades_target = st.sidebar.number_input(
        "Max Avg Trades / Month",
        min_value=min_trades_target,
        value=max(DEFAULT_TARGETS.max_avg_trades_per_month, min_trades_target),
        step=1.0,
    )

    return MonitoringTargets(
        min_profit_factor=float(pf_target),
        min_avg_monthly_net_pips=float(monthly_pips_target),
        min_avg_trades_per_month=float(min_trades_target),
        max_avg_trades_per_month=float(max_trades_target),
    )


def _build_trial_display_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    return dataframe.rename(
        columns={
            "study_name": "Study Name",
            "trial_number": "Trial #",
            "state": "State",
            "objective_value": "Objective Value",
            "metric_feasible": "Feasible",
            "metric_profit_factor": "Profit Factor",
            "metric_avg_monthly_net_pips": "Avg Monthly Net Pips",
            "metric_avg_trades_per_month": "Avg Trades/Month",
            "metric_total_net_pips": "Total Net Pips",
            "metric_total_trades": "Total Trades",
            "metric_positive_month_ratio": "Positive Month Ratio",
            "duration_minutes": "Duration (min)",
            "datetime_start": "Started At",
            "datetime_complete": "Completed At",
            "config_entry_style": "Entry Style",
            "config_rr": "RR",
            "config_max_risk_pips": "Max Risk (pips)",
            "config_risk_scale": "Risk Scale",
            "config_min_signal_score": "Min Signal Score",
        }
    )


def render_trial_detail_panel(row: pd.Series, targets: MonitoringTargets) -> None:
    """Show a detailed breakdown for one selected trial."""
    st.markdown(
        f"**{row['study_name']}** · trial **#{int(row['trial_number'])}** · **{row['state']}**"
    )
    st.caption(
        f"Started: {row.get('datetime_start')} · Completed: {row.get('datetime_complete')} · "
        f"Target: {_build_trial_target_status(row, targets)}"
    )

    metric_row_1 = st.columns(2)
    metric_row_1[0].metric("Profit Factor", f"{float(row.get('metric_profit_factor', 0.0)):.2f}")
    metric_row_1[1].metric(
        "Avg Monthly Pips",
        f"{float(row.get('metric_avg_monthly_net_pips', 0.0)):.2f}",
    )

    metric_row_2 = st.columns(2)
    metric_row_2[0].metric(
        "Avg Trades/Month",
        f"{float(row.get('metric_avg_trades_per_month', 0.0)):.2f}",
    )
    metric_row_2[1].metric("Objective", f"{float(row.get('objective_value', 0.0)):.2f}")

    pf_ratio = min(
        max(
            float(row.get("metric_profit_factor", 0.0)) / max(targets.min_profit_factor, 1e-9),
            0.0,
        ),
        1.0,
    )
    pips_ratio = min(
        max(
            float(row.get("metric_avg_monthly_net_pips", 0.0))
            / max(targets.min_avg_monthly_net_pips, 1e-9),
            0.0,
        ),
        1.0,
    )

    st.caption(f"PF progress toward {targets.min_profit_factor:.2f}")
    st.progress(pf_ratio)
    st.caption(f"Monthly pips progress toward {targets.min_avg_monthly_net_pips:.2f}")
    st.progress(pips_ratio)

    json_tab, config_tab = st.tabs(["Metrics JSON", "Config JSON"])
    with json_tab:
        st.json(
            {
                "feasible": bool(row.get("metric_feasible", False)),
                "profit_factor": float(row.get("metric_profit_factor", 0.0)),
                "avg_monthly_net_pips": float(row.get("metric_avg_monthly_net_pips", 0.0)),
                "avg_trades_per_month": float(row.get("metric_avg_trades_per_month", 0.0)),
                "total_net_pips": float(row.get("metric_total_net_pips", 0.0)),
                "total_trades": float(row.get("metric_total_trades", 0.0)),
                "positive_month_ratio": float(row.get("metric_positive_month_ratio", 0.0)),
                "duration_minutes": float(row.get("duration_minutes", 0.0)),
            }
        )
    with config_tab:
        strategy_payload = {
            key.removeprefix("config_"): row[key]
            for key in row.index
            if key.startswith("config_") and pd.notna(row[key])
        }
        st.json(strategy_payload)


def _resolve_selected_trial(candidate_df: pd.DataFrame) -> pd.Series | None:
    """Return the currently selected trial or a sensible default."""
    if candidate_df.empty:
        return None

    valid_labels = candidate_df["Trial Label"].tolist()
    selected_label = st.session_state.get("selected_trial_label")
    if selected_label not in valid_labels:
        selected_label = valid_labels[0]
        st.session_state["selected_trial_label"] = selected_label

    matched = candidate_df[candidate_df["Trial Label"] == selected_label]
    if matched.empty:
        return candidate_df.iloc[0]
    return matched.iloc[0]


def render_runtime_panel(db_config: DatabaseConfig) -> None:
    """Render compact runtime information in a single panel."""
    runtime_tab, context_tab = st.tabs(["System", "Context"])
    with runtime_tab:
        render_system_resource_section(show_header=False)
    with context_tab:
        st.metric("Database", db_config.database)
        st.caption(f"Host: `{db_config.host}:{db_config.port}`")
        st.caption(f"User: `{db_config.username}`")


def render_database_section(targets: MonitoringTargets) -> None:
    """Render database health and detailed Optuna monitoring views."""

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
        trials_df = fetch_optuna_trial_details(engine)
    except SQLAlchemyError as exc:
        st.error("Connected to PostgreSQL, but querying Optuna tables failed.")
        st.exception(exc)
        return

    st.success("Database connection OK")

    if trials_df.empty:
        st.info("No Optuna studies or trials were found in the configured database.")
        return

    overview_df = build_study_overview(trials_df, targets)
    candidate_df = build_candidate_trials(trials_df, targets)
    running_trials = trials_df[trials_df["state"] == "RUNNING"].copy()

    active_studies = int((overview_df["Running Trials"] + overview_df["Waiting Trials"] > 0).sum())
    completed_trials = int((trials_df["state"] == "COMPLETE").sum())
    running_trials_count = int((trials_df["state"] == "RUNNING").sum())
    pf_target_hits = (
        int((candidate_df["metric_profit_factor"] >= targets.min_profit_factor).sum())
        if not candidate_df.empty
        else 0
    )
    feasible_trials = int(candidate_df["metric_feasible"].sum()) if not candidate_df.empty else 0
    best_pf = float(candidate_df["metric_profit_factor"].max()) if not candidate_df.empty else 0.0

    st.caption(
        "Target monitor: "
        f"PF >= {targets.min_profit_factor:.2f}, "
        f"avg monthly net pips >= {targets.min_avg_monthly_net_pips:.2f}, "
        f"avg trades/month {targets.min_avg_trades_per_month:.2f}-{targets.max_avg_trades_per_month:.2f}."
    )

    metrics_row = st.columns(5)
    metrics_row[0].metric("Active Studies", active_studies)
    metrics_row[1].metric("Running Trials", running_trials_count)
    metrics_row[2].metric("Completed Trials", completed_trials)
    metrics_row[3].metric(f"PF >= {targets.min_profit_factor:.1f}", pf_target_hits)
    metrics_row[4].metric("Feasible Trials", feasible_trials, delta=f"best PF {best_pf:.2f}")

    if feasible_trials > 0:
        st.success(
            f"Target penuh sudah tercapai pada {feasible_trials} trial. "
            "Gunakan tab kandidat atau drilldown untuk melihat parameter terbaik."
        )
    elif pf_target_hits > 0:
        st.warning(
            f"PF sudah menembus target pada {pf_target_hits} trial, "
            "tetapi constraint pips/trade frequency belum terpenuhi."
        )
    else:
        st.info(
            "Belum ada trial dengan PF sesuai target. "
            "Dashboard menampilkan kandidat terdekat secara real-time."
        )

    selected_trial = _resolve_selected_trial(candidate_df)

    body_left, body_right = st.columns([2.1, 1.0], gap="medium")

    with body_left:
        with st.container(height=MAIN_PANEL_HEIGHT, border=True):
            summary_tab, qualified_tab, candidate_tab, drilldown_tab, recent_tab = st.tabs(
                ["Study Summary", "Qualified Trials", "Best Candidates", "Study Drilldown", "Recent Activity"]
            )

            with summary_tab:
                active_only = st.toggle("Active only", value=True, key="show_active_only")
                summary_df = overview_df.copy()
                if active_only:
                    filtered_summary = summary_df[
                        (summary_df["Running Trials"] + summary_df["Waiting Trials"]) > 0
                    ].copy()
                    if filtered_summary.empty:
                        filtered_summary = summary_df
                        st.info("No active study detected, showing all studies.")
                else:
                    filtered_summary = summary_df

                st.dataframe(
                    filtered_summary,
                    width="stretch",
                    height=TABLE_HEIGHT_LARGE,
                    hide_index=True,
                    column_config={
                        "PF Progress %": st.column_config.ProgressColumn(
                            "PF Progress",
                            min_value=0.0,
                            max_value=100.0,
                            format="%.0f%%",
                        ),
                        "Pips Progress %": st.column_config.ProgressColumn(
                            "Pips Progress",
                            min_value=0.0,
                            max_value=100.0,
                            format="%.0f%%",
                        ),
                        "Best Objective": st.column_config.NumberColumn("Best Objective", format="%.2f"),
                        "Best PF": st.column_config.NumberColumn("Best PF", format="%.2f"),
                        "Best Candidate PF": st.column_config.NumberColumn("Best Candidate PF", format="%.2f"),
                        "Best Avg Monthly Net Pips": st.column_config.NumberColumn(
                            "Best Avg Monthly Net Pips",
                            format="%.2f",
                        ),
                        "Best Candidate Pips": st.column_config.NumberColumn(
                            "Best Candidate Pips",
                            format="%.2f",
                        ),
                        "Best Candidate Trades/Month": st.column_config.NumberColumn(
                            "Best Candidate Trades/Month",
                            format="%.2f",
                        ),
                    },
                )

                state_chart_df = filtered_summary.set_index("Study Name")[
                    ["Completed Trials", "Running Trials", "Waiting Trials", "Pruned Trials", "Failed Trials"]
                ]
                st.caption("Trial-state distribution per study")
                st.bar_chart(state_chart_df)

            with qualified_tab:
                feasible_df = filter_candidate_trials(
                    candidate_df,
                    filter_mode="Feasible only",
                    targets=targets,
                )
                pf_hit_df = filter_candidate_trials(
                    candidate_df,
                    filter_mode="PF target hits",
                    targets=targets,
                )

                st.caption("Trials that fully meet all optimization constraints")
                if feasible_df.empty:
                    st.info("Belum ada trial yang memenuhi seluruh syarat.")
                else:
                    feasible_table = _build_trial_display_table(
                        feasible_df[
                            [
                                "Trial Label",
                                "study_name",
                                "trial_number",
                                "Target Status",
                                "metric_feasible",
                                "metric_profit_factor",
                                "metric_avg_monthly_net_pips",
                                "metric_avg_trades_per_month",
                                "metric_total_net_pips",
                                "metric_total_trades",
                                "metric_positive_month_ratio",
                                "objective_value",
                                "duration_minutes",
                                "datetime_start",
                                "datetime_complete",
                                "config_entry_style",
                                "config_rr",
                                "config_max_risk_pips",
                                "config_risk_scale",
                            ]
                        ]
                    )
                    st.dataframe(
                        feasible_table,
                        width="stretch",
                        height=TABLE_HEIGHT_MEDIUM,
                        hide_index=True,
                    )

                st.caption(f"Trials with PF >= {targets.min_profit_factor:.1f}")
                if pf_hit_df.empty:
                    st.info("Belum ada trial dengan PF sesuai target.")
                else:
                    pf_hit_table = _build_trial_display_table(
                        pf_hit_df[
                            [
                                "Trial Label",
                                "study_name",
                                "trial_number",
                                "Target Status",
                                "metric_feasible",
                                "metric_profit_factor",
                                "metric_avg_monthly_net_pips",
                                "metric_avg_trades_per_month",
                                "metric_total_net_pips",
                                "metric_total_trades",
                                "metric_positive_month_ratio",
                                "objective_value",
                                "duration_minutes",
                                "datetime_start",
                                "datetime_complete",
                                "config_entry_style",
                                "config_rr",
                                "config_max_risk_pips",
                                "config_risk_scale",
                            ]
                        ].head(20)
                    )
                    st.dataframe(
                        pf_hit_table,
                        width="stretch",
                        height=TABLE_HEIGHT_MEDIUM,
                        hide_index=True,
                    )

            with candidate_tab:
                control_col_1, control_col_2 = st.columns([0.8, 1.2])
                top_n = control_col_1.slider("Rows", min_value=10, max_value=50, value=15, step=5)
                filter_mode = control_col_2.selectbox(
                    "Filter",
                    options=["All candidates", "Feasible only", "PF target hits"],
                    index=0,
                    key="candidate_filter_mode",
                )
                candidate_view = filter_candidate_trials(
                    candidate_df,
                    filter_mode=filter_mode,
                    targets=targets,
                )

                if candidate_view.empty:
                    st.info("No completed trials matched the current candidate filter.")
                else:
                    candidate_options = candidate_view.head(top_n)["Trial Label"].tolist()
                    selected_label = st.selectbox(
                        "Focused trial",
                        options=candidate_options,
                        key="candidate_focus_label",
                    )
                    st.session_state["selected_trial_label"] = selected_label
                    candidate_table = _build_trial_display_table(
                        candidate_view[
                            [
                                "Trial Label",
                                "study_name",
                                "trial_number",
                                "Target Status",
                                "metric_feasible",
                                "metric_profit_factor",
                                "metric_avg_monthly_net_pips",
                                "metric_avg_trades_per_month",
                                "metric_total_net_pips",
                                "metric_total_trades",
                                "metric_positive_month_ratio",
                                "objective_value",
                                "duration_minutes",
                                "datetime_start",
                                "datetime_complete",
                                "config_entry_style",
                                "config_rr",
                                "config_max_risk_pips",
                                "config_risk_scale",
                            ]
                        ].head(top_n)
                    )
                    st.dataframe(
                        candidate_table,
                        width="stretch",
                        height=TABLE_HEIGHT_LARGE,
                        hide_index=True,
                    )

            with drilldown_tab:
                study_names = overview_df["Study Name"].tolist()
                selected_study_name = st.selectbox(
                    "Study",
                    options=study_names,
                    key="study_drilldown_name",
                )
                selected_study_df = candidate_df[candidate_df["study_name"] == selected_study_name].copy()
                selected_overview = overview_df[overview_df["Study Name"] == selected_study_name].iloc[0]

                headline_cols = st.columns(4)
                headline_cols[0].metric("Best PF", f"{float(selected_overview['Best PF']):.2f}")
                headline_cols[1].metric(
                    "Best Avg Pips",
                    f"{float(selected_overview['Best Avg Monthly Net Pips']):.2f}",
                )
                headline_cols[2].metric("PF Hits", int(selected_overview["PF >= Target Hits"]))
                headline_cols[3].metric("Feasible", int(selected_overview["Feasible Trials"]))

                if selected_study_df.empty:
                    st.info("The selected study has not completed any trial yet.")
                else:
                    best_label_options = selected_study_df["Trial Label"].tolist()
                    selected_study_label = st.selectbox(
                        "Focused trial",
                        options=best_label_options,
                        key="study_trial_detail_select",
                    )
                    st.session_state["selected_trial_label"] = selected_study_label

                    trend_df = selected_study_df.sort_values("trial_number").copy()
                    trend_df["Best PF So Far"] = trend_df["metric_profit_factor"].cummax()
                    trend_df["Best Pips So Far"] = trend_df["metric_avg_monthly_net_pips"].cummax()
                    trend_df["Best Objective So Far"] = trend_df["objective_value"].cummax()
                    trend_df = trend_df.set_index("trial_number")[
                        ["Best PF So Far", "Best Pips So Far", "Best Objective So Far"]
                    ]
                    st.caption("Best-so-far trend per completed trial")
                    st.line_chart(trend_df)

                    study_table = _build_trial_display_table(
                        selected_study_df[
                            [
                                "trial_number",
                                "Target Status",
                                "metric_feasible",
                                "metric_profit_factor",
                                "metric_avg_monthly_net_pips",
                                "metric_avg_trades_per_month",
                                "metric_total_net_pips",
                                "metric_total_trades",
                                "metric_positive_month_ratio",
                                "objective_value",
                                "duration_minutes",
                                "datetime_start",
                                "datetime_complete",
                                "config_entry_style",
                                "config_rr",
                                "config_max_risk_pips",
                                "config_risk_scale",
                                "config_min_signal_score",
                            ]
                        ]
                    )
                    st.dataframe(
                        study_table,
                        width="stretch",
                        height=TABLE_HEIGHT_MEDIUM,
                        hide_index=True,
                    )

            with recent_tab:
                recent_df = trials_df.sort_values(
                    by=["datetime_start", "trial_number"],
                    ascending=[False, False],
                    na_position="last",
                ).head(DEFAULT_RECENT_TRIAL_LIMIT)
                recent_table = _build_trial_display_table(
                    recent_df[
                        [
                            "study_name",
                            "trial_number",
                            "state",
                            "metric_profit_factor",
                            "metric_avg_monthly_net_pips",
                            "metric_avg_trades_per_month",
                            "objective_value",
                            "duration_minutes",
                            "datetime_start",
                            "datetime_complete",
                            "config_entry_style",
                            "config_rr",
                            "config_max_risk_pips",
                        ]
                    ]
                )
                st.dataframe(
                    recent_table,
                    width="stretch",
                    height=TABLE_HEIGHT_LARGE,
                    hide_index=True,
                )

                if running_trials.empty:
                    st.caption("No RUNNING trial rows detected at the moment.")
                else:
                    st.caption("Currently running trials")
                    running_table = _build_trial_display_table(
                        running_trials[
                            [
                                "study_name",
                                "trial_number",
                                "state",
                                "duration_minutes",
                                "datetime_start",
                                "config_entry_style",
                                "config_rr",
                                "config_max_risk_pips",
                                "config_risk_scale",
                            ]
                        ]
                    )
                    st.dataframe(
                        running_table,
                        width="stretch",
                        height=TABLE_HEIGHT_SMALL,
                        hide_index=True,
                    )

    with body_right:
        with st.container(height=MAIN_PANEL_HEIGHT, border=True):
            st.caption("System Monitor")
            render_system_resource_section(show_header=False)
            st.divider()

            detail_tab, log_tab, context_tab = st.tabs(["Selected Trial", "Log", "Context"])

            with detail_tab:
                if selected_trial is None:
                    st.info("No completed candidate trial available yet.")
                else:
                    detail_options = candidate_df.head(50)["Trial Label"].tolist()
                    current_index = (
                        detail_options.index(st.session_state["selected_trial_label"])
                        if st.session_state["selected_trial_label"] in detail_options
                        else 0
                    )
                    detail_label = st.selectbox(
                        "Trial",
                        options=detail_options,
                        index=current_index,
                        key="detail_focus_label",
                    )
                    st.session_state["selected_trial_label"] = detail_label
                    selected_trial = _resolve_selected_trial(candidate_df)
                    if selected_trial is not None:
                        render_trial_detail_panel(selected_trial, targets)

            with log_tab:
                render_log_section(show_header=False)

            with context_tab:
                render_runtime_panel(db_config)


def render_system_resource_section(*, show_header: bool = True) -> None:
    """Render CPU and memory metrics using metrics plus progress bars."""
    if show_header:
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


def render_log_section(*, show_header: bool = True) -> None:
    """Render a tail view of the configured batch log."""
    if show_header:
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
    return None


def main() -> None:
    """Main Streamlit entrypoint."""
    configure_page()
    apply_compact_styles()

    st.title("📊 WFO Admin Panel")

    render_sidebar_environment_summary()
    render_refresh_controls()
    targets = render_monitoring_target_controls()
    render_database_section(targets)


if __name__ == "__main__":
    main()
