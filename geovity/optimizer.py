"""Fast vectorized OFI optimizer for Geovity with Risk Management (SL/TP)."""

from __future__ import annotations

import optuna
import pandas as pd
import polars as pl
import vectorbt as vbt

try:
    # Support direct execution from the same directory.
    from ofi_research import calculate_ofi_signals, fetch_data_for_research
except ImportError:  # pragma: no cover
    # Support package-style imports when loaded as a module.
    from .ofi_research import calculate_ofi_signals, fetch_data_for_research


FEE_RATE = 0.0001


def run_fast_backtest(df: pl.DataFrame, sl_stop: float, tp_stop: float) -> float:
    """Run a vectorbt backtest on OFI signals with SL/TP and return Profit Factor."""
    try:
        required_columns = {"timestamp", "close", "entry_long", "entry_short"}
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns for backtest: {missing}")

        if df.is_empty():
            return 0.0

        # Convert the Polars frame to pandas right before sending data into vectorbt.
        pdf = df.select(["timestamp", "close", "entry_long", "entry_short"]).to_pandas()
        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"], utc=True)
        pdf["close"] = pdf["close"].astype(float)
        pdf["entry_long"] = pdf["entry_long"].astype(int)
        pdf["entry_short"] = pdf["entry_short"].astype(int)
        pdf = pdf.set_index("timestamp").sort_index()

        long_entries = pdf["entry_long"].eq(1)
        short_entries = pdf["entry_short"].eq(-1)

        # VectorBT will automatically execute SL or TP if the price hits the percentage limit
        portfolio = vbt.Portfolio.from_signals(
            close=pdf["close"],
            entries=long_entries,
            exits=short_entries,
            short_entries=short_entries,
            short_exits=long_entries,
            sl_stop=sl_stop,  # Stop Loss addition
            tp_stop=tp_stop,  # Take Profit addition
            fees=FEE_RATE,
        )

        profit_factor = portfolio.trades.profit_factor()
        return float(profit_factor)
    except Exception as exc:
        raise RuntimeError(f"Failed to run fast backtest: {exc}") from exc



def objective(trial: optuna.Trial, raw_df: pl.DataFrame) -> float:
    """Optuna objective that searches OFI parameters + SL/TP by Profit Factor."""
    try:
        # Order Flow Entry Parameters
        imb_threshold = trial.suggest_float("imb_threshold", 0.0001, 0.01)
        vol_percentile = trial.suggest_float("vol_percentile", 0.05, 0.90)
        
        # Risk Management Parameters
        # sl_stop: 0.0005 (0.05%) to 0.005 (0.5%)
        sl_stop = trial.suggest_float("sl_stop", 0.0005, 0.005)
        # tp_stop: 0.001 (0.1%) to 0.015 (1.5%) - Healthy Risk/Reward ratio
        tp_stop = trial.suggest_float("tp_stop", 0.001, 0.015)

        signal_df = calculate_ofi_signals(
            raw_df,
            imb_threshold=imb_threshold,
            vol_percentile=vol_percentile,
        )
        
        # Feed SL and TP into the backtester
        profit_factor = run_fast_backtest(signal_df, sl_stop=sl_stop, tp_stop=tp_stop)

        if pd.isna(profit_factor):
            return 0.0
        return float(profit_factor)
    except Exception:
        return 0.0


if __name__ == "__main__":
    import logging

    # Setup file logging for both general prints and Optuna output
    log_filename = "optimizer_log.txt"
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Attach file handler to Optuna's internal logger
    optuna_logger = optuna.logging.get_logger("optuna")
    file_handler = logging.FileHandler(log_filename)
    optuna_logger.addHandler(file_handler)

    # Pull the research dataset once, then reuse the same frame for every trial.
    raw_df = fetch_data_for_research(instrument="XAUUSD", timeframe="m1")

    # Create a study that maximizes Profit Factor
    study = optuna.create_study(direction="maximize")
    
    start_msg = "Starting extensive optimization (150 Trials) with Stop Loss & Take Profit..."
    print(start_msg)
    logging.info(start_msg)
    
    # Increased to 150 trials because there are now 4 parameters
    study.optimize(lambda trial: objective(trial, raw_df), n_trials=150)

    # Print and log the best results
    result_header = "\n--- BEST OPTIMIZATION RESULTS ---"
    print(result_header)
    logging.info("--- BEST OPTIMIZATION RESULTS ---")
    
    print("Best parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
        logging.info(f"Best parameter {key}: {value}")
        
    best_pf_msg = f"\nBest Profit Factor: {study.best_value}"
    print(best_pf_msg)
    logging.info(f"Best Profit Factor: {study.best_value}")