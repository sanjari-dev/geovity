-- ClickHouse DDL template for the Geovity quant research pipeline.

CREATE DATABASE IF NOT EXISTS geonera;

USE geonera;

-- ---------------------------------------------------------------------------
-- ENUM templates
-- Extend these ENUM members to match the instruments used in your environment.
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS candles
(
    `timestamp` DateTime64(3, 'UTC'),
    `instrument` Enum8(
        'AUDUSD' = 1,
        'EURUSD' = 2,
        'GBPUSD' = 3,
        'USDJPY' = 4,
        'XAUUSD' = 5
    ),
    `timeframe` Enum8(
        'm1' = 1,
        'm5' = 2,
        'm15' = 3,
        'm30' = 4,
        'h1' = 5,
        'h4' = 6,
        'd1' = 7,
        'w1' = 8
    ),
    `open` Float64,
    `high` Float64,
    `low` Float64,
    `close` Float64,
    `tick_count` UInt32,
    `min_spread` Float64,
    `max_spread` Float64,
    `avg_spread` Float64,
    `total_bid_volume` Float64,
    `total_ask_volume` Float64,
    `vwap` Float64
)
ENGINE = ReplacingMergeTree
ORDER BY (`instrument`, `timeframe`, `timestamp`);


CREATE TABLE IF NOT EXISTS ticks
(
    `timestamp` DateTime64(3, 'UTC'),
    `instrument` Enum8(
        'AUDUSD' = 1,
        'EURUSD' = 2,
        'GBPUSD' = 3,
        'USDJPY' = 4,
        'XAUUSD' = 5
    ),
    `bid` Float64,
    `ask` Float64,
    `bid_volume` Float64,
    `ask_volume` Float64
)
ENGINE = ReplacingMergeTree
ORDER BY (`instrument`, `timestamp`);


CREATE TABLE IF NOT EXISTS top_strategies
(
    `instrument` String,
    `timeframe` String,
    `study_name` String,
    `rank` UInt16,
    `trial_number` UInt32,
    `score` Float64,
    `feasible` Bool,
    `profit_factor` Float64,
    `avg_monthly_net_pips` Float64,
    `avg_trades_per_month` Float64,
    `total_net_pips` Float64,
    `total_trades` UInt32,
    `positive_month_ratio` Float64,
    `params_json` String,
    `metrics_json` String,
    `created_at` DateTime64(3, 'UTC')
)
ENGINE = MergeTree
ORDER BY (`instrument`, `timeframe`, `score`, `created_at`);

