# Geovity Quant Research Pipeline

Production-grade Python pipeline untuk mencari **Top 50 strategy parameter sets** berbasis **Pure Price Action, Volatility, dan Microstructure** dari data ClickHouse.

> Sistem ini **tidak menggunakan lagging indicators** seperti EMA, RSI, MACD, atau turunannya.  
> Semua sinyal dibangun dari fitur mentah candle/tick: **OHLCV, VWAP, spread, tick count, volume imbalance, wick/body structure, dan volatility regime**.

---

## 1. Ringkasan Arsitektur

Pipeline ini dibangun modular dan OOP dengan dependency injection, serta dibagi menjadi 5 lapisan utama:

### A. Data Layer
- Sumber data: ClickHouse
- Tabel utama:
  - `candles`
  - `ticks`
- Komponen:
  - `C:\dev\geonera\repo\geovity\src\trading_research\data\clickhouse_client.py`
  - `C:\dev\geonera\repo\geovity\src\trading_research\data\extract_candles.py`
  - `C:\dev\geonera\repo\geovity\src\trading_research\data\extract_ticks.py`
  - `C:\dev\geonera\repo\geovity\src\trading_research\data\normalize.py`
  - `C:\dev\geonera\repo\geovity\src\trading_research\data\cache.py`

### B. Feature Engineering
- Ekstraksi fitur price action mentah dari candles
- Tanpa technical indicators klasik
- Contoh fitur:
  - body size
  - upper/lower wick
  - body-to-range ratio
  - volume imbalance
  - spread volatility
  - VWAP distance
  - tick density
  - anomaly z-score berbasis volume/spread/range

Komponen:
- `C:\dev\geonera\repo\geovity\src\trading_research\features\price_action.py`

### C. Backtest & Execution Engine
- Engine: **NautilusTrader**
- Event-driven
- Tanpa look-ahead bias
- Order yang digunakan:
  - `Limit`
  - `StopLimit`
- Fitur risk control:
  - expiry order maksimal 48 jam
  - monthly circuit breaker
  - flatten saat drawdown bulanan breach

Komponen:
- `C:\dev\geonera\repo\geovity\src\trading_research\backtest\data_adapter.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\backtest\execution_model.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\backtest\circuit_breaker.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\backtest\nautilus_runner.py`

### D. Strategy Logic
- Strategy murni berbasis:
  - price structure
  - candle pressure
  - spread anomaly
  - volume imbalance
  - microstructure volatility
- Risk per trade dinamis:
  - 10 sampai 50 pips
- RR matrix:
  - `[1.0, 1.5, 2.0, 2.5, 3.0]`

Komponen:
- `C:\dev\geonera\repo\geovity\src\trading_research\strategies\signal_logic.py`

### E. Optimization & Reporting
- Optimizer: **Optuna**
- Objective:
  - maximize score
  - penalize hard constraint failures
- Hard constraints:
  - `Profit Factor > 2.0`
  - `Net Profit >= 100 pips / bulan`
  - `10–15 trades / bulan`
- Output:
  - Top 50 results
  - export ke JSON & Parquet
  - insert ke ClickHouse `top_strategies`

Komponen:
- `C:\dev\geonera\repo\geovity\src\trading_research\optimization\objective.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\optimization\study_runner.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\reporting\top50_export.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\reporting\db_storage.py`
- `C:\dev\geonera\repo\geovity\src\trading_research\cli\run_optuna.py`

---

## 2. Setup Environment

### Prasyarat
- Windows PowerShell
- Python 3.12+
- ClickHouse server aktif

### Langkah setup

Dari folder project:

```powershell
Set-Location C:\dev\geonera\repo\geovity
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\requirements.txt
```

### Verifikasi cepat

```powershell
python -m compileall .\src\trading_research
```

---

## 3. Environment Variables Opsional

CLI dapat membaca konfigurasi ClickHouse dari environment variables berikut:

- `CLICKHOUSE_HOST`
- `CLICKHOUSE_PORT`
- `CLICKHOUSE_USER`
- `CLICKHOUSE_PASSWORD`
- `CLICKHOUSE_DATABASE`
- `CLICKHOUSE_SECURE`

Contoh:

```powershell
$env:CLICKHOUSE_HOST = "localhost"
$env:CLICKHOUSE_PORT = "8123"
$env:CLICKHOUSE_USER = "default"
$env:CLICKHOUSE_PASSWORD = "secret"
$env:CLICKHOUSE_DATABASE = "quant"
```

---

## 4. CLI Usage

Entrypoint utama:

`C:\dev\geonera\repo\geovity\src\trading_research\cli\run_optuna.py`

### Bantuan CLI

```powershell
python .\src\trading_research\cli\run_optuna.py --help
```

### Argumen utama

- `--instrument`  
  Simbol instrumen, misalnya `AUDUSD`

- `--timeframe`  
  Timeframe candle, misalnya `m15`

- `--trials`  
  Jumlah trial Optuna

- `--start` / `--end`  
  Optional ISO timestamp range. Jika dikosongkan, sistem akan otomatis
  mendeteksi dan menggunakan `min(timestamp)` serta `max(timestamp)` dari data
  `candles` di ClickHouse untuk instrumen yang dipilih.

- `--study-name`  
  Nama study Optuna

- `--storage`  
  Storage Optuna, misalnya:
  - `sqlite:///optuna_audusd.db`

- `--cache-root`  
  Root folder untuk Parquet cache

- `--export-dir`  
  Folder output report

- `--top-n`  
  Jumlah hasil terbaik yang diekspor/disimpan

- `--show-progress`  
  Menampilkan progress bar Optuna

- `--skip-extract`  
  Skip ekstraksi dari ClickHouse dan hanya gunakan Parquet cache yang sudah ada

### Contoh penggunaan dasar

```powershell
python .\src\trading_research\cli\run_optuna.py `
  --instrument AUDUSD `
  --timeframe m15 `
  --trials 1000 `
  --study-name audusd_m15_research `
  --storage sqlite:///audusd_m15_optuna.db `
  --cache-root .\cache `
  --export-dir .\exports
```

### Contoh dengan range data

```powershell
python .\src\trading_research\cli\run_optuna.py `
  --instrument AUDUSD `
  --timeframe m15 `
  --trials 2000 `
  --start 2024-01-01T00:00:00+00:00 `
  --end 2025-01-01T00:00:00+00:00 `
  --study-name audusd_m15_2024 `
  --storage sqlite:///audusd_m15_2024.db `
  --cache-root .\cache `
  --export-dir .\exports `
  --show-progress
```

---

## 5. Output yang Dihasilkan

### File export
Disimpan ke folder export:
- `*.parquet`
- `*.json`

### ClickHouse
Top result akan dimasukkan ke tabel:
- `top_strategies`

Kolom utama:
- `instrument`
- `timeframe`
- `rank`
- `score`
- `profit_factor`
- `avg_monthly_net_pips`
- `avg_trades_per_month`
- `total_net_pips`
- `params_json`
- `metrics_json`

---

## 6. Production Hardening Notes

### Sudah diterapkan
- arsitektur modular OOP
- dependency injection
- type hints
- event-driven backtest
- order expiry logic
- monthly circuit breaker
- parquet caching
- penalized objective function
- Top-50 export & DB persistence

### Rekomendasi operasional
- gunakan `sqlite` atau PostgreSQL untuk Optuna storage persisten
- jalankan optimization pada dataset yang sudah dibersihkan dan tervalidasi
- lakukan extract ke cache terlebih dahulu untuk trial besar
- jalankan trial besar di machine dengan RAM cukup
- gunakan backup/retention untuk hasil `top_strategies`
- tambahkan monitoring/log rotation jika dijalankan terjadwal

### Rekomendasi berikutnya
- unit tests untuk feature calculations
- integration tests untuk CLI
- walk-forward validation
- out-of-sample validation
- Monte Carlo robustness analysis
- deployment automation / scheduled runs

---

## 7. File SQL Template

Template DDL ada di:

- `C:\dev\geonera\repo\geovity\database\schema.sql`

---

## 8. Catatan Penting Strategi

Engine ini dirancang untuk:
- riset kuantitatif
- pencarian parameter terbaik
- evaluasi kandidat strategi price action

Engine ini **bukan jaminan profit live trading**.  
Selalu lakukan:
- out-of-sample testing
- forward testing
- stress testing spread/slippage
- validasi kualitas data tick
