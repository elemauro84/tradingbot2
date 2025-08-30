import argparse
from pathlib import Path
import pandas as pd
from src.shared_utils import load_config, PerformanceReporter

def analyze_performance(trade_log_path: Path):
    """
    Reads a trade log from the given path and uses the PerformanceReporter class
    to generate all analysis and reports. This is the central function for all reporting.
    """
    # 1. Load configuration (still needed for market data paths, etc.)
    config = load_config()
    market = config.get('markets', ['BTC-USDT'])[0] # Assumes first market for benchmark

    if not trade_log_path.exists():
        print(f"❌ Error: Trade log not found at: {trade_log_path}")
        return

    trades_df = pd.read_csv(trade_log_path)
    if trades_df.empty:
        print("Trade log is empty. No performance to analyze.")
        return

    # 2. Instantiate the reporter with the trade data
    reporter = PerformanceReporter(trades_df, config)

    # 3. Generate the console summary
    print("\n" + "="*40 + f" PERFORMANCE ANALYSIS for {trade_log_path.name} " + "="*40)
    reporter.generate_console_summary()

    # 4. Generate the QuantStats HTML report (optional, needs market data)
    try:
        trades_df['entry_time'] = pd.to_datetime(trades_df['entry_time'])
        trades_df['exit_time'] = pd.to_datetime(trades_df['exit_time'])
        start_date = trades_df['entry_time'].min().strftime('%Y-%m-%d')
        end_date = trades_df['exit_time'].max().strftime('%Y-%m-%d')
        interval = config.get('chart_interval_minutes', 5)
        data_dir = config.get('backtest_data_dir', Path('backtest_data'))
        data_path = data_dir / f"{market.replace('-', '_')}_{interval}m.parquet"

        if not data_path.exists():
            print(f"⚠️ Warning: Historical data for benchmark not found at: {data_path}")
            print("Skipping QuantStats report generation.")
            return

        # --- START: Correct Data Loading and Preparation Block ---
        data = pd.read_parquet(data_path)

        # 1. Ensure all column names are lowercase.
        data.columns = [col.lower() for col in data.columns]

        # 2. Filter the DataFrame for the relevant date range.
        data = data.loc[start_date:end_date]

        # 3. Rename columns to the TitleCase format required by QuantStats.
        data.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
        # --- END: Correct Data Loading and Preparation Block ---

        # Use the trade log's filename to create a report title
        report_title_prefix = "LIVE" if "trades.csv" in trade_log_path.name else "BACKTEST"

        reporter.generate_quantstats_report(
            market_data=data,
            market=market,
            start_date=start_date,
            end_date=end_date,
            report_title_prefix=report_title_prefix
        )
    except Exception as e:
        print(f"⚠️ Warning: Could not generate QuantStats report due to an error: {e}")


if __name__ == "__main__":
    # This makes the script a powerful, reusable command-line tool
    parser = argparse.ArgumentParser(description="Analyze trading performance from a trade log CSV file.")
    parser.add_argument("tradelog", type=Path, help="Path to the trade log file (e.g., logs/trades.csv)")
    args = parser.parse_args()

    print(f"--- Performance Analyzer ---")
    analyze_performance(args.tradelog)
