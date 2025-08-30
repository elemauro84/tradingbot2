# In src/shared_utils.py
import configparser
import pandas as pd
import quantstats
import logging
import numpy as np
import os
import requests
import logging
from pathlib import Path
from pythonjsonlogger import jsonlogger
import sys
from typing import Dict, Any, List

# --- NEW: Centralized schema for the trade log CSV ---
TRADE_LOG_COLUMNS = [
    'trade_id',
    'execution_id',
    'trade_num', # This is added by PerformanceReporter, but good to have in the master list
    'entry_time',
    'exit_time',
    'market',
    'direction',
    'entry_reason',
    'exit_reason',
    'initial_size',
    'closing_size',
    'entry_price',
    'exit_price',
    'commission_cost',
    'net_pnl',
    'pnl_pct',
    'sl_dist_usd',
    'tp_dist_usd',
    'stop_loss_price',
    'take_profit_price',
    'stop_loss_anchor_price',
    'tp_levels_hit',
    'mfe',
    'mae',
    'hold_time_hours',
    'atr_on_entry',
    'adx_on_entry',
    'analysis_type',
    'post_exit_mfe',
    'time_to_max_mfe_bars',
    'drawdown_after_exit_usd'
]

class NotificationManager:
    """
    Handles sending notifications for bot events via Telegram.
    To be used as a shared utility.
    """
    def __init__(self, config: Dict):
        self.enabled = config.get('telegram_enabled', False)
        self.logger = logging.getLogger(__name__)

        # --- MODIFICATION ---
        # Load credentials directly from environment variables
        self.bot_token = os.getenv('TELEGRAM_BOT_TOKEN')
        self.chat_id = os.getenv('TELEGRAM_CHAT_ID')
        # --- END MODIFICATION ---

        if self.enabled and not (self.bot_token and self.chat_id):
            self.logger.error(
                "Telegram is enabled in config.ini, but TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables are not set."
            )
            self.enabled = False

    def send_message(self, message: str):
        """Sends a message to the configured Telegram chat."""
        if not self.enabled:
            return

        # Using HTML parsing for better formatting (<b> for bold, etc.)
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            'chat_id': self.chat_id,
            'text': message,
            'parse_mode': 'HTML'
        }

        try:
            response = requests.post(url, data=payload, timeout=10)
            response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to send Telegram notification: {e}")

def _parse_notifications_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [Notifications] section of the config."""
    section = 'Notifications'
    if parser.has_section(section):
        config['telegram_enabled'] = parser.getboolean(section, 'telegram_enabled', fallback=False)

def _get_list(parser: configparser.ConfigParser, section: str, option: str) -> List[str]:
    """Safely gets a comma-separated list from the config, returning an empty list if not found."""
    value = parser.get(section, option, fallback='')
    return [item.strip() for item in value.split(',') if item.strip()]

def _parse_application_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [Application] section of the config with fallbacks."""
    section = 'Application'
    config['markets'] = _get_list(parser, section, 'markets')
    config['max_concurrent_positions'] = parser.getint(section, 'max_concurrent_positions', fallback=1)
    # Provide sensible default paths inside the project structure
    config['state_file'] = Path(parser.get(section, 'state_file', fallback='state/multimarket_bot_state.json'))
    config['trade_log_file'] = Path(parser.get(section, 'trade_log_file', fallback='logs/trades.csv'))
    config['application_log_file'] = Path(parser.get(section, 'application_log_file', fallback='logs/bot_activity.log'))
    config['debug_mode'] = parser.getboolean(section, 'debug_mode', fallback=False)

def _parse_exchange_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [Exchange] section of the config with fallbacks."""
    section = 'Exchange'
    config['use_margin'] = parser.getboolean(section, 'use_margin', fallback=False)
    config['max_leverage'] = parser.getfloat(section, 'max_leverage', fallback=1.0)
    config['trading_fee_pct'] = parser.getfloat(section, 'trading_fee_pct', fallback=0.1)
    config['use_testnet'] = parser.getboolean(section, 'use_testnet', fallback=False)

def _parse_strategy_global_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [Strategy_Global] section of the config."""
    section = 'Strategy_Global'
    config['strategy_selection_mode'] = parser.get(section, 'strategy_selection_mode', fallback='combined')
    config['strategy_mode'] = parser.get(section, 'strategy_mode', fallback='long_and_short')
    config['chart_interval_minutes'] = parser.getint(section, 'chart_interval_minutes', fallback=3)
    config['htf_candle_interval_minutes'] = parser.getint(section, 'htf_candle_interval_minutes', fallback=15)
    config['shtf_candle_interval_minutes'] = parser.getint(section, 'shtf_candle_interval_minutes', fallback=60)

def _parse_filters_shared_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [Filters_Shared] section of the config."""
    section = 'Filters_Shared'
    # ADX
    config['htf_adx_window'] = parser.getint(section, 'htf_adx_window', fallback=18)
    config['adx_trend_threshold'] = parser.getint(section, 'adx_trend_threshold', fallback=27)
    config['adx_chop_zone_threshold'] = parser.getint(section, 'adx_chop_zone_threshold', fallback=13)
    config['adx_exit_persistence'] = parser.getint(section, 'adx_exit_persistence', fallback=10)
    # RSI
    config['htf_rsi_window'] = parser.getint(section, 'htf_rsi_window', fallback=9)
    config['htf_rsi_overbought'] = parser.getint(section, 'htf_rsi_overbought', fallback=63)
    config['htf_rsi_oversold'] = parser.getint(section, 'htf_rsi_oversold', fallback=36)
    config['ltf_rsi_window'] = parser.getint(section, 'ltf_rsi_window', fallback=9)
    config['ltf_rsi_overbought'] = parser.getint(section, 'ltf_rsi_overbought', fallback=63)
    config['ltf_rsi_oversold'] = parser.getint(section, 'ltf_rsi_oversold', fallback=36)
    # --- START MODIFICATION ---
    # S/R and Momentum Confirmation
    config['sr_lookback_period'] = parser.getint(section, 'sr_lookback_period', fallback=50)
    config['sr_level_tolerance_pct'] = parser.getfloat(section, 'sr_level_tolerance_pct', fallback=0.5)
    config['ltf_cci_period'] = parser.getint(section, 'ltf_cci_period', fallback=20)
    config['ltf_cci_oversold'] = parser.getint(section, 'ltf_cci_oversold', fallback=-100)
    config['ltf_cci_overbought'] = parser.getint(section, 'ltf_cci_overbought', fallback=100)
    config['ltf_macd_fast_period'] = parser.getint(section, 'ltf_macd_fast_period', fallback=12)
    config['ltf_macd_slow_period'] = parser.getint(section, 'ltf_macd_slow_period', fallback=26)
    config['ltf_macd_signal_period'] = parser.getint(section, 'ltf_macd_signal_period', fallback=9)
    # --- END MODIFICATION ---
    # Volume
    config['htf_volume_ma_window'] = parser.getint(section, 'htf_volume_ma_window', fallback=20)
    config['ltf_volume_ma_window'] = parser.getint(section, 'ltf_volume_ma_window', fallback=20)
    config['min_volume_quote_threshold'] = parser.getfloat(section, 'min_volume_quote_threshold', fallback=500.0)
    # ATR
    config['htf_atr_window'] = parser.getint(section, 'htf_atr_window', fallback=18)
    config['ltf_atr_window'] = parser.getint(section, 'ltf_atr_window', fallback=18)
    # Entry Refinements
    config['max_spread_pct'] = parser.getfloat(section, 'max_spread_pct', fallback=0.01)
    config['retest_tolerance_atr_multiplier'] = parser.getfloat(section, 'retest_tolerance_atr_multiplier', fallback=1.0)

def _parse_strategy_ema_trend_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    # This function is now simpler.
    section = 'Strategy_EmaTrend'
    config['htf_ema_short_window'] = parser.getint(section, 'htf_ema_short_window', fallback=9)
    config['htf_ema_long_window'] = parser.getint(section, 'htf_ema_long_window', fallback=54)
    config['shtf_ema_window'] = parser.getint(section, 'shtf_ema_window', fallback=200)

def _parse_strategy_bb_reversal_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    # This function now correctly contains all BB-specific parameters.
    section = 'Strategy_BbReversal'
    config['htf_bb_window'] = parser.getint(section, 'htf_bb_window', fallback=18)
    config['htf_bb_std_dev'] = parser.getfloat(section, 'htf_bb_std_dev', fallback=1.8)
    config['ltf_ema_short_window'] = parser.getint(section, 'ltf_ema_short_window', fallback=9)
    config['bb_stop_loss_atr_multiplier'] = parser.getfloat(section, 'bb_stop_loss_atr_multiplier', fallback=3.0)

    rr_str_list = _get_list(parser, section, 'bb_reversal_tp_levels_rr')
    if rr_str_list:
        config['bb_reversal_tp_levels_rr'] = [float(rr) for rr in rr_str_list]

    size_pct_str_list = _get_list(parser, section, 'bb_reversal_tp_levels_size_pct')
    if size_pct_str_list:
        config['bb_reversal_tp_levels_size_pct'] = [float(pct) for pct in size_pct_str_list]

def _parse_strategy_sections(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Orchestrator function to parse all strategy-related sections."""
    _parse_strategy_global_section(parser, config)
    _parse_filters_shared_section(parser, config)
    _parse_strategy_ema_trend_section(parser, config)
    _parse_strategy_bb_reversal_section(parser, config)

# MODIFIED to parse the new [TradeManagement_Global] section
def _parse_trade_management_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [TradeManagement_Global] section of the config with fallbacks."""
    section = 'TradeManagement_Global' # Changed section name
    config['risk_per_trade_pct'] = parser.getfloat(section, 'risk_per_trade_pct', fallback=5.0)
    config['portfolio_buffer_pct'] = parser.getfloat(section, 'portfolio_buffer_pct', fallback=0.0)
    config['stop_loss_limit_pct'] = parser.getfloat(section, 'stop_loss_limit_pct', fallback=0.5)
    config['atr_stop_loss_multiplier'] = parser.getfloat(section, 'atr_stop_loss_multiplier', fallback=3.5)
    rr_str_list = _get_list(parser, section, 'tp_levels_rr')
    size_pct_str_list = _get_list(parser, section, 'tp_levels_size_pct')

    if rr_str_list and size_pct_str_list:
        config['tp_levels_rr'] = [float(rr) for rr in rr_str_list]
        config['tp_levels_size_pct'] = [float(pct) for pct in size_pct_str_list]
    else:
        config['tp_levels_rr'] = []
        config['tp_levels_size_pct'] = []

    config['tsl_activation_level'] = parser.get(section, 'tsl_activation_level', fallback='none')

def _parse_backtesting_section(parser: configparser.ConfigParser, config: Dict[str, Any]):
    """Parses the [Backtesting] section of the config with fallbacks."""
    section = 'Backtesting'
    if parser.has_section(section):
        config['initial_cash'] = parser.getfloat(section, 'initial_cash', fallback=10000.0)
        config['backtest_data_dir'] = Path(parser.get(section, 'backtest_data_dir', fallback='backtest_data'))
        config['backtest_results_dir'] = Path(parser.get(section, 'backtest_results_dir', fallback='backtest_results'))
        config['post_trade_lookahead_bars'] = parser.getint(section, 'post_trade_lookahead_bars', fallback=0)

def _validate_config_rules(config: Dict[str, Any]):
    """
    Performs logical validation on the fully-loaded config dictionary.
    Exits the application if a critical rule is violated.
    """
    logger = logging.getLogger(__name__)
    logger.info("Performing logical validation of configuration...")

    # Rule 1: Must have at least one market to trade.
    if not config.get('markets'):
        print("FATAL: Config error in [Application]. 'markets' cannot be empty.")
        sys.exit(1)

    # Rule 2: Validate strategy selection mode.
    valid_modes = ['combined', 'ema_trend', 'bb_reversal']
    if config.get('strategy_selection_mode') not in valid_modes:
        print(f"FATAL: Config error in [Strategy_General]. 'strategy_selection_mode' must be one of {valid_modes}.")
        sys.exit(1)

    # --- NEW CHECKS START HERE ---

    # Rule 3: Timeframe intervals must be logical.
    if config.get('htf_candle_interval_minutes') <= config.get('chart_interval_minutes'):
        print("FATAL: Config error in [Strategy_General]. 'htf_candle_interval_minutes' must be greater than 'chart_interval_minutes'.")
        sys.exit(1)

    if config.get('shtf_candle_interval_minutes') <= config.get('htf_candle_interval_minutes'):
        print("FATAL: Config error in [Strategy_General]. 'shtf_candle_interval_minutes' must be greater than 'htf_candle_interval_minutes'.")
        sys.exit(1)

    # Rule 4: ADX thresholds must be logical.
    if config.get('adx_trend_threshold') <= config.get('adx_chop_zone_threshold'):
        print("FATAL: Config error in [Strategy_General]. 'adx_trend_threshold' must be greater than 'adx_chop_zone_threshold'.")
        sys.exit(1)

    # --- END NEW CHECKS ---

    # Rule 5: Validate general multi-level take-profit settings.
    if config.get('tp_levels_rr') or config.get('tp_levels_size_pct'):
        if len(config['tp_levels_rr']) != len(config['tp_levels_size_pct']):
            print("FATAL: Config error in [TradeManagement]. 'tp_levels_rr' and 'tp_levels_size_pct' must have the same number of items.")
            sys.exit(1)
        if not np.isclose(sum(config['tp_levels_size_pct']), 1.0):
            print(f"FATAL: Config error in [TradeManagement]. 'tp_levels_size_pct' values must sum to 1.0. Current sum: {sum(config['tp_levels_size_pct'])}")
            sys.exit(1)

    # Rule 6: Validate BB-reversal specific multi-level take-profit settings.
    if config.get('bb_tp_levels_size_pct'): # Check only if size_pct exists
        if 'bb_tp_levels_rr' in config and len(config['bb_tp_levels_rr']) != len(config['bb_tp_levels_size_pct']):
             print("FATAL: Config error in [Strategy_BbReversal]. If 'bb_tp_levels_rr' is present, it must have the same number of items as 'bb_tp_levels_size_pct'.")
             sys.exit(1)

        if not np.isclose(sum(config['bb_tp_levels_size_pct']), 1.0):
            print(f"FATAL: Config error in [Strategy_BbReversal]. 'bb_tp_levels_size_pct' values must sum to 1.0. Current sum: {sum(config['bb_tp_levels_size_pct'])}")
            sys.exit(1)

    logger.info("✅ Configuration validation passed.")

def load_config(config_path_str: str = "config.ini") -> Dict[str, Any]:
    """
    Loads, parses, and validates the configuration file into a dictionary.
    This function now uses fallbacks for all options to prevent crashes from
    a missing config value, making the application more resilient.
    """
    parser = configparser.ConfigParser()
    config_path = Path(config_path_str)
    if not config_path.exists():
        print(f"FATAL: Configuration file '{config_path_str}' not found.")
        sys.exit(1)
    parser.read(config_path)
    config_dict = {}
    try:
        _parse_application_section(parser, config_dict)
        _parse_exchange_section(parser, config_dict)
        _parse_strategy_sections(parser, config_dict) # This now calls all strategy parsers
        _parse_trade_management_section(parser, config_dict)
        _parse_backtesting_section(parser, config_dict)
        _parse_notifications_section(parser, config_dict)
    except (configparser.NoSectionError, ValueError) as e:
        # We no longer need to catch NoOptionError because of the fallbacks.
        # We catch ValueError in case a value has the wrong format (e.g., text where a number is expected).
        print(f"FATAL: Error parsing config file '{config_path_str}': {e}")
        sys.exit(1)

    _validate_config_rules(config_dict)

    return config_dict

class PerformanceReporter:
    """
    A centralized class for analyzing a trade log and generating various reports.
    """
    def __init__(self, trades_df: pd.DataFrame, config: Dict[str, Any]):
        self.trades_df = trades_df.copy()
        self.config = config
        self.initial_cash = config.get('initial_cash', 10000.0)

        # Centralize all data enrichment here.
        df = self.trades_df

        # Ensure key numeric columns are in the correct format.
        self.trades_df['net_pnl'] = pd.to_numeric(self.trades_df['net_pnl'], errors='coerce')
        self.trades_df['entry_reason'] = self.trades_df['entry_reason'].fillna('Unknown')

        if 'entry_price' in self.trades_df.columns:
            self.trades_df['entry_price'] = pd.to_numeric(self.trades_df['entry_price'], errors='coerce')

        if 'mfe' in self.trades_df.columns and 'mae' in self.trades_df.columns:
            self.trades_df['mfe'] = pd.to_numeric(self.trades_df['mfe'], errors='coerce')
            self.trades_df['mae'] = pd.to_numeric(self.trades_df['mae'], errors='coerce')

        # Store the final, enriched DataFrame.
        self.trades_df = df

    def generate_text_file_report(self, backtrader_analyzers: Dict = None) -> str:
        """
        Generates a comprehensive analysis report as a multi-line string,
        suitable for saving to a text file.
        """
        report_parts = []
        df = self.trades_df

        report_parts.append('--- BACKTEST PARAMETERS ---')
        params_to_log = {
            "General": ['strategy_selection_mode', 'risk_per_trade_pct', 'risk_reward_ratio'],
            "EMA Trend Strategy": ['htf_ema_short_window', 'htf_ema_long_window'],
            "BB Reversal Strategy": ['htf_bb_window', 'htf_bb_std_dev', 'ltf_ema_short_window', 'bb_stop_loss_atr_multiplier', 'bb_risk_reward_ratio'],
            "ADX Filter": ['htf_adx_window', 'adx_trend_threshold', 'adx_chop_zone_threshold'],
            "Confirmation Indicators": ['htf_rsi_window', 'htf_rsi_overbought', 'htf_rsi_oversold', 'ltf_rsi_window', 'htf_atr_window', 'htf_volume_ma_window']
        }
        for category, params in params_to_log.items():
            report_parts.append(f"\n# {category}")
            for param in params:
                value = self.config.get(param, 'N/A')
                report_parts.append(f"{param}: {value}")
        report_parts.append('-'*96)

        if df.empty:
            report_parts.append("No trades were executed.")
            return "\n".join(report_parts)

        trade_groups = df.groupby('trade_id')
        total_pnl_by_trade = trade_groups['net_pnl'].sum()

        winning_trades = total_pnl_by_trade[total_pnl_by_trade > 0]
        losing_trades = total_pnl_by_trade[total_pnl_by_trade <= 0]
        total_trades = len(total_pnl_by_trade)

        total_pnl = df['net_pnl'].sum()
        profit_factor = abs(winning_trades.sum() / losing_trades.sum()) if not losing_trades.empty and losing_trades.sum() != 0 else float('inf')

        report_parts.append('--- OVERALL PERFORMANCE ---')
        report_parts.append(f"Total Trades: {total_trades}")
        report_parts.append(f"Win Rate: {(len(winning_trades) / total_trades) * 100:.2f}% (Won: {len(winning_trades)} | Lost: {len(losing_trades)})")
        report_parts.append(f"Total Net PnL: ${total_pnl:,.2f}")
        report_parts.append(f"Profit Factor: {profit_factor:.2f}")
        report_parts.append(f"Average PnL/Trade: ${total_pnl_by_trade.mean():,.2f}")
        report_parts.append('-'*96)

        report_parts.append('--- PERFORMANCE BY STRATEGY ---')
        reason_groups = self.trades_df.groupby('entry_reason')
        for reason, group_df in reason_groups:
            reason_trade_groups = group_df.groupby('trade_id')
            reason_pnl_by_trade = reason_trade_groups['net_pnl'].sum()

            r_wins = reason_pnl_by_trade[reason_pnl_by_trade > 0]
            r_losses = reason_pnl_by_trade[reason_pnl_by_trade <= 0]
            r_total_trades = len(reason_pnl_by_trade)

            r_win_rate = (len(r_wins) / r_total_trades) * 100 if r_total_trades > 0 else 0
            r_profit_factor = abs(r_wins.sum() / r_losses.sum()) if not r_losses.empty and r_losses.sum() != 0 else float('inf')

            report_parts.append(f"\n📈 Strategy: '{reason}'")
            report_parts.append(f"  - Total Trades: {r_total_trades}")
            report_parts.append(f"  - Win Rate: {r_win_rate:.2f}%")
            report_parts.append(f"  - Profit Factor: {r_profit_factor:.2f}")
            report_parts.append(f"  - Total PnL: ${group_df['net_pnl'].sum():,.2f}")
            report_parts.append(f"  - Exit Breakdown:")
            exit_counts = group_df['exit_reason'].value_counts()

            # --- START OF CHANGE ---
            # Correctly and precisely count only signal exits by checking for the 'exit_' prefix.
            signal_exit_count = sum(count for reason, count in exit_counts.items() if reason.startswith("exit_"))

            initial_stop_hits = exit_counts.get('Initial Stop hit', 0)
            trailed_stop_hits = exit_counts.get('Trailed Stop hit', 0)

            report_parts.append(f"     - Initial Stop Hits (Loss):   {initial_stop_hits}")
            report_parts.append(f"     - Trailed Stop Hits (Breakeven): {trailed_stop_hits}")
            report_parts.append(f"     - Signal Exits:               {signal_exit_count}")
            # --- END OF CHANGE ---

            # Detailed TP Hit Analysis
            tp_hits_df = group_df[group_df['exit_reason'].str.contains("Take Profit")].copy()
            if not tp_hits_df.empty:
                tp_hits_df['tp_level'] = tp_hits_df['exit_reason'].str.extract(r'(\d+)').astype(int)
                max_tp_level_per_trade = tp_hits_df.groupby('trade_id')['tp_level'].max()

                tp_level_counts = max_tp_level_per_trade.value_counts().sort_index()

                total_tp_trades = len(max_tp_level_per_trade)
                report_parts.append(f"    - Trades with any TP Hit: {total_tp_trades}")

                cumulative_hits = 0
                for level, count in tp_level_counts.items():
                    reached_at_least_this_level = total_tp_trades - cumulative_hits
                    report_parts.append(f"      - Reached at least TP{level}: {reached_at_least_this_level} trades")
                    cumulative_hits += count

            if 'mfe' in group_df.columns and 'mae' in group_df.columns:
                wins_in_group = group_df[group_df['net_pnl'] > 0]
                losses_in_group = group_df[group_df['net_pnl'] <= 0]

                report_parts.append(f"  - Excursion Analysis:")
                if not wins_in_group.empty:
                    avg_mfe_wins = wins_in_group['mfe'].mean()
                    avg_mae_wins = wins_in_group['mae'].mean()
                    report_parts.append(f"    - Avg. MFE on Wins: ${avg_mfe_wins:,.2f} (Potential Profit)")
                    report_parts.append(f"    - Avg. MAE on Wins:  ${avg_mae_wins:,.2f} (Drawdown)")

                if not losses_in_group.empty:
                    avg_mfe_losses = losses_in_group['mfe'].mean()
                    avg_mae_losses = losses_in_group['mae'].mean()
                    report_parts.append(f"    - Avg. MFE on Losses: ${avg_mfe_losses:,.2f} (Brief Profit)")
                    report_parts.append(f"    - Avg. MAE on Losses: ${avg_mae_losses:,.2f} (Drawdown to Loss)")

        report_parts.append('-'*96)

        if 'hold_time_hours' in df.columns:
            report_parts.append('--- TRADE-BY-TRADE RECAP ---')
            recap_df = df.copy()

            display_cols = ['trade_num', 'direction', 'net_pnl', 'pnl_pct']

            if 'sl_dist_usd' in recap_df.columns:
                display_cols.append('sl_dist_usd')
            if 'tp_dist_usd' in recap_df.columns:
                display_cols.append('tp_dist_usd')

            display_cols.extend(['mfe', 'mae', 'entry_reason', 'exit_reason', 'duration_hrs'])

            recap_df['net_pnl'] = recap_df['net_pnl'].apply(lambda x: f'🎯 ${x:,.2f}' if x > 0 else f'💔 ${x:,.2f}')

            recap_df['pnl_pct'] = recap_df['pnl_pct'].apply(lambda x: f"{x:.2f}%")
            recap_df['duration_hrs'] = recap_df['hold_time_hours'].apply(lambda x: f"{x:.2f}")
            if 'mfe' in recap_df.columns:
                recap_df['mfe'] = recap_df['mfe'].apply(lambda x: f"${x:,.2f}")
            if 'mae' in recap_df.columns:
                recap_df['mae'] = recap_df['mae'].apply(lambda x: f"${x:,.2f}")

            if 'sl_dist_usd' in recap_df.columns:
                recap_df['sl_dist_usd'] = recap_df['sl_dist_usd'].apply(lambda x: f"${x:,.2f}")

            if 'tp_dist_usd' in recap_df.columns:
                recap_df['tp_dist_usd'] = recap_df['tp_dist_usd'].apply(lambda x: f"${x:,.2f}")

            # --- NEW: Set pandas display options for better formatting ---
            with pd.option_context(
                'display.max_rows', None,
                'display.max_columns', None,
                'display.width', 200, # Set a wider display width
                'display.max_colwidth', 45 # Truncate long strings in columns
            ):
                recap_string = recap_df[display_cols].to_string(index=False)

            report_parts.append(recap_string)
            report_parts.append('-'*96)

        # --- START OF MODIFICATION (Replace the entire POST-EXIT ANALYSIS block in this function) ---
        if 'post_exit_mfe' in self.trades_df.columns and self.config.get('post_trade_lookahead_bars', 0) > 0:
            report_parts.append('--- POST-EXIT ANALYSIS (Money Left on the Table) ---')
            analyzed_trades = self.trades_df[self.trades_df['analysis_type'].notna()].copy()

            if not analyzed_trades.empty:
                # Group by the entry reason (the strategy) and then by the analysis type
                analysis_groups = analyzed_trades.groupby(['entry_reason', 'analysis_type'])

                for (reason, analysis_type), group_df in analysis_groups:
                    avg_mfe = group_df['post_exit_mfe'].mean()
                    avg_drawdown = group_df['drawdown_after_exit_usd'].mean()
                    avg_time_bars = group_df['time_to_max_mfe_bars'].mean()
                    trade_count = len(group_df)
                    label = analysis_type.replace('_', ' ').replace('tp', 'TP ').title()

                    report_parts.append(f"\n📈 After '{label}' exits for '{reason}' strategy ({trade_count} trades):")
                    report_parts.append(f"   - Avg. Missed Profit: ${avg_mfe:,.2f}")
                    report_parts.append(f"   - Avg. Drawdown to get it: ${avg_drawdown:,.2f}")
                    report_parts.append(f"   - Avg. Time to reach it: {avg_time_bars:.1f} bars")
            else:
                report_parts.append("No profitable trades were analyzed for post-exit potential.")
            report_parts.append('-'*96)
        # --- END OF MODIFICATION ---

        if backtrader_analyzers:
            report_parts.append('--- OVERALL METRICS (from Backtrader) ---')
            sqn = backtrader_analyzers.get('sqn', {}).get('sqn', 'N/A')
            sharpe = backtrader_analyzers.get('sharpe', {}).get('sharperatio', 'N/A')
            drawdown = backtrader_analyzers.get('drawdown', {}).get('max', {}).get('drawdown', 0)
            report_parts.append(f"System Quality Number (SQN): {sqn:.2f}" if isinstance(sqn, float) else f"SQN: {sqn}")
            report_parts.append(f"Sharpe Ratio: {sharpe:.2f}" if isinstance(sharpe, float) else f"Sharpe Ratio: {sharpe}")
            report_parts.append(f"Max Drawdown: {drawdown:.2f}%")
            report_parts.append('-'*96)

        return "\n".join(report_parts)

    def generate_console_summary(self):
        if self.trades_df.empty:
            print("No trades to analyze.")
            return

        # --- START OF MODIFICATION ---

        # Group individual executions by 'trade_id' to analyze performance on a per-trade basis.
        trade_groups = self.trades_df.groupby('trade_id')
        total_pnl_by_trade = trade_groups['net_pnl'].sum()

        total_trades = len(total_pnl_by_trade)
        winning_trades = total_pnl_by_trade[total_pnl_by_trade > 0]
        losing_trades = total_pnl_by_trade[total_pnl_by_trade <= 0]
        num_wins = len(winning_trades)
        win_rate = (num_wins / total_trades) * 100 if total_trades > 0 else 0

        # Overall PnL is the sum of all execution PnLs.
        total_pnl = self.trades_df['net_pnl'].sum()
        profit_factor = abs(winning_trades.sum() / losing_trades.sum()) if not losing_trades.empty and losing_trades.sum() != 0 else float('inf')

        overall_pnl_icon = "🎯" if total_pnl > 0 else "💔"

        print('-' * 40, 'OVERALL PERFORMANCE', '-' * 40)
        print(f"Total Trades: {total_trades}")
        print(f"Win Rate: {win_rate:.2f}% (Won: {num_wins} | Lost: {len(losing_trades)})")
        print(f"Total Net PnL: ${total_pnl:,.2f}")
        print(f"Profit Factor: {profit_factor:.2f}")
        print(f"Average PnL/Trade: ${total_pnl_by_trade.mean():,.2f}")
        print('-' * 96)

        print('--- PERFORMANCE BY STRATEGY ---')
        reason_groups = self.trades_df.groupby('entry_reason')
        for reason, group_df in reason_groups:
            # For each strategy, group again by trade_id to get per-trade stats
            reason_trade_groups = group_df.groupby('trade_id')
            reason_pnl_by_trade = reason_trade_groups['net_pnl'].sum()

            r_wins = reason_pnl_by_trade[reason_pnl_by_trade > 0]
            r_losses = reason_pnl_by_trade[reason_pnl_by_trade <= 0]
            r_total_trades = len(reason_pnl_by_trade)
            r_win_rate = (len(r_wins) / r_total_trades) * 100 if r_total_trades > 0 else 0
            r_profit_factor = abs(r_wins.sum() / r_losses.sum()) if not r_losses.empty and r_losses.sum() != 0 else float('inf')

            print(f"\n📈 Strategy: '{reason}'")
            print(f"   - Total Trades: {r_total_trades}")
            print(f"   - Win Rate: {r_win_rate:.2f}%")
            print(f"   - Profit Factor: {r_profit_factor:.2f}")
            print(f"   - Total PnL: ${group_df['net_pnl'].sum():,.2f}")
            print(f"   - Exit Breakdown:")
            exit_counts = group_df['exit_reason'].value_counts()
            # --- START OF CHANGE ---
            # Correctly and precisely count only signal exits by checking for the 'exit_' prefix.
            signal_exit_count = sum(count for reason, count in exit_counts.items() if reason.startswith("exit_"))

            initial_stop_hits = exit_counts.get('Initial Stop hit', 0)
            trailed_stop_hits = exit_counts.get('Trailed Stop hit', 0)

            print(f"     - Initial Stop Hits (Loss):   {initial_stop_hits}")
            print(f"     - Trailed Stop Hits (Breakeven): {trailed_stop_hits}")
            print(f"     - Signal Exits:               {signal_exit_count}")
            # --- END OF CHANGE ---

            # Detailed TP Hit Analysis
            tp_hits_df = group_df[group_df['exit_reason'].str.contains("Take Profit")].copy()
            if not tp_hits_df.empty:
                # Extract the TP level number from the reason string
                tp_hits_df['tp_level'] = tp_hits_df['exit_reason'].str.extract(r'(\d+)').astype(int)
                # For each trade, find the maximum TP level it reached
                max_tp_level_per_trade = tp_hits_df.groupby('trade_id')['tp_level'].max()

                # Count how many trades had a max TP level of 1, 2, etc.
                tp_level_counts = max_tp_level_per_trade.value_counts().sort_index()

                total_tp_trades = len(max_tp_level_per_trade)
                print(f"     - Trades with any TP Hit: {total_tp_trades}")

                cumulative_hits = 0
                for level, count in tp_level_counts.items():
                    # This calculation shows how many trades reached *at least* this level
                    reached_at_least_this_level = total_tp_trades - cumulative_hits
                    print(f"       - Reached at least TP{level}: {reached_at_least_this_level} trades")
                    cumulative_hits += count

            if 'mfe' in group_df.columns and 'mae' in group_df.columns:
                # MFE/MAE analysis is still useful on a per-execution basis
                wins_in_group = group_df[group_df['net_pnl'] > 0]
                losses_in_group = group_df[group_df['net_pnl'] <= 0]

                print(f"\n   - Excursion Analysis (per execution):")
                if not wins_in_group.empty:
                    avg_mfe_wins = wins_in_group['mfe'].mean()
                    avg_mae_wins = wins_in_group['mae'].mean()
                    print(f"     - Avg. MFE on Winning Executions: ${avg_mfe_wins:,.2f} | Avg. MAE on Winning Executions: ${avg_mae_wins:,.2f}")

                if not losses_in_group.empty:
                    avg_mfe_losses = losses_in_group['mfe'].mean()
                    avg_mae_losses = losses_in_group['mae'].mean()
                    print(f"     - Avg. MFE on Losing Executions: ${avg_mfe_losses:,.2f} | Avg. MAE on Losing Executions: ${avg_mae_losses:,.2f}")

        print('-' * 96)

        # --- START OF MODIFICATION (Replace the entire POST-EXIT ANALYSIS block in this function) ---
        if 'post_exit_mfe' in self.trades_df.columns and self.config.get('post_trade_lookahead_bars', 0) > 0:
            print('--- POST-EXIT ANALYSIS (Money Left on the Table) ---')
            analyzed_trades = self.trades_df[self.trades_df['analysis_type'].notna()].copy()

            if not analyzed_trades.empty:
                # Group by the entry reason (the strategy) and then by the analysis type
                analysis_groups = analyzed_trades.groupby(['entry_reason', 'analysis_type'])

                for (reason, analysis_type), group_df in analysis_groups:
                    avg_mfe = group_df['post_exit_mfe'].mean()
                    avg_drawdown = group_df['drawdown_after_exit_usd'].mean()
                    avg_time_bars = group_df['time_to_max_mfe_bars'].mean()
                    trade_count = len(group_df)
                    label = analysis_type.replace('_', ' ').replace('tp', 'TP ').title()

                    print(f"\n📈 After '{label}' exits for '{reason}' strategy ({trade_count} trades):")
                    print(f"   - Avg. Missed Profit: ${avg_mfe:,.2f}")
                    print(f"   - Avg. Drawdown to get it: ${avg_drawdown:,.2f}")
                    print(f"   - Avg. Time to reach it: {avg_time_bars:.1f} bars")
            else:
                print("No trades were analyzed for post-exit potential.")
            print('-' * 96)
        # --- END OF MODIFICATION ---

    def generate_quantstats_report(self, market_data: pd.DataFrame, market: str, start_date: str, end_date: str, report_title_prefix="", run_timestamp=""):
        """
        Generates a QuantStats HTML report and saves it to a unique file.
        """
        if self.trades_df.empty or 'exit_time' not in self.trades_df.columns:
            print("Cannot generate QuantStats report: Trade log is empty or missing 'exit_time'.")
            return
        trades = self.trades_df.sort_values('exit_time').copy()
        trades['exit_time'] = pd.to_datetime(trades['exit_time'])
        equity = self.initial_cash
        start_time = trades['exit_time'].iloc[0] - pd.Timedelta(days=1)
        equity_curve = pd.Series({start_time: self.initial_cash})
        for index, trade in trades.iterrows():
            equity += trade['net_pnl']
            equity_curve[trade['exit_time']] = equity
        returns = equity_curve.resample('d').last().pct_change(fill_method=None).fillna(0)
        if returns.index.tz is not None:
            returns.index = returns.index.tz_localize(None)
        benchmark_close = market_data['Close']
        if benchmark_close.index.tz is not None:
            benchmark_close.index = benchmark_close.index.tz_localize(None)
        benchmark_returns = benchmark_close.resample('d').last().pct_change().fillna(0)
        results_dir = self.config.get('backtest_results_dir', Path('backtest_results'))
        results_dir.mkdir(exist_ok=True, parents=True)

        # This logic now uses the run_timestamp to create a unique filename.
        ts = f"_{run_timestamp}" if run_timestamp else ""
        filename = results_dir / f"report_{report_title_prefix}_{market.replace('-', '_')}_{start_date}_to_{end_date}{ts}.html"

        title = f'{report_title_prefix} {market} Strategy vs. Buy & Hold ({start_date} to {end_date})'
        try:
            quantstats.reports.html(returns, benchmark=benchmark_returns, output=str(filename), title=title)
            print(f"\n✅ QuantStats performance report saved to: {filename}")
        except Exception as e:
            print(f"\n❌ Could not generate QuantStats report. Error: {e}")

def setup_loggers(config: Dict[str, Any]):
    """
    Sets up both the main application logger and the dedicated trade events logger.
    This function should be called once at the start of the application.
    """
    # 1. Configure the root logger for general application activity
    log_file = config.get('application_log_file', Path('logs/bot_activity.log'))
    debug_mode = config.get('debug_mode', False)
    logging_level = logging.DEBUG if debug_mode else logging.INFO

    # Get the root logger and clear any existing handlers to avoid duplication
    root_logger = logging.getLogger()
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    logging.basicConfig(
        level=logging_level,
        format="%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode='a'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    # 2. Configure the dedicated logger for structured trade events
    event_logger = logging.getLogger('trade_events')
    event_logger.setLevel(logging.INFO)
    # Prevent events from propagating to the root logger, so they don't appear in bot_activity.log
    event_logger.propagate = False

    # --- START OF FIX ---
    # Define the path for the operational log file
    operational_log_path = Path('logs/trade_events.jsonl')
    # Ensure the parent directory exists BEFORE creating the handler
    operational_log_path.parent.mkdir(parents=True, exist_ok=True)
    # --- END OF FIX ---

    # Point the handler to the operational log file
    json_handler = logging.FileHandler('logs/trade_events.jsonl', mode='a')

    # Use a formatter that outputs structured JSON
    formatter = jsonlogger.JsonFormatter(
        '%(asctime)s %(levelname)s %(message)s'
    )
    json_handler.setFormatter(formatter)

    # Clear any old handlers on the event_logger and add the new one
    if event_logger.hasHandlers():
        event_logger.handlers.clear()
    event_logger.addHandler(json_handler)

    logging.info("Loggers configured successfully.")

    # --- NEW: Mute the verbose logging from the binance-connector library ---
    logging.getLogger('binance').setLevel(logging.INFO)
    logging.getLogger('binance.um_futures.websocket_client').setLevel(logging.WARNING)


def combine_tp_levels(tp_prices: list, tp_levels_size_pct_str: str) -> list:
    """
    Combines a list of pre-calculated take-profit prices with their
    corresponding position size percentages.

    Args:
        tp_prices: A list of take-profit prices (e.g., [100.50, 102.75]).
        tp_levels_size_pct_str: The comma-separated string of size percentages
                                 from the config file (e.g., "0.6, 0.4").

    Returns:
        A list of dictionaries, where each dict contains a 'price' and 'size_pct'.
        Example: [{'price': 100.50, 'size_pct': 0.6}, {'price': 102.75, 'size_pct': 0.4}]
    """
    tp_levels_size_pct = parse_tp_levels(tp_levels_size_pct_str)

    if len(tp_prices) != len(tp_levels_size_pct):
        # Or handle this error in a way that suits your bot's logging
        raise ValueError("The number of TP prices must match the number of TP size percentages.")

    tp_levels = []
    for i, price in enumerate(tp_prices):
        tp_levels.append({
            'price': price,
            'size_pct': tp_levels_size_pct[i]
        })

    return tp_levels
