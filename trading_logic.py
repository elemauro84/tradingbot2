# In src/logic/trading_logic.py

import pandas as pd
import numpy as np
import logging
import talib
from finta import TA
from typing import Dict, Any, Tuple, Optional, List
from src.api.binance_api import BinanceAPI
from src.state.position_manager import Position
from .strategies import EmaTrendStrategy, BbReversalStrategy

logger = logging.getLogger(__name__)

class StrategyLogic:
    """
    A stateless container for the core trading strategy's calculations and signal generation.
    This version acts as a "meta-strategy" or "selector". It determines the market
    regime (e.g., trending or ranging) and then delegates the signal generation
    to the appropriate, independent strategy module.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ema_trend_strategy = EmaTrendStrategy(self.config)
        self.bb_reversal_strategy = BbReversalStrategy(self.config)
        self.strategy_map = {
            'ema_trend': self.ema_trend_strategy,
            'bb_reversal': self.bb_reversal_strategy
        }

    def calculate_indicators(self, df: pd.DataFrame, config_prefix: str) -> pd.DataFrame:
        """
        Calculates and adds all necessary technical indicators to the given DataFrame.
        This version defensively preserves the 'timestamp' column.
        """
        # Ensure we are working with a copy
        df_indicators = df.copy()

        # Preserve the timestamp column
        if 'timestamp' not in df_indicators.columns:
            raise ValueError("Input DataFrame to calculate_indicators must contain a 'timestamp' column.")

        timestamps = df_indicators.pop('timestamp')

        # Now, proceed with calculations on the OHLCV data
        df_indicators.rename(columns=str.lower, inplace=True)
        df_indicators = df_indicators.astype({'open': float, 'high': float, 'low': float, 'close': float, 'volume': float})

        if config_prefix == "HTF_":
            df_indicators['ema_short'] = TA.EMA(df_indicators, period=self.config['htf_ema_short_window'])
            df_indicators['ema_long'] = TA.EMA(df_indicators, period=self.config['htf_ema_long_window'])
            bbands_df = TA.BBANDS(df_indicators, period=self.config['htf_bb_window'], std_multiplier=self.config['htf_bb_std_dev'])
            df_indicators['bb_lower'] = bbands_df['BB_LOWER']
            df_indicators['bb_middle'] = bbands_df['BB_MIDDLE']
            df_indicators['bb_upper'] = bbands_df['BB_UPPER']
            df_indicators['rsi'] = TA.RSI(df_indicators, period=self.config['htf_rsi_window'])
            df_indicators['atr'] = TA.ATR(df_indicators, period=self.config['htf_atr_window'])
            df_indicators['volume_ma'] = TA.SMA(df_indicators, period=self.config['htf_volume_ma_window'], column='volume')
            df_indicators['volatility'] = df_indicators['atr'] / df_indicators['close']
            df_indicators['adx'] = TA.ADX(df_indicators, period=self.config['htf_adx_window'])
            # --- START OF MODIFICATION ---
        elif config_prefix == "SHTF_":
            df_indicators['shtf_ema'] = TA.EMA(df_indicators, period=self.config['shtf_ema_window'])
        # --- END OF MODIFICATION ---
        elif config_prefix == "LTF_":
            df_indicators['rsi'] = TA.RSI(df_indicators, period=self.config['ltf_rsi_window'])
            df_indicators['atr'] = TA.ATR(df_indicators, period=self.config['ltf_atr_window'])
            df_indicators['volume_ma'] = TA.SMA(df_indicators, period=self.config['ltf_volume_ma_window'], column='volume')
            df_indicators['ltf_ema_short'] = TA.EMA(df_indicators, period=self.config['ltf_ema_short_window'])
            # --- START OF ADDITION ---
            # Add CCI Calculation
            df_indicators['cci'] = talib.CCI(
                df_indicators['high'], df_indicators['low'], df_indicators['close'],
                timeperiod=self.config['ltf_cci_period']
            )
            # --- START MODIFICATION ---
            # Add MACD Calculation using configurable parameters
            df_indicators['macd'], df_indicators['macdsignal'], df_indicators['macdhist'] = talib.MACD(
                df_indicators['close'],
                fastperiod=self.config['ltf_macd_fast_period'],
                slowperiod=self.config['ltf_macd_slow_period'],
                signalperiod=self.config['ltf_macd_signal_period']
            )
            # --- END MODIFICATION ---

            df_indicators['cdl_hammer'] = talib.CDLHAMMER(df_indicators['open'], df_indicators['high'], df_indicators['low'], df_indicators['close'])
            df_indicators['cdl_shootingstar'] = talib.CDLSHOOTINGSTAR(df_indicators['open'], df_indicators['high'], df_indicators['low'], df_indicators['close'])
            df_indicators['cdl_engulfing'] = talib.CDLENGULFING(df_indicators['open'], df_indicators['high'], df_indicators['low'], df_indicators['close'])

        # Add the timestamp column back to the start of the DataFrame
        df_indicators.insert(0, 'timestamp', timestamps)

        return df_indicators

    def generate_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame, pos_status: str, entry_reason: Optional[str]) -> Dict[str, str]:
        """
        Main signal hub. The logic flow is prioritized:
        1.  If in a position, check for an exit signal from the entry strategy.
        2.  If not in a position, check for an entry signal based on market conditions.
        """
        # Added shtf_df to the validation check ---
        if len(htf_df) < 2 or ltf_df.empty or shtf_df.empty or htf_df.iloc[-1].isnull().any() or ltf_df.iloc[-1].isnull().any() or shtf_df.iloc[-1].isnull().any():
            return {'signal': 'HOLD', 'reason': 'not_enough_data_or_nan'}


        # Basic data validation
        if len(htf_df) < 2 or ltf_df.empty or htf_df.iloc[-1].isnull().any() or ltf_df.iloc[-1].isnull().any():
            return {'signal': 'HOLD', 'reason': 'not_enough_data_or_nan'}

        # --- Part 1: EXIT Logic (Highest Priority) ---
        # If we are in a position, the only thing that matters is checking for an exit signal.
        if pos_status in ["in_long", "in_short"]:
            strategy_that_opened_the_trade = self.strategy_map.get(entry_reason)

            if strategy_that_opened_the_trade:
                # Ask the specific strategy that opened the position for an exit signal.
                return strategy_that_opened_the_trade.generate_exit_signal(htf_df, ltf_df, shtf_df, pos_status)
            else:
                logger.warning(f"Position is active but entry_reason '{entry_reason}' is unknown. Cannot generate exit.")
                return {'signal': 'HOLD', 'reason': 'unknown_entry_reason_for_exit'}

        # --- Part 2: ENTRY Logic ---
        # If we are not in a position, determine the market regime and look for an entry.
        if pos_status == "out":
            mode = self.config.get('strategy_selection_mode', 'combined')
            # All calls to generate_entry_signal below have been updated to pass shtf_df
            if mode == 'combined':
                adx = htf_df.iloc[-1]['adx']
                trend_threshold = self.config['adx_trend_threshold']
                chop_threshold = self.config['adx_chop_zone_threshold']

                if adx > trend_threshold:
                    return self.strategy_map['ema_trend'].generate_entry_signal(htf_df, ltf_df, shtf_df)
                elif adx > chop_threshold:
                    return self.strategy_map['bb_reversal'].generate_entry_signal(htf_df, ltf_df, shtf_df)
                else:
                    return {'signal': 'HOLD', 'reason': 'adx_in_chop_zone'}

            elif mode in self.strategy_map:
                return self.strategy_map[mode].generate_entry_signal(htf_df, ltf_df, shtf_df)
        return {'signal': 'HOLD', 'reason': 'no_signal_condition_met'}

class RiskManager:
    """
    A centralized calculator for position sizing, stop-loss, and take-profit levels.
    """
    def __init__(self, config: Dict[str, Any], api: BinanceAPI):
        self.config = config
        self.api = api

    def calculate_position_size(
        self,
        total_portfolio_usdt: float,
        market: str,
        market_data: Dict[str, Any],
        is_short: bool = False
    ) -> tuple[float, str]:
        """
        Calculates a full list of take-profit levels based on a hierarchy of settings
        defined in the configuration file.

        The selection hierarchy is as follows:
        1.  Checks for strategy-specific multi-level TP settings (e.g., 'bb_tp_levels_rr').
        2.  If not found, falls back to the global multi-level TP settings ('tp_levels_rr').
        3.  If no multi-level settings are found, falls back to a single TP target based on a
            simple risk-to-reward ratio (e.g., 'bb_risk_reward_ratio' or 'risk_reward_ratio').

        Args:
            entry_price (float): The entry price of the trade.
            stop_loss_price (float): The stop-loss price for the trade.
            is_short (bool): True if the position is a short, False for a long.
            entry_reason (Optional[str]): The reason for entry (e.g., 'bb_reversal'),
                                          used to select strategy-specific settings.
        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each dictionary defines a
                                  take-profit level with its 'price' and 'size_pct'.
        """
        # --- START OF CHANGE ---
        # Apply the portfolio buffer to get the usable capital for this trade.
        buffer_pct = self.config.get('portfolio_buffer_pct', 0.0) / 100.0
        effective_portfolio_usdt = total_portfolio_usdt * (1 - buffer_pct)

        if buffer_pct > 0:
            logger.info(f"Applying {buffer_pct*100:.1f}% portfolio buffer. Total: ${total_portfolio_usdt:,.2f}, Effective for sizing: ${effective_portfolio_usdt:,.2f}")
        # --- END OF CHANGE ---

        current_price = market_data.get('current_price')
        if not current_price or total_portfolio_usdt <= 0:
            return 0.0, "Could not calculate size due to invalid price or portfolio value."

        risk_per_trade_pct = self.config['risk_per_trade_pct'] / 100.0
        if risk_per_trade_pct <= 0:
            return 0.0, "risk_per_trade_pct must be greater than zero."

        htf_df = market_data.get('htf_indicators_df')
        if htf_df is None or htf_df.empty or 'atr' not in htf_df.columns:
            return 0.0, "HTF ATR not available for risk calculation."

        atr = htf_df.iloc[-1]['atr']
        if pd.isna(atr) or not atr > 0:
            return 0.0, "ATR is invalid (zero, negative, or NaN)."

        # Calculate position size based on risk parameters
        stop_dist_per_coin = atr * self.config['atr_stop_loss_multiplier']
        risk_amount_usdt = total_portfolio_usdt * risk_per_trade_pct
        risk_based_size = risk_amount_usdt / stop_dist_per_coin if stop_dist_per_coin > 0 else 0.0

        # Calculate position size based on margin/leverage constraints
        leverage = self.config.get('max_leverage', 1.0) if self.config.get('use_margin', False) else 1.0
        max_position_value_usdt = self.api.get_max_position_size_in_usdt(leverage, is_short)
        max_margin_size = max_position_value_usdt / current_price if current_price > 0 else 0.0

        # The final position size is the smaller of the two constraints
        position_size = min(risk_based_size, max_margin_size)

        status_msg = (f"Risk Size: {risk_based_size:.4f} | "
                      f"Max Size: {max_margin_size:.4f} -> "
                      f"Final: {position_size:.4f}")

        min_order_size = self.config['min_trade_amounts'].get(market, 1e-6)
        if 0 < position_size < min_order_size:
            return 0.0, f"Calculated size {position_size:.8f} is below minimum {min_order_size:.8f} for {market}."

        logger.info(f"Position size calculation for {market}: {status_msg}")
        return position_size, status_msg

    def calculate_initial_stops(self, entry_price: float, htf_atr: float, position_status: str) -> tuple[float, float]:
        atr_sl_multiplier = self.config['atr_stop_loss_multiplier']
        if position_status == 'in_short':
            stop_price = entry_price + (htf_atr * atr_sl_multiplier)
        else:
            stop_price = entry_price - (htf_atr * atr_sl_multiplier)
        return stop_price, stop_price

    def calculate_take_profit_levels(
        self,
        entry_price: float,
        stop_loss_price: float,
        is_short: bool,
        entry_reason: Optional[str] = None,
        htf_df: Optional[pd.DataFrame] = None
    ) -> List[Dict[str, Any]]:
        """
        Calculates a full list of take-profit levels based on Risk:Reward multiples.
        It first looks for strategy-specific R:R levels (e.g., 'bb_reversal_tp_levels_rr')
        and falls back to global settings if they are not found.
        """
        exit_plan = []
        source = "Unknown"

        # --- START: REVISED DYNAMIC R:R LOGIC ---

        # Dynamically look for config keys prefixed with the strategy's entry_reason.
        # If a strategy-specific key isn't found, default to the global key.
        # --- START: MODIFIED LOGIC FOR SHORTER LOGS ---
        tp_rr_levels = self.config.get(f'{entry_reason}_tp_levels_rr', self.config.get('tp_levels_rr', []))
        tp_size_pct_levels = self.config.get(f'{entry_reason}_tp_levels_size_pct', self.config.get('tp_levels_size_pct', []))
        source = f"Multi-Level TP (Src: {entry_reason or 'Global'})"

        if not tp_rr_levels:
            rr_ratio = self.config.get(f'{entry_reason}_risk_reward_ratio', self.config.get('risk_reward_ratio', 2.0))
            source = f"Single TP (Src: {entry_reason or 'Global'})"
            tp_rr_levels = [rr_ratio]
            tp_size_pct_levels = [1.0]
        # --- END: MODIFIED LOGIC FOR SHORTER LOGS ---

        # Ensure the number of R:R levels and size percentages match.
        if len(tp_rr_levels) != len(tp_size_pct_levels):
            logger.error(f"Config mismatch for '{entry_reason}': {len(tp_rr_levels)} R:R levels but {len(tp_size_pct_levels)} size percentages. Cannot create exit plan.")
            return []

        # Calculate the TP prices based on the selected R:R levels.
        risk_distance = abs(entry_price - stop_loss_price)
        for i, rr_ratio in enumerate(tp_rr_levels):
            profit_distance = risk_distance * rr_ratio
            size_percentage = tp_size_pct_levels[i]
            tp_price = entry_price - profit_distance if is_short else entry_price + profit_distance
            exit_plan.append({'price': tp_price, 'size_pct': size_percentage})
        # --- END: REVISED DYNAMIC R:R LOGIC ---

        logger.info(f"Generated exit plan using '{source}'. Entry: ${entry_price:.4f}, SL: ${stop_loss_price:.4f}")
        for i, level in enumerate(exit_plan):
            logger.info(f"  - TP Level {i+1}: Price=${level['price']:.4f}, Size={level['size_pct']*100:.0f}% (R:R {tp_rr_levels[i]})")

        return exit_plan

    def calculate_final_stop_price(self, position: Position, entry_candle: Dict[str, float]) -> float:
        """
        Calculates the DEFINITIVE stop-loss price after an entry is confirmed.
        This is crucial for strategies that place stops based on candle structure
        (e.g., below the low of the entry candle) rather than just the entry price.
        """
        atr = position.atr_at_entry
        entry_reason = position.entry_reason or ""

        # --- START OF MODIFICATION ---
        # Check if the strategy is one that uses an anchor price for its stop loss.
        if 'bb_reversal' in entry_reason or 'ema_trend' in entry_reason:

            # Determine which ATR multiplier to use based on the strategy.
            if 'bb_reversal' in entry_reason:
                sl_multiplier = self.config['bb_stop_loss_atr_multiplier']
                strategy_name = "BB Reversal"
            else: # ema_trend
                sl_multiplier = self.config['atr_stop_loss_multiplier']
                strategy_name = "EMA Trend"

            # Check if a valid anchor price was provided by the strategy.
            if position.stop_loss_anchor_price > 0:
                if position.status == 'in_short':
                    stop_price = position.stop_loss_anchor_price + (atr * sl_multiplier)
                    logger.info(f"✅ Dynamic SL for {strategy_name} (Short) set to {stop_price:.4f} (Anchor High: {position.stop_loss_anchor_price})")
                else:  # 'in_long'
                    stop_price = position.stop_loss_anchor_price - (atr * sl_multiplier)
                    logger.info(f"✅ Dynamic SL for {strategy_name} (Long) set to {stop_price:.4f} (Anchor Low: {position.stop_loss_anchor_price})")
                return stop_price

        # --- END OF MODIFICATION ---

        # For all other strategies (like ema_trend), the default is to use the initially calculated stop price.
        logger.info(f"Using initial stop price for {position.entry_reason}: {position.initial_stop_price:.4f}")
        return position.initial_stop_price

    def calculate_trade_parameters(self, market: str, signal_data: Dict) -> Dict:
        """
        Calculates all necessary trade parameters (size, SL, TP) based on the signal.
        This method now handles two types of signals:
        1. Standard signals with RR-based TPs (e.g., from EmaTrendStrategy).
        2. Signals with pre-calculated dynamic TPs (e.g., from BbReversalStrategy).
        """
        strategy_name = signal_data['reason']
        strategy_config = shared_utils.get_strategy_config(self.config, strategy_name)

        entry_price = self.trader.get_current_price(market)
        direction = 'long' if signal_data['signal'] == 'BUY' else 'short'

        # --- 1. Calculate Stop-Loss ---
        htf_atr = self.data_fetcher.get_latest_htf_atr(market)
        sl_multiplier = float(strategy_config.get('bb_stop_loss_atr_multiplier') or strategy_config['atr_stop_loss_multiplier'])
        stop_loss_price = self.calculate_stop_loss(entry_price, direction, htf_atr, sl_multiplier)

        # --- 2. Calculate Position Size ---
        position_size = self.calculate_position_size(market, entry_price, stop_loss_price)

        # --- 3. Calculate Take-Profit Levels ---
        tp_levels = []
        # Check if the signal contains pre-calculated TP levels
        if 'take_profit_1' in signal_data:
            # Logic for BB Reversal Strategy with dynamic TPs
            tp_prices = [signal_data[k] for k in sorted(signal_data.keys()) if k.startswith('take_profit_')]
            tp_size_pct_str = strategy_config.get('bb_tp_levels_size_pct') or strategy_config['tp_levels_size_pct']
            tp_levels = shared_utils.combine_tp_levels(tp_prices, tp_size_pct_str)
        else:
            # Fallback to RR-based TPs for other strategies like EMA Trend
            rr_str = strategy_config['risk_reward_ratio']
            tp_rr_str = strategy_config['tp_levels_rr']
            tp_size_pct_str = strategy_config['tp_levels_size_pct']
            tp_levels = self.calculate_rr_based_tp_levels(entry_price, stop_loss_price, direction, rr_str, tp_rr_str, tp_size_pct_str)

        if not position_size or position_size <= 0:
            return None

        return {
            "market": market,
            "direction": direction,
            "entry_price": entry_price,
            "position_size": position_size,
            "stop_loss_price": stop_loss_price,
            "tp_levels": tp_levels,
            "strategy": strategy_name
        }


class ExecutionLogic:
    """
    A stateless logic container that determines what action to take based on a signal
    and market state. It returns a command, but does not execute it.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def determine_action(
        self,
        signal_data: Dict[str, Any],
        position: Position,
        market_data: Dict[str, Any],
        risk_manager: RiskManager,
        portfolio_value: float
    ) -> Dict[str, Any]:
        """
        Takes the current state and returns a dictionary representing a command.
        """
        signal = signal_data.get('signal')
        reason = signal_data.get('reason')

        if position.status == 'out' and signal in ["BUY", "SELL"]:
            htf_df = market_data.get('htf_indicators_df', pd.DataFrame())
            if htf_df.empty:
                return {"action": "HOLD"}

            latest_htf = htf_df.iloc[-1]
            htf_atr = latest_htf.get('atr')
            adx_value = latest_htf.get('adx')

            is_short = (signal == "SELL")
            can_trade_signal = not (is_short and not self.config.get('use_margin', False))
            position_size, size_status = risk_manager.calculate_position_size(
                portfolio_value, position.market, market_data, is_short
            )

            initial_stop_price = None
            if pd.notna(htf_atr) and htf_atr > 0:
                initial_stop_price, _ = risk_manager.calculate_initial_stops(
                    market_data['current_price'], htf_atr, 'in_short' if is_short else 'in_long'
                )

            is_trade_valid = all([
                can_trade_signal,
                position_size > 0,
                pd.notna(htf_atr) and htf_atr > 0,
                initial_stop_price is not None
            ])

            if is_trade_valid:
                logger.info(f"All components valid for {signal} signal on {position.market}.")
                # --- START OF CHANGE ---
                return {
                    "action": "ENTER_LONG" if not is_short else "ENTER_SHORT",
                    "size": position_size,
                    "stop_price": initial_stop_price,
                    "atr_at_entry": htf_atr,
                    "adx_at_entry": adx_value,
                    "reason": reason,
                    "stop_loss_anchor_price": signal_data.get('stop_loss_anchor_price', 0.0) # Pass the anchor price
                }
                # --- END OF CHANGE ---
            else:
                logger.warning(
                    f"Trade entry for {position.market} aborted. "
                    f"Signal: {signal}, Valid: {is_trade_valid}, "
                    f"Can Trade: {can_trade_signal}, Size: {position_size}, "
                    f"HTF ATR: {htf_atr}, Stop Price: {initial_stop_price}. "
                    f"Sizing Status: '{size_status}'"
                )
                return {"action": "HOLD"}

        if (position.status == 'in_long' and signal == "SELL") or \
           (position.status == 'in_short' and signal == "BUY"):
            return {"action": "EXIT_POSITION", "reason": reason or "exit_signal"}

        return {"action": "HOLD"}
