import pandas as pd
import talib
import logging
from typing import Dict, List
from abc import ABC, abstractmethod
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)


# --- Base Class ---
class BaseStrategy(ABC):
    """
    An abstract base class that defines the interface for all strategy modules.
    """
    def __init__(self, config: Dict):
        self.config = config

    @abstractmethod
    def generate_entry_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame) -> Dict[str, str]:
        """
        Generates an entry signal based on the strategy's logic.
        """
        pass

    @abstractmethod
    def generate_exit_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame, pos_status: str) -> Dict[str, str]:
        """
        Generates an exit signal for a position opened by this strategy.
        """
        pass

    def _find_support_resistance(self, df: pd.DataFrame) -> Dict[str, List[float]]:
        """Identifies recent swing lows (support) and highs (resistance) using find_peaks."""
        lookback = self.config['sr_lookback_period']
        # Ensure we don't look back further than the data we have
        df_slice = df.tail(min(len(df), lookback)).copy()

        # find_peaks identifies maxima, so we use -df['low'] for minima (support)
        support_indices, _ = find_peaks(-df_slice['low'], distance=3)
        resistance_indices, _ = find_peaks(df_slice['high'], distance=3)

        supports = df_slice['low'].iloc[support_indices].tolist()
        resistances = df_slice['high'].iloc[resistance_indices].tolist()

        return {'supports': sorted(supports, reverse=True), 'resistances': sorted(resistances)}

class EmaTrendStrategy(BaseStrategy):
    """
    Implements a trend-following strategy.
    -   **Trend Definition**: Uses an EMA crossover on a higher timeframe (HTF).
    -   **Entry Condition**: Enters on a pullback into the EMA zone, confirmed by
        RSI, volume, and a bullish/bearish candlestick pattern on the lower timeframe (LTF).
    """
    def generate_entry_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame) -> Dict[str, str]:
        """Generates a signal based on the new S/R + Momentum logic."""
        latest_htf = htf_df.iloc[-1]
        latest_ltf = ltf_df.iloc[-1]
        previous_ltf = ltf_df.iloc[-2]
        latest_shtf = shtf_df.iloc[-1]
        current_price = latest_ltf['close']

        # --- [DIAGNOSTIC LOGGING] Break down every condition for analysis ---

        # 1. Trend Filters
        is_shtf_bullish = current_price > latest_shtf['shtf_ema']
        is_shtf_bearish = current_price < latest_shtf['shtf_ema']
        is_uptrend = latest_htf['ema_short'] > latest_htf['ema_long']
        is_downtrend = latest_htf['ema_short'] < latest_htf['ema_long']

        # 2. Price Action Zone
        sr_levels = self._find_support_resistance(ltf_df)
        tolerance = self.config['sr_level_tolerance_pct'] / 100.0
        is_testing_support = any(abs(current_price - level) / level < tolerance for level in sr_levels.get('supports', []))
        is_testing_resistance = any(abs(current_price - level) / level < tolerance for level in sr_levels.get('resistances', []))
        # S/R Conflict Check
        is_setup_conflicted = False
        conflict_atr_multiplier = 1.0 # New tunable parameter: How many ATRs away must a conflict be to be ignored?
        latest_ltf_atr = ltf_df.iloc[-1]['atr']

        # Check for a potential SHORT trade conflict
        active_resistance_level = None
        for level in sr_levels.get('resistances', []):
            if abs(current_price - level) / level < tolerance:
                active_resistance_level = level
                break

        if active_resistance_level and pd.notna(latest_ltf_atr):
            # Find all conflicting supports (i.e., support levels above our entry resistance)
            conflicting_supports = [s for s in sr_levels.get('supports', []) if s > active_resistance_level]
            if conflicting_supports:
                # Find the one that is CLOSEST (i.e., the lowest price) to our entry
                closest_conflict = min(conflicting_supports)
                distance_to_conflict = abs(closest_conflict - active_resistance_level)

                # If the closest conflict is within X ATRs of our entry, the setup is conflicted
                if distance_to_conflict < (latest_ltf_atr * conflict_atr_multiplier):
                    is_setup_conflicted = True

        # Check for a potential LONG trade conflict
        active_support_level = None
        for level in sr_levels.get('supports', []):
            if abs(current_price - level) / level < tolerance:
                active_support_level = level
                break

        if active_support_level and pd.notna(latest_ltf_atr):
            # Find all conflicting resistances (i.e., resistance levels below our entry support)
            conflicting_resistances = [r for r in sr_levels.get('resistances', []) if r < active_support_level]
            if conflicting_resistances:
                # Find the one that is CLOSEST (i.e., the highest price) to our entry
                closest_conflict = max(conflicting_resistances)
                distance_to_conflict = abs(active_support_level - closest_conflict)

                # If the closest conflict is within X ATRs of our entry, the setup is conflicted
                if distance_to_conflict < (latest_ltf_atr * conflict_atr_multiplier):
                    is_setup_conflicted = True

        # 3. Momentum Confirmation
        is_cci_bullish_confirm = (previous_ltf['cci'] <= self.config['ltf_cci_oversold'] and latest_ltf['cci'] > self.config['ltf_cci_oversold'])
        is_cci_bearish_confirm = (previous_ltf['cci'] >= self.config['ltf_cci_overbought'] and latest_ltf['cci'] < self.config['ltf_cci_overbought'])
        is_macd_momentum_bullish = latest_ltf['macdhist'] > previous_ltf['macdhist']
        is_macd_momentum_bearish = latest_ltf['macdhist'] < previous_ltf['macdhist']

        # 4. Candlestick Trigger
        is_bullish_pattern = (latest_ltf['cdl_hammer'] > 0 or latest_ltf['cdl_engulfing'] > 0)
        is_bearish_pattern = (latest_ltf['cdl_shootingstar'] < 0 or latest_ltf['cdl_engulfing'] < 0)

        # --- Log the state of all conditions for debugging ---
        long_conditions = {
            "is_shtf_bullish": is_shtf_bullish,
            "is_uptrend": is_uptrend,
            "is_testing_support": is_testing_support,
            "is_cci_bullish_confirm": is_cci_bullish_confirm,
            "is_macd_momentum_bullish": is_macd_momentum_bullish,
            "is_bullish_pattern": is_bullish_pattern,
            "NOT is_setup_conflicted": not is_setup_conflicted
        }
        logger.debug(f"LONG signal check conditions: {long_conditions}")

        short_conditions = {
            "is_shtf_bearish": is_shtf_bearish,
            "is_downtrend": is_downtrend,
            "is_testing_resistance": is_testing_resistance,
            "is_cci_bearish_confirm": is_cci_bearish_confirm,
            "is_macd_momentum_bearish": is_macd_momentum_bearish,
            "is_bearish_pattern": is_bearish_pattern,
            "NOT is_setup_conflicted": not is_setup_conflicted
        }
        logger.debug(f"SHORT signal check conditions: {short_conditions}")

        # --- Final Signal Generation (using the boolean variables) ---
        if self.config['strategy_mode'] in ['long_only', 'long_and_short']:
            if all(long_conditions.values()):
                active_support_level = next((level for level in sr_levels.get('supports', []) if abs(current_price - level) / level < tolerance), current_price)
                return {'signal': 'BUY', 'reason': 'ema_trend', 'stop_loss_anchor_price': active_support_level}

        if self.config['strategy_mode'] in ['short_only', 'long_and_short']:
            if all(short_conditions.values()):
                active_resistance_level = next((level for level in sr_levels.get('resistances', []) if abs(current_price - level) / level < tolerance), current_price)
                return {'signal': 'SELL', 'reason': 'ema_trend', 'stop_loss_anchor_price': active_resistance_level}

        return {'signal': 'HOLD', 'reason': 'no_ema_trend_signal'}

    def generate_exit_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame, pos_status: str) -> Dict[str, str]:
        """
        Exit signal is triggered if the HTF candle closes on the wrong side of the SHTF EMA,
        indicating the macro trend structure has been violated.
        """
        if shtf_df.empty or htf_df.empty:
            return {'signal': 'HOLD', 'reason': 'not_enough_data_for_ema_exit'}

        latest_htf = htf_df.iloc[-1]
        latest_shtf = shtf_df.iloc[-1]

        htf_close = latest_htf['close']
        shtf_ema = latest_shtf['shtf_ema']

        # Exit a long position if the HTF candle closes below the SHTF EMA
        if pos_status == "in_long" and htf_close < shtf_ema:
            return {'signal': 'SELL', 'reason': 'exit_htf_below_shtf'}

        # Exit a short position if the HTF candle closes above the SHTF EMA
        if pos_status == "in_short" and htf_close > shtf_ema:
            return {'signal': 'BUY', 'reason': 'exit_htf_above_shtf'}

        # If no exit condition is met, hold the position
        return {'signal': 'HOLD', 'reason': 'no_ema_exit_condition'}
    # --- END OF CHANGE ---


class BbReversalStrategy(BaseStrategy):
    """
    Implements a mean-reversion strategy.
    -   **Setup**: Enters after the price has gone outside the Bollinger Bands and then
        crossed back inside, confirmed by a similar cross on the RSI.
    -   **Confirmation**: Uses a "two-candle rule" on the LTF to ensure the reversal
        has momentum before entering.
    """
    def generate_entry_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame) -> Dict[str, str]:
        """
        Generates a signal based on the Bollinger Band mean-reversion logic.
        """
        if len(htf_df) < 2 or len(ltf_df) < 2:
            return {'signal': 'HOLD', 'reason': 'not_enough_data_for_reversal'}

        latest_htf, previous_htf = htf_df.iloc[-1], htf_df.iloc[-2]
        latest_ltf, previous_ltf = ltf_df.iloc[-1], ltf_df.iloc[-2]

        # --- [DIAGNOSTIC LOGGING] Break down every condition for analysis ---

        # 1. HTF Setup Conditions
        is_price_bullish_setup = latest_htf['close'] > latest_htf['bb_lower'] and previous_htf['close'] <= previous_htf['bb_lower']
        is_price_bearish_setup = latest_htf['close'] < latest_htf['bb_upper'] and previous_htf['close'] >= previous_htf['bb_upper']
        is_rsi_bullish_setup = latest_htf['rsi'] > self.config['htf_rsi_oversold'] and previous_htf['rsi'] <= self.config['htf_rsi_oversold']
        is_rsi_bearish_setup = latest_htf['rsi'] < self.config['htf_rsi_overbought'] and previous_htf['rsi'] >= self.config['htf_rsi_overbought']

        # 2. LTF Confirmation Conditions
        is_ltf_momentum_confirm_bullish = (latest_ltf['close'] > latest_ltf['ltf_ema_short'] and previous_ltf['close'] > previous_ltf['ltf_ema_short'])
        is_ltf_momentum_confirm_bearish = (latest_ltf['close'] < latest_ltf['ltf_ema_short'] and previous_ltf['close'] < previous_ltf['ltf_ema_short'])
        is_ltf_volume_confirming = latest_ltf['volume'] > latest_ltf['volume_ma']

        # Combined LTF trigger for clarity
        is_ltf_bullish_trigger = is_ltf_momentum_confirm_bullish or is_ltf_volume_confirming
        is_ltf_bearish_trigger = is_ltf_momentum_confirm_bearish or is_ltf_volume_confirming

        # Log the state of all conditions for debugging
        long_conditions = {
            "is_price_bullish_setup": is_price_bullish_setup,
            "is_rsi_bullish_setup": is_rsi_bullish_setup,
            "is_ltf_bullish_trigger": is_ltf_bullish_trigger,
            "(momentum_ok)": is_ltf_momentum_confirm_bullish, # Log sub-conditions for detail
            "(volume_ok)": is_ltf_volume_confirming
        }
        logger.debug(f"[BbReversal] LONG signal check conditions: {long_conditions}")

        short_conditions = {
            "is_price_bearish_setup": is_price_bearish_setup,
            "is_rsi_bearish_setup": is_rsi_bearish_setup,
            "is_ltf_bearish_trigger": is_ltf_bearish_trigger,
            "(momentum_ok)": is_ltf_momentum_confirm_bearish, # Log sub-conditions for detail
            "(volume_ok)": is_ltf_volume_confirming
        }
        logger.debug(f"[BbReversal] SHORT signal check conditions: {short_conditions}")

        # --- Final Signal Generation ---
        if self.config['strategy_mode'] in ['long_only', 'long_and_short']:
            if is_price_bullish_setup and is_rsi_bullish_setup and is_ltf_bullish_trigger:
                return {
                    'signal': 'BUY',
                    'reason': 'bb_reversal',
                    'stop_loss_anchor_price': previous_htf['low']
                }

        if self.config['strategy_mode'] in ['short_only', 'long_and_short']:
            if is_price_bearish_setup and is_rsi_bearish_setup and is_ltf_bearish_trigger:
                return {
                    'signal': 'SELL',
                    'reason': 'bb_reversal',
                    'stop_loss_anchor_price': previous_htf['high']
                }

        return {'signal': 'HOLD', 'reason': 'no_bb_reversal_signal'}

    def generate_exit_signal(self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame, shtf_df: pd.DataFrame, pos_status: str) -> Dict[str, str]:
        """
        Exit signal for BB Reversal. Exits if the price reaches the opposite Bollinger Band
        OR if ADX falls below the chop threshold, indicating the market has gone flat.
        """
        latest_htf = htf_df.iloc[-1]
        adx_chop_exit_threshold = self.config['adx_chop_zone_threshold']
        persistence_period = self.config.get('adx_exit_persistence', 1)

        adx_is_persistently_weak = False
        if len(htf_df) > persistence_period:
            last_n_candles_adx = htf_df['adx'].tail(persistence_period + 1)
            if (last_n_candles_adx < adx_chop_exit_threshold).all():
                adx_is_persistently_weak = True

        if adx_is_persistently_weak:
            if pos_status == "in_long":
                return {'signal': 'SELL', 'reason': f'exit_adx_chop_{persistence_period}'}
            elif pos_status == "in_short":
                return {'signal': 'BUY', 'reason': f'exit_adx_chop_{persistence_period}'}

        return {'signal': 'HOLD', 'reason': 'no_bb_exit_condition'}

    def _find_divergence(self, htf_df: pd.DataFrame, lookback: int = 30) -> Dict[str, bool]:
        """
        Identifies regular bullish or bearish RSI divergence.

        Args:
            htf_df: The higher timeframe DataFrame.
            lookback: The number of recent candles to check for divergence.

        Returns:
            A dictionary indicating if bullish or bearish divergence was found.
        """
        df = htf_df.tail(lookback).copy()
        df.reset_index(drop=True, inplace=True)

        # Find peaks (highs) and troughs (lows) in price and RSI
        price_lows_idx, _ = find_peaks(-df['low'])
        price_highs_idx, _ = find_peaks(df['high'])
        rsi_lows_idx, _ = find_peaks(-df['rsi'])
        rsi_highs_idx, _ = find_peaks(df['rsi'])

        is_bullish_divergence = False
        is_bearish_divergence = False

        # --- Check for Bullish Divergence ---
        # Requires at least two price lows to compare
        if len(price_lows_idx) >= 2 and len(rsi_lows_idx) >= 2:
            # Get the last two price lows
            last_price_low_idx = price_lows_idx[-1]
            prev_price_low_idx = price_lows_idx[-2]

            # Condition 1: Price made a lower low
            if df['low'][last_price_low_idx] < df['low'][prev_price_low_idx]:
                # Find corresponding RSI lows
                # We need to find the RSI low that occurred around the same time as the price low
                corresponding_rsi_low_for_last_price_low = rsi_lows_idx[rsi_lows_idx <= last_price_low_idx][-1]
                corresponding_rsi_low_for_prev_price_low = rsi_lows_idx[rsi_lows_idx <= prev_price_low_idx][-1]

                # Condition 2: RSI made a higher low
                if df['rsi'][corresponding_rsi_low_for_last_price_low] > df['rsi'][corresponding_rsi_low_for_prev_price_low]:
                    is_bullish_divergence = True

        # --- Check for Bearish Divergence ---
        # Requires at least two price highs to compare
        if len(price_highs_idx) >= 2 and len(rsi_highs_idx) >= 2:
            # Get the last two price highs
            last_price_high_idx = price_highs_idx[-1]
            prev_price_high_idx = price_highs_idx[-2]

            # Condition 1: Price made a higher high
            if df['high'][last_price_high_idx] > df['high'][prev_price_high_idx]:
                # Find corresponding RSI highs
                corresponding_rsi_high_for_last_price_high = rsi_highs_idx[rsi_highs_idx <= last_price_high_idx][-1]
                corresponding_rsi_high_for_prev_price_high = rsi_highs_idx[rsi_highs_idx <= prev_price_high_idx][-1]

                # Condition 2: RSI made a lower high
                if df['rsi'][corresponding_rsi_high_for_last_price_high] < df['rsi'][corresponding_rsi_high_for_prev_price_high]:
                    is_bearish_divergence = True

        return {'bullish': is_bullish_divergence, 'bearish': is_bearish_divergence}
