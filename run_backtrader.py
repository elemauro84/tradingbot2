import argparse
import backtrader as bt
import pandas as pd
import logging
import sys
from typing import Optional
from pathlib import Path
import datetime
import backtrader.indicators as btind
from pythonjsonlogger import jsonlogger
from src.shared_utils import load_config, PerformanceReporter, setup_loggers, TRADE_LOG_COLUMNS
from src.logic.trading_logic import StrategyLogic, RiskManager, ExecutionLogic
from src.state.position_manager import BacktestPositionManager, Position
from src.api.binance_api import BinanceAPI
from src.processing.performance_analyzer import analyze_performance

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

try:
    config = load_config("config.ini")
except SystemExit as e:
    sys.exit(e.code)
log_file = config['application_log_file']
log_file.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.DEBUG if config['debug_mode'] else logging.INFO, format="%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s", handlers=[logging.FileHandler(log_file, mode='w'), logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

class MockBacktraderAPI(BinanceAPI):
    """ A mock API class that lets our RiskManager interact with backtrader's broker. """
    def __init__(self, strategy):
        super().__init__(api_key="mock", api_secret="mock") # Initialize parent class
        self._strategy = strategy

    def get_max_position_size_in_usdt(self, leverage: float, is_short: bool = False) -> float:
        return self._strategy.broker.getcash() * leverage

class BtStrategy(bt.Strategy):
    params = (('config', None), ('ltf_indicators', None), ('htf_indicators', None),('shtf_indicators', None), ('event_logger', None), ('results_dir', None))

    def log(self, text: str, level: str = 'info', trade_num: Optional[int] = None):
        """
        A standardized logger for the strategy.
        Prepends a trade number if one is provided.
        """
        prefix = f"[Trade #{trade_num}] " if trade_num is not None else ""
        message = f"{prefix}{text}"

        logger_method = getattr(logging, level, logging.info)
        logger_method(message)

    def __init__(self):
        # --- Initialization of components ---
        self.config = self.p.config
        self.event_logger = self.p.event_logger
        self.ltf_indicators = self.p.ltf_indicators
        self.htf_indicators = self.p.htf_indicators
        self.shtf_indicators = self.p.shtf_indicators
        market_name = self.datas[0]._name.split('/')[0]
        self.strategy_logic = StrategyLogic(self.config)
        self.mock_api = MockBacktraderAPI(self)
        self.risk_manager = RiskManager(self.config, self.mock_api)
        self.position_manager = BacktestPositionManager([market_name], self.config)
        self.execution_logic = ExecutionLogic(self.config)
        self.ltf_data, self.htf_data, self.shtf_data = self.datas[0], self.datas[1], self.datas[2]
        self.entry_order = None
        self.oco_sets = []
        self.cancellation_reason = None
        self.custom_trade_log = []
        self.active_trade_high = self.active_trade_low = 0.0
        self.active_sl_price = self.active_tp_price = 0.0
        self.trades_to_analyze_post_exit = []
        self.lookahead_bars = self.config.get('post_trade_lookahead_bars', 0)
        self.cooldown_counter = 0
        self.entry_failed_on_bar = -1
        self.equity_log = []
        self.results_dir = self.p.results_dir
        self.trade_counter = 0
        self.reason_emojis = {
            'ema_trend': '⚡',
            'bb_reversal': '⚡'
        }


    def _handle_entry_fill(self, order: bt.Order):
        """
        Manages all logic after an entry order is filled.
        This version places a full set of multi-level OCO orders.
        """
        market_name = self.datas[0]._name.split('/')[0]
        pos_before_fill = self.position_manager.get_position(market_name)

        # --- Increment and assign the trade number ---
        self.trade_counter += 1
        current_trade_num = self.trade_counter

        reason = pos_before_fill.entry_reason
        emoji = self.reason_emojis.get(reason, '')

        is_short = pos_before_fill.status == 'pending_short'
        entry_price = order.executed.price
        entry_dt = self.datas[0].datetime.datetime(0)
        initial_position_size = abs(order.executed.size)

        # --- UPDATED FORMATTING ---
        reason_str = f"{emoji} {reason} {emoji}" if emoji else reason
        self.log(f'✅ [ENTRY] {"SHORT" if is_short else "LONG"} entry for {market_name} filled by {reason_str}. Price: {entry_price:.2f}, Size: {initial_position_size:.6f}', trade_num=current_trade_num)

        # Update the position manager with the filled entry details
        self.position_manager.open_position(
            market=market_name,
            entry_order_id=f"backtest_{order.ref}",
            filled_price=entry_price,
            filled_quantity=initial_position_size,
            is_short=is_short,
            atr_at_entry=pos_before_fill.atr_at_entry,
            initial_stop_price=pos_before_fill.initial_stop_price,
            entry_time=entry_dt.isoformat()
        )
        pos_after_fill = self.position_manager.get_position(market_name)
        pos_after_fill.initial_size = initial_position_size
        pos_after_fill.log_trade_num = current_trade_num
        self.active_trade_high = self.active_trade_low = entry_price

        # --- NEW EVENT LOG ---
        self.event_logger.info("Entry order filled", extra={
            'event_type': 'ENTRY_FILLED', 'trade_id': pos_after_fill.trade_id,
            'market': market_name, 'status': pos_after_fill.status,
            'current_size': pos_after_fill.position_size, 'price': entry_price,
            'details': f"Backtest filled at {entry_price:.2f} with size {initial_position_size}"
        })
        # --- END NEW EVENT LOG ---

        # --- Calculate and Place Protective OCO Orders ---
        entry_candle = {'high': self.ltf_data.high[0], 'low': self.ltf_data.low[0]}
        sl_price = self.risk_manager.calculate_final_stop_price(pos_after_fill, entry_candle)

        current_dt = pd.to_datetime(self.htf_data.datetime.datetime(0))
        htf_slice = self.htf_indicators.loc[:current_dt]
        tp_levels = self.risk_manager.calculate_take_profit_levels(
            entry_price=pos_after_fill.entry_price,
            stop_loss_price=sl_price,
            is_short=is_short,
            entry_reason=pos_after_fill.entry_reason,
            htf_df=htf_slice
        )

        pos_after_fill.take_profit_levels = tp_levels
        self.active_sl_price = sl_price
        self.active_tp_price = tp_levels[0]['price'] if tp_levels else 0.0
        self.oco_sets = []
        tp_order_side = self.sell if not is_short else self.buy
        sl_order_side = self.sell if not is_short else self.buy

        self.log(f"🛡️ [PROTECT] Placing SL for {market_name} at {sl_price:.2f}", trade_num=current_trade_num)

        for i, level in enumerate(tp_levels):
            tp_price = level['price']
            partial_size = initial_position_size * level['size_pct']
            sl_part = sl_order_side(exectype=bt.Order.Stop, price=sl_price, size=partial_size)
            tp_part = tp_order_side(exectype=bt.Order.Limit, price=tp_price, size=partial_size, oco=sl_part)

            self.log(f"🎯 [PROTECT] Placing TP {i+1} for {market_name} at {tp_price:.2f} (Size: {partial_size:.6f})", trade_num=current_trade_num)

            self.oco_sets.append({
                'level': i + 1,
                'sl_order': sl_part,
                'tp_order': tp_part,
                'size_pct': level['size_pct']
            })

        self.entry_order = None

        self.event_logger.info("Protective OCO orders placed", extra={
            'event_type': 'PROTECTIVE_ORDERS_PLACED', 'trade_id': pos_after_fill.trade_id,
            'market': market_name, 'status': pos_after_fill.status,
            'current_size': pos_after_fill.position_size,
            'details': f"Backtest SL set at {sl_price}, {len(tp_levels)} OCO TP levels set."
        })

    def _handle_exit_fill(self, order: bt.Order):
        """
        Manages all logic for any trade exit, including PARTIAL, FINAL, and MARKET exits.
        This version is upgraded to handle the multi-level OCO logic robustly.
        """
        market_name = self.datas[0]._name.split('/')[0]
        pos = self.position_manager.get_position(market_name)
        if not pos or pos.status not in ['in_long', 'in_short']:
            return

        # --- Get the trade number for logging ---
        trade_num = getattr(pos, 'log_trade_num', None)

        is_take_profit = any(s['tp_order'].ref == order.ref for s in self.oco_sets)
        is_stop_loss = any(s['sl_order'].ref == order.ref for s in self.oco_sets)

        trade_size = abs(order.executed.size)
        entry_price = pos.entry_price
        exit_price = order.executed.price
        gross_pnl = (exit_price - entry_price) * trade_size if pos.status == 'in_long' else (entry_price - exit_price) * trade_size
        commission = (entry_price * trade_size + exit_price * trade_size) * (self.config['trading_fee_pct'] / 100)
        net_pnl = gross_pnl - commission

        if is_stop_loss:
            is_trailed_stop = False
            if pos.status == 'in_long' and order.executed.price >= pos.entry_price:
                is_trailed_stop = True
            elif pos.status == 'in_short' and order.executed.price <= pos.entry_price:
                is_trailed_stop = True

            exit_reason = "Trailed Stop hit" if is_trailed_stop else "Initial Stop hit"

            # --- START OF MODIFICATION ---
            pnl_icon = "🎯" if net_pnl >= 0 else "💔" # Use >= to handle breakeven
            self.log(f"💔 [STOP LOSS] {exit_reason} for {market_name} at {exit_price:.2f}. Net PnL: {pnl_icon} ${net_pnl:,.2f}", level='info', trade_num=trade_num)
            # --- END OF MODIFICATION ---

            self.event_logger.info("Stop loss hit", extra={
                'event_type': 'STOP_LOSS_HIT', 'trade_id': pos.trade_id,
                'market': market_name, 'status': 'out', 'current_size': 0.0,
                'order_id': f"backtest_{order.ref}", 'price': exit_price, 'pnl': net_pnl,
                'details': f"Position fully closed by stop-loss ({exit_reason})."
            })

            is_trailed_stop_for_analysis = order.executed.price == pos.entry_price
            if self.lookahead_bars > 0 and is_trailed_stop_for_analysis:
                self.log("ℹ️ [INFO] Trailed (breakeven) stop hit. Scheduling post-exit analysis.", level='debug', trade_num=trade_num)
                self.trades_to_analyze_post_exit.append({
                    'direction': 'LONG' if pos.status == 'in_long' else 'SHORT', 'exit_price': order.executed.price,
                    'start_bar_index': len(self), 'post_exit_high': order.executed.price, 'post_exit_low': order.executed.price,
                    'post_exit_min_price': order.executed.price, 'post_exit_max_price': order.executed.price,
                    'max_mfe_bar_index': len(self), 'custom_log_index': len(self.custom_trade_log),
                    'analysis_type': 'trailed_sl_hit', 'initial_size': pos.initial_size
                })

            for oco_set in self.oco_sets:
                if oco_set['sl_order'].ref != order.ref:
                    self.cancel(oco_set['sl_order'])
                    self.cancel(oco_set['tp_order'])

            self._log_final_trade(order, pos, exit_reason)
            self._log_trade_closure(pos, exit_reason)
            self._reset_trade_state(market_name)
            return

        elif is_take_profit:
            executed_oco_set = next((s for s in self.oco_sets if s['tp_order'].ref == order.ref), None)
            remaining_oco_sets = [s for s in self.oco_sets if s['tp_order'].ref != order.ref]
            tp_level_hit = executed_oco_set['level'] if executed_oco_set else 0
            exit_reason = f"Take Profit {tp_level_hit} hit"

            pnl_icon = "🎯" if net_pnl > 0 else "💔"
            self.log(f"🎯 [PARTIAL EXIT] {exit_reason} for {market_name} at {exit_price:.2f}. Size: {trade_size:.6f}, Net PnL: {pnl_icon} ${net_pnl:,.2f}", trade_num=trade_num)

            remaining_size_log = pos.position_size - trade_size
            self.event_logger.info("Partial take profit hit", extra={
                'event_type': 'PARTIAL_TAKE_PROFIT_HIT', 'trade_id': pos.trade_id, 'market': market_name,
                'status': pos.status, 'current_size': remaining_size_log, 'order_id': f"backtest_{order.ref}",
                'price': exit_price, 'pnl': net_pnl,
                'details': f"TP level {tp_level_hit} hit. Filled {trade_size:.6f}. Remaining size {remaining_size_log:.6f}."
            })

            self._log_final_trade(order, pos, exit_reason, partial_size=trade_size)
            pos.position_size -= trade_size

            if not remaining_oco_sets:
                self.log(f"✅ [FINAL EXIT] All TP levels hit for {market_name}. Position closed.", trade_num=trade_num)
                self._log_trade_closure(pos, "All TPs Hit")
                if self.lookahead_bars > 0:
                    analysis_type = f'final_tp{tp_level_hit}_hit'
                    self.log(f"ℹ️ [INFO] Final TP hit '{analysis_type}'. Scheduling post-exit analysis.", level='debug', trade_num=trade_num)
                    self.trades_to_analyze_post_exit.append({
                        'direction': 'LONG' if pos.status == 'in_long' else 'SHORT', 'exit_price': order.executed.price,
                        'start_bar_index': len(self), 'post_exit_high': order.executed.price, 'post_exit_low': order.executed.price,
                        'post_exit_min_price': order.executed.price, 'post_exit_max_price': order.executed.price,
                        'max_mfe_bar_index': len(self), 'custom_log_index': len(self.custom_trade_log) - 1,
                        'analysis_type': analysis_type, 'initial_size': pos.initial_size
                    })
                self._reset_trade_state(market_name)
                return
            else:
                self.log(f"ℹ️ [INFO] Partial exit on {market_name} complete. Remaining size: {pos.position_size:.6f}", level='debug', trade_num=trade_num)
                self.cancellation_reason = (f" OCO orders cancelled.")
                for oco_set in remaining_oco_sets:
                    self.cancel(oco_set['sl_order'])
                    self.cancel(oco_set['tp_order'])
                self.oco_sets = []

                if not pos.tp_levels_hit:
                    new_sl_price = pos.entry_price
                    self.log(f"🛡️ [TRAIL] First TP hit for {market_name}. Trailing stop to breakeven: {new_sl_price:.2f}", trade_num=trade_num)
                else:
                    new_sl_price = min(pos.tp_levels_hit) if pos.status == 'in_short' else max(pos.tp_levels_hit)
                    self.log(f"🛡️ [TRAIL] Subsequent TP hit for {market_name}. Trailing stop to previous TP: {new_sl_price:.2f}", trade_num=trade_num)

                pos.tp_levels_hit.add(order.executed.price)
                self.active_sl_price = new_sl_price
                sl_order_side = self.sell if pos.status == 'in_long' else self.buy
                tp_order_side = self.sell if pos.status == 'in_long' else self.buy

                self.event_logger.info("Stop loss trailed", extra={
                    'event_type': 'STOP_LOSS_TRAILED', 'trade_id': pos.trade_id, 'market': market_name,
                    'status': pos.status, 'current_size': pos.position_size, 'price': new_sl_price,
                    'details': f"New backtest stop-loss set to {new_sl_price:.2f} to protect remaining position."
                })

                for oco_set in remaining_oco_sets:
                    new_tp_price = oco_set['tp_order'].price
                    partial_size = abs(oco_set['tp_order'].size)
                    new_sl_order = sl_order_side(exectype=bt.Order.Stop, price=new_sl_price, size=partial_size)
                    new_tp_order = tp_order_side(exectype=bt.Order.Limit, price=new_tp_price, size=partial_size, oco=new_sl_order)
                    self.oco_sets.append({
                        'level': oco_set['level'], 'sl_order': new_sl_order,
                        'tp_order': new_tp_order, 'size_pct': oco_set['size_pct']
                    })
            return

        else: # Market exits from signals
            exit_reason = self.cancellation_reason or "Market Exit"
            pnl_icon = "🎯" if net_pnl > 0 else "💔"
            self.log(f"🔶 [SIGNAL EXIT] {market_name} exit via signal '{exit_reason}'. Price: {exit_price:.2f}, Net PnL: {pnl_icon} ${net_pnl:,.2f}", trade_num=trade_num)

            if self.lookahead_bars > 0 and net_pnl > 0:
                has_prior_tp = any(t['trade_id'] == pos.trade_id and 'Take Profit' in t['exit_reason'] for t in self.custom_trade_log)
                analysis_type = None
                if has_prior_tp: analysis_type = 'signal_exit_after_tp1'
                elif exit_reason.startswith("exit_"): analysis_type = 'signal_exit_profit'

                if analysis_type:
                    self.log(f"ℹ️ [INFO] Profitable signal exit '{analysis_type}'. Scheduling post-exit analysis.", level='debug', trade_num=trade_num)
                    self.trades_to_analyze_post_exit.append({
                        'direction': 'LONG' if pos.status == 'in_long' else 'SHORT', 'exit_price': order.executed.price,
                        'start_bar_index': len(self), 'post_exit_high': order.executed.price, 'post_exit_low': order.executed.price,
                        'post_exit_min_price': order.executed.price, 'post_exit_max_price': order.executed.price,
                        'max_mfe_bar_index': len(self), 'custom_log_index': len(self.custom_trade_log),
                        'analysis_type': analysis_type, 'initial_size': pos.initial_size
                    })

            self._log_final_trade(order, pos, exit_reason)
            self._log_trade_closure(pos, exit_reason)
            self._reset_trade_state(market_name)
            return

    def _log_final_trade(self, order: bt.Order, pos_before_exit: Position, exit_reason: str, partial_size: float = None):
        """
        Helper function to log a full or partial trade execution to the custom log.
        This version is complete and includes all original fields.
        """
        trade_size = partial_size if partial_size is not None else abs(order.executed.size)
        entry_price = pos_before_exit.entry_price

        # --- Calculations ---
        gross_pnl = (order.executed.price - entry_price) * trade_size if pos_before_exit.status == 'in_long' else (entry_price - order.executed.price) * trade_size
        commission = (entry_price * trade_size + order.executed.price * trade_size) * (self.config['trading_fee_pct'] / 100)
        net_pnl = gross_pnl - commission
        pnl_pct = (net_pnl / (entry_price * trade_size)) * 100 if entry_price * trade_size != 0 else 0
        hold_hours = (self.datas[0].datetime.datetime(0) - datetime.datetime.fromisoformat(pos_before_exit.entry_time)).total_seconds() / 3600
        initial_size = pos_before_exit.initial_size # Get the initial size of the trade

        # Calculate per-unit excursion
        mfe_per_unit = (self.active_trade_high - entry_price) if pos_before_exit.status == 'in_long' else (entry_price - self.active_trade_low)
        mae_per_unit = (entry_price - self.active_trade_low) if pos_before_exit.status == 'in_long' else (self.active_trade_high - entry_price)

        # Scale by the initial position size to get the total dollar value
        mfe = mfe_per_unit * initial_size
        mae = mae_per_unit * initial_size
        is_take_profit = exit_reason == "Take Profit hit"

        # --- NEW: Calculate SL/TP distance in USD based on initial trade size ---
        sl_dist_usd = abs(entry_price - self.active_sl_price) * initial_size
        tp_dist_usd = abs(self.active_tp_price - entry_price) * initial_size if self.active_tp_price > 0 else 0.0
        # --- END NEW ---

        # --- Log Append ---
        self.custom_trade_log.append({
            'trade_id': pos_before_exit.trade_id,
            'execution_id': f"bt_exit_{order.ref}",
            'entry_time': pos_before_exit.entry_time,
            'exit_time': self.datas[0].datetime.datetime(0).isoformat(),
            'market': pos_before_exit.market,
            'direction': 'LONG' if pos_before_exit.status == 'in_long' else 'SHORT',
            'entry_reason': pos_before_exit.entry_reason,
            'exit_reason': exit_reason,
            # If it's a partial exit, the 'initial_size' for this closing transaction can be seen as the size before this closing amount.
            'initial_size': pos_before_exit.initial_size,
            'closing_size': trade_size,
            'entry_price': entry_price,
            'exit_price': order.executed.price,
            'commission_cost': commission,
            'net_pnl': net_pnl,
            'pnl_pct': pnl_pct,
            'sl_dist_usd': sl_dist_usd,
            'tp_dist_usd': tp_dist_usd,
            'stop_loss_price': self.active_sl_price,
            'take_profit_price': self.active_tp_price,
            # This field is now included again
            'stop_loss_anchor_price': pos_before_exit.stop_loss_anchor_price,
            'tp_levels_hit': str(order.executed.price) if is_take_profit else '',
            'mfe': mfe,
            'mae': mae,
            'hold_time_hours': hold_hours,
            # All original context fields are now included
            'atr_on_entry': pos_before_exit.atr_at_entry,
            'adx_on_entry': pos_before_exit.adx_at_entry,
            # These are initialized here and will be populated later by _process_pending_analysis
            'analysis_type': None,
            'post_exit_mfe': 0.0,
            'time_to_max_mfe_bars': 0,
            'drawdown_after_exit_usd': 0.0
            })

    def notify_order(self, order: bt.Order):
        """Acts as a dispatcher, routing completed orders to the correct handler."""
        if order.status in [order.Submitted, order.Accepted]:
            return

        market_name = self.datas[0]._name.split('/')[0]
        pos_status = self.position_manager.get_position(market_name).status

        if order.status == order.Completed:
            if pos_status.startswith('pending_'):
                self._handle_entry_fill(order)
            elif pos_status.startswith('in_'):
                self._handle_exit_fill(order)

        elif order.status == order.Canceled:
            if self.cancellation_reason and self.cancellation_reason.startswith("exit_"):
                # This is an intentional cancellation from our EXIT_POSITION signal.
                # The exit log is handled in _handle_exit_fill. We don't need to log twice.
                return

            is_normal_oco_cancellation = False
            for oco_set in self.oco_sets:
                if (order.ref == oco_set['sl_order'].ref and oco_set['tp_order'].status == bt.Order.Completed) or \
                   (order.ref == oco_set['tp_order'].ref and oco_set['sl_order'].status == bt.Order.Completed):
                    is_normal_oco_cancellation = True
                    break

            if is_normal_oco_cancellation:
                self.log(f"ℹ️ [INFO] Paired OCO order for {market_name} cancelled as expected after its partner filled.", level='debug')
            else:
                self.log(f"ℹ️ [CANCEL] An order was cancelled for {market_name}. Ref: {order.ref}", level='debug')

        elif order.status in [order.Margin, order.Rejected]:
            self.log(f"❌ [ERROR] Entry order for {market_name} failed: {order.getstatusname()}. Portfolio Value: {self.broker.getvalue():.2f}", level='error')
            if self.entry_order and self.entry_order.ref == order.ref:
                self.entry_failed_on_bar = len(self)
                self.cooldown_counter = 10
                self.log(f"⏳ [COOLDOWN] Initiating 10-bar cooldown due to entry failure.", level='warning')
                self.position_manager.close_position(market_name)
                self.entry_order = None

    def _process_pending_analysis(self, force_final: bool = False):
        """Calculates 'money left on the table' for trades in the analysis queue."""
        if not self.trades_to_analyze_post_exit: return

        current_bar_index = len(self)
        current_high = self.ltf_data.high[0]
        current_low = self.ltf_data.low[0]

        for trade in list(self.trades_to_analyze_post_exit):
            # Update high/low watermarks for MFE and drawdown tracking
            if trade['direction'] == 'LONG':
                if current_high > trade['post_exit_high']:
                    trade['post_exit_high'] = current_high
                    trade['max_mfe_bar_index'] = current_bar_index
                trade['post_exit_min_price'] = min(trade['post_exit_min_price'], current_low)
            else: # SHORT
                if current_low < trade['post_exit_low']:
                    trade['post_exit_low'] = current_low
                    trade['max_mfe_bar_index'] = current_bar_index
                trade['post_exit_max_price'] = max(trade['post_exit_max_price'], current_high)

            # Finalize analysis if lookahead period is over or forced
            if force_final or current_bar_index >= trade['start_bar_index'] + self.lookahead_bars:
                # Calculate MFE (money left on the table)
                mfe_per_unit = (trade['post_exit_high'] - trade['exit_price']) if trade['direction'] == 'LONG' else (trade['exit_price'] - trade['post_exit_low'])
                mfe = mfe_per_unit * trade['initial_size']

                # Calculate Drawdown during the lookahead period
                drawdown_per_unit = 0.0
                if trade['direction'] == 'LONG':
                    drawdown_per_unit = (trade['exit_price'] - trade['post_exit_min_price'])
                else: # SHORT
                    drawdown_per_unit = (trade['post_exit_max_price'] - trade['exit_price'])
                drawdown_usd = drawdown_per_unit * trade['initial_size']

                # Calculate time to reach MFE
                time_to_mfe = trade['max_mfe_bar_index'] - trade['start_bar_index']

                # Update the original log entry with all the results
                log_idx = trade['custom_log_index']
                self.custom_trade_log[log_idx]['post_exit_mfe'] = mfe
                self.custom_trade_log[log_idx]['analysis_type'] = trade['analysis_type']
                self.custom_trade_log[log_idx]['time_to_max_mfe_bars'] = time_to_mfe
                self.custom_trade_log[log_idx]['drawdown_after_exit_usd'] = drawdown_usd

                self.trades_to_analyze_post_exit.remove(trade)

    def _reset_trade_state(self, market_name: str):
        """Helper function to reset all trade-related state variables after a trade is fully closed."""
        self.log(f"Resetting trade state for {market_name}.")
        # Close the position in the state manager, which resets its internal record.
        self.position_manager.close_position(market_name)

        # Reset the strategy's internal trackers.
        self.active_trade_high = self.active_trade_low = 0.0
        self.entry_order = None
        self.cancellation_reason = None # <<< Added this line
        self.oco_sets = []

    def next(self):
        # --- NEW: Log equity on every bar ---
        self.equity_log.append({
            'timestamp': self.datas[0].datetime.datetime(0).isoformat(),
            'value': self.broker.getvalue()
        })
        # --- END NEW ---
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1 # Decrement the counter
            return # Skip all logic for this bar
        if self.lookahead_bars > 0:
            self._process_pending_analysis()
        market_name = self.datas[0]._name.split('/')[0]
        pos = self.position_manager.get_position(market_name)
        if pos.status in ['in_long', 'in_short']:
            self.active_trade_high = max(self.active_trade_high, self.ltf_data.high[0])
            self.active_trade_low = min(self.active_trade_low, self.ltf_data.low[0])

        htf_slice = self.htf_indicators.loc[:pd.to_datetime(self.htf_data.datetime.datetime(0))]
        ltf_slice = self.ltf_indicators.loc[:pd.to_datetime(self.ltf_data.datetime.datetime(0))]
        shtf_slice = self.shtf_indicators.loc[:pd.to_datetime(self.shtf_data.datetime.datetime(0))]
        if htf_slice.empty or ltf_slice.empty or shtf_slice.empty:
            return
        signal_data = self.strategy_logic.generate_signal(htf_slice, ltf_slice, shtf_slice, pos.status, pos.entry_reason)
        market_data = {'current_price': self.ltf_data.close[0], 'htf_indicators_df': htf_slice}

        # 1. Directly query the backtrader broker for available cash.
        # This is a more accurate representation of free collateral for a new position.
        available_cash_for_sizing = self.broker.getcash()

        # 2. Pass this accurate value into the decision-making logic.
        # The RiskManager will now calculate size based on what's actually available.
        command = self.execution_logic.determine_action(
            signal_data, pos, market_data, self.risk_manager, available_cash_for_sizing
        )
        if command.get('action') in ["ENTER_LONG", "ENTER_SHORT"]:
            reason = command['reason']
            emoji = self.reason_emojis.get(reason, '')

            # --- UPDATED FORMATTING ---
            reason_str = f"{emoji} {reason} {emoji}" if emoji else reason
            self.log(f"📈 [SIGNAL] {command['action']} signal for {market_name}. Reason: {reason_str}, Size: {command['size']:.6f}")

            # --- NEW EVENT LOG ---
            self.event_logger.info("Entry order pending", extra={
                'event_type': 'ENTRY_PENDING', 'trade_id': None, # trade_id is created on fill
                'market': market_name, 'status': 'pending_long' if command['action'] == "ENTER_LONG" else 'pending_short',
                'current_size': command['size'], 'reason': command['reason'],
                'details': f"Backtest placing entry order for reason: {command['reason']}"
            })
            # --- END NEW EVENT LOG ---

            # --- START OF CHANGE ---
            # Add the missing 'entry_order_id' and new 'stop_loss_anchor_price' arguments
            self.position_manager.set_pending_entry(
                market=market_name, entry_order_id="", quantity=command['size'],
                is_short=(command['action'] == "ENTER_SHORT"),
                atr=command['atr_at_entry'], stop_price=command['stop_price'],
                adx=command['adx_at_entry'], reason=command['reason'],
                stop_loss_anchor_price=command.get('stop_loss_anchor_price', 0.0)
            )
            # --- END OF CHANGE ---

            if command['action'] == "ENTER_SHORT":
                self.entry_order = self.sell(size=command['size'])
            else:
                self.entry_order = self.buy(size=command['size'])

        elif command.get('action') == "EXIT_POSITION":
            self.cancellation_reason = command['reason']
            for oco_set in self.oco_sets:
                self.cancel(oco_set['sl_order'])
                self.cancel(oco_set['tp_order'])
            self.close()

    def stop(self):
        """ Called once at the end of the backtest. """
        # Finalize any pending analysis for trades that closed near the end
        if self.lookahead_bars > 0:
            self.log("Finalizing any remaining post-exit analysis...")
            self._process_pending_analysis(force_final=True)
        self.log(f'Ending Value {self.broker.getvalue():.2f}')
        # --- NEW: Save the equity curve log ---
        if self.equity_log and self.results_dir:
            try:
                equity_df = pd.DataFrame(self.equity_log)
                equity_filename = self.results_dir / "equity_curve.csv"
                equity_df.to_csv(equity_filename, index=False)
                self.log(f"Equity curve saved.")
            except Exception as e:
                self.log(f"Could not save equity curve due to an error: {e}")
        # --- END NEW ---

    def _log_trade_closure(self, pos: Position, reason: str):
        """Logs a summary and a separator line when a trade is fully closed."""
        trade_num = getattr(pos, 'log_trade_num', None)
        if trade_num is None: return

        # Calculate final PnL for the whole trade
        trade_executions = [t for t in self.custom_trade_log if t['trade_id'] == pos.trade_id]
        total_net_pnl = sum(t['net_pnl'] for t in trade_executions)

        entry_reason = pos.entry_reason
        entry_emoji = self.reason_emojis.get(entry_reason, '')
        direction = "LONG" if pos.status == 'in_long' else "SHORT"
        pnl_icon = "🎯" if total_net_pnl >= 0 else "💔"

        reason_str = f"{entry_emoji} {entry_reason} {entry_emoji}" if entry_emoji else entry_reason
        self.log(f"🏁 [TRADE #{trade_num} END] {pos.market} {direction} ({reason_str}) | Final PnL: {pnl_icon} ${total_net_pnl:,.2f} | Exit: {reason}", trade_num=None)
        self.log("-" * 80, trade_num=None)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run a backtest using backtrader.")
    parser.add_argument('--start_date', type=str, required=True, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end_date', type=str, required=True, help='End date (YYYY-MM-DD)')
    args = parser.parse_args()

    # --- NEW: Initialize loggers right after loading config ---
    try:
        config = load_config("config.ini")
        setup_loggers(config) # This sets up both loggers
    except SystemExit as e:
        sys.exit(e.code)
    # --- END NEW ---

    event_logger = logging.getLogger('trade_events')

    # --- NEW: Backtest-specific Sanity Checks ---
    logger.info("Performing backtest-specific sanity checks...")
    ltf_interval_minutes = config['chart_interval_minutes']
    data_dir = Path(config['backtest_data_dir'])
    # Check that data files exist for all markets intended for the backtest.
    # The current script is single-market, but this makes it robust for future expansion.
    for market in config['markets']:
        data_path = data_dir / f"{market.replace('-', '_')}_{ltf_interval_minutes}m.parquet"
        if not data_path.exists():
            print(f"FATAL: Backtest data file not found for market '{market}' at expected path: {data_path}")
            sys.exit(1)
    logger.info("✅ Backtest data files found.")
    # For this script, we'll still proceed with only the first market.
    market = config['markets'][0]
    data_path = data_dir / f"{market.replace('-', '_')}_{ltf_interval_minutes}m.parquet"
    # --- END NEW ---

    # --- START: Correct Data Loading and Preparation Block ---
    df_full = pd.read_parquet(data_path)

    # 1. Ensure all column names are lowercase to handle any source file inconsistencies.
    df_full.columns = [col.lower() for col in df_full.columns]

    # 2. Set the index to be a datetime object.
    df_full.index = pd.to_datetime(df_full.index)

    # 3. Filter the DataFrame for the backtest date range.
    df_filtered = df_full.loc[args.start_date:args.end_date].copy()

    # ADD THIS BLOCK to ensure the main data is tz-naive
    if df_filtered.index.tz is not None:
        logger.info("Localizing main OHLCV data index to tz-naive for consistency.")
        df_filtered.index = df_filtered.index.tz_localize(None)

    # 4. Drop any redundant timestamp columns.
    for col_name in ['timestamp', 'datetime']:
        if col_name in df_filtered.columns:
            logger.info(f"Removing redundant column '{col_name}' from source data.")
            df_filtered.drop(columns=[col_name], inplace=True)

    # 5. Rename columns to the TitleCase format required by libraries.
    #    No `errors='ignore'` is needed now because step 1 guarantees the lowercase names exist.
    df_filtered.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
    # --- END: Correct Data Loading and Preparation Block ---

    if df_filtered.empty:
        logger.error("❌ No data found for the specified date range. Exiting."); sys.exit(1)

    logger.info("Pre-calculating all strategy indicators for the backtest period...")
    strategy_logic = StrategyLogic(config)
    htf_interval = f"{config['htf_candle_interval_minutes']}min"
    shtf_interval = f"{config['shtf_candle_interval_minutes']}min"
    htf_df_raw = df_filtered.resample(htf_interval).agg({
        'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'
    }).dropna()

    # --- START OF ADDITION ---
    shtf_df_raw = df_filtered.resample(shtf_interval).agg({
        'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'
    }).dropna()
    # --- END OF ADDITION ---

    if htf_df_raw.empty:
        logger.error(f"❌ No Higher Time Frame (HTF) data could be generated for the period {args.start_date} to {args.end_date} with a {htf_interval} interval.")
        logger.error("   This usually happens if the backtest duration is shorter than the HTF interval.")
        logger.error("   Please try a longer date range.")
        sys.exit(1)

    ltf_df_for_calc = df_filtered.reset_index()
    ltf_index_col_name = ltf_df_for_calc.columns[0]
    ltf_indicators_df = strategy_logic.calculate_indicators(
        ltf_df_for_calc.rename(columns={ltf_index_col_name: 'timestamp'}), "LTF_"
    )

    htf_df_for_calc = htf_df_raw.reset_index()
    htf_index_col_name = htf_df_for_calc.columns[0]
    htf_indicators_df = strategy_logic.calculate_indicators(
        htf_df_for_calc.rename(columns={htf_index_col_name: 'timestamp'}), "HTF_"
    )

    # --- START OF FIX ---
    # Add this block to calculate the SHTF indicators and create the missing DataFrame
    shtf_df_for_calc = shtf_df_raw.reset_index()
    shtf_index_col_name = shtf_df_for_calc.columns[0]
    shtf_indicators_df = strategy_logic.calculate_indicators(
        shtf_df_for_calc.rename(columns={shtf_index_col_name: 'timestamp'}), "SHTF_"
    )
    # --- END OF FIX ---

    # ADD THESE THREE LINES HERE:
    ltf_indicators_df.set_index('timestamp', inplace=True)
    htf_indicators_df.set_index('timestamp', inplace=True)
    shtf_indicators_df.set_index('timestamp', inplace=True)

    logger.info("Indicator pre-calculation complete.")
    # --- FIX: Ensure timezone-naive index for compatibility with backtrader ---
    # Backtrader uses tz-naive datetimes, so we must remove timezone info from our
    # indicator dataframes before passing them to the strategy.
    # --- NEW CORRECTED CODE ---
    if pd.api.types.is_datetime64_any_dtype(ltf_indicators_df.index) and ltf_indicators_df.index.tz is not None:
        logger.info("Localizing LTF indicator index to tz-naive for backtrader.")
        ltf_indicators_df.index = ltf_indicators_df.index.tz_localize(None)

    if pd.api.types.is_datetime64_any_dtype(htf_indicators_df.index) and htf_indicators_df.index.tz is not None:
        logger.info("Localizing HTF indicator index to tz-naive for backtrader.")
        htf_indicators_df.index = htf_indicators_df.index.tz_localize(None)

    if pd.api.types.is_datetime64_any_dtype(shtf_indicators_df.index) and shtf_indicators_df.index.tz is not None:
        logger.info("Localizing SHTF indicator index to tz-naive for backtrader.")
        shtf_indicators_df.index = shtf_indicators_df.index.tz_localize(None)


    cerebro = bt.Cerebro()
    cerebro.broker.set_coo(True)

    ltf_feed = bt.feeds.PandasData(dataname=df_filtered, name=f"{market}/{ltf_interval_minutes}m", open='Open', high='High', low='Low', close='Close', volume='Volume', openinterest=-1)
    cerebro.adddata(ltf_feed)

    htf_interval_minutes = config['htf_candle_interval_minutes']
    cerebro.resampledata(ltf_feed, timeframe=bt.TimeFrame.Minutes, compression=htf_interval_minutes, name=f"{market}/{htf_interval_minutes}m")

    # --- START OF ADDITION ---
    shtf_interval_minutes = config['shtf_candle_interval_minutes']
    cerebro.resampledata(ltf_feed, timeframe=bt.TimeFrame.Minutes, compression=shtf_interval_minutes, name=f"{market}/{shtf_interval_minutes}m")
    # --- END OF ADDITION ---

    cerebro.broker.setcash(config['initial_cash'])
    leverage = config.get('max_leverage', 1.0) if config.get('use_margin', False) else 1.0

    # --- MODIFIED BROKER SETUP ---
    # For a futures-like simulation, you need to specify the margin per trade.
    # Margin is the inverse of leverage. If leverage is 2x, margin is 50% (0.5).
    # The multiplier for crypto perpetuals is 1.
    cerebro.broker.setcommission(
        commission=config['trading_fee_pct'] / 100,
        leverage=leverage, # Leverage is still useful for backtrader's internal calcs
        margin=1.0 / leverage if leverage > 1 else None, # Set margin based on leverage
        mult=1.0, # Multiplier for crypto perps is 1
        name=market # Naming the commission scheme is good practice
    )
    # --- END MODIFICATION ---

    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trade_analyzer")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe_ratio", timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.SQN, _name="sqn")

    # --- NEW: Create a unique, versioned directory for this backtest run's results ---
    base_results_dir = Path(config['backtest_results_dir'])
    run_date_str = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    market_name = market.replace('-', '_')
    versioned_results_dir = base_results_dir / f"{market_name}_{args.start_date}_to_{args.end_date}_{run_date_str}"

    # ADD THIS LINE to ensure the directory is created
    versioned_results_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving all results for this run to: {versioned_results_dir}")
    # --- END NEW ---

    # --- NEW: Reconfigure the event logger to save to the results directory ---
    event_logger = logging.getLogger('trade_events')
    # Remove any existing handlers to avoid logging to the default logs/ folder
    if event_logger.hasHandlers():
        event_logger.handlers.clear()

    # Create a new handler pointing to our versioned results directory
    event_log_path = versioned_results_dir / "trade_events.jsonl"
    json_handler = logging.FileHandler(event_log_path, mode='a')
    formatter = jsonlogger.JsonFormatter(
        '%(asctime)s %(levelname)s %(message)s'
    )
    json_handler.setFormatter(formatter)
    event_logger.addHandler(json_handler)
    # --- END NEW ---


    cerebro.addstrategy(
        BtStrategy,
        config=config,
        event_logger=event_logger,
        ltf_indicators=ltf_indicators_df,
        htf_indicators=htf_indicators_df,
        shtf_indicators=shtf_indicators_df,
        results_dir=versioned_results_dir
    )

    logger.info('Starting Portfolio Value: %.2f' % cerebro.broker.getvalue())
    results = cerebro.run()
    strategy_instance = results[0]
    logger.info('Final Portfolio Value: %.2f' % cerebro.broker.getvalue())

    if not strategy_instance.custom_trade_log:
        logger.info("No trades were executed. Skipping analysis.")
    else:
        # First, create the DataFrame from the raw log
        trades_df = pd.DataFrame(strategy_instance.custom_trade_log)

        # --- NEW: Generate the sequential trade_num column ---
        # This column is derived after the fact, so we create it here.
        if not trades_df.empty and 'trade_id' in trades_df.columns:
            trade_num_map = {trade_id: i + 1 for i, trade_id in enumerate(trades_df['trade_id'].unique())}
            trades_df.insert(0, 'trade_num', trades_df['trade_id'].map(trade_num_map))
        else:
            # Ensure the column exists even if there are no trades, to prevent KeyErrors
            trades_df['trade_num'] = pd.Series(dtype='int')
        # --- END NEW ---

        # Now, save the completed trade data to a CSV file
        trades_filename = versioned_results_dir / "trades.csv"
        trades_df.to_csv(trades_filename, index=False, columns=TRADE_LOG_COLUMNS)
        logger.info(f"✅ Backtest trade log saved.")

        # Now, call our centralized analyzer to generate all reports from that file
        analyze_performance(trades_filename)

    # ===================================================================
    # START: Per-Trade Chart Generation with Plotly (Resized Volume Panel)
    # ===================================================================
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        from datetime import timedelta
        from src.logic.trading_logic import RiskManager

        logger.info("Generating interactive individual trade charts with Plotly...")

        risk_manager_for_plots = RiskManager(config, api=None)

        def get_sr_levels_for_plot(df_slice: pd.DataFrame, config_dict: dict):
            lookback = config_dict['sr_lookback_period']
            lookback_df = df_slice.tail(min(len(df_slice), lookback)).copy()
            from scipy.signal import find_peaks
            support_indices, _ = find_peaks(-lookback_df['low'], distance=3)
            resistance_indices, _ = find_peaks(lookback_df['high'], distance=3)
            supports = lookback_df['low'].iloc[support_indices].tolist()
            resistances = lookback_df['high'].iloc[resistance_indices].tolist()
            return {'supports': sorted(supports, reverse=True)[:3], 'resistances': sorted(resistances)[:3]}

        ohlcv_data = df_filtered.copy()
        charts_dir = versioned_results_dir / "trade_charts"
        charts_dir.mkdir(exist_ok=True)

        for trade_id, trade_executions in trades_df.groupby('trade_id'):

            first_leg = trade_executions.iloc[0]
            entry_time = pd.to_datetime(first_leg['entry_time']).tz_localize(None)
            final_exit_time = pd.to_datetime(trade_executions.iloc[-1]['exit_time']).tz_localize(None)

            is_short = first_leg['direction'] == 'SHORT'
            htf_slice_at_entry = htf_indicators_df.loc[:entry_time]

            all_tp_levels = risk_manager_for_plots.calculate_take_profit_levels(
                entry_price=first_leg['entry_price'], stop_loss_price=first_leg['stop_loss_price'],
                is_short=is_short, entry_reason=first_leg['entry_reason'], htf_df=htf_slice_at_entry)

            sr_levels = None
            if first_leg['entry_reason'] == 'ema_trend':
                ltf_slice_at_entry = ltf_indicators_df.loc[:entry_time]
                sr_levels = get_sr_levels_for_plot(ltf_slice_at_entry, config)

            time_buffer = timedelta(minutes=config['htf_candle_interval_minutes'] * 25)
            chart_start = entry_time - time_buffer
            chart_end = final_exit_time + time_buffer

            trade_htf_indicators = htf_indicators_df.loc[chart_start:chart_end]
            if trade_htf_indicators.empty: continue
            trade_shtf_indicators = shtf_indicators_df.loc[chart_start:chart_end]

            # --- LAYOUT CHANGE: Adjusted row_heights to make volume panel smaller ---
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                vertical_spacing=0.03,
                                row_heights=[0.85, 0.15]) # Changed from [0.7, 0.3]

            fig.add_trace(go.Candlestick(x=trade_htf_indicators.index,
                                        open=trade_htf_indicators['open'], high=trade_htf_indicators['high'],
                                        low=trade_htf_indicators['low'], close=trade_htf_indicators['close'],
                                        name='Price (15min)'), row=1, col=1)
            fig.add_trace(go.Bar(x=trade_htf_indicators.index, y=trade_htf_indicators['volume'], name='Volume (15min)', marker_color='grey'), row=2, col=1)

            if first_leg['entry_reason'] == 'ema_trend':
                fig.add_trace(go.Scatter(x=trade_htf_indicators.index, y=trade_htf_indicators['ema_short'], mode='lines', name='HTF EMA Short', line=dict(color='#0099FF', width=2)), row=1, col=1)
                fig.add_trace(go.Scatter(x=trade_htf_indicators.index, y=trade_htf_indicators['ema_long'], mode='lines', name='HTF EMA Long', line=dict(color='#FF6600', width=2)), row=1, col=1)
                fig.add_trace(go.Scatter(x=trade_shtf_indicators.index, y=trade_shtf_indicators['shtf_ema'], mode='lines', name='SHTF EMA', line=dict(color='white', width=1, dash='dot')), row=1, col=1)
                if sr_levels:
                    for s in sr_levels['supports']: fig.add_hline(y=s, line_width=1, line_dash="dash", line_color="#CCCC00", row=1, col=1)
                    for r in sr_levels['resistances']: fig.add_hline(y=r, line_width=1, line_dash="dash", line_color="#A020F0", row=1, col=1)

            elif first_leg['entry_reason'] == 'bb_reversal':
                fig.add_trace(go.Scatter(x=trade_htf_indicators.index, y=trade_htf_indicators['bb_upper'], mode='lines', name='BB Upper', line=dict(color='rgba(100,149,237,0.5)')), row=1, col=1)
                fig.add_trace(go.Scatter(x=trade_htf_indicators.index, y=trade_htf_indicators['bb_lower'], mode='lines', name='BB Lower', line=dict(color='rgba(100,149,237,0.5)'), fill='tonexty', fillcolor='rgba(100,149,237,0.1)'), row=1, col=1)
                fig.add_trace(go.Scatter(x=trade_htf_indicators.index, y=trade_htf_indicators['bb_middle'], mode='lines', name='BB Middle', line=dict(color='grey', width=1, dash='dot')), row=1, col=1)

            fig.add_trace(go.Scatter(x=[entry_time], y=[first_leg['entry_price']], mode='markers', name='Entry', marker=dict(color='limegreen', size=12, symbol='triangle-up')), row=1, col=1)
            if first_leg['stop_loss_anchor_price'] > 0:
                 fig.add_trace(go.Scatter(x=[entry_time], y=[first_leg['stop_loss_anchor_price']], mode='markers', name='SL Anchor', marker=dict(color='cyan', size=12, symbol='x')), row=1, col=1)
            for _, execution in trade_executions.iterrows():
                fig.add_trace(go.Scatter(x=[pd.to_datetime(execution['exit_time']).tz_localize(None)], y=[execution['exit_price']], mode='markers', name='Exit', marker=dict(color='red', size=12, symbol='triangle-down')), row=1, col=1)

            fig.add_hline(y=first_leg['stop_loss_price'], line_width=2, line_dash="dash", line_color="red", name="Initial SL", row=1, col=1)
            for level in all_tp_levels:
                fig.add_hline(y=level['price'], line_width=1, line_dash="dash", line_color="green", name="TP", row=1, col=1)

            fig.update_layout(template='plotly_dark', title_text=f"Trade #{first_leg['trade_num']}: {first_leg['market']} ({first_leg['direction']}) - {first_leg['entry_reason']}", xaxis_rangeslider_visible=False, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))

            filename = charts_dir / f"trade_{first_leg['trade_num']}_{first_leg['market'].replace('-', '_')}_{first_leg['entry_reason']}.html"
            fig.write_html(str(filename))

        logger.info(f"✅ Saved interactive individual trade charts to: {charts_dir}")

    except ImportError:
        logger.warning("`plotly` or `kaleido` is not installed. Skipping per-trade chart generation. To enable, run: pip install plotly 'kaleido==0.2.1'")
    except Exception as e:
        logger.error(f"❌ An error occurred during chart generation: {e}", exc_info=True)
    # ===================================================================
    # END: Per-Trade Chart Generation with Plotly (Resized Volume Panel)
    # ===================================================================

    # The text summary report must still be generated here as it uses backtrader-specific analyzers
    reporter = PerformanceReporter(trades_df, config) #
    analyzer_results = {
        'sqn': strategy_instance.analyzers.sqn.get_analysis(), #
        'sharpe': strategy_instance.analyzers.sharpe_ratio.get_analysis(), #
        'drawdown': strategy_instance.analyzers.drawdown.get_analysis() #
    }
    report_string = reporter.generate_text_file_report(backtrader_analyzers=analyzer_results) #
    report_filename = versioned_results_dir / f"summary_{market_name}_{args.start_date}_to_{args.end_date}_{run_date_str}.txt" #

    # The "print(report_string)" line has been removed to clean up the console output.

    # This block now has more robust error handling to ensure any issue is reported.
    try:
        with open(report_filename, 'w') as f:
            f.write(report_string)
        logger.info(f"✅ Detailed text summary saved to: {report_filename}")
    except Exception as e:
        # This will now catch any error during file saving (not just IOError).
        logger.error(f"❌ Could not save text summary file: {e}", exc_info=True)

    cerebro.plot(style='candlestick', barup='green', bardown='red')
