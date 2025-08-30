import logging
import csv
import pandas as pd
import traceback
import html
import uuid
import orjson
from collections import deque
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Deque
from pathlib import Path
from src.api.binance_api import BinanceAPI
from src.state.position_manager import MultiMarketPositionManager, Position, MonitoredTrade, PostExitMonitor
from src.logic.trading_logic import ExecutionLogic, RiskManager, StrategyLogic
from src.shared_utils import TRADE_LOG_COLUMNS, NotificationManager

logger = logging.getLogger(__name__)
event_logger = logging.getLogger('trade_events')

class MultiMarketTrader:
    """
    The orchestrator of the trading bot. This refactored version clarifies the
    order lifecycle and enhances safety and logging.
    """
    def __init__(self, api: BinanceAPI, position_manager: MultiMarketPositionManager, market_scanner: 'MarketScanner', config: Dict[str, Any], notifier: NotificationManager):
        self.api = api
        self.position_manager = position_manager
        self.market_scanner = market_scanner
        self.config = config
        self.event_logger = logging.getLogger('trade_events')
        self.risk_manager = RiskManager(self.config, self.api)
        self.execution_logic = ExecutionLogic(self.config)
        self.trade_log_file = config['trade_log_file']
        self.post_exit_monitor = PostExitMonitor(self.config)
        self.trade_counter = self._get_last_trade_num()
        self.reason_emojis = {
            'ema_trend': '⚡',
            'bb_reversal': '⚡'
        }
        self.market_cooldowns: Dict[str, datetime] = {}
        self.entry_cooldown_minutes = 15 # Cooldown period after a failed entry
        self.notifier = NotificationManager(self.config)

    def perform_startup_checks_and_notify(self):
        """
        Performs an expanded series of pre-flight checks on the Binance account and bot config,
        then logs and sends a summary notification.
        """
        logger.info("--- Performing Startup Pre-Flight Checks ---")

        log_lines = ["\n\n============== 🚀 BOT STARTUP CHECKS 🚀 =============="]
        tg_lines = ["🚀 <b>Bot Startup Status</b>\n"]

        try:
            # 1. Check Portfolio Balance
            account_details = self.api.get_account_details()
            balance = account_details.get("total_wallet_balance", 0.0)
            log_lines.append(f"✅ Portfolio Balance: {float(balance):,.2f} USDT")
            tg_lines.append(f"💰 <b>Balance:</b> {float(balance):,.2f} USDT")

            # 2. Check API Permissions
            permissions = self.api.get_api_permissions()
            if permissions.get("can_trade"):
                log_lines.append("✅ API Permissions: Read Info, Trade Enabled")
                tg_lines.append(f"🔑 <b>API Status:</b> Read & Trade OK")
            else:
                log_lines.append("❌ API Permissions: Trading is DISABLED for this key.")
                tg_lines.append(f"❌ <b>API Status:</b> TRADING DISABLED")

            # 3. Expanded Bot Configuration Display
            markets_str = ", ".join(self.config.get('markets', []))
            strategy_mode = self.config.get('strategy_selection_mode', 'N/A')
            risk_pct = self.config.get('risk_per_trade_pct', 'N/A')
            max_pos = self.config.get('max_concurrent_positions', 1) # Default to 1 if not found

            # --- START OF MODIFICATION ---
            # Calculate available position slots
            active_positions = self.position_manager.get_active_positions()
            available_slots = max_pos - len(active_positions)

            log_lines.append("\n--- Bot Configuration ---")
            log_lines.append(f"Markets: {markets_str}")
            log_lines.append(f"Strategy Mode: {strategy_mode.title()}")
            log_lines.append(f"Risk per Trade: {risk_pct}%")
            log_lines.append(f"Position Slots: {available_slots} available of {max_pos} total.") # New line
            log_lines.append("-" * 60)

            tg_lines.append(f"🤖 <b>Bot Mode:</b> {strategy_mode.title()} on {markets_str}")
            tg_lines.append(f"Risk={risk_pct}%, Slots={available_slots}/{max_pos}") # Modified line
            # --- END OF MODIFICATION ---

            tg_lines.append("\n" + ("-"*25))

            # 4. Per-Market Checks
            for market in self.config.get('markets', []):
                log_lines.append(f"\nMARKET: {market}")
                api_market = market.replace('-', '')

                # Leverage Check (now reads from config)
                configured_leverage = self.config.get('max_leverage', 1.0)
                log_lines.append(f"  - Configured Leverage: {configured_leverage}x (Using account's default margin type: Cross/Isolated)")
                tg_lines.append(f"<b>{market}</b> | {configured_leverage}x Lev")

                # Automatic Minimum Notional Check
                min_notional = self.api.market_min_notional.get(api_market)
                if min_notional:
                    log_lines.append(f"  - Min Notional Value (from exchange): {min_notional} USDT")

                    risk_amount_usdt = float(balance) * (float(risk_pct) / 100.0)
                    market_data = self.market_scanner.market_data.get(market)

                    if market_data and not market_data.get('htf_indicators_df', pd.DataFrame()).empty:
                        htf_df = market_data['htf_indicators_df']
                        latest_atr = htf_df.iloc[-1]['atr']
                        current_price = market_data['current_price']
                        sl_multiplier = self.config.get('atr_stop_loss_multiplier', 4.0) # Get multiplier for calc

                        if pd.notna(latest_atr) and latest_atr > 0 and current_price > 0:
                            stop_dist_per_coin = latest_atr * float(sl_multiplier)
                            estimated_size_coins = risk_amount_usdt / stop_dist_per_coin
                            estimated_notional = estimated_size_coins * current_price

                            log_lines.append(f"  - Estimated Trade Notional: ${estimated_notional:,.2f} USDT")
                            if estimated_notional >= min_notional:
                                log_lines.append("    - ✅ PASS: Estimated trade size is above the exchange minimum.")
                            else:
                                log_lines.append("    - ❌ FAIL: Estimated trade size is BELOW minimum. Trades will likely fail.")
                        else:
                            log_lines.append("    - ⚠️ WARN: Could not estimate trade notional (ATR/Price not ready).")
                    else:
                        log_lines.append("    - ⚠️ WARN: Could not estimate trade notional (Market data not ready).")
                else:
                    log_lines.append(f"  - ⚠️ WARN: Could not fetch Min Notional for {market}.")

            log_lines.append("\n====================================================\n")

        except Exception as e:
            log_lines.append(f"\n❌ ERROR DURING STARTUP CHECKS: {e}")
            log_lines.append(traceback.format_exc())
            safe_error_message = html.escape(str(e))
            tg_lines.append(f"\n❌ <b>Error during checks:</b>\n<pre>{safe_error_message}</pre>")

        # Send notifications
        final_log_message = "\n".join(log_lines)
        final_tg_message = "\n".join(tg_lines)

        logger.info(final_log_message)
        self.notifier.send_message(final_tg_message)

    def send_heartbeat_summary(self, ws_is_connected: bool):
        """Sends a periodic status update to confirm the bot is running."""
        logger.info("Sending heartbeat summary...")

        ws_status_icon = "✅" if ws_is_connected else "❌"
        ws_status_text = "Connected" if ws_is_connected else "DISCONNECTED"

        lines = [
            "🤖 BOT HEARTBEAT",
            f"\nTimestamp: <code>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</code>",
            f"WebSocket: {ws_status_icon} <code>{ws_status_text}</code>"
        ]

        active_positions = self.position_manager.get_active_positions()
        max_pos = self.config.get('max_concurrent_positions', 1)

        lines.append(f"\n--- Active Positions ({len(active_positions)}/{max_pos}) ---")

        if not active_positions:
            lines.append("No active positions.")
        else:
            for market in active_positions:
                pos = self.position_manager.get_position(market)
                market_data = self.market_scanner.market_data.get(market)

                if not pos or not market_data or 'current_price' not in market_data:
                    lines.append(f"\n<code>{market}</code>: Data not available.")
                    continue

                current_price = market_data['current_price']
                entry_price = pos.entry_price
                size = pos.position_size
                direction = "LONG" if pos.status == 'in_long' else "SHORT"

                if entry_price > 0 and size > 0:
                    pnl_dir = 1 if direction == "LONG" else -1
                    unrealized_pnl = (current_price - entry_price) * size * pnl_dir
                    unrealized_pnl_pct = ((current_price - entry_price) / entry_price) * 100 * pnl_dir
                    pnl_icon = "🟢" if unrealized_pnl >= 0 else "🔴"

                    lines.append(f"\nMarket: <code>{market} ({direction})</code>")
                    lines.append(f"  Entry: <code>${entry_price:,.4f}</code>")
                    lines.append(f"  Size: <code>{size:.6f}</code>")
                    lines.append(f"  Unrealized PnL: {pnl_icon} <code>${unrealized_pnl:,.2f} ({unrealized_pnl_pct:+.2f}%)</code>")
                    lines.append(f"  Current Price: <code>${current_price:,.4f}</code>")
                else:
                    lines.append(f"\n<code>{market} ({direction})</code>: Position details incomplete.")

        self.notifier.send_message("\n".join(lines))

    def _get_last_trade_num(self) -> int:
        """Reads the trade log to find the last used trade number for persistence."""
        if not self.trade_log_file.exists():
            return 0
        try:
            # We need to manually add 'trade_num' if it's an old log file
            df = pd.read_csv(self.trade_log_file)
            if 'trade_id' in df.columns and not df.empty:
                # Re-create the trade_num mapping from the unique trade_ids
                trade_num_map = {trade_id: i + 1 for i, trade_id in enumerate(df['trade_id'].unique())}
                return max(trade_num_map.values()) if trade_num_map else 0
            return 0
        except Exception as e:
            logger.error(f"Could not read last trade number from log file: {e}. Starting from 0.")
            return 0

    def _calculate_portfolio_value(self) -> float:
        """Calculates the total portfolio value in USDT for risk calculation."""
        if self.api.use_margin:
            details = self.api.get_margin_account_details()
            if details and details.get('total_net_asset_of_btc'):
                btc_price = self.api.get_current_price("BTC-USDT")
                if btc_price > 0:
                    return details['total_net_asset_of_btc'] * btc_price
            logger.warning("Could not determine margin portfolio value. Returning 0.")
            return 0.0
        else:
            return self.api.get_balance("USDT")

    def _log_trade_execution(self, position_before_exit: Position, exit_price: float, closing_size: float, execution_id: str, exit_reason: str):
        """
        Logs the details of a single trade execution (full or partial) to a CSV file.
        """
        market = position_before_exit.market
        entry_price = position_before_exit.entry_price

        if not all([market, closing_size > 0, entry_price > 0, position_before_exit.trade_id]):
            logger.error(f"Cannot log execution, essential data missing from position: {position_before_exit}")
            return

        is_long = position_before_exit.status.startswith('in_long')
        # PnL calculations are now based on the closing_size, not the total position size.
        gross_pnl = (exit_price - entry_price) * closing_size if is_long else (entry_price - exit_price) * closing_size

        entry_value_partial = entry_price * closing_size
        exit_value_partial = exit_price * closing_size
        commission_pct = self.config.get('trading_fee_pct', 0.1) / 100
        commission_cost = (entry_value_partial + exit_value_partial) * commission_pct
        net_pnl = gross_pnl - commission_cost
        pnl_pct = (net_pnl / entry_value_partial) * 100 if entry_value_partial != 0 else 0

        # --- START OF FIX ---

        # Determine the price of the *next* active TP level for logging purposes.
        next_tp_price = 0.0
        if position_before_exit.take_profit_levels:
            # Find the prices of TPs that haven't been hit yet
            hit_tp_prices = position_before_exit.tp_levels_hit
            # Create a new set including the current exit_price if it was a TP hit, to find the *next* level correctly
            if "Take Profit" in exit_reason:
                hit_tp_prices.add(exit_price)
            remaining_tps = [lvl['price'] for lvl in position_before_exit.take_profit_levels if lvl['price'] not in hit_tp_prices]
            if remaining_tps:
                # The next TP is the lowest remaining price for a long, or the highest for a short.
                next_tp_price = min(remaining_tps) if is_long else max(remaining_tps)

        # --- END OF FIX ---

        initial_size = position_before_exit.initial_size # Get the initial size

        # Calculate MFE/MAE and scale by the initial position size
        mfe_per_unit = (position_before_exit.highest_price_reached - entry_price) if is_long else (entry_price - position_before_exit.lowest_price_reached)
        mae_per_unit = (entry_price - position_before_exit.lowest_price_reached) if is_long else (position_before_exit.highest_price_reached - entry_price)

        mfe = mfe_per_unit * initial_size
        mae = mae_per_unit * initial_size

        # Calculate hold time
        entry_time_dt = datetime.fromisoformat(position_before_exit.entry_time.replace('Z', '+00:00'))
        exit_time_dt = datetime.now(timezone.utc)
        hold_time_hours = (exit_time_dt - entry_time_dt).total_seconds() / 3600

        # --- NEW: Calculate SL/TP distance in USD based on initial trade size ---
        sl_dist_usd = abs(entry_price - position_before_exit.trailing_stop_price) * initial_size
        tp_dist_usd = abs(next_tp_price - entry_price) * initial_size if next_tp_price > 0 else 0.0
        # --- END NEW ---

        # Create the dictionary with the exact same keys as the backtester's log
        log_entry = {
            'trade_id': position_before_exit.trade_id,
            'execution_id': execution_id,
            'entry_time': position_before_exit.entry_time,
            'exit_time': exit_time_dt.isoformat(),
            'market': market,
            'direction': 'LONG' if is_long else 'SHORT',
            'entry_reason': position_before_exit.entry_reason,
            'exit_reason': exit_reason,
            'initial_size': position_before_exit.initial_size,
            'closing_size': closing_size,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'commission_cost': commission_cost,
            'net_pnl': net_pnl,
            'pnl_pct': pnl_pct,
            'sl_dist_usd': sl_dist_usd,
            'tp_dist_usd': tp_dist_usd,
            'stop_loss_price': position_before_exit.trailing_stop_price, # Use trailing_stop_price for accuracy
            'take_profit_price': next_tp_price, # Use the calculated next TP price
            'tp_levels_hit': str(list(position_before_exit.tp_levels_hit)),
            'mfe': mfe,
            'mae': mae,
            'hold_time_hours': hold_time_hours,
            'atr_on_entry': position_before_exit.atr_at_entry,
            'adx_on_entry': position_before_exit.adx_at_entry,
            'analysis_type': None, # Placeholder for backtest-specific field
            'post_exit_mfe': 0.0   # Placeholder for backtest-specific field
        }

        try:
            file_exists = self.trade_log_file.exists()
            self.trade_log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.trade_log_file.open('a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=TRADE_LOG_COLUMNS)
                if not file_exists:
                    writer.writeheader()
                writer.writerow(log_entry)
            logger.info(f"💾 Trade Execution {execution_id} logged. PnL: ${net_pnl:,.2f}")
        except IOError as e:
            logger.error(f"Could not write to trade log file {self.trade_log_file}: {e}")

        # --- NEW: Trigger Post-Exit Analysis Monitoring ---
        api_market = market.replace('-', '')
        min_qty = self.api.market_min_qty.get(api_market, 1e-8)
        is_final_exit = position_before_exit.position_size - closing_size < min_qty

        # We only analyze profitable trades that are fully closed
        if self.config.get('post_trade_lookahead_bars', 0) > 0 and net_pnl > 0 and is_final_exit:
            lookahead_bars = self.config.get('post_trade_lookahead_bars')
            interval_minutes = self.config.get('chart_interval_minutes')
            lookahead_seconds = lookahead_bars * interval_minutes * 60

            trade_to_monitor = MonitoredTrade(
                trade_id=position_before_exit.trade_id,
                market=market,
                direction='LONG' if is_long else 'SHORT',
                exit_price=exit_price,
                exit_timestamp=exit_time_dt.timestamp(),
                initial_size=initial_size,
                lookahead_end_timestamp=exit_time_dt.timestamp() + lookahead_seconds
            )
            self.post_exit_monitor.start_monitoring(trade_to_monitor)
        # --- END NEW ---

    def process_signals(self):
        """The main decision-making loop. It gets a command and executes it."""
        # 1. Update price watermarks for MFE/MAE tracking on all active positions
        for market in self.position_manager.get_active_positions():
            pos = self.position_manager.get_position(market)
            if pos and self.market_scanner.raw_histories.get(market):
                latest_candle = self.market_scanner.raw_histories[market][-1]
                self.position_manager.update_position_management_state(
                    market, pos.trailing_stop_price, # TSL not updated here
                    max(pos.highest_price_reached, latest_candle['high']),
                    min(pos.lowest_price_reached, latest_candle['low'])
                )

        # 2. Scan for opportunities and execute commands
        opportunities = self.market_scanner.scan_for_opportunities(self.position_manager)
        portfolio_value = self._calculate_portfolio_value()

        for market, signal_data in opportunities.items(): # Changed variable name for clarity
            # --- [DIAGNOSTIC LOGGING] Log the entire decision pipeline ---
            pos = self.position_manager.get_position(market)
            market_data = self.market_scanner.market_data[market]

            logger.info(f"--- Signal Processing for {market} ---")
            logger.info(f"  - Position Status: {pos.status.upper()}")
            logger.info(f"  - Signal Received: {signal_data.get('signal')} (Reason: {signal_data.get('reason')})")

            # Check for cooldown
            if market in self.market_cooldowns:
                if datetime.now(timezone.utc) < self.market_cooldowns[market]:
                    logger.info(f"  - Outcome: HOLD (Market is in cooldown)")
                    continue
                else:
                    del self.market_cooldowns[market]
                    logger.info("  - Cooldown ended for this market.")

            command = self.execution_logic.determine_action(
                signal_data, pos, market_data, self.risk_manager, portfolio_value
            )
            action = command.get('action')
            logger.info(f"  - Action Determined: {action} (Reason: {command.get('reason')})")

            if action in ["ENTER_LONG", "ENTER_SHORT"]:
                if self.position_manager.can_open_position():
                    logger.info("  - Outcome: Executing ENTRY.")
                    self.execute_entry(market, command, market_data)
                else:
                    logger.info("  - Outcome: HOLD (Max concurrent positions reached).")
            elif action == "EXIT_POSITION":
                logger.info("  - Outcome: Executing EXIT.")
                self.execute_exit(market, command.get('reason', 'signal_exit'))
            else: # action == "HOLD"
                logger.info("  - Outcome: HOLD (No action required).")
            logger.info("-" * (len(market) + 26)) # Separator for clarity

    def execute_entry(self, market: str, command: Dict[str, Any], market_data: Dict[str, Any]):
        if not self.position_manager.can_open_position():
            logger.info(f"Cannot open new position for {market}. Max positions reached.")
            return

        is_short = command['action'] == "ENTER_SHORT"
        order_type = "sell" if is_short else "buy"
        reason = command['reason']
        emoji = self.reason_emojis.get(reason, '')
        reason_str = f"{emoji} {reason} {emoji}" if emoji else reason
        logger.info(f"📈 [SIGNAL] {command['action']} signal for {market}. Reason: {reason_str}, Size: {command['size']:.6f}")

        # --- START OF RACE CONDITION FIX ---
        # 1. Generate a unique client order ID BEFORE placing the order.
        client_order_id = f"xt-{uuid.uuid4().hex}"

        # 2. Immediately set the bot's state to PENDING with this new ID.
        self.position_manager.set_pending_entry(
            market, client_order_id, command['size'], is_short,
            command['atr_at_entry'], command['stop_price'], command['adx_at_entry'],
            command['reason'], command.get('stop_loss_anchor_price', 0.0)
        )
        self.position_manager.save_state()
        logger.info(f"⏳ [PENDING] Set state to PENDING for {market} with Client Order ID: {client_order_id}. Now placing order.")

        # 3. Place the order with the exchange, using our custom ID.
        order_result = self.api.place_order(
            order_type=order_type, market=market, quantity=command['size'],
            price=market_data['current_price'], order_subtype='limit',
            newClientOrderId=client_order_id
        )

        # 4. Handle the result of the API call.
        if not order_result or not order_result.get('orderId'):
            logger.error(f"❌ [ERROR] Failed to place entry order for {market}. API response: {order_result}. REVERTING state.")
            self.position_manager.close_position(market) # Revert state back to 'out'
            self.position_manager.save_state()

            cooldown_end_time = datetime.now(timezone.utc) + timedelta(minutes=self.entry_cooldown_minutes)
            self.market_cooldowns[market] = cooldown_end_time
            logger.warning(f"⏳ Initiating cooldown for {market} until {cooldown_end_time.isoformat()} due to entry failure.")
            message = f"❌ <b>ENTRY FAILED</b>\n\n<b>Market:</b> {market}\n<b>Reason:</b> Could not place entry order. Reverting state."
            self.notifier.send_message(message)
            return

        logger.info(f"✅ [PLACED] Entry order for {market} placed successfully. Exchange Order ID: {order_result['orderId']}")
        # --- END OF RACE CONDITION FIX ---

    def reconcile_open_orders(self):
        """
        A robust reconciliation function that checks both PENDING and ACTIVE positions.
        - For PENDING orders, it checks if they have been filled.
        - For ACTIVE trades, it ensures protective orders are still in place.
        """
        logger.info("--- Starting Order Reconciliation ---")

        # Get all markets the bot is managing, not just active ones
        all_managed_markets = self.position_manager.markets

        for market in all_managed_markets:
            pos = self.position_manager.get_position(market)
            if not pos or pos.status == 'out':
                continue

            # --- Part 1: Check PENDING positions ---
            if pos.status.startswith('pending_'):
                logger.info(f"Reconciling PENDING position for {market} (Order ID: {pos.active_entry_order_id})")
                order_status_data = self.api.get_order_status(pos.active_entry_order_id, market)

                if order_status_data:
                    status = order_status_data.get('status')
                    if status == 'FILLED':
                        logger.info(f"RECONCILIATION: Detected FILLED entry for {market}. Verifying current position size...")

                        # --- START OF FIX: Correctly parse the position list ---
                        position_info_list = self.api.get_position_risk_info(market)
                        position_amt = 0.0

                        # The API returns a list; we must find the position for our specific symbol.
                        if position_info_list:
                            for pos_data in position_info_list:
                                if pos_data.get('symbol') == market.replace('-', ''):
                                    position_amt = float(pos_data.get('positionAmt', 0.0))
                                    break # Found our market, no need to look further

                        api_market = market.replace('-', '')
                        min_qty = self.api.market_min_qty.get(api_market, 0.000001)

                        if abs(position_amt) < min_qty:
                            logger.warning(f"RECONCILIATION: Entry order {pos.active_entry_order_id} was filled, but no active position found on exchange. Clearing bot state.")
                            self.position_manager.close_position(market)
                        else:
                            logger.warning(f"RECONCILIATION: Detected a missed fill for an active position in {market}. Processing it now.")
                            fill_details = {
                                'order_id': str(order_status_data.get('orderId')),
                                'price': float(order_status_data.get('avgPrice')),
                                'quantity': float(order_status_data.get('executedQty'))
                            }
                            self._handle_entry_fill(market, fill_details)
                        # --- END OF FIX ---
                    elif status in ['CANCELED', 'EXPIRED', 'REJECTED']:
                        logger.warning(f"RECONCILIATION: Pending order for {market} is {status}. Resetting position.")
                        self.position_manager.close_position(market)
                else:
                    logger.error(f"RECONCILIATION: Could not fetch status for pending order on {market}. Will retry next cycle.")

            # --- Part 2: Check ACTIVE positions ---
            elif pos.status in ['in_long', 'in_short']:
                # Log the bot's understanding of the position from its state file.
                logger.info(f"Reconciling ACTIVE position for {market}:")
                logger.info(f"  - Bot State: Status={pos.status.upper()}, Entry Price=${pos.entry_price:,.4f}, Size={pos.position_size}")

                bot_known_ids = set()
                for oco_set in pos.oco_sets:
                    bot_known_ids.add(str(oco_set.get('stop_loss_id')))
                    bot_known_ids.add(str(oco_set.get('take_profit_id')))

                try:
                    exchange_open_orders = self.api.get_open_orders_for_market(market)

                    if not exchange_open_orders:
                        logger.warning(f"  - Exchange State: No open protective orders found for {market}.")
                    else:
                        logger.info(f"  - Exchange State: Found {len(exchange_open_orders)} open order(s) for {market}:")
                        for order in exchange_open_orders:
                            order_type = order.get('type')
                            stop_price = order.get('stopPrice')
                            order_size = order.get('origQty')
                            # Use more descriptive labels for clarity
                            if order_type == 'TAKE_PROFIT_MARKET':
                                logger.info(f"    - 🎯 Take Profit found: Size={order_size}, Trigger Price=${stop_price}")
                            elif order_type == 'STOP_MARKET':
                                logger.info(f"    - 🛡️ Stop Loss found: Size={order_size}, Trigger Price=${stop_price}")
                            else:
                                logger.info(f"    - ❔ Other order found: Type={order_type}, Size={order_size}")

                    exchange_open_ids = {str(o['orderId']) for o in exchange_open_orders}

                    missing_protective_orders = bot_known_ids - exchange_open_ids
                    if missing_protective_orders:
                        logger.critical(f"CRITICAL RECONCILIATION: Position for {market} is unprotected! Missing SL/TP orders: {missing_protective_orders}.")
                        self.notifier.send_message(
                            f"🚨 <b>CRITICAL: UNPROTECTED POSITION</b> 🚨\n\n"
                            f"Position for <b>{market}</b> has missing protective orders. "
                            f"Initiating an immediate emergency market exit."
                        )
                        self.execute_exit(market, "reconciliation_unprotected_position")
                except Exception as e:
                    logger.error(f"RECONCILIATION: Could not fetch open orders for active position on {market}: {e}")
            # --- END OF MODIFICATION ---

        logger.info("--- Order Reconciliation Finished ---")

    def _place_initial_exit_orders(self, market: str, fill_price: float):
        """
        Calculates and places the full set of initial OCO orders to protect a newly opened position.
        This version is made more robust by accepting the actual fill_price.
        """
        position = self.position_manager.get_position(market)
        if not position or position.status not in ['in_long', 'in_short']:
            logger.warning(f"Attempted to place protective orders for {market}, but no active position found.")
            return

        is_short = position.status == 'in_short'
        trade_num = position.log_trade_num

        # Use the provided fill_price as the primary reference for the entry candle.
        # This avoids race conditions with the market scanner.
        entry_candle = {'high': fill_price, 'low': fill_price}
        try:
            # We still try to get the latest candle to see if we can get a better high/low for the SL anchor.
            latest_candle = self.market_scanner.market_data[market]['ltf_indicators_df'].iloc[-1]
            entry_candle = {'high': latest_candle['high'], 'low': latest_candle['low']}
            logger.info("Using latest LTF candle for SL anchor calculation.")
        except (KeyError, IndexError):
            logger.warning(f"Could not get latest candle data for {market} during order placement. Using fill_price as a fallback for SL calculation.")

        sl_price = self.risk_manager.calculate_final_stop_price(position, entry_candle)

        htf_df = self.market_scanner.market_data[market]['htf_indicators_df']
        tp_levels = self.risk_manager.calculate_take_profit_levels(
            entry_price=position.entry_price,
            stop_loss_price=sl_price,
            is_short=is_short,
            entry_reason=position.entry_reason,
            htf_df=htf_df
        )

        position.initial_stop_price = sl_price
        position.trailing_stop_price = sl_price
        position.take_profit_levels = tp_levels
        position.initial_size = position.position_size
        position.oco_sets = []
        exit_side = 'SELL' if not is_short else 'BUY'

        logger.info(f"[Trade #{trade_num}] 🛡️ [PROTECT] Placing SL for {market} at {sl_price:.4f}")

        for i, level in enumerate(tp_levels):
            partial_size = position.initial_size * level['size_pct']
            stop_loss_limit_pct = self.config['stop_loss_limit_pct'] / 100.0
            stop_limit_price = sl_price * (1 - stop_loss_limit_pct) if not is_short else sl_price * (1 + stop_loss_limit_pct)

            oco_response = self.api.place_oco_order(
                market=market, side=exit_side, quantity=partial_size,
                price=level['price'], stop_price=sl_price, stop_limit_price=stop_limit_price
            )

            if oco_response:
                oco_set = {
                    'level': i + 1,
                    'stop_loss_id': oco_response['stop_loss_id'],
                    'take_profit_id': oco_response['take_profit_id'],
                    'size': partial_size
                }
                position.oco_sets.append(oco_set)
                logger.info(f"[Trade #{trade_num}] 🎯 [PROTECT] Placing TP {i+1} for {market} at {level['price']:.4f} (Size: {partial_size:.8f})")
            else:
                logger.critical(f"❌ [ERROR] FAILED to place OCO set {i+1} for {market}. Position is unprotected!")
                logger.critical("!!! INITIATING EMERGENCY MARKET EXIT !!!")
                self.execute_exit(market, "safety_exit_oco_failure")
                return

        self.position_manager.save_state()

        # --- START OF CHANGE: More detailed entry notification ---
        sl_price_log = position.trailing_stop_price
        tp1_price = tp_levels[0]['price'] if tp_levels else 'N/A'
        direction = "SHORT" if is_short else "LONG"

        message = (
            f"✅ NEW POSITION & ORDERS PLACED\n\n"
            f"Market: <code>{market}</code>\n"
            f"Trade #: <code>{trade_num}</code>\n"
            f"Direction: <code>{direction}</code>\n"
            f"Reason: <code>{position.entry_reason}</code>\n\n"
            f"Entry Price: <code>${position.entry_price:,.4f}</code>\n"
            f"Size: <code>{position.initial_size:.6f}</code>\n\n"
            f"🛡️ Stop Loss: <code>${sl_price_log:,.4f}</code>\n"
            f"🎯 Take Profit 1: <code>${tp1_price:,.4f}</code>"
        )
        self.notifier.send_message(message)
        # --- END OF CHANGE ---
        event_logger.info("Protective OCO orders placed", extra={
            'event_type': 'PROTECTIVE_ORDERS_PLACED', 'trade_id': position.trade_id,
            'market': market, 'status': position.status, 'current_size': position.position_size,
            'details': f"SL set at {sl_price:.4f}, {len(tp_levels)} OCO TP levels placed."
        })
        logger.info(f"[Trade #{trade_num}] ✅ All protective orders for {market} are in place. The bot will now manage the position.")

    def process_order_update(self, data: Dict[str, Any]):
        """
        Handles incoming order update events from the WebSocket stream.
        """
        try:
            market = data['s']
            order_id = str(data['i'])
            order_status = data['X']

            if order_status != 'FILLED':
                return

            position = self.position_manager.get_position(market)
            if not position or position.status not in ['in_long', 'in_short']:
                return


            trade_num = position.log_trade_num
            is_short = position.status == 'in_short'
            executed_set = None
            is_stop_loss = False
            for oco_set in position.oco_sets:
                if oco_set['take_profit_id'] == order_id:
                    executed_set = oco_set
                    break
                if oco_set['stop_loss_id'] == order_id:
                    executed_set = oco_set
                    is_stop_loss = True
                    break

            if not executed_set:
                return

            exit_price = float(data.get('p', 0.0))
            filled_qty = float(data.get('l', 0.0))
            entry_price = position.entry_price

            # --- PNL Calculation for Logging ---
            gross_pnl = ((exit_price - entry_price) * filled_qty) if not is_short else ((entry_price - exit_price) * filled_qty)
            commission = (entry_price * filled_qty + exit_price * filled_qty) * (self.config.get('trading_fee_pct', 0.1) / 100)
            net_pnl = gross_pnl - commission
            pnl_icon = "🎯" if net_pnl >= 0 else "💔"

            if is_stop_loss:
                # --- MODIFIED LOG ---
                logger.info(f"[Trade #{trade_num}] 💔 [STOP LOSS] Stop loss hit for {market}. Price: {exit_price:.4f}. Net PnL: {pnl_icon} ${net_pnl:,.2f}")

                # --- ADD THIS NOTIFICATION ---
                message = (
                    f"💔 STOP LOSS HIT\n\n"
                    f"Market: <code>{market}</code>\n"
                    f"Trade #: <code>{trade_num}</code>\n"
                    f"Exit Price: <code>${exit_price:,.4f}</code>\n\n"
                    f"Net PnL: <code>${net_pnl:,.2f} ({pnl_pct:+.2f}%)</code>"
                )
                # --- END OF ADDITION ---

                event_logger.info("Stop loss hit", extra={
                    'event_type': 'STOP_LOSS_HIT', 'trade_id': position.trade_id,
                    'market': market, 'status': 'out', 'current_size': 0.0,
                    'order_id': order_id, 'price': exit_price,
                    'details': f"Position fully closed by stop-loss."
                })

                for other_oco in position.oco_sets:
                    if other_oco['stop_loss_id'] != executed_set['stop_loss_id']:
                        self.api.cancel_order(other_oco['stop_loss_id'], market)
                        self.api.cancel_order(other_oco['take_profit_id'], market)

                # We log the trade execution *before* closing the position state
                self._log_trade_execution(
                    position_before_exit=position, exit_price=exit_price,
                    closing_size=position.position_size, # Log full remaining size
                    execution_id=order_id, exit_reason="Stop Loss hit"
                )
                self._log_trade_closure(position, "Stop Loss hit")
                self.position_manager.close_position(market)
                return

            else: # It was a Take-Profit hit
                # --- MODIFIED LOG ---
                logger.info(f"[Trade #{trade_num}] 🎯 [PARTIAL EXIT] Take Profit {executed_set['level']} hit for {market}. Price: {exit_price:.4f}, Size: {filled_qty:.8f}, Net PnL: {pnl_icon} ${net_pnl:,.2f}")

                # --- ADD THIS NOTIFICATION ---
                message = (
                    f"🎯 TAKE PROFIT HIT (TP {executed_set['level']})\n\n"
                    f"Market: <code>{market}</code>\n"
                    f"Trade #: <code>{trade_num}</code>\n"
                    f"Exit Price: <code>${exit_price:,.4f}</code>\n\n"
                    f"Partial PnL: <code>${net_pnl:,.2f} ({pnl_pct:+.2f}%)</code>"
                )
                self.notifier.send_message(message)
                # --- END OF ADDITION ---

                event_logger.info("Partial take profit hit", extra={
                    'event_type': 'PARTIAL_TAKE_profit_HIT', 'trade_id': position.trade_id,
                    'market': market, 'status': position.status,
                    'current_size': position.position_size - filled_qty,
                    'order_id': order_id, 'price': exit_price,
                    'details': f"TP level {executed_set['level']} hit. Filled {filled_qty:.8f}."
                })

                pos_before_partial_exit = self.position_manager.get_position(market)
                if pos_before_partial_exit:
                    self._log_trade_execution(
                        position_before_exit=pos_before_partial_exit,
                        exit_price=exit_price, closing_size=filled_qty,
                        execution_id=order_id, exit_reason=f"Take Profit {executed_set['level']} hit"
                    )

                position = self.position_manager.update_after_partial_exit(
                    market=market, filled_qty=filled_qty,
                    fill_price=exit_price, executed_set=executed_set
                )

                if not position.oco_sets:
                    logger.info(f"[Trade #{trade_num}] ✅ [FINAL EXIT] All TP levels hit for {market}. Position closed.")
                    self._log_trade_closure(position, "All TPs Hit")
                    self.position_manager.close_position(market)
                else:
                    logger.info(f"[Trade #{trade_num}] ℹ️ [INFO] Partial exit on {market} complete. Remaining size: {position.position_size:.8f}", level='debug')
                    for other_oco in list(position.oco_sets):
                        self.api.cancel_order(other_oco['stop_loss_id'], market)
                        self.api.cancel_order(other_oco['take_profit_id'], market)
                    position.oco_sets.clear()

                    if not position.tp_levels_hit:
                        new_sl_price = position.entry_price
                        # --- MODIFIED LOG ---
                        logger.info(f"[Trade #{trade_num}] 🛡️ [TRAIL] First TP hit for {market}. Trailing stop to breakeven: {new_sl_price:.4f}")
                        self.notifier.send_message( # <-- Add this
                            f"🛡️ <b>Stop Loss Trailed for {market}</b>\n\n"
                            f"<b>Trade #:</b> {trade_num}\n"
                            f"New stop loss has been moved to breakeven at <b>${new_sl_price:,.4f}</b>."
                        )
                    else:
                        new_sl_price = min(position.tp_levels_hit) if is_short else max(position.tp_levels_hit)
                        # --- MODIFIED LOG ---
                        logger.info(f"[Trade #{trade_num}] 🛡️ [TRAIL] Subsequent TP hit for {market}. Trailing stop to previous TP: {new_sl_price:.4f}")
                        self.notifier.send_message( # <-- Add this
                            f"🛡️ <b>Stop Loss Trailed for {market}</b>\n\n"
                            f"<b>Trade #:</b> {trade_num}\n"
                            f"New stop loss has been moved to previous TP at <b>${new_sl_price:,.4f}</b>."
                        )
                    remaining_tp_levels = [lvl for lvl in position.take_profit_levels if lvl['price'] not in position.tp_levels_hit]
                    exit_side = 'SELL' if not is_short else 'BUY'

                    event_logger.info("Stop loss trailed", extra={
                        'event_type': 'STOP_LOSS_TRAILED', 'trade_id': position.trade_id,
                        'market': market, 'status': position.status,
                        'current_size': position.position_size, 'price': new_sl_price,
                        'details': f"New stop-loss set to {new_sl_price:.4f}."
                    })

                    for i, level in enumerate(remaining_tp_levels):
                        partial_size = position.initial_size * level['size_pct']
                        new_tp_price = level['price']
                        stop_loss_limit_pct = self.config['stop_loss_limit_pct'] / 100.0
                        stop_limit_price = new_sl_price * (1 - stop_loss_limit_pct) if not is_short else new_sl_price * (1 + stop_loss_limit_pct)
                        new_oco = self.api.place_oco_order(
                            market, exit_side, partial_size, new_tp_price, new_sl_price, stop_limit_price
                        )
                        if not new_oco:
                            logger.critical(f"❌ [ERROR] FAILED to place trailed OCO for {market}. Position is unprotected!")
                            self.execute_exit(market, "safety_exit_oco_failure_after_tp1")
                            break
                self.position_manager.save_state()
        except Exception as e:
            logger.error(f"❌ Error in process_order_update: {e}")
            logger.error(f"  - Raw data: {data}")

    def _handle_entry_fill(self, market: str, order_data: Dict[str, Any]):
        pending_pos = self.position_manager.get_position(market)
        if not pending_pos or not pending_pos.status.startswith('pending_'):
            logger.error(f"Received an entry fill for {market} but found no pending position. Ignoring.")
            return

        # --- CHANGE: Increment counter and get reason/emoji ---
        self.trade_counter += 1
        current_trade_num = self.trade_counter
        reason = pending_pos.entry_reason
        emoji = self.reason_emojis.get(reason, '')
        reason_str = f"{emoji} {reason} {emoji}" if emoji else reason

        filled_price = order_data['price']
        filled_quantity = order_data['quantity']
        is_short = (pending_pos.status == 'pending_short')

        # --- CHANGE: Updated log message ---
        logger.info(f"[Trade #{current_trade_num}] ✅ [ENTRY] {'SHORT' if is_short else 'LONG'} entry for {market} filled by {reason_str}. Price: {filled_price:.4f}, Size: {filled_quantity:.8f}")

        self.position_manager.open_position(
            market=market,
            entry_order_id=order_data['order_id'],
            filled_price=filled_price,
            filled_quantity=filled_quantity,
            is_short=is_short,
            atr_at_entry=pending_pos.atr_at_entry,
            initial_stop_price=pending_pos.initial_stop_price,
            entry_time=datetime.now(timezone.utc).isoformat()
        )

        filled_pos = self.position_manager.get_position(market)
        # --- CHANGE: Store the trade number in the position state ---
        filled_pos.log_trade_num = current_trade_num

        self._place_initial_exit_orders(market, filled_price)

    def _handle_exit_fill(self, market: str, order_data: Dict[str, Any], is_stop_loss: bool):
        """Handles the logic for a filled protective order (SL or TP)."""
        exit_reason = "Stop Loss hit" if is_stop_loss else "Take Profit hit"
        logger.warning(f"❌ {exit_reason.upper()} for {market} was hit at {order_data['price']}.")

        pos_before_exit = self.position_manager.get_position(market)
        if not pos_before_exit: return

         # Call the new logging function with the correct parameters
        self._log_trade_execution(
            position_before_exit=pos_before_exit,
            exit_price=order_data['price'],
            closing_size=order_data['quantity'],
            execution_id=order_data['order_id'],
            exit_reason=exit_reason
        )

        self.position_manager.close_position(market)

    def execute_exit(self, market: str, reason: str) -> float:
        """
        Fully exits a position due to a signal or other logic, cancelling all protective
        orders and placing a final market order to ensure closure.
        """
        pos = self.position_manager.get_position(market)
        if not pos or pos.status not in ['in_long', 'in_short']:
            return 0.0

        trade_num = pos.log_trade_num
        # --- MODIFIED LOG ---
        logger.warning(f"🔶 [SIGNAL EXIT] Initiating exit for {market}. Reason: {reason}. Size: {pos.position_size:.8f}")

        event_logger.info("Signal exit initiated", extra={
            'event_type': 'FINAL_EXIT_SIGNAL', 'trade_id': pos.trade_id,
            'market': market, 'status': 'out', 'current_size': 0.0,
            'details': f"Exiting position due to strategy signal: {reason}"
        })

        orders_to_cancel = [str(order_id) for oco_set in pos.oco_sets for order_id in (oco_set['stop_loss_id'], oco_set['take_profit_id'])]
        for order_id in set(orders_to_cancel):
            if order_id: self.api.cancel_order(order_id, market)

        avg_fill_price = 0.0
        api_market = market.replace('-', '')
        min_trade_size = self.api.market_min_qty.get(api_market, 1e-8)
        if pos.position_size > min_trade_size:
            order_type = "buy" if pos.status == 'in_short' else "sell"

            order_result = self.api.place_order(
                order_type=order_type, market=market, quantity=pos.position_size,
                price=0, order_subtype='market'
            )
            # FIX: The correct key in the response for a market order is 'avgPrice'.
            if order_result and float(order_result.get('avgPrice', 0.0)) > 0:
                avg_fill_price = float(order_result['avgPrice'])

                # --- PNL Calculation for Logging ---
                gross_pnl = ((avg_fill_price - pos.entry_price) * pos.position_size) if pos.status == 'in_long' else ((pos.entry_price - avg_fill_price) * pos.position_size)
                commission = (pos.entry_price * pos.position_size + avg_fill_price * pos.position_size) * (self.config.get('trading_fee_pct', 0.1) / 100)
                net_pnl = gross_pnl - commission
                pnl_icon = "🎯" if net_pnl >= 0 else "💔"

                # --- NEW LOG ---
                logger.info(f"[Trade #{trade_num}] ✅ [FINAL EXIT] Successfully market-closed {market} at avg price {avg_fill_price:.4f}. Net PnL: {pnl_icon} ${net_pnl:,.2f}")

                message = (
                    f"🔶 SIGNAL EXIT\n\n"
                    f"Market: <code>{market}</code>\n"
                    f"Trade #: <code>{trade_num}</code>\n"
                    f"Reason: <code>{reason}</code>\n"
                    f"Exit Price: <code>${avg_fill_price:,.4f}</code>\n\n"
                    f"Net PnL: <code>${net_pnl:,.2f} ({pnl_pct:+.2f}%)</code>"
                )
                self.notifier.send_message(message)
                self._log_trade_closure(pos_before_final_exit, reason)

            # --- START OF CHANGE: Handle cases where the position is already closed ---
            elif order_result and order_result.get('status') == 'NEW' and float(order_result.get('executedQty', 0.0)) == 0.0:
                logger.warning(f"[Trade #{trade_num}] ✅ [FINAL EXIT] Reconciliation exit attempted, but position was already closed on the exchange. State is now synchronized.")
                # We still log a "closure" event so we know the trade is over.
                self._log_trade_closure(pos, f"{reason} (already closed)")
            # --- END OF CHANGE ---
            else:
                logger.error(f"❌ [ERROR] Market-close order for {market} failed. State will be reset, but trade is not logged. API: {order_result}")

        self.position_manager.close_position(market)
        return avg_fill_price

    def _log_trade_closure(self, pos: Position, reason: str):
        """Logs a summary and a separator line when a live trade is fully closed."""
        trade_num = pos.log_trade_num
        if trade_num is None: return

        # For live trading, we read the log file to get the final PnL
        try:
            df = pd.read_csv(self.trade_log_file)
            trade_executions = df[df['trade_id'] == pos.trade_id]
            total_net_pnl = trade_executions['net_pnl'].sum()
        except Exception as e:
            logger.error(f"Could not read trade log to calculate final PnL for closure message: {e}")
            total_net_pnl = 0.0

        entry_reason = pos.entry_reason
        entry_emoji = self.reason_emojis.get(entry_reason, '')
        direction = "LONG" if pos.status.startswith('in_long') else "SHORT"
        pnl_icon = "🎯" if total_net_pnl >= 0 else "💔"
        reason_str = f"{entry_emoji} {entry_reason} {entry_emoji}" if entry_emoji else entry_reason

        logger.info(f"🏁 [TRADE #{trade_num} END] {pos.market} {direction} ({reason_str}) | Final PnL: {pnl_icon} ${total_net_pnl:,.2f} | Exit: {reason}")
        logger.info("-" * 80)

    def send_daily_summary(self):
        """Reads the trade log and sends a 24-hour performance summary."""
        logger.info("Generating daily performance summary...")
        if not self.trade_log_file.exists():
            self.notifier.send_message("ℹ️ <b>Daily Summary</b>\n\nNo trades were made in the last 24 hours.")
            return

        df = pd.read_csv(self.trade_log_file)
        if df.empty:
            self.notifier.send_message("ℹ️ <b>Daily Summary</b>\n\nNo trades were made in the last 24 hours.")
            return

        df['exit_time'] = pd.to_datetime(df['exit_time'])

        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=24)
        recent_trades = df[df['exit_time'] >= cutoff_time]

        if recent_trades.empty:
            self.notifier.send_message("ℹ️ <b>Daily Summary</b>\n\nNo trades were made in the last 24 hours.")
            return

        total_pnl = recent_trades['net_pnl'].sum()
        trade_ids = recent_trades['trade_id'].unique()
        num_trades = len(trade_ids)

        # Group by trade_id to correctly calculate wins and losses for trades with partial exits
        pnl_per_trade = recent_trades.groupby('trade_id')['net_pnl'].sum()
        num_wins = (pnl_per_trade > 0).sum()

        win_rate = (num_wins / num_trades) * 100 if num_trades > 0 else 0
        pnl_icon = "📈" if total_pnl >= 0 else "📉"

        date_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        message = (
            f"{pnl_icon} <b>Daily PnL Summary</b> ({date_str})\n\n"
            f"<b>Total Net PnL:</b> ${total_pnl:,.2f}\n"
            f"<b>Total Trades:</b> {num_trades}\n"
            f"<b>Wins:</b> {num_wins}\n"
            f"<b>Win Rate:</b> {win_rate:.2f}%"
        )
        self.notifier.send_message(message)

class MarketScanner:
    """Scans markets for trading opportunities.: This class no longer contains the strategy logic itself.
    Instead, it uses the StrategyLogic class to perform calculations. Its main role is now data aggregation and management."""

    def __init__(self, api: BinanceAPI, markets: List[str], strategy_logic: StrategyLogic, config: Dict[str, Any]):
        self.config = config
        self.api = api
        self.markets = markets
        self.strategy_logic = strategy_logic
        self.historical_data = {}
        self.htf_candle_interval_minutes = self.config['htf_candle_interval_minutes']
        max_indicator_window_htf = max(
            self.config['htf_ema_long_window'],
            self.config['htf_bb_window'],
            self.config['htf_rsi_window'],
            self.config['htf_atr_window'],
            self.config['htf_volume_ma_window']
        )
        max_indicator_window_ltf = max(
            self.config['ltf_rsi_window'],
            self.config['ltf_atr_window'],
            self.config['ltf_volume_ma_window']
        )
        self.raw_chart_interval_minutes = self.config['chart_interval_minutes']
        self.min_htf_candles_for_full_calculation = max_indicator_window_htf + 5
        self.min_ltf_candles_for_full_calculation = max_indicator_window_ltf + 5
        raw_candles_needed_for_htf = self.min_htf_candles_for_full_calculation * (self.htf_candle_interval_minutes // self.raw_chart_interval_minutes)
        raw_candles_needed_ltf = self.min_ltf_candles_for_full_calculation
        self.total_raw_candles_to_maintain = max(raw_candles_needed_for_htf, raw_candles_needed_ltf) * 2

        # Data storage deques are the same
        self.raw_histories: Dict[str, Deque[Dict[str, Any]]] = {m: deque(maxlen=self.total_raw_candles_to_maintain) for m in markets}
        self.htf_candles: Dict[str, Deque[Dict[str, Any]]] = {m: deque(maxlen=self.min_htf_candles_for_full_calculation * 2) for m in markets}
        self.ltf_candles: Dict[str, Deque[Dict[str, Any]]] = {m: deque(maxlen=self.min_ltf_candles_for_full_calculation * 2) for m in markets}
        self.shtf_candle_interval_minutes = self.config['shtf_candle_interval_minutes']
        max_indicator_window_shtf = self.config['shtf_ema_window']
        self.min_shtf_candles_for_full_calculation = max_indicator_window_shtf + 5
        self.shtf_candles: Dict[str, Deque[Dict[str, Any]]] = {m: deque(maxlen=self.min_shtf_candles_for_full_calculation * 2) for m in markets}

        self.building_candles: Dict[str, Dict[str, Any]] = {
            m: {'htf': None, 'ltf': None, 'shtf': None} for m in markets
        }
        self.market_data: Dict[str, Dict] = {m: {} for m in markets}

    def prime_market_data(self):
        """Fetches initial historical data to populate indicators before starting."""
        # --- START OF CHANGE (Step 5) ---
        timestamps_file = Path(self.config.get('state_file')).parent / 'run_timestamps.json'
        last_timestamps = {}
        if timestamps_file.exists():
            try:
                last_timestamps = orjson.loads(timestamps_file.read_bytes())
            except orjson.JSONDecodeError:
                logger.warning("Could not read timestamp file, performing full data prime.")
        # --- END OF CHANGE (Step 5) ---
        for market in self.markets:
            logger.info(f"Priming historical data for {market}...")
            # Fetch a sufficient number of initial candles
            chart_data = self.api.fetch_historical_candles_with_timestamps(market, self.total_raw_candles_to_maintain, self.raw_chart_interval_minutes)
            # --- START OF CHANGE (Step 5) ---
            last_ts = last_timestamps.get(market)
            if last_ts:
                start_dt = datetime.fromtimestamp(last_ts, tz=timezone.utc)
                end_dt = datetime.now(timezone.utc)
                # Fetch the data for the time the bot was offline
                logger.info(f"Last known candle for {market} is from {start_dt}. Fetching gap data...")
                gap_data = self.api.fetch_candles_by_range(market, self.raw_chart_interval_minutes, start_dt, end_dt)
                chart_data.extend(gap_data)

            # Always fetch the most recent block of candles to ensure our deques are full
            # and we have the latest data, regardless of any gap fill.
            recent_data = self.api.fetch_historical_candles_with_timestamps(market, self.total_raw_candles_to_maintain, self.raw_chart_interval_minutes)

            # Combine and de-duplicate the data
            if chart_data:
                # Create a dict from recent_data for quick lookups
                recent_data_map = {candle['timestamp']: candle for candle in recent_data}
                # Update the map with gap_data (overwriting any overlaps)
                for candle in chart_data:
                    recent_data_map[candle['timestamp']] = candle
                # Convert back to a sorted list of candles
                chart_data = sorted(recent_data_map.values(), key=lambda x: x['timestamp'])
            else:
                chart_data = recent_data
            # --- END OF CHANGE (Step 5) ---
            if not chart_data:
                logger.warning(f"Could not prime data for {market}. It will be populated by the websocket.")
                continue

            # Populate history deques
            for raw_candle in chart_data:
                self.raw_histories[market].append(raw_candle)
                self._aggregate_candle(market, raw_candle, 'htf', self.htf_candle_interval_minutes, self.htf_candles[market])
                # --- MODIFICATION: Aggregate SHTF candles during priming ---
                self._aggregate_candle(market, raw_candle, 'shtf', self.shtf_candle_interval_minutes, self.shtf_candles[market])
                self._aggregate_candle(market, raw_candle, 'ltf', self.raw_chart_interval_minutes, self.ltf_candles[market])

            # --- START OF FIX ---
            # Set the initial current_price from the last historical candle
            if self.raw_histories[market]:
                self.market_data[market]['current_price'] = self.raw_histories[market][-1]['close']
            # --- END OF FIX ---

            # Perform initial indicator calculation
            self.recalculate_market_indicators(market)
            logger.info(f"Data for {market} primed successfully.")

    def _aggregate_candle(self, market: str, raw_candle: Dict, timeframe_key: str, interval_minutes: int, target_deque: Deque):
        """Aggregates a single raw candle into a building HTF or LTF candle."""
        building_candle = self.building_candles[market][timeframe_key]

        # Calculate the timestamp for the start of the interval bucket
        interval_seconds = interval_minutes * 60
        candle_bucket_ts = (raw_candle['timestamp'] // interval_seconds) * interval_seconds

        if not building_candle:
            # First candle, so we start a new building candle
            self.building_candles[market][timeframe_key] = {
                'timestamp': candle_bucket_ts,
                'open': raw_candle['open'],
                'high': raw_candle['high'],
                'low': raw_candle['low'],
                'close': raw_candle['close'],
                'volume': raw_candle['volume']
            }
            return

        if candle_bucket_ts > building_candle['timestamp']:
            # The raw candle is in a new interval, so the building_candle is complete
            # 1. Finalize and append the completed candle to our history
            if target_deque and target_deque[-1]['timestamp'] == building_candle['timestamp']:
                target_deque[-1] = building_candle # Update if it's the same
            else:
                target_deque.append(building_candle)

            # 2. Start a new building_candle
            self.building_candles[market][timeframe_key] = {
                'timestamp': candle_bucket_ts,
                'open': raw_candle['open'],
                'high': raw_candle['high'],
                'low': raw_candle['low'],
                'close': raw_candle['close'],
                'volume': raw_candle['volume']
            }
        else:
            # This raw candle belongs to the same interval, so update the building_candle
            building_candle['high'] = max(building_candle['high'], raw_candle['high'])
            building_candle['low'] = min(building_candle['low'], raw_candle['low'])
            building_candle['close'] = raw_candle['close']
            building_candle['volume'] += raw_candle['volume']

    def process_new_candle(self, market: str, candle_data: Dict):
        """Efficiently processes a single new candle from a WebSocket stream."""
        logger.debug(f"Trader is processing a new candle for {market}...")

        # --- CHANGE 1: Call the dedicated parsing function ---
        # Replace the inline dictionary creation with a call to your new method.
        parsed_candle = self.parse_api_candle(candle_data)

        # All subsequent logic remains the same, but now uses `parsed_candle`
        last_ts = self.raw_histories[market][-1]['timestamp'] if self.raw_histories[market] else 0
        if parsed_candle['timestamp'] > last_ts:
            self.raw_histories[market].append(parsed_candle)
        elif parsed_candle['timestamp'] == last_ts:
            self.raw_histories[market][-1] = parsed_candle
        else:
            return # Ignore out-of-order candle

        # Update market_data with everything
        self.market_data[market].update({
            'current_price': parsed_candle['close'],
            'timestamp': datetime.now(timezone.utc)
        })

        # The rest of your logic uses the clean `parsed_candle` dictionary
        self._aggregate_candle(market, parsed_candle, 'htf', self.htf_candle_interval_minutes, self.htf_candles[market])
        self._aggregate_candle(market, parsed_candle, 'shtf', self.shtf_candle_interval_minutes, self.shtf_candles[market])
        self._aggregate_candle(market, parsed_candle, 'ltf', self.raw_chart_interval_minutes, self.ltf_candles[market])
        self.recalculate_market_indicators(market)
        logger.debug(f"Processed new candle for {market}. New price: {parsed_candle['close']}")

    def recalculate_market_indicators(self, market: str):
        """Recalculates indicators for a market using the StrategyLogic class."""
        htf_df = self.strategy_logic.calculate_indicators(pd.DataFrame(list(self.htf_candles[market])), "HTF_")
        ltf_df = self.strategy_logic.calculate_indicators(pd.DataFrame(list(self.ltf_candles[market])), "LTF_")
        # --- MODIFICATION: Calculate SHTF indicators ---
        shtf_df = self.strategy_logic.calculate_indicators(pd.DataFrame(list(self.shtf_candles[market])), "SHTF_")
        self.market_data[market]['htf_indicators_df'] = htf_df
        self.market_data[market]['ltf_indicators_df'] = ltf_df
        self.market_data[market]['shtf_indicators_df'] = shtf_df

    def scan_for_opportunities(self, position_manager: MultiMarketPositionManager) -> Dict[str, str]:
        """Scan all markets for trading opportunities. MODIFIED: Passes entry_reason to logic."""
        opportunities = {}
        for market in self.markets:
            htf_df = self.market_data[market].get('htf_indicators_df')
            ltf_df = self.market_data[market].get('ltf_indicators_df')
            # --- MODIFICATION: Get SHTF indicators and pass to signal generator ---
            shtf_df = self.market_data[market].get('shtf_indicators_df')

            if htf_df is None or htf_df.empty or ltf_df is None or ltf_df.empty:
                opportunities[market] = "HOLD"
                continue

            position = position_manager.positions[market]
            pos_status = position.status
            entry_reason = position.entry_reason # Get the reason from the position object

            signal = self.strategy_logic.generate_signal(htf_df, ltf_df, shtf_df, pos_status, entry_reason)

            opportunities[market] = signal

        return opportunities

    @staticmethod
    def parse_api_candle(raw_candle: dict) -> dict:
        """
        Parses the raw kline dictionary from the Binance API websocket stream,
        converting string values for price/volume to floats and timestamps to ints.

        Args:
            raw_candle (dict): The dictionary from the 'k' field of the API message.

        Returns:
            dict: A clean dictionary with correct data types and readable keys.
        """
        # The structure of raw_candle is based on the logs - Raw WebSocket message received: {"result":null,"id":1}].
        parsed = {
            'timestamp': int(raw_candle['t']) // 1000,
            'start_time': int(raw_candle['t']),
            'close_time': int(raw_candle['T']),
            'symbol': str(raw_candle['s']),
            'interval': str(raw_candle['i']),
            'open': float(raw_candle['o']),
            'close': float(raw_candle['c']),
            'high': float(raw_candle['h']),
            'low': float(raw_candle['l']),
            'volume': float(raw_candle['v']),
            'quote_volume': float(raw_candle['q']),
            'trade_count': int(raw_candle['n']),
            'is_closed': bool(raw_candle['x'])
        }
        return parsed
