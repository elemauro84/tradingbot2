# In src/live_trader.py

import os
import sys
import logging
import time
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import orjson
import pandas as pd
from src.shared_utils import load_config, setup_loggers, NotificationManager
from src.api.binance_api import BinanceAPI
from src.logic.trading_logic import StrategyLogic
from src.state.position_manager import MultiMarketPositionManager
from src.trading.trader import MultiMarketTrader, MarketScanner
from binance.websocket.um_futures.websocket_client import UMFuturesWebsocketClient

try:
    config = load_config("config.ini")
    setup_loggers(config)
except SystemExit as e:
    sys.exit(e.code)

logger = logging.getLogger(__name__)
log = logging.getLogger(__name__)
raw_ws_logger = logging.getLogger('raw_websocket_messages')

def main():
    # --- START OF ADDITION ---
    # Setup to parse command-line arguments for manual trading
    parser = argparse.ArgumentParser(description="Binance Trading Bot")
    parser.add_argument('--trade', type=str, choices=['BUY', 'SELL'], help='Initiate a manual trade (BUY or SELL).')
    parser.add_argument('--market', type=str, help='The market to trade (e.g., SOL-USDT).')
    parser.add_argument('--size', type=float, help='The position size for the manual trade.')
    args = parser.parse_args()
    # --- END OF ADDITION ---
    logger.info("======================================================")
    logger.info("  STARTING LIVE TRADING BOT (Official Connector)  ")
    logger.info("======================================================")

    # Instantiate notifier early to catch startup and fatal errors
    notifier = NotificationManager(config)

    # --- START OF CHANGE ---
    api_key = os.getenv("BINANCE_API_KEY")
    private_key_path = os.getenv("BINANCE_PRIVATE_KEY_PATH")

    if not api_key or not private_key_path:
        logger.critical("❌ API key or private key path not set. Please set BINANCE_API_KEY and BINANCE_PRIVATE_KEY_PATH environment variables. Exiting.")
        sys.exit(1)
    # --- END OF CHANGE ---


    while True:
        ws_client = None
        try:
            logger.info("Attempting to establish API and WebSocket connections...")
            api = BinanceAPI(api_key, private_key_path, config)
            if not api.test_api_connection():
                logger.error("API connection test failed! Retrying in 30 seconds...")
                time.sleep(30)
                continue

            strategy_logic = StrategyLogic(config)
            pos_manager = MultiMarketPositionManager(config['markets'], config['state_file'], config)
            scanner = MarketScanner(api, config['markets'], strategy_logic, config)
            # Pass the notifier instance to the trader
            trader = MultiMarketTrader(api, pos_manager, scanner, config, notifier)

            logger.info("Priming market data before starting websocket...")
            scanner.prime_market_data()
            logger.info("Market data priming complete.")

            logger.info("--- Performing initial state reconciliation on startup ---")
            trader.reconcile_open_orders()

            # --- START OF ADDITION ---
            # Perform and report pre-flight checks
            trader.perform_startup_checks_and_notify()
            # --- END OF ADDITION ---
            # --- START OF ADDITION ---
            def execute_manual_trade(market, direction, size):
                """A helper function to build and execute a manual trade."""
                logger.info(f"--- INITIATING MANUAL TRADE: {direction} {size} {market} ---")

                # We need to gather some basic data to simulate a signal
                market_data = scanner.market_data.get(market)
                if not market_data or market_data.get('htf_indicators_df', pd.DataFrame()).empty:
                    logger.error(f"Cannot place manual trade. Market data for {market} is not ready.")
                    return

                htf_df = market_data['htf_indicators_df']
                latest_htf = htf_df.iloc[-1]
                current_price = market_data['current_price']

                if pd.isna(latest_htf['atr']):
                    logger.error("Cannot place manual trade. ATR is not available.")
                    return

                # Build a 'command' dictionary similar to what the strategy logic would create
                is_short = (direction == 'SELL')
                status_for_stops = 'in_short' if is_short else 'in_long'

                # Use the risk manager to calculate a sensible stop loss
                initial_stop_price, _ = trader.risk_manager.calculate_initial_stops(
                    current_price, latest_htf['atr'], status_for_stops
                )

                command = {
                    "action": "ENTER_SHORT" if is_short else "ENTER_LONG",
                    "size": size,
                    "stop_price": initial_stop_price,
                    "atr_at_entry": latest_htf['atr'],
                    "adx_at_entry": latest_htf.get('adx', 0),
                    "reason": "manual_test_trade",
                    "stop_loss_anchor_price": market_data.get('ltf_indicators_df', pd.DataFrame()).iloc[-1]['low' if not is_short else 'high']
                }

                # Execute the entry
                trader.execute_entry(market, command, market_data)

            # --- END OF ADDITION ---
            # State for managing websocket health and data gap-filling
            shared_state = {
                'last_message_time': datetime.now(timezone.utc),
                'last_kline_timestamps': {}
            }
            timestamps_file = Path(config.get('state_file')).parent / 'run_timestamps.json'
            last_timestamp_save_time = datetime.now(timezone.utc)

            # Timers for periodic background tasks
            last_reconciliation_time = datetime.now(timezone.utc)
            reconciliation_interval_minutes = 15
            last_keep_alive_time = datetime.now(timezone.utc)
            keep_alive_interval_minutes = 30
            # Set timer to send the first summary soon after startup, then every 24h
            last_heartbeat_time = datetime.now(timezone.utc) - timedelta(hours=2) # Send first heartbeat soon after start
            heartbeat_interval_hours = 2

            try:
                raw_ws_log_path = Path('logs/websocket_raw.log')
                raw_ws_log_path.parent.mkdir(parents=True, exist_ok=True)
                # Create a simple file handler that just logs the message
                raw_handler = logging.FileHandler(raw_ws_log_path, mode='a')
                raw_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))

                # Configure the logger
                raw_ws_logger.setLevel(logging.DEBUG)
                raw_ws_logger.addHandler(raw_handler)
                raw_ws_logger.propagate = False # Prevent double-logging to the main log
                logger.info(f"Raw WebSocket message logging configured to: {raw_ws_log_path}")
            except Exception as e:
                logger.error(f"Could not set up raw websocket logger: {e}")
            # --- END: Add this block ---

            def handle_message(ws_client, message):
                """
                A single callback to handle all websocket messages.
                This version is hardened to handle messages arriving as strings or dicts
                and correctly processes all kline formats.
                """
                shared_state['last_message_time'] = datetime.now(timezone.utc)

                # --- START OF ROBUSTNESS FIX ---
                raw_ws_logger.debug(f"Received message of type: {type(message)}")

                msg_dict = None
                if isinstance(message, dict):
                    msg_dict = message
                elif isinstance(message, (str, bytes)):
                    try:
                        msg_dict = orjson.loads(message)
                    except orjson.JSONDecodeError:
                        raw_ws_logger.error(f"Could not decode non-dict message: {message}")
                        return
                else:
                    raw_ws_logger.warning(f"Ignoring message of unhandled type: {type(message)}")
                    return

                raw_ws_logger.debug(orjson.dumps(msg_dict))
                # --- END OF ROBUSTNESS FIX ---

                # --- START OF UNIFIED LOGIC ---
                # 1. Handle Order Updates first, as they are distinct
                if msg_dict.get('e') == 'ORDER_TRADE_UPDATE':
                    order_data = msg_dict.get('o', {})
                    market_symbol = order_data.get('s')
                    order_status = order_data.get('X')

                    if not market_symbol: return
                    market = next((m for m in config['markets'] if m.replace('-', '') == market_symbol), None)
                    if not market: return

                    pos = pos_manager.get_position(market)
                    if not pos or not pos.status.startswith('pending_'): return

                    client_order_id_from_msg = order_data.get('c')
                    if pos.active_entry_order_id != client_order_id_from_msg: return

                    if order_status == 'FILLED':
                        avg_price = float(order_data.get('ap', 0.0))
                        last_price = float(order_data.get('L', 0.0))
                        final_price = avg_price if avg_price > 0 else last_price

                        if final_price <= 0:
                            logger.error(f"WebSocket fill message for {market} has an invalid price. Cannot process fill. Data: {order_data}")
                            return

                        fill_details = {
                            'order_id': str(order_data.get('i')),
                            'price': final_price,
                            'quantity': float(order_data.get('z'))
                        }
                        logger.info(f"WebSocket detected FINAL FILL for order {fill_details['order_id']} on {market}.")
                        trader._handle_entry_fill(market, fill_details)
                    return # Exit after handling the order update

                # 2. Handle Kline (Candle) Data
                candle_data = None
                # Check for multi-stream format (has 'stream' and 'data' keys)
                if 'stream' in msg_dict and '@kline' in msg_dict['stream']:
                    candle_data = msg_dict.get('data', {}).get('k')
                # Check for single-stream format (has 'e': 'kline' at the top level)
                elif msg_dict.get('e') == 'kline':
                    candle_data = msg_dict.get('k')

                # 3. If a candle was found and is closed, process it
                if candle_data and candle_data.get('x'): # 'x': true means candle is closed
                    logger.debug(f"Processing closed candle for {candle_data.get('s')}: {candle_data}")
                    market_symbol = candle_data.get('s')
                    matched_market = next((m for m in config['markets'] if m.replace('-', '') == market_symbol), None)
                    if matched_market:
                        shared_state['last_kline_timestamps'][matched_market] = candle_data.get('t') // 1000
                        scanner.process_new_candle(matched_market, candle_data)
                        trader.process_signals()
                # --- END OF UNIFIED LOGIC ---

            logger.info("Initializing WebSocket client...")
            # --- REMOVE THE IF/ELSE AND REPLACE WITH THIS ---
            # We are now Futures-only
            ws_client = UMFuturesWebsocketClient(on_message=handle_message)
            response = api.client.new_listen_key()
            listen_key = response['listenKey']
            # --- END OF REPLACEMENT ---

            interval_str = api.interval_map.get(str(config['chart_interval_minutes']), f"{config['chart_interval_minutes']}m")
            kline_streams = [f"{market.replace('-', '').lower()}@kline_{interval_str}" for market in config['markets']]
            ws_client.subscribe(stream=kline_streams)
            logger.info(f"Subscribed to kline streams: {kline_streams}")


            ws_client.user_data(listen_key=listen_key, id=1)
            logger.info("Subscribed to FUTURES userData stream.")

            # Send startup notification via Telegram
            try:
                startup_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S %Z')
                markets_str = ", ".join(config.get('markets', []))
                message = (
                    f"✅ <b>Trading Bot Online</b>\n\n"
                    f"Monitoring markets: <b>{markets_str}</b>\n"
                    f"Startup Time: {startup_time}"
                )
                notifier.send_message(message)
            except Exception as e:
                logger.error(f"Failed to send startup notification: {e}")

            logger.info("Bot is now fully event-driven and running.")

            # --- START OF ADDITION ---
            # Check if a manual trade was requested
            if args.trade:
                if not (args.market and args.size):
                    logger.error("For a manual trade, you must provide --market and --size.")
                    sys.exit(1)

                # --- START OF CHANGE: Add a short delay ---
                logger.info("Manual trade requested. Waiting 5 seconds for bot to stabilize...")
                time.sleep(5)
                # --- END OF CHANGE ---

                # --- START OF FIX ---
                # Execute the trade
                execute_manual_trade(args.market.upper(), args.trade.upper(), args.size)

                logger.info("Manual trade order has been placed. The bot will now continue running to manage the position.")
                # We no longer exit here. The script will proceed to the main while True loop.
                # --- END OF FIX ---

            while True:
                now = datetime.now(timezone.utc)

                # 1. WebSocket Watchdog
                if now - shared_state['last_message_time'] > timedelta(minutes=5):
                    logger.warning("No WebSocket message received in 5 minutes. Reconnecting...")
                    notifier.send_message("⚠️ <b>WEBSOCKET STALE</b> ⚠️\n\nNo message received for 5 minutes. The bot is forcing a full reconnection.")
                    break

                # 2. Periodic State Reconciliation
                if now - last_reconciliation_time > timedelta(minutes=reconciliation_interval_minutes):
                    logger.info("--- Performing scheduled state reconciliation ---")
                    trader.reconcile_open_orders()
                    last_reconciliation_time = now

                 # 3. Listen Key Keep-Alive
                if now - last_keep_alive_time > timedelta(minutes=keep_alive_interval_minutes):
                    logger.info("--- Sending listenKey ping ---")
                    if listen_key and not api.renew_listen_key(listen_key):
                        logger.error("ListenKey ping failed or key is invalid. Forcing reconnect.")
                        break
                    last_keep_alive_time = now

                # --- START OF CHANGE: Add heartbeat trigger ---
                # 4. Periodic Heartbeat Summary
                if now - last_heartbeat_time >= timedelta(hours=heartbeat_interval_hours):
                    # Check ws status right before sending
                    ws_ok = (now - shared_state['last_message_time']) < timedelta(minutes=5)
                    trader.send_heartbeat_summary(ws_is_connected=ws_ok)
                    last_heartbeat_time = now
                # --- END OF CHANGE ---

                # 5. Periodically save the last known candle timestamps
                if now - last_timestamp_save_time > timedelta(minutes=1):
                    try:
                        if shared_state['last_kline_timestamps']:
                            timestamps_file.parent.mkdir(parents=True, exist_ok=True)
                            with timestamps_file.open('wb') as f:
                                f.write(orjson.dumps(shared_state['last_kline_timestamps']))
                            last_timestamp_save_time = now
                    except IOError as e:
                        logger.error(f"Could not save timestamp state file: {e}")

                time.sleep(60)

        except Exception as e:
            logger.error(f"An unhandled error occurred in the main loop: {e}", exc_info=True)
            message = (
                f"🚨 <b>FATAL ERROR & RESTART</b> 🚨\n\n"
                f"The bot crashed and will attempt to restart in 30 seconds. Please check the logs.\n\n"
                f"<b>Error:</b> {str(e)}"
            )
            notifier.send_message(message)
            time.sleep(30)

        finally:
            if ws_client:
                logger.info("Closing existing WebSocket connection...")
                ws_client.stop()

if __name__ == "__main__":
    main()
