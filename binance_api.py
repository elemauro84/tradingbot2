# In src/api/binance_api.py

import time
import logging
import sys
import json
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
from binance.um_futures import UMFutures
from binance.error import ClientError
from binance.spot import Spot
from tenacity import retry, wait_fixed, stop_after_attempt, retry_if_exception_type
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

def is_retryable_error(exception: BaseException) -> bool:
    """
    Determines if an exception is something we should retry.
    We only want to retry on server errors (5xx) or specific rate limit errors (418, 429).
    We do NOT want to retry on client-side errors like invalid parameters (400).
    """
    if not isinstance(exception, ClientError):
        return False # Don't retry non-Binance errors

    # HTTP 418 is used as a specific "you are banned" error code by Binance
    # HTTP 429 means you are being rate-limited
    if exception.status_code in [418, 429]:
        logger.warning(f"Rate limit error encountered (HTTP {exception.status_code}). Retrying after a longer wait.")
        return True

    # Retry on all server-side errors (5xx)
    if exception.status_code >= 500:
        logger.warning(f"Server-side error encountered (HTTP {exception.status_code}). Retrying.")
        return True

    # For any other client error (e.g., 400 Bad Request), do not retry.
    logger.error(f"Unretryable client error (HTTP {exception.status_code}): {exception.error_message}")
    return False

def wait_for_retry(retry_state) -> int:
    """
    Custom wait function that waits longer for rate limit errors.
    """
    exception = retry_state.outcome.exception()
    if isinstance(exception, ClientError) and exception.status_code in [418, 429]:
        # Wait a full minute if we've been rate-limited.
        return 60
    else:
        # For other retryable errors, wait 5 seconds.
        return 5

# The new, smarter decorator that will be applied to all API calls.
api_retry_decorator = retry(
    wait=wait_for_retry,
    stop=stop_after_attempt(5), # Increased attempts to handle longer waits
    retry=retry_if_exception_type(ClientError) # Using the simpler retry condition for broader compatibility
)
# --- END OF CHANGE ---

class BinanceAPI:
    """
    Binance API client refactored for the official binance-connector-python library
    and for FUTURES trading.
    """
    def __init__(self, api_key: str, private_key_path: str, config: Dict[str, Any]):
        """
        Initializes the API client.
        """
        # --- Step 1: Set up basic attributes ---
        self.config = config
        self.api_key = api_key
        self.private_key_content = None
        self.use_margin = self.config.get('use_margin', False)
        self.max_leverage = self.config.get('max_leverage', 1.0)
        self.client = None # Initialize client as None

        # --- Step 2: Read the private key from file ---
        if private_key_path:
            try:
                with open(private_key_path, "r") as f:
                    self.private_key_content = f.read()
            except Exception as e:
                logger.critical(f"❌ Failed to read private key file: {e}. Exiting.")
                sys.exit(1)

        # --- Step 3: CREATE THE CLIENT OBJECT ---
        if self.use_margin:
            # Logic for Spot/Margin client
            base_url = "https://testnet.binance.vision" if self.config.get('use_testnet', False) else "https://api.binance.com"
            self.client = Spot(api_key=self.api_key, private_key=self.private_key_content, base_url=base_url)
        else:
            # Logic for Futures client
            base_url = "https://testnet.binancefuture.com" if self.config.get('use_testnet', False) else "https://fapi.binance.com"
            self.client = UMFutures(key=self.api_key, private_key=self.private_key_content, base_url=base_url)
        # Fetch and parse exchange rules on initialization
        self.exchange_info = self._fetch_exchange_info()
        self.market_precision = self._get_market_precision()
        self.price_precision = self._get_market_price_precision()
        self.market_min_notional = self._get_market_min_notional()
        self.market_min_qty = self._get_market_min_qty()
        # --- Step 4: NOW that self.client exists, call methods that use it ---
        self._quote_currencies = self._fetch_all_quote_currencies()
        self.interval_map = {'1': '1m', '3': '3m', '5': '5m', '15': '15m', '30': '30m', '60': '1h', '120': '2h', '240': '4h'}

    def _fetch_all_quote_currencies(self) -> List[str]:
        """Extracts unique quote currencies from the stored exchange info."""
        logger.info("Fetching all available Futures quote currencies from Binance...")
        # --- CHANGE: Method call is now client.exchange_info() ---
        exchange_info = self.client.exchange_info()
        symbols = exchange_info.get('symbols', [])
        quote_assets = {s['quoteAsset'] for s in symbols}
        sorted_quotes = sorted(list(quote_assets), key=len, reverse=True)
        logger.info(f"Found {len(sorted_quotes)} unique quote currencies.")
        return sorted_quotes

    @api_retry_decorator
    def get_open_orders_for_market(self, market: str) -> List[Dict[str, Any]]:
        """
        Reliably fetches all open orders for a specific market by bypassing the
        problematic high-level library function.
        """
        api_market = market.replace('-', '')
        try:
            # Use the lower-level sign_request to call the documented GET endpoint.
            # This is the most stable way to get open orders for a symbol.
            payload = {'symbol': api_market}
            open_orders = self.client.sign_request("GET", "/fapi/v1/openOrders", payload)
            return open_orders
        except Exception as e:
            logger.error(f"Could not fetch open orders for {market} using direct API call: {e}")
            # Return an empty list on failure to prevent crashes downstream.
            return []

    @api_retry_decorator
    def _fetch_exchange_info(self) -> List[Dict]:
        """Fetches and returns the full exchange info."""
        logger.info("Fetching exchange information from Binance...")
        return self.client.exchange_info().get('symbols', [])

    def _get_market_precision(self) -> Dict[str, int]:
        """Extracts the quantity precision for each market from stored exchange info."""
        precision_map = {}
        for symbol in self.exchange_info:
            precision_map[symbol['symbol']] = symbol['quantityPrecision']
        return precision_map

    def _get_market_min_notional(self) -> Dict[str, float]:
        """Extracts the minimum notional value for each market."""
        min_notional_map = {}
        for symbol in self.exchange_info:
            for f in symbol.get('filters', []):
                if f.get('filterType') == 'MIN_NOTIONAL':
                    min_notional_map[symbol['symbol']] = float(f.get('notional', '5.0'))
                    break
        return min_notional_map

    def parse_market_currencies(self, market: str) -> Tuple[str, str]:
        market_no_hyphen = market.replace('-', '')
        for quote in self._quote_currencies:
            if market_no_hyphen.endswith(quote):
                return market_no_hyphen[:-len(quote)], quote
        logger.warning(f"Could not definitively parse market {market}, using fallback logic.")
        return market_no_hyphen[:-4], market_no_hyphen[-4:]

    def _get_market_min_qty(self) -> Dict[str, float]:
        """Extracts the minimum order quantity (minQty) for each market."""
        min_qty_map = {}
        for symbol in self.exchange_info:
            for f in symbol.get('filters', []):
                if f.get('filterType') == 'LOT_SIZE':
                    min_qty_map[symbol['symbol']] = float(f.get('minQty', '0.0'))
                    break
        return min_qty_map

    @api_retry_decorator
    def fetch_historical_candles_with_timestamps(self, market: str, limit: int, interval_minutes: int) -> List[Dict]:
        """Fetches a list of the most recent klines for a futures market."""
        api_market = market.replace('-', '')
        interval_str = self.interval_map.get(str(interval_minutes), f"{interval_minutes}m")

        # --- CHANGE: Method call is now client.klines() and requires millisecond timestamps ---
        end_time = int(datetime.utcnow().timestamp() * 1000)
        start_time = end_time - (limit * interval_minutes * 60 * 1000)

        klines = self.client.klines(api_market, interval_str, startTime=start_time, endTime=end_time, limit=limit)

        return [{
            "timestamp": k[0] // 1000, "open": float(k[1]), "high": float(k[2]),
            "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])
        } for k in klines]

    @api_retry_decorator
    def get_balance(self, asset: str) -> float:
        """Gets the available balance for a single asset in the Futures wallet."""
        # --- CHANGE: Method call is now client.balance() ---
        balances = self.client.balance()
        for item in balances:
            if item['asset'] == asset:
                return float(item['availableBalance'])
        return 0.0

    @api_retry_decorator
    def place_order(self, order_type: str, market: str, quantity: float, price: float = 0, order_subtype: str = 'market', newClientOrderId: str = None) -> Optional[Dict]:
        """
        Places an order on the Futures exchange.
        Handles both MARKET and LIMIT orders and accepts a custom client order ID.
        """
        api_market = market.replace('-', '')

        params = {
            "symbol": api_market,
            "side": "BUY" if order_type == 'buy' else "SELL",
            "quantity": quantity
        }

        if newClientOrderId:
            params["newClientOrderId"] = newClientOrderId

        if order_subtype.upper() == 'LIMIT':
            if price <= 0:
                logger.error("Limit price must be greater than zero for a LIMIT order.")
                return None
            params["type"] = "LIMIT"
            params["price"] = price
            params["timeInForce"] = "GTC"
        elif order_subtype.upper() == 'MARKET':
            params["type"] = "MARKET"
        else:
            logger.error(f"Unsupported order subtype: {order_subtype}")
            return None

        try:
            logger.debug(f"Placing order with params: {params}")
            order_result = self.client.new_order(**params)
            return order_result
        except ClientError as e:
            logger.error(
                f"Failed to place order for {market}. "
                f"Status: {e.status_code}, Code: {e.error_code}, Msg: {e.error_message}"
            )
            return None

    def _get_market_price_precision(self) -> Dict[str, int]:
        """Extracts the price precision for each market from stored exchange info."""
        precision_map = {}
        for symbol in self.exchange_info:
            for f in symbol.get('filters', []):
                if f.get('filterType') == 'PRICE_FILTER':
                    # tickSize is something like "0.01", we need to count the decimals.
                    tick_size = f.get('tickSize').rstrip('0')
                    if '.' in tick_size:
                        precision_map[symbol['symbol']] = len(tick_size.split('.')[1])
                    else:
                        precision_map[symbol['symbol']] = 0
                    break
        return precision_map

    @api_retry_decorator
    def place_oco_order(self, market: str, side: str, quantity: float, price: float, stop_price: float, stop_limit_price: float) -> Optional[Dict[str, Any]]:
        """
        Simulates OCO by placing a batch of one TP and one SL order for Futures.
        This version correctly formats ALL numeric parameters to the required precision.
        """
        api_market = market.replace('-', '')

        # --- START OF FINAL FIX: Format ALL numeric parameters ---
        try:
            qty_precision = self.market_precision.get(api_market)
            prc_precision = self.price_precision.get(api_market)

            if qty_precision is None or prc_precision is None:
                logger.error(f"Could not find required precision for market {api_market}. Cannot place OCO order.")
                return None

            # Format all numbers as strings with the exact number of decimal places required by the exchange.
            formatted_quantity = f"{quantity:.{qty_precision}f}"
            formatted_price = f"{price:.{prc_precision}f}"
            formatted_stop_price = f"{stop_price:.{prc_precision}f}"

        except Exception as e:
            logger.error(f"Error formatting parameters for OCO order: {e}")
            return None

        params = [
            {'symbol': api_market, 'side': side, 'quantity': formatted_quantity, 'type': 'TAKE_PROFIT_MARKET', 'stopPrice': formatted_price, 'reduceOnly': 'true'},
            {'symbol': api_market, 'side': side, 'quantity': formatted_quantity, 'type': 'STOP_MARKET', 'stopPrice': formatted_stop_price, 'reduceOnly': 'true'}
        ]
        # --- END OF FINAL FIX ---

        logger.debug(f"Placing Futures Batch Order (OCO simulation) with params: {params}")
        try:
            # We now use the low-level sign_request to bypass library issues, sending a perfectly formatted payload.
            payload = {"batchOrders": json.dumps(params)}
            batch_response = self.client.sign_request("POST", "/fapi/v1/batchOrders", payload)
        except Exception as e:
            logger.error(f"Failed to place OCO batch order due to an unexpected error: {e}")
            return None

        if not isinstance(batch_response, list):
            logger.error(f"Failed to place full OCO batch order. Invalid response format: {batch_response}")
            return None

        tp_order = next((o for o in batch_response if o.get('type') == 'TAKE_PROFIT_MARKET'), None)
        sl_order = next((o for o in batch_response if o.get('type') == 'STOP_MARKET'), None)

        if not tp_order or not sl_order or 'orderId' not in tp_order or 'orderId' not in sl_order:
            logger.error(f"Failed to place full OCO batch order. Response: {batch_response}")
            if tp_order and 'orderId' in tp_order: self.cancel_order(tp_order['orderId'], market)
            if sl_order and 'orderId' in sl_order: self.cancel_order(sl_order['orderId'], market)
            return None

        return {'take_profit_id': str(tp_order['orderId']), 'stop_loss_id': str(sl_order['orderId'])}

    @api_retry_decorator
    def cancel_order(self, order_id: str, market: str) -> bool:
        """Cancels an existing futures order."""
        api_market = market.replace('-', '')
        try:
            # --- CHANGE: Method call is now client.cancel_order() ---
            self.client.cancel_order(symbol=api_market, orderId=order_id)
            logger.info(f"✅ Successfully sent cancellation for futures order {order_id}.")
            return True
        except ClientError as e:
            # Error code for "Unknown order" might be different, check docs if issues arise
            if e.error_code == -2011:
                logger.warning(f"Futures order {order_id} already cancelled or filled. Treating as success.")
                return True
            raise

    @api_retry_decorator
    def get_max_position_size_in_usdt(self, leverage: float, is_short: bool = False) -> float:
        """Calculates max position size in USDT based on Futures account available balance."""
        available_balance = self.get_balance('USDT')
        if available_balance <= 0: return 0.0
        max_position_value_usdt = available_balance * leverage
        logger.info(f"Max affordable position size calculated: ${max_position_value_usdt:,.2f} USDT")
        return max_position_value_usdt

    def test_api_connection(self) -> bool:
        """Tests the connection to the Binance API (Futures endpoint)."""
        try:
            # --- CHANGE: Method call is now client.time() ---
            self.client.time()
            logger.info("✅ Binance Futures API connection successful.")
            return True
        except Exception as e:
            logger.error(f"❌ Binance Futures API connection test failed: {e}")
            return False

    @api_retry_decorator
    def renew_listen_key(self, listen_key: str) -> bool:
        try:
            self.client.renew_listen_key(listenKey=listen_key)
            logger.info("Successfully renewed listenKey.")
            return True
        except ClientError as e:
            if e.error_code == -1125:
                 logger.error(f"ListenKey '{listen_key[:10]}...' is invalid or has expired.")
                 return False
            logger.error(f"Failed to renew listenKey: {e}")
            raise

    def fetch_candles_by_range(self, market: str, interval_minutes: int, start_dt: datetime, end_dt: datetime) -> List[Dict]:
        """
        Fetches all historical klines for a market in a given date range.
        Handles API pagination (1000 candle limit) by fetching in chunks.
        """
        api_market = market.replace('-', '')
        interval_str = self.interval_map.get(str(interval_minutes), f"{interval_minutes}m")

        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)

        all_klines = []
        fetch_start_ms = start_ms

        logger.info(f"Fetching historical candle gap for {market} from {start_dt} to {end_dt}...")

        while True:
            # The API is exclusive of endTime, so we fetch up to end_ms
            klines = self.client.klines(
                api_market,
                interval_str,
                startTime=fetch_start_ms,
                endTime=end_ms,
                limit=1000 # Max limit
            )

            if not klines:
                break # No more data in the range

            all_klines.extend(klines)

            # The next fetch should start right after the last candle we received
            last_kline_ts = klines[-1][0]
            fetch_start_ms = last_kline_ts + 1

            if fetch_start_ms >= end_ms:
                break # We've fetched up to or past our desired end time

        logger.info(f"Fetched a total of {len(all_klines)} candles for the period.")

        # Format the data just like the original method
        return [{
            "timestamp": k[0] // 1000, "open": float(k[1]), "high": float(k[2]),
            "low": float(k[3]), "close": float(k[4]), "volume": float(k[5])
        } for k in all_klines]

    @api_retry_decorator
    def get_api_permissions(self) -> Dict[str, bool]:
        """
        Checks the permissions of the current API key for the entire account.
        This MUST be called using the Spot client, as it's a SAPI endpoint.
        """
        # Create a temporary Spot client to access the correct SAPI endpoint
        # We assume the main client is UMFutures, and use its credentials
        temp_spot_client = Spot(api_key=self.api_key, private_key=self.private_key_content)
        info = temp_spot_client.api_trading_status()
        # --- START OF FINAL FIX ---
        # The correct key to check is 'isLocked'. Trading is enabled if 'isLocked' is False.
        permissions_data = info.get('data', {})
        # We default to a locked state (True) if the key is missing for safety.
        is_locked = permissions_data.get('isLocked', True)
        is_trading_enabled = is_locked is False

        return {"can_trade": is_trading_enabled, "can_read_info": True}
        # --- END OF FINAL FIX ---

    @api_retry_decorator
    def get_position_info(self, market: str) -> List[Dict[str, Any]]:
        """
        Fetches position risk information for a specific futures market.
        CORRECTED to use the get_position_risk endpoint.
        """
        api_market = market.replace('-', '')
        # This is the correct method to get position details including leverage and margin type.
        return self.client.get_position_risk(symbol=api_market)

    @api_retry_decorator
    def get_account_details(self) -> Optional[Dict]:
        account_details = self.client.account()
        return {
            "total_wallet_balance": float(account_details.get('totalWalletBalance', 0.0)),
            "assets": account_details.get('assets', [])
        }

    @api_retry_decorator
    def get_order_status(self, client_order_id: str, market: str) -> Optional[Dict]:
        """Fetches the status of a single order by its Client Order ID."""
        api_market = market.replace('-', '')
        try:
            # The correct method is query_order, and the parameter for our custom ID
            # is 'origClientOrderId'. This is the fix.
            return self.client.query_order(symbol=api_market, origClientOrderId=client_order_id)
        except ClientError as e:
            logger.error(f"Could not get status for order with Client ID {client_order_id} on {market}: {e}")
            return None

    @api_retry_decorator
    def get_position_risk_info(self, market: str) -> List[Dict[str, Any]]:
        """
        Fetches position risk information for a specific market.
        This is the correct endpoint to get the current positionAmt.
        """
        api_market = market.replace('-', '')
        return self.client.get_position_risk(symbol=api_market)
