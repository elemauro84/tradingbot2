import sys
import logging
import orjson
import os
import numpy as np
from threading import RLock
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Tuple, Set
from src.api.binance_api import BinanceAPI

logger = logging.getLogger(__name__)

@dataclass
class Position:
    """A structured way to hold information about a single market position."""
    market: str
    trade_id: Optional[str] = None
    status: str = 'out'
    entry_price: float = 0.0
    position_size: float = 0.0
    entry_time: Optional[str] = None
    atr_at_entry: float = 0.0
    adx_at_entry: float = 0.0
    initial_stop_price: float = 0.0
    trailing_stop_price: float = 0.0
    highest_price_reached: float = 0.0
    lowest_price_reached: float = float('inf')
    active_entry_order_id: Optional[str] = None
    oco_sets: List[Dict[str, Any]] = field(default_factory=list)
    take_profit_levels: List[Dict[str, float]] = field(default_factory=list)
    tp_levels_hit: Set[float] = field(default_factory=set)
    entry_reason: Optional[str] = None
    initial_size: float = 0.0
    stop_loss_anchor_price: float = 0.0
    log_trade_num: Optional[int] = None

    def to_dict(self):
        """Converts the dataclass instance to a dictionary."""
        return asdict(self)

def default_serializer(obj):
    """A custom serializer for orjson to handle special types like numpy, sets, and Path objects."""
    if isinstance(obj, (np.integer, np.int64)): return int(obj)
    if isinstance(obj, (np.floating, np.float64)): return float(obj)
    if isinstance(obj, set): return list(obj)
    if isinstance(obj, Path): return str(obj)
    raise TypeError(f"Type {type(obj)} not serializable")


class MultiMarketPositionManager:
    """
    Manages the state of all positions across multiple markets. This class is the SINGLE SOURCE OF TRUTH
    for all position data. It persists its state to a file and is thread-safe.
    """
    def __init__(self, markets: List[str], state_file: Path, bot_config: Dict):
        self.markets = markets
        self.state_file = state_file
        self.config = bot_config
        self._lock = RLock()
        self.positions: Dict[str, Position] = self._load_state()
        if not self.positions:
            self.positions = {market: Position(market=market) for market in markets}
        # --- START OF CHANGE: Ensure all configured markets exist in the state ---
        # This makes the bot robust to changes in the config.ini file.
        state_updated = False
        for market in self.markets:
            if market not in self.positions:
                logger.warning(f"Market '{market}' from config not found in state file. Creating new position entry.")
                self.positions[market] = Position(market=market)
                state_updated = True

        # If we added new markets, save the updated state immediately.
        if state_updated:
            self.save_state()
        # --- END OF CHANGE ---

    def _save_state_unlocked(self):
        """
        Saves state without acquiring a new lock. MUST be called by a method that already holds the lock.
        This version implements atomic writes to prevent file corruption.
        """
        temp_file = self.state_file.with_suffix(self.state_file.suffix + '.tmp')
        try:
            serializable_positions = {market: asdict(pos) for market, pos in self.positions.items()}
            self.state_file.parent.mkdir(parents=True, exist_ok=True)

            # 1. Write to the temporary file first.
            with temp_file.open('wb') as f:
                f.write(orjson.dumps(serializable_positions, default=default_serializer, option=orjson.OPT_INDENT_2))

            # 2. If the write is successful, atomically rename it to the final file.
            # This is much safer than writing directly to the main file.
            os.rename(temp_file, self.state_file)

        except (IOError, OSError) as e:
            logger.error(f"❌ Critical: Failed to save state to {self.state_file}: {e}")
            # If something went wrong, try to clean up the temp file if it exists
            if temp_file.exists():
                os.remove(temp_file)

    def _load_state(self) -> Dict[str, Position]:
        """Loads positions from the state file. Called only on init."""
        if not self.state_file.exists():
            logger.info("State file not found. Starting with a fresh state.")
            return {}
        try:
            file_content = self.state_file.read_bytes()
            if not file_content:
                logger.warning("State file is empty. Starting with a fresh state.")
                return {}
            loaded_data = orjson.loads(file_content)
            reconstructed_positions = {}
            for market, pos_data in loaded_data.items():

                pos_data['tp_levels_hit'] = set(pos_data.get('tp_levels_hit', []))

                # We create the Position object from the loaded data.
                reconstructed_positions[market] = Position(**pos_data)

            logger.info(f"✅ Successfully loaded previous state from {self.state_file}")
            return reconstructed_positions
        except Exception as e:
            logger.error(f"❌ An unexpected error occurred while loading state: {e}. Starting fresh.")
            return {}

    def save_state(self):
        """
        Explicitly saves the current state to the file. This method is thread-safe.
        """
        with self._lock:
            self._save_state_unlocked()
            logger.debug("Position state explicitly saved to file.")

    def get_position(self, market: str) -> Optional[Position]:
        """Safely gets a single position object."""
        with self._lock:
            return self.positions.get(market)

    def _close_position_unlocked(self, market: str):
        """Internal method to reset state without acquiring a new lock."""
        self.positions[market] = Position(market=market)
        logger.info(f"✅ STATE: Records for {market} cleared. Position is OUT.")
        self._save_state_unlocked()

    def close_position(self, market: str):
        """Public method to close a position, acquiring the lock."""
        with self._lock:
            self._close_position_unlocked(market)

    def get_active_positions(self) -> List[str]:
        with self._lock:
            return [m for m, p in self.positions.items() if p.status in ['in_long', 'in_short']]

    def can_open_position(self) -> bool:
        with self._lock:
            max_positions = self.config['max_concurrent_positions']
            active_positions = self.get_active_positions()
            return len(active_positions) < max_positions

    def update_position_management_state(self, market: str, new_tsl_price: float, new_high: float, new_low: float):
        with self._lock:
            pos = self.positions[market]
            state_changed = False
            if new_tsl_price != pos.trailing_stop_price:
                pos.trailing_stop_price = new_tsl_price
                state_changed = True
            if new_high != pos.highest_price_reached:
                pos.highest_price_reached = new_high
                state_changed = True
            if new_low != pos.lowest_price_reached:
                pos.lowest_price_reached = new_low
                state_changed = True

    def set_pending_entry(self, market: str, entry_order_id: str, quantity: float, is_short: bool, atr: float, stop_price: float, adx: float, reason: str, stop_loss_anchor_price: float = 0.0):
        with self._lock:
            pos = self.positions[market]
            pos.status = 'pending_long' if not is_short else 'pending_short'
            pos.active_entry_order_id = entry_order_id
            pos.position_size = quantity
            pos.atr_at_entry = atr
            pos.adx_at_entry = adx
            pos.initial_stop_price = stop_price
            pos.trailing_stop_price = stop_price
            pos.entry_reason = reason
            pos.stop_loss_anchor_price = stop_loss_anchor_price
            logger.info(f"⏳ STATE: Position for {market} is now {pos.status.upper()}. Awaiting fill for reason: '{reason}'.")

    def open_position(self, market: str, entry_order_id: str, filled_price: float, filled_quantity: float, is_short: bool, atr_at_entry: float, initial_stop_price: float, entry_time=None):
        with self._lock:
            pos = self.positions[market]

            # --- NEW LOGIC: Generate and assign the unique trade ID ---
            entry_time_str = entry_time or datetime.now(timezone.utc).isoformat()
            # Convert ISO 8601 string to a Unix timestamp for a simple, unique number
            timestamp_sec = int(datetime.fromisoformat(entry_time_str.replace('Z', '+00:00')).timestamp())
            pos.trade_id = f"{market}-{timestamp_sec}"
            # --- END NEW LOGIC ---

            pos.status = 'in_short' if is_short else 'in_long'
            pos.entry_price = filled_price
            pos.position_size = filled_quantity
            pos.entry_time = entry_time or datetime.now(timezone.utc).isoformat()
            pos.atr_at_entry = atr_at_entry
            pos.initial_stop_price = initial_stop_price
            pos.trailing_stop_price = initial_stop_price
            pos.highest_price_reached = filled_price
            pos.lowest_price_reached = filled_price
            pos.active_entry_order_id = None
            logger.info(f"✅ STATE: Position for {market} recorded as {pos.status.upper()}. Size: {filled_quantity:.8f}")

    def update_after_partial_exit(self, market: str, filled_qty: float, fill_price: float, executed_set: Dict) -> Position:
        """Updates position state after a partial TP hit. Thread-safe."""
        with self._lock:
            pos = self.positions[market]
            pos.position_size -= filled_qty
            pos.tp_levels_hit.add(fill_price)
            # Remove the executed set from the tracker
            # Use a list comprehension to avoid modifying list while iterating
            pos.oco_sets = [s for s in pos.oco_sets if s.get('take_profit_id') != executed_set.get('take_profit_id')]
            return pos

class BacktestPositionManager(MultiMarketPositionManager):
    """
    An in-memory version of the PositionManager for backtesting.
    It inherits all logic but overrides file I/O and threading to be faster.
    """
    def __init__(self, markets: List[str], bot_config: Dict):
        self.markets = markets
        self.config = bot_config
        self._lock = threading.Lock() # Kept for interface consistency.
        self.positions: Dict[str, Position] = {market: Position(market=market) for market in markets}

    def _save_state_unlocked(self):
        """Overrides parent method to do nothing, as there's no file to save."""
        pass

    def save_state(self):
        """Overrides parent method to do nothing."""
        pass

    def _load_state(self) -> Dict[str, Position]:
        """Overrides parent method to return a fresh state, as there's no file to load."""
        return {}

@dataclass
class MonitoredTrade:
    """A structured way to hold information about a recently closed trade being analyzed."""
    trade_id: str
    market: str
    direction: str  # 'LONG' or 'SHORT'
    exit_price: float
    exit_timestamp: float  # Unix timestamp for easy comparison
    initial_size: float
    lookahead_end_timestamp: float

    # Fields to be updated with new candle data
    post_exit_high: float = field(init=False)
    post_exit_low: float = field(init=False)
    post_exit_min_price: float = field(init=False) # For drawdown tracking
    post_exit_max_price: float = field(init=False) # For drawdown tracking
    max_mfe_bar_timestamp: float = field(init=False)

    def __post_init__(self):
        """Initialize dynamic fields based on the exit price."""
        self.post_exit_high = self.exit_price
        self.post_exit_low = self.exit_price
        self.post_exit_min_price = self.exit_price
        self.post_exit_max_price = self.exit_price
        self.max_mfe_bar_timestamp = self.exit_timestamp

class PostExitMonitor:
    """
    Manages the state of all recently closed trades that are undergoing post-exit analysis.
    This class persists its state to a file to survive restarts.
    """
    def __init__(self, bot_config: Dict[str, Any]):
        self.config = bot_config
        self.state_file = Path(self.config.get('state_file', 'state/bot_state.json')).parent / 'post_exit_monitor_state.json'
        # We use a dictionary to store MonitoredTrade objects, keyed by trade_id for fast lookups.
        self.monitored_trades: Dict[str, MonitoredTrade] = self._load_state()

    def _save_state(self):
        """Saves the current state of monitored trades to a file using an atomic write."""
        temp_file = self.state_file.with_suffix(self.state_file.suffix + '.tmp')
        try:
            serializable_data = {trade_id: asdict(trade) for trade_id, trade in self.monitored_trades.items()}
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with temp_file.open('wb') as f:
                f.write(orjson.dumps(serializable_data, option=orjson.OPT_INDENT_2))
            os.rename(temp_file, self.state_file)
        except Exception as e:
            logger.error(f"❌ Critical: Failed to save post-exit monitor state to {self.state_file}: {e}")
            if temp_file.exists():
                os.remove(temp_file)

    def _load_state(self) -> Dict[str, MonitoredTrade]:
        """Loads the state of monitored trades from the file on startup."""
        if not self.state_file.exists():
            return {}
        try:
            file_content = self.state_file.read_bytes()
            if not file_content: return {}

            loaded_data = orjson.loads(file_content)
            reconstructed_trades = {}
            for trade_id, trade_data in loaded_data.items():
                reconstructed_trades[trade_id] = MonitoredTrade(**trade_data)

            logger.info(f"✅ Successfully loaded {len(reconstructed_trades)} trades for post-exit monitoring from {self.state_file}")
            return reconstructed_trades
        except Exception as e:
            logger.error(f"❌ Error loading post-exit monitor state: {e}. Starting fresh.")
            return {}

    def start_monitoring(self, trade_to_monitor: MonitoredTrade):
        """Adds a new closed trade to the monitoring queue."""
        logger.info(f"📈 Starting post-exit monitoring for trade_id: {trade_to_monitor.trade_id}")
        self.monitored_trades[trade_to_monitor.trade_id] = trade_to_monitor
        self._save_state()

    def update_with_new_candle(self, market: str, candle: Dict[str, Any]):
        """
        Updates all relevant monitored trades with data from a new candle.
        (We will implement the logic for this in the next step).
        """
        pass

    def check_and_finalize(self):
        """
        Checks if any monitored trades have completed their lookahead period,
        calculates final metrics, logs them, and removes them from the queue.
        (We will implement the logic for this in the next step).
        """
        pass
