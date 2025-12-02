import logging
from typing import Dict, Optional, Tuple
from brokers.kite_broker import KiteBroker
from core.risk_engine import RiskEngine

logger = logging.getLogger(__name__)

class ExecutionEngine:
    def __init__(self, broker: KiteBroker, risk_engine: RiskEngine):
        self.broker = broker
        self.risk_engine = risk_engine
        self.active_orders = {} # Store active OCO/Stop orders

    def calculate_position_size(self, symbol: str, account_equity: float, risk_per_trade: float = 0.01, stop_loss_pct: float = 0.02) -> int:
        """
        Calculate position size based on risk percentage and stop loss.
        Risk Amount = Equity * Risk Per Trade
        Position Size = Risk Amount / (Price * Stop Loss Pct)
        """
        price = self.broker.last_price(symbol)
        if not price or price <= 0:
            logger.warning(f"Could not fetch price for {symbol}")
            return 0
        
        risk_amount = account_equity * risk_per_trade
        stop_loss_amt = price * stop_loss_pct
        
        if stop_loss_amt == 0:
            return 0
            
        qty = int(risk_amount / stop_loss_amt)
        return qty

    def place_oco_order(self, symbol: str, qty: int, side: str, stop_loss: float, take_profit: float):
        """
        Simulate OCO (One Cancels Other) order.
        In a real scenario with Kite, this might use GTT (Good Till Triggered) orders.
        Here we place the entry and would theoretically monitor for exit.
        """
        # 1. Place Entry
        try:
            order_id = self.broker.market_buy(symbol, qty) if side.upper() == "BUY" else self.broker.market_sell(symbol, qty)
            logger.info(f"Placed entry order {order_id} for {symbol}")
            
            # 2. Register exits (Conceptual - would need a background loop to monitor)
            self.active_orders[order_id] = {
                "symbol": symbol,
                "qty": qty,
                "side": side,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "status": "OPEN"
            }
            return order_id
        except Exception as e:
            logger.error(f"Failed to place OCO entry: {e}")
            return None

    def check_risk_limits(self, symbol: str, qty: int, side: str, account_equity: float) -> bool:
        """
        Check if a proposed trade violates any risk limits.
        """
        # 1. Max Position Size Check (e.g., max 5% of equity)
        max_pos_value = account_equity * 0.05
        price = self.broker.last_price(symbol) or 0
        if (qty * price) > max_pos_value:
            logger.warning(f"Risk Reject: Position value {qty*price} exceeds limit {max_pos_value}")
            return False
        return True

    def enforce_circuit_breaker(self, current_drawdown: float, max_drawdown_limit: float = 0.10) -> bool:
        """
        Automated Enforcement Policy:
        Suspend trading if portfolio drawdown exceeds limit (e.g., 10%).
        Returns True if trading should be SUSPENDED.
        """
        if current_drawdown > max_drawdown_limit:
            logger.critical(f"CIRCUIT BREAKER TRIGGERED: Drawdown {current_drawdown:.2%} > Limit {max_drawdown_limit:.2%}")
            # In a real system, this would cancel all open orders and maybe flatten positions
            return True
        return False
