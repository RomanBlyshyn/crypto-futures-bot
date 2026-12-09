from typing import Optional

from bingx import BingX


class TradeExecutor:
    def __init__(self, client: BingX):
        self.client = client

    def get_balance(self, currency: Optional[str] = None):
        return self.client.get_balance(currency=currency)

    def get_positions(self, symbol: Optional[str] = None):
        return self.client.get_positions(symbol=symbol)

    def get_open_orders(self, symbol: Optional[str] = None):
        return self.client.get_open_orders(symbol=symbol)

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        leverage: Optional[int] = None,
        position_mode: str = "oneway",
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        working_type: str = "MARK_PRICE",
    ):
        return self.client.place_market_order(
            symbol=symbol,
            side=side,
            quantity=quantity,
            leverage=leverage,
            position_mode=position_mode,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
            stop_loss=stop_loss,
            take_profit=take_profit,
            working_type=working_type,
        )

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        price: float,
        quantity: float,
        leverage: Optional[int] = None,
        position_mode: str = "oneway",
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ):
        return self.client.place_limit_order(
            symbol=symbol,
            side=side,
            price=price,
            quantity=quantity,
            leverage=leverage,
            position_mode=position_mode,
            reduce_only=reduce_only,
            client_order_id=client_order_id,
        )

    def close_position(
        self,
        symbol: str,
        side: str,
        quantity: float,
        leverage: Optional[int] = None,
    ):
        return self.client.close_position(
            symbol=symbol,
            side=side,
            quantity=quantity,
            leverage=leverage,
        )

    def cancel_order(
        self,
        symbol: str,
        order_id: Optional[str] = None,
        client_order_id: Optional[str] = None,
    ):
        return self.client.cancel_order(
            symbol=symbol,
            order_id=order_id,
            client_order_id=client_order_id,
        )

    def place_stop_market_close(
        self,
        symbol: str,
        side: str,
        position_side: str,
        stop_price: float,
        quantity: Optional[float] = None,
        working_type: str = "MARK_PRICE",
    ):
        return self.client.place_stop_market_close(
            symbol=symbol,
            side=side,
            position_side=position_side,
            stop_price=stop_price,
            quantity=quantity,
            working_type=working_type,
        )

    def place_take_profit_market_close(
        self,
        symbol: str,
        side: str,
        position_side: str,
        stop_price: float,
        quantity: Optional[float] = None,
        working_type: str = "MARK_PRICE",
    ):
        return self.client.place_take_profit_market_close(
            symbol=symbol,
            side=side,
            position_side=position_side,
            stop_price=stop_price,
            quantity=quantity,
            working_type=working_type,
        )

    def place_reduce_only_limit_close(
        self,
        symbol: str,
        side: str,
        position_side: str,
        price: float,
        quantity: float,
    ):
        return self.client.place_reduce_only_limit_close(
            symbol=symbol,
            side=side,
            position_side=position_side,
            price=price,
            quantity=quantity,
        )

    def place_market_partial_close(
        self,
        symbol: str,
        side: str,
        position_side: str,
        quantity: float,
    ):
        return self.client.place_market_partial_close(
            symbol=symbol,
            side=side,
            position_side=position_side,
            quantity=quantity,
        )

    def place_take_profit_trigger_close(
        self,
        symbol: str,
        side: str,
        position_side: str,
        stop_price: float,
        quantity: float,
        working_type: str = "MARK_PRICE",
    ):
        return self.client.place_take_profit_trigger_close(
            symbol=symbol,
            side=side,
            position_side=position_side,
            stop_price=stop_price,
            quantity=quantity,
            working_type=working_type,
        )

    def set_leverage(self, symbol: str, leverage: int, position_side: Optional[str] = None):
        return self.client.set_leverage(
            symbol=symbol,
            leverage=leverage,
            position_side=position_side,
        )
