from unittest.mock import Mock

from fintorch.dtype import Candle
from fintorch.enum import MarketType, OrderSide, TimeFrame
from fintorch.exchange._local.market._trade import LocalMarketTrade


def test_stop_wins_ambiguous_candle():
    data = Mock()
    data.get_symbol_info.return_value.price_precision = 2
    data.get_current_candle.return_value = Candle.from_list(
        [0, 100, 101, 99, 100, 1, 1]
    )
    trade = LocalMarketTrade(TimeFrame.MIN1, data, MarketType.FUTURE)
    trade.load_state_dict({})
    trade.next(60)
    trade.set_entry_order("TEST", OrderSide.BUY, 100)
    trade.next(120)
    position = trade.get_position("TEST")
    assert position.is_open and position.entry_price == 100
    profit = trade.set_exit_order(position, 100, price=110)
    stop = trade.set_exit_order(position, 100, stop_price=90)
    data.get_current_candle.return_value = Candle.from_list(
        [120, 100, 111, 89, 105, 1, 1]
    )
    trade.next(180)
    assert position.is_closed and position.exit_price == 90
    assert stop.filled_price == 90
    assert profit.status.is_closed and profit.filled_price is None
