from unittest.mock import Mock
import numpy as np
from fintorch.dtype import Position
from fintorch.engine import Measures
from fintorch.enum import PositionSide, TimeFrame


def position(side, exit_price, timestamp):
    p = Position()
    p.side = side
    p.entry_price = 100
    p.exit_price = exit_price
    p.entry_timestamp = timestamp
    p.exit_timestamp = timestamp + 60
    p.entry_percentage = p.exit_percentage = 100
    return p


def measures(positions):
    strategy = Mock(symbol="TEST", time_frame=TimeFrame.MIN1)
    exchange = Mock()
    exchange.future.data.get_symbol_info.return_value.quantity_precision = 4
    return Measures(
        TimeFrame.MIN1, strategy, exchange, positions, 1, 1000, "fixed", 0.1
    )


def test_equity_and_fees():
    result = measures(
        [position(PositionSide.LONG, 110, 0), position(PositionSide.SHORT, 110, 60)]
    )
    assert result.equity_series == [1097.9, 995.8]
    assert result.net_profit == -4.2
    assert result.commission_paid == 4.2
    assert result.winning_ratio == 50
    assert result.profit_factor == 1


def test_empty_metrics():
    result = measures([])
    assert result.days == 0 and result.net_profit == 0
    assert result.equity_series == []
    assert np.isnan(result.winning_ratio)
    assert np.isnan(result.sharpe_ratio)
