import pytest
from fintorch.dtype import Position
from fintorch.enum import PositionSide


@pytest.mark.parametrize(
    "side, exit_price, profit, fee",
    [(PositionSide.LONG, 110, 20, 0.42), (PositionSide.SHORT, 90, 20, 0.38)],
)
def test_notional_fees(side, exit_price, profit, fee):
    position = Position()
    assert not position.is_open
    position.side = side
    position.entry_price = 100
    position.exit_price = exit_price
    position.quantity = 2
    position.leverage = 5
    assert position.profit == profit
    assert position.paid_fee(0.1) == fee
