"""Offline example of gross and net position P&L."""

from fintorch.dtype import Position
from fintorch.enum import PositionSide


def run():
    position = Position()
    position.side = PositionSide.LONG
    position.entry_price = 100.0
    position.exit_price = 110.0
    position.quantity = 2.0
    position.leverage = 1
    gross = position.profit
    fees = position.paid_fee(0.1)
    return gross, fees, round(gross - fees, 2)


if __name__ == "__main__":
    print(run())
