import copy
import math
from typing import List, Union
from datetime import datetime

import numpy as np
import pandas as pd

from ..dtype import Position
from ..enum import TimeFrame
from ..exchange import Exchange
from ..strategy import Strategy
from ..utils.timestamp import ceil_timestamp


class Measures:
    def __init__(
        self,
        interval: TimeFrame,
        strategy: Strategy,
        exchange: Exchange,
        positions: List[Position],
        leverage: int,
        initial_capital: int,
        margin_assignment_method: str,
        fee_percentage: float = 0.1,
        risk_free_percentage: float = 4,
    ):
        self.interval: TimeFrame = interval
        self.strategy: Strategy = strategy
        self.exchange: Exchange = exchange

        self.positions: List[Position] = copy.deepcopy(positions)
        self.leverage: int = leverage
        self.initial_capital: int = initial_capital
        self.margin_assignment_method: str = margin_assignment_method
        self.fee_percentage: float = fee_percentage
        self.risk_free_percentage: float = risk_free_percentage

        self.symbol = self.strategy.symbol
        self.time_frame = self.strategy.time_frame
        self.symbol_info = self.exchange.future.data.get_symbol_info(
            symbol=self.strategy.symbol
        )
        self.candles_df = self.exchange.future.data.get_candles_dataframe(
            symbol=self.symbol, time_frame=self.interval
        )

        self.__assign_quantity()

    @property
    def days(self) -> float:
        if not self.positions:
            return 0.0
        first_entry_timestamp = self.positions[0].entry_timestamp
        last_exit_timestamp = (
            self.positions[-1].exit_timestamp or self.positions[-1].current_timestamp
        )
        total_duration = last_exit_timestamp - first_entry_timestamp
        return np.round(total_duration / TimeFrame.DAY1)

    @property
    def bars(self) -> np.ndarray:
        return np.round(
            np.array([item.duration for item in self.positions])
            / self.strategy.time_frame
        )

    @property
    def paid_fees(self) -> np.ndarray:
        return np.array(
            [p.paid_fee(fee_percentage=self.fee_percentage) for p in self.positions]
        )

    @property
    def profits(self) -> np.ndarray:
        profits = np.array([p.profit for p in self.positions])
        return profits

    @property
    def profit_percentages(self) -> np.ndarray:
        return np.round(self.profits / self.initial_capital * 100, 2)

    @property
    def average_bars_in_trade(self) -> int:
        return np.round(self.bars.mean())

    @property
    def average_bars_in_winning_trade(self) -> int:
        return np.round(self.bars[0 < self.profits].mean())

    @property
    def average_bars_in_losing_trade(self) -> int:
        return np.round(self.bars[self.profits < 0].mean())

    @property
    def net_profit(self) -> float:
        return np.round(self.profits.sum() - self.paid_fees.sum(), 2)

    @property
    def commission_paid(self) -> np.floating:
        return np.round(self.paid_fees.sum(), 2)

    @property
    def gross_profit(self) -> float:
        return np.round(self.profits[0 <= self.profits].sum(), 2)

    @property
    def gross_loss(self) -> float:
        return np.abs(np.round(self.profits[self.profits < 0].sum(), 2))

    @property
    def profit_factor(self) -> float:
        return (
            np.round(self.gross_profit / self.gross_loss, 2)
            if self.gross_loss
            else (np.inf if self.gross_profit else np.nan)
        )

    @property
    def maximum_run_up(self) -> float:
        equity, minimum_equity = self.initial_capital, self.initial_capital
        maximum_run_up = 0
        for position in self.positions:
            run_up = round(equity - minimum_equity + position.run_up, 2)
            maximum_run_up = max(maximum_run_up, run_up)

            equity += position.profit
            minimum_equity = min(minimum_equity, equity)

        return maximum_run_up

    @property
    def maximum_draw_down(self) -> float:
        equity, maximum_equity, maximum_equity_timestamp = (
            self.initial_capital,
            self.initial_capital,
            0,
        )
        maximum_draw_down, maximum_draw_down_duration = 0, 0
        for position in self.positions:
            draw_down = round(maximum_equity - equity + abs(position.draw_down), 2)
            maximum_draw_down = max(maximum_draw_down, draw_down)

            position_exit_timestamp = (
                position.exit_timestamp or position.current_timestamp
            )
            draw_down_duration = (
                position_exit_timestamp - maximum_equity_timestamp
            ) / self.strategy.time_frame
            maximum_draw_down_duration = max(
                maximum_draw_down_duration, draw_down_duration
            )

            equity = round(
                equity + position.profit - position.paid_fee(self.fee_percentage), 2
            )
            maximum_equity = max(maximum_equity, equity)
            if equity == maximum_equity:
                maximum_equity_timestamp = position.entry_timestamp

        return maximum_draw_down

    @property
    def buy_and_hold(self) -> float:
        quantity_round_factor = 10**self.symbol_info.quantity_precision

        first_timestamp = self.positions[0].entry_timestamp
        last_timestamp = (
            self.positions[-1].exit_timestamp or self.positions[-1].current_timestamp
        )

        first_timestamp = first_timestamp // self.interval * self.interval
        last_timestamp = last_timestamp // self.interval * self.interval

        first_timestamp = max(first_timestamp, self.candles_df.index[0])
        last_timestamp = min(last_timestamp, self.candles_df.index[-1])

        entry_price = self.candles_df.loc[first_timestamp].open
        exit_price = self.candles_df.loc[last_timestamp].close

        quantity = self.initial_capital / entry_price
        quantity = math.floor(quantity * quantity_round_factor) / quantity_round_factor
        dust = round(self.initial_capital - quantity * entry_price, 2)
        entry_fee = round(quantity * entry_price * self.fee_percentage / 100, 2)
        exit_fee = round(quantity * exit_price * self.fee_percentage / 100, 2)
        paid_fees = entry_fee + exit_fee

        buy_and_hold = exit_price * quantity - entry_price * quantity + dust - paid_fees
        buy_and_hold = np.round(buy_and_hold, 2)

        return buy_and_hold

    @property
    def sharpe_ratio(self) -> float:
        if len(self.positions) < 2:
            return np.nan
        mean_rfp = self.risk_free_percentage / len(self.positions)
        mean_fp = self.fee_percentage * 2
        mean_pp = self.profit_percentages.mean()
        numerator = mean_pp - mean_rfp - mean_fp
        denominator = self.profit_percentages.std(ddof=1)
        ratio = (
            np.round(numerator / denominator * np.sqrt(365), 2)
            if denominator > 0
            else np.nan
        )

        return ratio

    @property
    def sortino_ratio(self) -> float:
        neg_pp = self.profit_percentages[self.profit_percentages < 0]

        if len(self.positions) < 2:
            return np.nan
        mean_rfp = self.risk_free_percentage / len(self.positions)
        mean_fp = self.fee_percentage * 2
        mean_pp = self.profit_percentages.mean()
        numerator = mean_pp - mean_rfp - mean_fp
        denominator = neg_pp.std(ddof=1)
        ratio = (
            np.round(numerator / denominator * np.sqrt(365), 2)
            if denominator > 0
            else np.nan
        )

        return ratio

    @property
    def number_of_total_trades(self) -> int:
        return len(self.positions)

    @property
    def number_of_winning_trades(self) -> int:
        return (0 <= self.profits).sum()

    @property
    def number_of_losing_trades(self) -> int:
        return (self.profits < 0).sum()

    @property
    def winning_ratio(self) -> float:
        if not self.number_of_total_trades:
            return np.nan
        return np.round(
            self.number_of_winning_trades / self.number_of_total_trades * 100, 2
        )

    @property
    def average_trades(self) -> float:
        net_profits = self.profits - self.paid_fees
        return np.round(net_profits.mean(), 2)

    @property
    def average_winning_trades(self) -> np.floating:
        net_profits = self.profits - self.paid_fees
        return np.round(net_profits[0 <= net_profits].mean(), 2)

    @property
    def average_losing_trades(self) -> np.floating:
        net_profits = self.profits - self.paid_fees
        return np.round(np.abs(net_profits[net_profits < 0].mean()), 2)

    @property
    def ratio_average_win_to_average_loss(self) -> float:
        return np.round(self.average_winning_trades / self.average_losing_trades)

    @property
    def largest_winning_trade(self) -> np.floating:
        profits = self.profits[0 <= self.profits]
        return np.round(np.max(profits), 2) if 0 < len(profits) else np.nan

    @property
    def largest_losing_trade(self) -> np.floating:
        profits = self.profits[self.profits < 0]
        return np.round(np.max(np.abs(profits)), 2) if 0 < len(profits) else np.nan

    @property
    def equity_series(self) -> List[float]:
        return list(self.initial_capital + np.cumsum(self.profits - self.paid_fees))

    @property
    def buy_and_hold_series(self) -> List[float]:
        return list(self.initial_capital + np.cumsum(self.buy_and_hold))

    @property
    def draw_down_series(self) -> List[float]:
        equity, maximum_equity = self.initial_capital, self.initial_capital
        series = []
        for position in self.positions:
            draw_down = round(maximum_equity - equity + abs(position.draw_down), 2)
            equity = round(
                equity + position.profit - position.paid_fee(self.fee_percentage), 2
            )
            maximum_equity = max(maximum_equity, equity)

            series.append(draw_down)

        return series

    def __assign_quantity(self):
        quantity_round_factor = 10**self.symbol_info.quantity_precision

        equities = [self.initial_capital]
        for position in self.positions:
            position.leverage = self.leverage

            equity = (
                equities[-1]
                if "compound" == self.margin_assignment_method
                else self.initial_capital
            )
            equity = max(equity, 0)
            quantity = (
                equity
                / position.entry_price
                * position.entry_percentage
                / 100
                * position.leverage
            )
            position.quantity = (
                math.floor(quantity * quantity_round_factor) / quantity_round_factor
            )

            profit = position.profit
            paid_fee = position.paid_fee(fee_percentage=self.fee_percentage)
            equities.append(equities[-1] + profit - paid_fee)

    def __str__(self) -> str:
        return (
            "Measures:\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
            "\t- {:<64}{}\n"
            "\t- {:<64}{}\n\n"
        ).format(
            "Days",
            self.days,
            "Average bars in trade",
            self.average_bars_in_trade,
            "Average bars in winning trade",
            self.average_bars_in_winning_trade,
            "Average bars in losing trade",
            self.average_bars_in_losing_trade,
            "Net profit",
            self.net_profit,
            "Commission paid",
            self.commission_paid,
            "Gross profit",
            self.gross_profit,
            "Gross loss",
            self.gross_loss,
            "Profit factor",
            self.profit_factor,
            "Max run up",
            self.maximum_run_up,
            "Max draw down",
            self.maximum_draw_down,
            "Buy and hold",
            self.buy_and_hold,
            "Sharpe ratio",
            self.sharpe_ratio,
            "Sortino ratio",
            self.sortino_ratio,
            "Number of total trades",
            self.number_of_total_trades,
            "Number of winning trades",
            self.number_of_winning_trades,
            "Number of losing trades",
            self.number_of_losing_trades,
            "winning ratio",
            self.winning_ratio,
            "Average trades",
            self.average_trades,
            "Average winning trades",
            self.average_winning_trades,
            "Average losing trades",
            self.average_losing_trades,
            "Average win to average loss ratio",
            self.ratio_average_win_to_average_loss,
            "Largest winning trade",
            self.largest_winning_trade,
            "Largest losing trade",
            self.largest_losing_trade,
        )
