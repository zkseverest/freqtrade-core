# pragma pylint: disable=missing-docstring, invalid-name
# flake8: noqa: F401
"""Базовый вход ТЕКУЩЕЙ линии БЕЗ ML (для сравнения со старой стратегией, 2026-07-24).

Гейт 1:1 с `IchimokuFreqAI_4h_ETH._ichimoku_gates`: close>облако & Tenkan>Kijun &
close>close[-26] (state-вход). Барьеры как у линии: SL 1.5×ATR14 / TP 3.75×ATR14 (RR 2.5),
тайм-экзит 36ч. Тейк детектируется по экстремуму бара, выход по закрытию свечи (как в движке).
Никакого FreqAI. Плечо 3.0, чтобы profit%/DD% были на шкале линии.
"""
from freqtrade.strategy import IStrategy
from freqtrade.persistence import Trade
from pandas import DataFrame
import pandas as pd
import numpy as np
import talib.abstract as ta
from datetime import datetime


class IchimokuBaseNoML(IStrategy):
    INTERFACE_VERSION = 3
    can_short = True
    timeframe = '1h'
    trading_mode = 'futures'
    margin_mode = 'isolated'
    use_custom_stoploss = True
    stoploss = -0.99
    trailing_stop = False
    startup_candle_count = 120

    SL_MULT = 1.5
    TP_MULT = 3.75
    MAX_HOURS = 36

    order_types = {'entry': 'market', 'exit': 'market', 'stoploss': 'market',
                   'stoploss_on_exchange': False}

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        h, l, c = dataframe['high'], dataframe['low'], dataframe['close']
        tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
        kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
        cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
        dataframe['ich_long'] = (c > cloud_top) & (tenkan > kijun) & (c > c.shift(26))
        dataframe['ich_short'] = (c < cloud_bot) & (tenkan < kijun) & (c < c.shift(26))
        dataframe['atr14'] = ta.ATR(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[dataframe['ich_long'].fillna(False),
                      ['enter_long', 'enter_tag']] = (1, 'ich_long')
        dataframe.loc[dataframe['ich_short'].fillna(False),
                      ['enter_short', 'enter_tag']] = (1, 'ich_short')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def _entry_atr(self, pair: str, trade: Trade):
        """ATR14 бара ВХОДА (по trade.open_date_utc), не последнего бара периода."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        sub = df.loc[df['date'] <= trade.open_date_utc]
        if sub.empty:
            return None
        atr = sub['atr14'].iloc[-1]
        return None if (pd.isna(atr) or atr <= 0) else float(atr)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> float:
        atr = self._entry_atr(pair, trade)
        if atr is None:
            return None
        sl_dist = self.SL_MULT * atr
        sl_price = trade.open_rate + sl_dist if trade.is_short else trade.open_rate - sl_dist
        sl_pct = (sl_price / trade.open_rate) - 1.0
        return -sl_pct if trade.is_short else sl_pct

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        last = df.iloc[-1]
        atr = last.get('atr14', None)
        if atr is None or pd.isna(atr) or atr <= 0:
            return None
        # тейк по экстремуму бара (как в движке линии)
        tp_dist = self.TP_MULT * atr
        if trade.is_short and float(last['low']) <= trade.open_rate - tp_dist:
            return 'tp_short'
        if (not trade.is_short) and float(last['high']) >= trade.open_rate + tp_dist:
            return 'tp_long'
        # тайм-экзит 36ч
        if (current_time - trade.open_date_utc).total_seconds() / 3600.0 >= self.MAX_HOURS:
            return 'time_exit'
        return None

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag,
                 side: str, **kwargs) -> float:
        return 3.0
