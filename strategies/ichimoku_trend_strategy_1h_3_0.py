# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

from freqtrade.strategy import IStrategy
from freqtrade.strategy.parameters import IntParameter, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
import pandas as pd
import talib.abstract as ta
from datetime import datetime


class IchimokuTrend1h3_1(IStrategy):
    """
    1H-ВЕРСИЯ Ichimoku V3.1 (конверсия с 4h → 1h, 2026-07-24).

    Отличие от оригинала `IchimokuTrend3_1`: весь Ишимоку-паттерн («тренд → коррекция В
    облако → пробой» + EMA-фильтр) считается НА БАЗОВОМ 1h таймфрейме (было — на 4h через
    @informative). Логика, параметры паттерна и ATR-барьеры сохранены 1:1; сменён только
    таймфрейм сигналов. Плечо 3.0 — для сопоставимости с FreqAI-линией.

    Вход ЛОНГ: цена была N свечей выше облака → коррекция В облако (без пробоя низа) →
    пробой облака вверх, при подтверждении (Tenkan>Kijun, зелёное облако, Chikou выше) и
    EMA-фильтре. Шорт зеркально.
    Выход: цена ниже/выше облака (трендовый) + ATR-стоп/тейк (custom_stoploss/custom_exit).
    """

    INTERFACE_VERSION = 3
    can_short = True
    timeframe = '1h'
    trading_mode = 'futures'
    margin_mode = 'isolated'
    liquidation_buffer = 0.05

    use_custom_stoploss = True
    stoploss = -0.99
    trailing_stop = False
    startup_candle_count = 200

    order_types = {
        'entry': 'market',
        'exit': 'market',
        'stoploss': 'market',
        'stoploss_on_exchange': False,
    }
    order_time_in_force = {'entry': 'GTC', 'exit': 'GTC'}

    # --- Параметры Ichimoku ---
    tenkan_period = IntParameter(7, 13, default=9, space='buy', optimize=False)
    kijun_period = IntParameter(20, 30, default=26, space='buy', optimize=False)
    senkou_b_period = IntParameter(40, 60, default=52, space='buy', optimize=False)
    # --- Паттерн входа ---
    trend_candles_required = IntParameter(2, 6, default=3, space='buy', optimize=True)
    correction_lookback = IntParameter(1, 5, default=3, space='buy', optimize=True)
    # --- EMA-фильтр ---
    ema_period = IntParameter(20, 300, default=100, space='buy', optimize=True)
    ema_lookback = IntParameter(5, 20, default=11, space='buy', optimize=False)
    ema_threshold = DecimalParameter(0.5, 1.0, default=0.8, decimals=2, space='buy', optimize=False)
    # --- ATR SL/TP ---
    atr_period = IntParameter(20, 40, default=20, space='buy', optimize=True)
    atr_mult_sl = DecimalParameter(1.0, 3.0, default=2.75, decimals=1, space='sell', optimize=True)
    atr_mult_tp = DecimalParameter(2.0, 6.0, default=4.5, decimals=1, space='sell', optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Все индикаторы Ишимоку на БАЗОВОМ 1h (перенос из @informative('4h'))."""
        if dataframe.empty:
            return dataframe
        tenkan = self.tenkan_period.value
        kijun = self.kijun_period.value
        senkou_b = self.senkou_b_period.value

        # ── ICHIMOKU ──
        dataframe['tenkan_sen'] = (dataframe['high'].rolling(tenkan).max()
                                   + dataframe['low'].rolling(tenkan).min()) / 2
        dataframe['kijun_sen'] = (dataframe['high'].rolling(kijun).max()
                                  + dataframe['low'].rolling(kijun).min()) / 2
        dataframe['senkou_a'] = ((dataframe['tenkan_sen'] + dataframe['kijun_sen']) / 2).shift(kijun)
        dataframe['senkou_b'] = ((dataframe['high'].rolling(senkou_b).max()
                                  + dataframe['low'].rolling(senkou_b).min()) / 2).shift(kijun)
        dataframe['cloud_top'] = dataframe[['senkou_a', 'senkou_b']].max(axis=1)
        dataframe['cloud_bottom'] = dataframe[['senkou_a', 'senkou_b']].min(axis=1)

        # ── позиция относительно облака ──
        dataframe['price_above_cloud'] = dataframe['close'] > dataframe['cloud_top']
        dataframe['price_below_cloud'] = dataframe['close'] < dataframe['cloud_bottom']
        dataframe['price_in_cloud'] = (
            (dataframe['close'] >= dataframe['cloud_bottom']) &
            (dataframe['close'] <= dataframe['cloud_top'])
        )
        dataframe['tenkan_above_kijun'] = dataframe['tenkan_sen'] > dataframe['kijun_sen']
        dataframe['tenkan_below_kijun'] = dataframe['tenkan_sen'] < dataframe['kijun_sen']
        dataframe['cloud_green'] = dataframe['senkou_a'] > dataframe['senkou_b']
        dataframe['cloud_red'] = dataframe['senkou_a'] < dataframe['senkou_b']
        dataframe['chikou_above_price'] = dataframe['close'] > dataframe['close'].shift(kijun)
        dataframe['chikou_below_price'] = dataframe['close'] < dataframe['close'].shift(kijun)

        # ── ПАТТЕРН: тренд → коррекция в облако → пробой ──
        trend_req = self.trend_candles_required.value
        corr_lookback = self.correction_lookback.value

        # ЛОНГ
        dataframe['above_cloud_count'] = dataframe['price_above_cloud'].rolling(trend_req).sum()
        dataframe['uptrend_established'] = dataframe['above_cloud_count'] >= trend_req
        dataframe['valid_correction_long'] = False
        for i in range(1, corr_lookback + 1):
            was_in_cloud = dataframe['price_in_cloud'].shift(i)
            not_below = dataframe['price_below_cloud'].shift(i) != True
            had_trend = dataframe['uptrend_established'].shift(i + 1)
            dataframe['valid_correction_long'] = (
                dataframe['valid_correction_long'] | (was_in_cloud & not_below & had_trend)
            )
        dataframe['no_breakdown_long'] = True
        for i in range(1, corr_lookback + 1):
            dataframe['no_breakdown_long'] = (
                dataframe['no_breakdown_long'] & (dataframe['price_below_cloud'].shift(i) != True)
            )
        dataframe['breakout_up'] = (
            (dataframe['close'] > dataframe['cloud_top']) &
            (dataframe['close'].shift(1) <= dataframe['cloud_top'].shift(1))
        )
        dataframe['pullback_long_ready'] = (
            dataframe['valid_correction_long'] & dataframe['no_breakdown_long']
            & dataframe['breakout_up']
        )

        # ШОРТ (зеркально)
        dataframe['below_cloud_count'] = dataframe['price_below_cloud'].rolling(trend_req).sum()
        dataframe['downtrend_established'] = dataframe['below_cloud_count'] >= trend_req
        dataframe['valid_correction_short'] = False
        for i in range(1, corr_lookback + 1):
            was_in_cloud = dataframe['price_in_cloud'].shift(i)
            not_above = dataframe['price_above_cloud'].shift(i) != True
            had_trend = dataframe['downtrend_established'].shift(i + 1)
            dataframe['valid_correction_short'] = (
                dataframe['valid_correction_short'] | (was_in_cloud & not_above & had_trend)
            )
        dataframe['no_breakup_short'] = True
        for i in range(1, corr_lookback + 1):
            dataframe['no_breakup_short'] = (
                dataframe['no_breakup_short'] & (dataframe['price_above_cloud'].shift(i) != True)
            )
        dataframe['breakout_down'] = (
            (dataframe['close'] < dataframe['cloud_bottom']) &
            (dataframe['close'].shift(1) >= dataframe['cloud_bottom'].shift(1))
        )
        dataframe['pullback_short_ready'] = (
            dataframe['valid_correction_short'] & dataframe['no_breakup_short']
            & dataframe['breakout_down']
        )

        # ── подтверждение тренда ──
        dataframe['up_trend_ok'] = (
            dataframe['tenkan_above_kijun'] & dataframe['cloud_green']
            & dataframe['chikou_above_price']
        )
        dataframe['down_trend_ok'] = (
            dataframe['tenkan_below_kijun'] & dataframe['cloud_red']
            & dataframe['chikou_below_price']
        )

        # ── EMA-фильтр ──
        dataframe['ema'] = ta.EMA(dataframe, timeperiod=self.ema_period.value)
        dataframe['above_ema'] = (dataframe['close'] > dataframe['ema']).astype(int)
        dataframe['below_ema'] = (dataframe['close'] < dataframe['ema']).astype(int)
        above_ratio = dataframe['above_ema'].rolling(self.ema_lookback.value).mean()
        below_ratio = dataframe['below_ema'].rolling(self.ema_lookback.value).mean()
        dataframe['ema_signal'] = 0
        dataframe.loc[above_ratio >= self.ema_threshold.value, 'ema_signal'] = 1
        dataframe.loc[below_ratio >= self.ema_threshold.value, 'ema_signal'] = -1

        # ── ATR для барьеров ──
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period.value)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe['pullback_long_ready'] == True) &
                (dataframe['up_trend_ok'] == True) &
                (dataframe['ema_signal'] == 1)
            ),
            ['enter_long', 'enter_tag']
        ] = (1, 'ichimoku_pullback_long')
        dataframe.loc[
            (
                (dataframe['pullback_short_ready'] == True) &
                (dataframe['down_trend_ok'] == True) &
                (dataframe['ema_signal'] == -1)
            ),
            ['enter_short', 'enter_tag']
        ] = (1, 'ichimoku_pullback_short')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # трендовый выход: цена вышла из облака против позиции
        dataframe.loc[dataframe['close'] < dataframe['cloud_bottom'],
                      ['exit_long', 'exit_tag']] = (1, 'price_below_cloud')
        dataframe.loc[dataframe['close'] > dataframe['cloud_top'],
                      ['exit_short', 'exit_tag']] = (1, 'price_above_cloud')
        return dataframe

    def _entry_atr(self, pair: str, trade: Trade):
        """ATR бара ВХОДА (не последнего бара периода — иначе барьер неверный в бэктесте)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        sub = df.loc[df['date'] <= trade.open_date_utc]
        if sub.empty:
            return None
        atr = sub['atr'].iloc[-1]
        return None if pd.isna(atr) else float(atr)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> float:
        atr = self._entry_atr(pair, trade)
        if atr is None:
            return None
        sl_distance = atr * self.atr_mult_sl.value
        if trade.is_short:
            sl_price = trade.open_rate + sl_distance
        else:
            sl_price = trade.open_rate - sl_distance
        sl_percent = (sl_price / trade.open_rate) - 1
        if trade.is_short:
            sl_percent = -sl_percent
        return sl_percent

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        atr = self._entry_atr(pair, trade)
        if atr is None:
            return None
        tp_distance = atr * self.atr_mult_tp.value
        if trade.is_short:
            if current_rate <= trade.open_rate - tp_distance:
                return 'atr_take_profit_short'
        else:
            if current_rate >= trade.open_rate + tp_distance:
                return 'atr_take_profit_long'
        return None

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag,
                 side: str, **kwargs) -> float:
        return 3.0
