"""
GridRangeBaseline — движок правил стратегии «решётка (GRID) в боковике» на 2h, С НУЛЯ, без ML.

Журнал: `user-data-ai/strategies/Grid_Range_Research.md`. Индикаторы, состояние и маски первого входа — ТОЛЬКО из
`analytics.signals.grid_range` (единая точка истины); движок отвечает за исполнение:
  * первый вход рынком по open следующего бара после сигнала «отклонение от средней линии канала Дончиана(n) ≥ d0 единиц»
    в состоянии «коридор сформирован» (возраст ≥ age_min баров, ширина в диапазоне, фильтры тренда/волатильности/расширения);
  * докупки (ноги решётки) через `adjust_trade_position` на open 1h-свечи (как интра-коридор MR-Range R9, ось принята сверкой):
    `add_mode step` — при цене ≤ первый вход − k·step·единица (k = 1..max_adds), `edge` — одна докупка у границы канала;
  * тейк верхней ноги (LIFO, частичный выход): `aux_exit prev` — по цене открытия предыдущей ноги, `atr` — нога + aux_tp·единица,
    `hold` — держать до основного выхода;
  * основной выход (вся позиция) по ЗАКРЫТОМУ бару ТФ: `base_exit mean` — закрытие пересекло среднюю линию канала (+ base_tp·единица),
    `atr` — первый вход + base_tp·единица; тайм-барьер `hb` часов; `exit_adx` — выход при ADX ≥ порога (режим сломался);
  * стоп всей позиции — за границей канала сигнального бара первого входа с отступом `sl_off`·ATR (`sl_mode edge`),
    либо первый вход − sl·ATR (`sl_mode atr`); уровень заморожен на всю сделку.
Единица отклонения/шага: `unit atr` — ATR14 сигнального бара, `unit width` — половина ширины канала сигнального бара.

Конфиг, секция `grid` (ключи ядра — см. `grid_range.DEFAULTS`; ключи исполнения — `EXEC_DEFAULTS` ниже).
Конфигу с докупками нужен `"position_adjustment_enable": true` (в классе не включаем: флаг меняет цикл бэктеста).
Правила ошибок: lookahead ATR/канала (`date < open_date_utc`), закрытый бар при `--timeframe-detail 1h` (`date ≤ t − ТФ`),
никаких `hours=N` (сроки через `_tf_sec`), `custom_stoploss` → None без данных, стоп — абсолютный уровень, отношение всегда от
`current_rate` (после докупки бэктестер может пометить выход как `trailing_stop_loss` — это тот же стоп, см. `custom_stoploss`).
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

# Импорт ядра: в бэктестах PYTHONPATH=/home/dev/trade; во вьюере FreqUI (VPS-2) analytics смонтирован в /freqtrade/analytics (#38b)
for _p in ("/home/dev/trade", "/freqtrade"):
    if _p not in sys.path:
        sys.path.append(_p)
from analytics.signals import grid_range as gc  # noqa: E402

logger = logging.getLogger(__name__)

OHLCV = ("date", "open", "high", "low", "close", "volume")


class GridRangeBaseline(IStrategy):
    """Решётка в сформированном боковике (канал Дончиана длинного периода), без ML."""

    INTERFACE_VERSION = 3
    can_short = True
    timeframe = "2h"                      # переопределяется конфигом (`timeframe`)
    startup_candle_count = 2400
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    minimal_roi = {"0": 100.0}
    stoploss = -0.99                      # только предохранитель; рабочий стоп — custom_stoploss
    use_custom_stoploss = True
    position_adjustment_enable = False   # включать ТОЛЬКО в конфиге
    max_entry_position_adjustment = -1   # лимит ног — в коде (`max_adds`, `max_entries`): счётчик freqtrade не знает о циклах

    # Параметры исполнения (ядро — `grid_range.DEFAULTS`)
    EXEC_DEFAULTS: Dict = {
        "step": 1.0,          # шаг решётки в единицах (`unit`) от цены ПЕРВОГО входа
        "add_mode": "step",   # step — докупка на каждом шаге; edge — одна докупка у границы канала (edge_tol·ATR от границы)
        "max_adds": 3,        # максимум одновременно открытых докупок (ног сверх первой)
        "edge_tol": 0.25,     # допуск касания границы для `edge` (ATR)
        "add_mult": 1.0,      # множитель стейка k-й докупки: unit × add_mult^k (1.0 — равные ноги)
        "max_entries": 12,    # предохранитель: всего входов за сделку (первый + докупки, с учётом циклов)
        "base_exit": "mean",  # mean — закрытие бара ТФ пересекло среднюю линию (+ base_tp); atr — первый вход + base_tp·единица
        "base_tp": 0.0,       # добавка к цели основного выхода (единицы); 0 — ровно средняя / не используется при atr
        "mid_frozen": 0,      # 1 — средняя линия сигнального бара первого входа; 0 — текущая (последний закрытый бар)
        "aux_exit": "prev",   # тейк верхней докупки: prev — цена открытия предыдущей ноги; atr — её цена + aux_tp·единица; hold — до основного выхода
        "aux_tp": 1.0,        # дистанция тейка докупки для `atr` (единицы)
        "sl_mode": "edge",    # edge — за границей канала сигнального бара с отступом sl_off·ATR; atr — первый вход − sl·ATR
        "sl_off": 0.5,        # отступ стопа за границу (ATR)
        "sl": 2.0,            # стоп в ATR от первого входа для `sl_mode atr`
        "hb": 96,             # тайм-барьер всей сделки, часы (0 = off)
        "exit_adx": 0.0,      # выход всей позиции при ADX14 закрытого бара ≥ порога (0 = off)
        "sides": "both",      # both | long | short
        "leverage": 3,
        "no_reentry_same_bar": True,
        "trade_from": None,   # запрет входов до даты (прогрев, #44)
        "day_loss_limit": 0.0,  # дневной бюджет убытка в USDT (R5 MR-Range), 0 = off; только для первых входов
        "hist_days": 0,       # dry / live: дописать слева историю ТФ с диска на столько дней (окна 365 д полные; R10 MR-Range)
    }

    plot_config = {
        "main_plot": {"g_mid": {"color": "#ff8c00"}, "g_hi": {"color": "#c0c0c0"}, "g_lo": {"color": "#c0c0c0"},
                      "ema20": {"color": "#e0a000"}, "ema50": {"color": "#00a0e0"}},
        "subplots": {"ADX": {"adx14": {"color": "#ff4040"}},
                     "age": {"g_age": {"color": "#40c040"}},
                     "width/ATR": {"g_w": {"color": "#c0c040"}},
                     "ranks": {"er_rank": {"color": "#40c0c0"}, "bbw_rank": {"color": "#c040c0"}, "vol_rank_365": {"color": "#c04040"}},
                     "slope/vexp": {"g_slope": {"color": "#4040c0"}, "g_vexp": {"color": "#808080"}},
                     "state": {"g_state": {"color": "#40c040"}}},
    }

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.g: Dict = {**gc.DEFAULTS, **self.EXEC_DEFAULTS, **dict(config.get("grid", {}))}
        if self.g.get("side") and self.g["side"] != "both":      # синоним
            self.g["sides"] = self.g["side"]
        self._last_exit_bar: Dict[str, datetime] = {}
        self._ctx_cache: Dict[Tuple[str, pd.Timestamp], Dict[str, float]] = {}

    # ------------------------------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------------------------------
    def _tf_sec(self) -> int:
        """Длина бара ТФ в секундах (никаких хардкодов часов)."""
        return int(pd.Timedelta(self.timeframe).total_seconds())

    def _hb_bars(self) -> int:
        """Тайм-барьер в барах ТФ (0 = выключен)."""
        hb = int(self.g["hb"] or 0)
        return max(1, hb * 3600 // self._tf_sec()) if hb > 0 else 0

    def _bar_start(self, t: datetime) -> pd.Timestamp:
        """Начало бара ТФ, содержащего момент t."""
        ts = pd.Timestamp(t)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.floor(f"{self._tf_sec()}s")

    def _closed_df(self, pair: str, current_time: datetime) -> Optional[DataFrame]:
        """Закрытые бары ТФ на момент current_time (при detail 1h незакрытая свеча ТФ отбрасывается).
        Колонка date отсортирована → граница через searchsorted (O(log N) вместо булевой маски на каждой 1h-свече)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        cutoff = pd.Timestamp(current_time) - timedelta(seconds=self._tf_sec())
        n = int(df["date"].searchsorted(cutoff, side="right"))
        return df.iloc[:n]

    def leverage(self, pair: str, current_time: datetime, current_rate: float, proposed_leverage: float, max_leverage: float,
                 entry_tag: Optional[str], side: str, **kwargs) -> float:
        return float(min(self.g["leverage"], max_leverage))

    # ------------------------------------------------------------------------------------------
    # Индикаторы и сигналы
    # ------------------------------------------------------------------------------------------
    def _extend_history(self, dataframe: DataFrame, pair: str) -> Tuple[DataFrame, int]:
        """Dry / live: дописать слева свечи ТФ с диска (`dp.historic_ohlcv`) на `grid.hist_days` дней — окна 365 дней
        (ранг волатильности) считаются как в бэктесте (freqtrade на Binance даёт на старте ≤ 2494 свечей 2h; R10 MR-Range).
        Все индикаторы причинные → расчёт на склеенном кадре и взятие хвоста = расчёт на полной истории. Бэктест и hist_days = 0 —
        кадр без изменений. Возвращает (кадр, число добавленных строк)."""
        days = int(self.g.get("hist_days") or 0)
        if days <= 0 or self.dp is None:
            return dataframe, 0
        from freqtrade.enums import RunMode
        if self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return dataframe, 0
        try:
            hist = self.dp.historic_ohlcv(pair, self.timeframe)
        except Exception as e:  # noqa: BLE001 — без истории бот работает, но окна короче: предупреждение в лог
            logger.warning("GRID: история с диска недоступна для %s (%s) — окна 365 дней неполные", pair, e)
            return dataframe, 0
        if hist is None or hist.empty:
            logger.warning("GRID: нет истории на диске для %s — окна 365 дней неполные", pair)
            return dataframe, 0
        first = dataframe["date"].min()
        hist = hist[(hist["date"] < first) & (hist["date"] >= first - pd.Timedelta(days=days))]
        if hist.empty:
            logger.warning("GRID: история на диске %s не доходит до %s — окна 365 дней неполные", pair, first)
            return dataframe, 0
        gap = first - hist["date"].max()
        if gap > pd.Timedelta(seconds=self._tf_sec()):
            logger.warning("GRID: разрыв между историей с диска и live у %s: %s", pair, gap)
        cols = list(OHLCV)
        work = pd.concat([hist[cols], dataframe[cols]], ignore_index=True)
        return work, len(hist)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        work, n_add = self._extend_history(dataframe, metadata["pair"])
        if n_add == 0:
            return self._indicators(dataframe)
        work = self._indicators(work)
        tail = work.iloc[n_add:]
        for c in [c for c in work.columns if c not in OHLCV]:
            dataframe[c] = tail[c].values
        return dataframe

    def _indicators(self, dataframe: DataFrame) -> DataFrame:
        """Все колонки индикаторов, состояния и сырых сигналов на переданном кадре."""
        ind = gc.build_indicators(dataframe, self.timeframe, self.g)
        for c in ind.columns:
            dataframe[c] = ind[c].values
        state = gc.state_mask(ind, self.g)
        long_m, short_m = gc.entry_masks(dataframe, ind, self.g)
        dataframe["g_state"] = state.values.astype(int)
        dataframe["g_long_raw"] = long_m.values
        dataframe["g_short_raw"] = short_m.values
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        ok = dataframe["g_state"].astype(bool)
        if self.g.get("trade_from"):
            ok &= dataframe["date"] >= pd.Timestamp(self.g["trade_from"], tz="UTC")
        long_m = dataframe["g_long_raw"].astype(bool) & ok
        short_m = dataframe["g_short_raw"].astype(bool) & ok
        both = long_m & short_m
        long_m &= ~both
        short_m &= ~both
        sides = self.g["sides"]
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        if sides in ("both", "long"):
            dataframe.loc[long_m, "enter_long"] = 1
            dataframe.loc[long_m, "enter_tag"] = "GRID_L"
        if sides in ("both", "short"):
            dataframe.loc[short_m, "enter_short"] = 1
            dataframe.loc[short_m, "enter_tag"] = "GRID_S"
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ------------------------------------------------------------------------------------------
    # Контекст сделки: сигнальный бар первого входа (заморожен) и ноги решётки (из исполненных ордеров)
    # ------------------------------------------------------------------------------------------
    def _ctx(self, pair: str, trade: Trade) -> Optional[Dict[str, float]]:
        """ATR14, границы и средняя канала сигнального бара — последний бар строго ДО открытия сделки (lookahead-дисциплина);
        `u` — единица отклонения/шага (ATR или половина ширины канала). None, если данных нет.
        Значения заморожены на сделку → кэш по (пара, время открытия): колбэки зовутся на каждой 1h-свече / каждом цикле бота."""
        key = (pair, pd.Timestamp(trade.open_date_utc))
        hit = self._ctx_cache.get(key)
        if hit is not None:
            return hit
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        i = int(df["date"].searchsorted(key[1], side="left"))      # первый бар с date ≥ open → сигнальный = i − 1
        if i <= 0:
            return None
        row = df.iloc[i - 1]
        vals = [row.get(k) for k in ("atr14", "g_hi", "g_lo", "g_mid")]
        if any(v is None or pd.isna(v) for v in vals) or float(vals[0]) <= 0 or float(vals[1]) <= float(vals[2]):
            return None
        a, hi, lo, mid = (float(v) for v in vals)
        u = a if self.g["unit"] == "atr" else (hi - lo) / 2.0
        ctx = {"a": a, "hi": hi, "lo": lo, "mid": mid, "u": u}
        if len(self._ctx_cache) > 5000:                           # предохранитель роста в долгом live
            self._ctx_cache.clear()
        self._ctx_cache[key] = ctx
        return ctx

    def _legs(self, trade: Trade) -> List:
        """Открытые ноги решётки — стек исполненных входов за вычетом частичных выходов (LIFO: каждый частичный выход
        закрывает верхнюю докупку). Нога 0 — первый вход. Считается из ордеров сделки (без temp-ключей, устойчиво к рестарту)."""
        stack: List = []
        try:
            orders = trade.select_filled_orders()
        except Exception:  # noqa: BLE001 — расчёт ног не должен ронять бота
            return stack
        for o in orders:
            if o.ft_order_side == trade.entry_side:
                stack.append(o)
            elif o.ft_order_side == trade.exit_side and stack:
                stack.pop()
        return stack

    def _leg_stake(self, order, trade: Trade) -> float:
        """Стейк (маржа) ноги в USDT: стоимость ордера ÷ плечо."""
        return float(order.safe_cost) / max(float(trade.leverage or 1.0), 1.0)

    def _target_price(self, base: float, dist: float, trade: Trade) -> float:
        """Цена цели/уровня по направлению сделки: лонг — base + dist, шорт — base − dist."""
        return base - dist if trade.is_short else base + dist

    # ------------------------------------------------------------------------------------------
    # Исполнение: запрет перевхода на баре выхода, дневной бюджет
    # ------------------------------------------------------------------------------------------
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if Trade.get_trades_proxy(pair=pair, is_open=True):
            return True                          # докупка решётки — правила в adjust_trade_position
        if self._day_loss_exceeded(current_time):
            return False
        if not self.g["no_reentry_same_bar"]:
            return True
        signal_bar = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())   # сигнальный бар = бар перед баром входа
        last_exit = self._last_exit_bar.get(pair)
        return not (last_exit is not None and signal_bar <= last_exit)

    def _day_loss_exceeded(self, current_time: datetime) -> bool:
        """Дневной бюджет убытка: реализованный P&L сделок, закрытых с 00:00 UTC текущего дня, ≤ −лимит → первые входы запрещены."""
        lim = float(self.g.get("day_loss_limit") or 0.0)
        if lim <= 0:
            return False
        day0 = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
        realized = 0.0
        for t in Trade.get_trades_proxy(is_open=False, close_date=day0):
            if t.close_date_utc is not None and t.close_date_utc >= day0:
                realized += float(t.close_profit_abs or 0.0)
        return realized <= -lim

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float, rate: float, time_in_force: str,
                           exit_reason: str, current_time: datetime, **kwargs) -> bool:
        if exit_reason != "partial_exit":
            self._last_exit_bar[pair] = self._bar_start(current_time)
        return True

    # ------------------------------------------------------------------------------------------
    # Решётка: докупки и тейки ног (на open 1h-свечи в бэктесте, каждый цикл в live)
    # ------------------------------------------------------------------------------------------
    def adjust_trade_position(self, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float, current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float, **kwargs):
        """1) тейк верхней докупки (частичный выход, LIFO); 2) докупка на следующем уровне решётки.
        Уровни — от цены первого входа в единицах сигнального бара; повторная докупка запрещена в баре ТФ последнего
        исполненного ордера (как интра-коридор MR-Range: не более одной докупки на бар ТФ)."""
        if trade.has_open_orders:
            return None
        ctx = self._ctx(trade.pair, trade)
        if ctx is None:
            return None
        legs = self._legs(trade)
        if not legs:
            return None
        u, a = ctx["u"], ctx["a"]
        p0 = float(legs[0].safe_price)
        unit0 = self._leg_stake(legs[0], trade)
        n_aux = len(legs) - 1
        # 1) тейк верхней докупки
        aux_exit = str(self.g["aux_exit"])
        if n_aux > 0 and aux_exit != "hold":
            top = legs[-1]
            if aux_exit == "prev":
                target = float(legs[-2].safe_price)
            elif aux_exit == "atr":
                target = self._target_price(float(top.safe_price), float(self.g["aux_tp"]) * u, trade)
            else:
                raise ValueError(f"grid.aux_exit {aux_exit}")
            rate = current_exit_rate if current_exit_rate else current_rate
            hit = (rate <= target) if trade.is_short else (rate >= target)
            if hit:
                stake = self._leg_stake(top, trade)
                total = float(trade.stake_amount or 0.0)
                if total > 0 and stake < total:                         # не закрывать всю позицию частичным выходом
                    remaining = total - stake
                    if min_stake is None or remaining >= float(min_stake):
                        return -stake, "grid_take"
        # 2) докупка
        if n_aux >= int(self.g["max_adds"]) or trade.nr_of_successful_entries >= int(self.g["max_entries"]):
            return None
        k = n_aux + 1
        mode = str(self.g["add_mode"])
        if mode == "step":
            level = self._target_price(p0, -float(self.g["step"]) * k * u, trade)
        elif mode == "edge":
            if n_aux >= 1:
                return None                                              # у границы — одна докупка
            edge = ctx["hi"] if trade.is_short else ctx["lo"]
            level = self._target_price(edge, float(self.g["edge_tol"]) * a, trade)
        else:
            raise ValueError(f"grid.add_mode {mode}")
        # уровень докупки — внутри канала сигнального бара (за границей — пробой, там стоп)
        if (not trade.is_short and level < ctx["lo"]) or (trade.is_short and level > ctx["hi"]):
            return None
        rate = current_entry_rate if current_entry_rate else current_rate
        hit = (rate >= level) if trade.is_short else (rate <= level)
        if not hit:
            return None
        last = getattr(trade, "date_last_filled_utc", None)
        if last is not None and pd.Timestamp(last) >= self._bar_start(current_time):
            return None                                                  # в баре ТФ последнего ордера не докупаем
        stake = unit0 * float(self.g["add_mult"]) ** k
        if min_stake is not None:
            stake = max(stake, float(min_stake))
        return min(stake, max_stake), f"grid_add{k}"

    # ------------------------------------------------------------------------------------------
    # Стоп и основной выход
    # ------------------------------------------------------------------------------------------
    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        ctx = self._ctx(pair, trade)
        if ctx is None:
            return None
        if str(self.g["sl_mode"]) == "edge":
            off = float(self.g["sl_off"]) * ctx["a"]
            stop = ctx["hi"] + off if trade.is_short else ctx["lo"] - off
        else:
            legs = trade.select_filled_orders(trade.entry_side)
            p0 = float(legs[0].safe_price) if legs else float(trade.open_rate)
            stop = self._target_price(p0, -float(self.g["sl"]) * ctx["a"], trade)
        # Обычный вызов: отношение от current_rate — freqtrade применяет его к той же цене, абсолютный уровень сохраняется.
        # После исполнения ордера (after_fill) бэктестер 2026.8 применяет наше отношение ДВАЖДЫ: к цене ордера (этот вызов, allow_refresh)
        # и затем к средней цене позиции (`recalc_trade_from_orders` → `adjust_stop_loss(open_rate, pct)`, только ужесточение) — остаётся
        # более жёсткий из двух уровней (дымовой тест 12.10.2026: после докупок стоп уезжал на 0.5–1.7 ATR). Поэтому в бэктесте отношение
        # берём от «жёсткой» из двух цен (лонг — большей, шорт — меньшей): оба применения дают уровень ≤ stop, итог ровно stop.
        # В dry / live после исполнения последним словом остаётся этот вызов с текущей ценой биржи → отношение от current_rate.
        ref = current_rate
        if after_fill and self.dp is not None:
            from freqtrade.enums import RunMode
            if self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
                avg = float(trade.open_rate)
                ref = min(current_rate, avg) if trade.is_short else max(current_rate, avg)
        return stoploss_from_absolute(stop, ref, is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float, **kwargs):
        closed = self._closed_df(pair, current_time)
        if closed is None or closed.empty:
            return None
        entry_bar = self._bar_start(trade.open_date_utc)
        i0 = int(closed["date"].searchsorted(entry_bar, side="left"))
        k = len(closed) - i0                 # число закрытых баров ТФ с бара входа включительно
        if k <= 0:
            return None
        last = closed.iloc[-1]
        ctx = self._ctx(pair, trade)
        if ctx is not None:
            mode = str(self.g["base_exit"])
            tp = float(self.g["base_tp"]) * ctx["u"]
            if mode == "mean":
                mid = ctx["mid"] if int(self.g["mid_frozen"]) else last["g_mid"]
                target = self._target_price(float(mid), tp, trade) if pd.notna(mid) else None
            elif mode == "atr":
                legs = trade.select_filled_orders(trade.entry_side)
                p0 = float(legs[0].safe_price) if legs else float(trade.open_rate)
                target = self._target_price(p0, tp, trade)
            else:
                raise ValueError(f"grid.base_exit {mode}")
            if target is not None:
                c = float(last["close"])
                if (trade.is_short and c <= target) or (not trade.is_short and c >= target):
                    return "mean" if mode == "mean" else "tp"
        ex_adx = float(self.g.get("exit_adx") or 0.0)
        if ex_adx > 0 and pd.notna(last["adx14"]) and float(last["adx14"]) >= ex_adx:
            return "regime"
        hb = self._hb_bars()
        if hb > 0 and k >= hb:
            return "time"
        return None
