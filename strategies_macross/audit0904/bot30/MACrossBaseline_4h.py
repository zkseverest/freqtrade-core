"""
MACrossBaseline_4h — базовая стратегия линии MACross БЕЗ машинного обучения.

Назначение: контрольная точка части B программы. Всё, что делает ML-версия сверх этого —
фильтрация сигналов. Без этих цифр сравнивать ML не с чем.

Логика (1:1 с меткой T40 `analytics/target_lab/targets/ma_cross_outcome.py`):
  вход   — пересечение EMA10 × EMA50 на закрытом баре; лонг при пересечении снизу вверх,
           шорт — сверху вниз; исполнение на открытии следующего бара
  стоп   — 1.5 × ATR14, зафиксированный на баре сигнала
  тейк   — 3.0 × ATR14 (RR 2:1)
  время  — принудительный выход через 24 бара (4 суток)

Источник истины паттерна — `signals/_ma_cross_core.py` (копия лабораторного модуля).
Формулы средних здесь не дублируются.

⚠️ Реализм исполнения: стоп в бэктесте freqtrade проверяется по low/high бара (внутрибарно),
тейк через `custom_exit` — по закрытию бара. Для внутрибарного тейка прогонять
с `--timeframe-detail 1h`. Разница между двумя режимами фиксируется в журнале.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_prev_date
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

sys.path.insert(0, os.path.dirname(__file__))
from signals._ma_cross_core import (  # noqa: E402
    atr as ma_atr,
    cross_dir,
    moving_average,
    primary_params,
)
import vol_state  # noqa: E402  — флаги `macross.vol_state` / `macross.regime` (ветка XLM VolState)


class MACrossBaseline_4h(IStrategy):
    """Крест скользящих средних с ATR-барьерами. Без ML."""

    INTERFACE_VERSION = 3
    timeframe = "4h"
    can_short = True

    # выходы полностью управляются кодом стратегии
    minimal_roi = {"0": 100.0}
    stoploss = -0.99                 # аварийный предохранитель, рабочий стоп — custom_stoploss
    use_custom_stoploss = True
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    # 250 баров прогрева: фильтры матрицы M1b опираются на EMA200 и rolling-окна 200.
    # Единая величина для ВСЕХ прогонов линии — иначе строки матрицы считаются на разных
    # отрезках и несравнимы (стоимость: бэктест стартует ~2023-02-12 вместо 2023-01-21).
    startup_candle_count: int = 250

    # ── параметры каркаса (совпадают с параметрами метки T40) ──────────────
    sl_mult: float = 1.5             # стоп в ATR14
    tp_mult: float = 3.0             # тейк в ATR14
    max_bars: int = 24               # временной барьер, баров
    leverage_value: float = 3.0      # плечо (задано пользователем)

    # ── runner-выходы по закрытым свечам — порт из ML-движка (ETH Ч2 §4.24) ──
    # "" = выключено (родные тейк+тайм-барьер) · "th" = держать пока тренд жив ·
    # "trailc" = трейл по закрытиям · "both" = гибрид (лучший на ETH).
    # Тейк-ордер и тайм-барьер заменяются конструкцией; родной SL живёт.
    runner_mode: str = ""
    runner_trail_atr: float = 3.0    # откат закрытия от закрытого пика, ATR
    runner_cap_bars: int = 90        # потолок удержания взведённой позиции, баров

    # Отрисовка средних на графике сделок (FreqUI). Имена колонок фиксированные —
    # периоды берутся из конфига в populate_indicators, plot_config статичен.
    plot_config = {
        "main_plot": {
            "ema_short": {"color": "#f0a30a"},
            "ema_long": {"color": "#3b78e7"},
        },
    }

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        """Фиксированное плечо линии."""
        return min(self.leverage_value, max_leverage)

    def bot_start(self, **kwargs) -> None:
        """Параметры барьеров из секции `macross` конфига (для матрицы M1)."""
        cfg = (self.config or {}).get("macross", {})
        self.sl_mult = float(cfg.get("sl_mult", self.sl_mult))
        self.tp_mult = float(cfg.get("tp_mult", self.tp_mult))
        self.max_bars = int(cfg.get("max_bars", self.max_bars))
        self.runner_mode = str(cfg.get("runner_mode", self.runner_mode))
        self.runner_trail_atr = float(cfg.get("runner_trail_atr", self.runner_trail_atr))
        self.runner_cap_bars = int(cfg.get("runner_cap_bars", self.runner_cap_bars))

    def _ma_params(self, pair: Optional[str] = None) -> tuple[int, int, str]:
        """
        Параметры средних. Приоритет: секция `macross` конфига → `macross_pairs[пара]` →
        `PRIMARY`.

        `macross` — для батчей (один движок, разные конфиги, без копий стратегии).
        `macross_pairs` — для ВЬЮЕРА (2026-08-19): его конфиг один на все пары, а кресты
        у пар разные; без пер-парной карты график рисовал дефолт 10/50 при входах по 5/20.
        """
        cfg = (self.config or {}).get("macross", {})
        per_pair = ((self.config or {}).get("macross_pairs", {}) or {}).get(pair or "", {})
        short_p, long_p, kind = primary_params()
        return (int(cfg.get("short", per_pair.get("short", short_p))),
                int(cfg.get("long", per_pair.get("long", long_p))),
                str(cfg.get("kind", per_pair.get("kind", kind))))

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Средние, ATR, направление пересечения и величины для фильтров матрицы M1b."""
        if dataframe.empty:
            return dataframe
        short_p, long_p, kind = self._ma_params(metadata.get("pair"))
        c = dataframe["close"]
        atr = ma_atr(dataframe)
        dataframe["atr"] = atr
        dataframe["cross_dir"] = cross_dir(dataframe, short_p, long_p, kind)
        # сами средние — в датафрейм, иначе FreqUI нечего рисовать (plot_config выше)
        dataframe["ema_short"] = moving_average(c, short_p, kind)
        dataframe["ema_long"] = moving_average(c, long_p, kind)

        # ── величины для ручных фильтров (только прошлые и текущий бары) ────
        adx = ta.adx(dataframe["high"], dataframe["low"], c, length=14)
        dataframe["adx14"] = adx.iloc[:, 0] if adx is not None and not adx.empty else 0.0

        ema200 = c.ewm(span=200, adjust=False).mean()
        dataframe["ema200_slope"] = ema200 - ema200.shift(20)

        # Сила креста = СКОРОСТЬ прохождения средних друг через друга, |Δdist| в ATR.
        # ⚠️ Брать сам |dist| нельзя: на баре пересечения расхождение средних равно нулю
        # по построению, поэтому условие «|dist| выше своей медианы» не выполняется никогда
        # (проверено прогоном M1b-R3: 0 сделок). Меру силы несёт приращение, а не уровень.
        spread_ma = (moving_average(c, short_p, kind) - moving_average(c, long_p, kind))
        dataframe["dist_atr"] = (spread_ma / atr.replace(0, np.nan)).abs()
        cross_speed = (spread_ma.diff() / atr.replace(0, np.nan)).abs()
        dataframe["cross_speed"] = cross_speed
        dataframe["speed_med200"] = cross_speed.rolling(200, min_periods=100).median()

        # частота крестов = прокси пилы
        is_cross = (dataframe["cross_dir"] != 0).astype(float)
        dataframe["ncross50"] = is_cross.rolling(50).sum()
        dataframe["ncross_med"] = dataframe["ncross50"].rolling(200, min_periods=100).median()

        # Kaufman Efficiency Ratio: направленность рынка против шума
        net = (c - c.shift(20)).abs()
        path = c.diff().abs().rolling(20).sum().replace(0, np.nan)
        dataframe["eff20"] = (net / path).clip(0.0, 1.0)

        # Перцентиль волатильности — фильтр R7. Мотивация из разбора метки T40 (журнал §3.2):
        # тейк 3×ATR требует большего хода, чем стоп 1.5×ATR, поэтому в нижнем квартиле
        # волатильности кресты систематически не доходят до тейка (средний исход −0.16R
        # против +0.23…+0.41R в остальных квартилях).
        dataframe["vol_pct200"] = (atr / c).rolling(200, min_periods=100).rank(pct=True)
        # состояние рынка (ветка XLM VolState): только при включённых флагах конфига.
        # ⚠️ Окно `vol_rank` = 365 дней > прогрев 250 баров: для базы с флагом задавать в
        # конфиге `"startup_candle_count": 2300` (vol_state.STARTUP_BARS), иначе ранг NaN/усечён.
        dataframe = vol_state.add_vol_rank(dataframe, self.config)
        dataframe = vol_state.add_regime(dataframe, self.config)
        return dataframe

    def _entry_filter(self, dataframe: DataFrame) -> pd.Series:
        """
        Ручной фильтр входа из матрицы M1b. Задаётся ключом `macross.filter` в конфиге,
        составные фильтры — через `+` (например `adx20+ema200`).

        Все компоненты используют только закрытые бары. `none` — вход по голому кресту.
        """
        spec = str((self.config or {}).get("macross", {}).get("filter", "none")).strip()
        mask = pd.Series(True, index=dataframe.index)
        if spec in ("", "none"):
            return mask
        cd = dataframe["cross_dir"]
        for part in spec.split("+"):
            key = part.strip()
            if key == "adx20":                       # R1: тренд не мёртвый
                cond = dataframe["adx14"] > 20
            elif key == "adx25":                     # R1': более жёсткий порог
                cond = dataframe["adx14"] > 25
            elif key == "ema200":                    # R2: согласие со старшим трендом
                cond = np.sign(dataframe["ema200_slope"]) == np.sign(cd)
            elif key == "distmed":                   # R3: крест уверенный, не касательный
                cond = dataframe["cross_speed"] > dataframe["speed_med200"]
            elif key == "nochop":                    # R4: не пила
                cond = dataframe["ncross50"] <= dataframe["ncross_med"]
            elif key == "eff30":                     # R5: рынок направленный
                cond = dataframe["eff20"] > 0.30
            elif key == "vol25":                     # R7: не входить в нижнем квартиле волы
                cond = dataframe["vol_pct200"] > 0.25
            elif key == "vol40":                     # R7': более жёсткий отсев штиля
                cond = dataframe["vol_pct200"] > 0.40
            elif key == "volband":                   # R9: СРЕДНЯЯ зона волатильности
                # Гипотеза пользователя: высокая вола случайно выносит и на тейк, и на стоп;
                # низкая при направленном движении чаще доводит до тейка; максимум — в середине.
                # Границы 0.25/0.75 заданы АПРИОРИ (межквартильный размах), не подбирались.
                cond = (dataframe["vol_pct200"] > 0.25) & (dataframe["vol_pct200"] < 0.75)
            elif key == "volband2":                  # R9': более узкая середина
                cond = (dataframe["vol_pct200"] > 0.20) & (dataframe["vol_pct200"] < 0.60)
            else:
                raise ValueError(f"неизвестный фильтр M1b: {key}")
            mask &= cond.fillna(False)
        return mask

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Вход по направлению пересечения, при выполнении ручного фильтра (если задан)."""
        if dataframe.empty:
            return dataframe
        ok = dataframe["atr"].notna() & (dataframe["atr"] > 0) & self._entry_filter(dataframe)
        # гейт по состоянию рынка (флаги `vol_state` / `regime`): без флагов маски = True
        long_ok, short_ok = vol_state.entry_gate(dataframe, self.config)
        ev = dataframe["cross_dir"] != 0
        state_ok = np.where(dataframe["cross_dir"] > 0, long_ok, short_ok)
        vol_state.log_signals(dataframe, self.config, None, ev & ~state_ok, "base")
        dataframe.loc[ok & long_ok & (dataframe["cross_dir"] > 0), ["enter_long", "enter_tag"]] = (1, "cross_up")
        dataframe.loc[ok & short_ok & (dataframe["cross_dir"] < 0), ["enter_short", "enter_tag"]] = (1, "cross_dn")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выходов по сигналу нет — только барьеры (см. custom_exit / custom_stoploss)."""
        return dataframe

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """
        Запрет входа на том же баре, где закрылась предыдущая сделка пары.

        Мотив (указание пользователя, 2026-08-19): в бэктесте freqtrade выход и новый
        вход исполняются в пределах одного бара по ценам этого бара — в реале успеть
        выйти и перезайти по таким ценам маловероятно. Реалистичный каркас: новый вход
        не раньше СЛЕДУЮЩЕГО бара после выхода.

        Отключается ключом `macross.no_reentry_same_bar: false` (по умолчанию ВКЛЮЧЕН —
        прогоны до 2026-08-19 шли БЕЗ запрета, при сравнении учитывать).
        """
        if not bool((self.config or {}).get("macross", {}).get("no_reentry_same_bar", True)):
            return True
        bar_start = timeframe_to_prev_date(self.timeframe, current_time)
        closed = Trade.get_trades_proxy(pair=pair, is_open=False)
        last_close = max((t.close_date_utc for t in closed if t.close_date_utc), default=None)
        return last_close is None or last_close < bar_start

    def _entry_atr(self, pair: str, trade: Trade) -> Optional[float]:
        """ATR14 на баре СИГНАЛА — фиксируется один раз и не пересчитывается по ходу сделки.

        ⚠️ Строго `<` (не `<=`): вход происходит на открытии свечи, следующей за сигнальной,
        и `open_date_utc` совпадает с датой свечи входа. В бэктесте анализированный датафрейм
        содержит все свечи, поэтому `<=` вернул бы ATR свечи ВХОДА — посчитанный по её
        high/low/close, которые в момент входа ещё в будущем (однобарный lookahead в размере
        барьеров + расхождение с live, где свеча входа ещё не в датафрейме).
        Метка T40 (`ma_cross_outcome`) использует ATR сигнального бара — паритет обязателен.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        rows = df.loc[df["date"] < trade.open_date_utc]
        if rows.empty:
            return None
        value = rows.iloc[-1]["atr"]
        return None if pd.isna(value) or value <= 0 else float(value)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """Стоп 1.5×ATR14 от цены входа. При отсутствии данных — None (НЕ 1: иначе зомби-позиция)."""
        atr_entry = self._entry_atr(pair, trade)
        if atr_entry is None:
            return None
        offset = self.sl_mult * atr_entry
        stop_price = trade.open_rate + offset if trade.is_short else trade.open_rate - offset
        return stoploss_from_absolute(
            stop_price, current_rate, is_short=trade.is_short, leverage=trade.leverage
        )

    def _runner_exit(self, pair: str, trade: Trade, current_time: datetime,
                     current_rate: float, a: float) -> Optional[str]:
        """
        Runner-выходы по ЗАКРЫТЫМ свечам — порт 1:1 из `MACrossFreqAI_4h` (ETH Ч2 §4.24).
        Состояний нет — взвод и решения пересчитываются детерминированно (рестарт-
        безопасно): взвод = закрытый пик ≥ tp_mult·ATR, либо возраст > тайм-барьера
        (пережил гейт бара max_bars: профит>0 И тренд здоров). Выход — по открытию
        текущей свечи.
        """
        d = -1.0 if trade.is_short else 1.0
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        hist = df[df["date"] < current_time]
        closed = hist[hist["date"] >= trade.open_date_utc]
        if len(closed) < 1 or len(hist) < 3:
            return None
        age_bars = int((current_time - trade.open_date_utc).total_seconds() // (4 * 3600))
        peak = float(closed["low"].min() if trade.is_short else closed["high"].max())
        armed = (peak - trade.open_rate) * d / a >= self.tp_mult

        b1, b0, bm1 = hist.iloc[-1], hist.iloc[-2], hist.iloc[-3]

        def hlth(cur, prev) -> bool:
            """Здоровье тренда: спред на стороне сделки И оба наклона EMA в её сторону."""
            return ((cur["ema_short"] - cur["ema_long"]) * d > 0
                    and (cur["ema_short"] - prev["ema_short"]) * d > 0
                    and (cur["ema_long"] - prev["ema_long"]) * d > 0)

        if not armed:
            if age_bars < self.max_bars:
                return None           # обычная фаза: работает родной стоп
            if age_bars == self.max_bars:
                # гейт тайм-барьера: держим дальше только в профите и при живом тренде
                if (current_rate - trade.open_rate) * d > 0 and hlth(b1, b0):
                    return None       # TB-взвод — пережил барьер
                return "time_barrier"
            # age_bars > max_bars: пережил гейт бара 24 → взведён
        if age_bars >= self.runner_cap_bars:
            return "runner_cap"
        if self.runner_mode in ("th", "both"):
            if (b1["ema_short"] - b1["ema_long"]) * d <= 0:
                return "th_cross"     # обратный крест — немедленно
            if not hlth(b1, b0) and not hlth(b0, bm1):
                return "th_weak"      # здоровье потеряно 2 закрытых бара подряд
            if self.runner_mode == "th":
                return None
        # "trailc"/"both": закрытие последнего бара отступило ≥ D·ATR от закрытого пика
        if (peak - float(b1["close"])) * d / a >= self.runner_trail_atr:
            return "trailc"
        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """Тейк 3.0×ATR14 и временной барьер 24 бара (либо runner-выходы, если включены)."""
        atr_entry = self._entry_atr(pair, trade)
        if self.runner_mode:
            # §4.24 ETH-ветки: тейк и тайм-барьер полностью заменены runner-логикой
            # по закрытым свечам; родной стоп sl_mult·ATR работает в custom_stoploss
            return (self._runner_exit(pair, trade, current_time, current_rate, atr_entry)
                    if atr_entry is not None else None)
        if atr_entry is not None:
            target = self.tp_mult * atr_entry
            reached = (
                current_rate <= trade.open_rate - target if trade.is_short
                else current_rate >= trade.open_rate + target
            )
            if reached:
                return "take_profit"
        held = current_time - trade.open_date_utc
        if held >= timedelta(hours=4 * self.max_bars):
            return "time_barrier"
        return None
