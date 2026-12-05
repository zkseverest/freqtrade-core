"""
PPRFreqAI_TC_F0nf_noPPR — НЕ-PPR вход поверх обученных моделей TC F0nf (traj_slope / +regime_persistence).
======================================================================================================

Зачем (журнал §14.14): все TC-модификации И DT-A входят по ОДНОМУ паттерну PPR
(`entry_mode=ppr_any`). Вход определяет тайминг → входы синхронны → реальная корреляция
портфеля высокая (низкая месячная корреляция P&L обманчива — она про магнитуду, не про тайминг).
Чтобы развязать тайминг, нужен ДРУГОЙ паттерн входа (не PPR). Здесь вход — не-PPR price-action:
  E2 `ma_pullback` | E3 `donchian` | E4 `pa_trend`  (выбор через `freqai.entry_params.entry_mode`).

Архитектура (указание пользователя — ОТДЕЛЬНАЯ ветка noPPR, базовый DT.py НЕ трогаем):
  • Наследуемся от PPRFreqAI_TC_F0nf → `feature_engineering_*` и `set_freqai_targets` ИДЕНТИЧНЫ →
    обученные модели `tcf0nf_s4 / tcf0nf_d5` ПЕРЕИСПОЛЬЗУЮТСЯ БЕЗ переобучения (identifier тот же,
    фичи совпадают — ровно как `v25_mlrr` переиспользовал `dtfl2_P_time`).
  • Переопределяем ТОЛЬКО вход/стоп:
      populate_indicators   → + atr14_raw (сырой ATR14 для фикс-барьера, не фича)
      populate_entry_trend  → не-PPR PA-паттерн + ML-гейт traj_slope (+ T2 regime-гейт для D5)
      confirm_trade_entry   → фикс ATR-барьер 1×SL / 2×TP (эталон v25_mlrr); структурный стоп PPR
                              здесь не применим (нет prev_high/prev_low PPR-свечи)
  • custom_stoploss / custom_exit / order_filled / bot_loop_start — НАСЛЕДУЮТСЯ (trade_data как в базе).

ML-гейт (журнал §4, строка 128):  & (do_predict==1) & (знак &-fwd_sharpe, |·| > min_sharpe).
  Колонка &-fwd_sharpe хранит предсказание traj_slope (DT.py перезаписывает её primary_target'ом).

Паттерны (журнал §4, строки 126-128; bull = EMA50 > EMA200, bear = EMA50 < EMA200):
  ma_pullback long = bull & (low < EMA50) & (close > EMA50)              — откат к EMA50 по тренду
  donchian    long = bull & (close > high.rolling(20).max().shift(1))    — пробой 20-барного максимума
  pa_trend    long = bull & (pin | outside)                             — разворотная свеча по тренду
  short — зеркально. pin/outside в журнале не уточнены → стандартные определения (см. ниже).

Не-PPR вход ОБЯЗАН иметь ATR-стоп (иначе зомби — см. правило custom_stoploss/return None, cleanup 86400).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import talib.abstract as ta
from pandas import DataFrame
from freqtrade.strategy import stoploss_from_absolute

from PPRFreqAI_TC_F0nf import PPRFreqAI_TC_F0nf

# Не-PPR паттерны входа (требуют свой стоп вместо структурного стопа PPR)
_NON_PPR = {"ma_pullback", "donchian", "pa_trend", "outside_bar", "pinbar"}
# Паттерны со СТРУКТУРНЫМ стопом за low/high бара (а не ATR-барьером)
_STRUCT_STOP = {"outside_bar", "pinbar"}

# ATR-барьеры по умолчанию (RR 2:1) — как в эталоне v25_mlrr. Перекрываются entry_params.{sl_atr,tp_atr}.
_SL_ATR = 1.0
_TP_ATR = 2.0


class PPRFreqAI_TC_F0nf_noPPR(PPRFreqAI_TC_F0nf):
    """Не-PPR price-action вход поверх обученных traj_slope-моделей F0nf (reuse, без переобучения)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        # RR-свип: SL/TP в ATR через entry_params (sl_atr/tp_atr). RR = tp_atr / sl_atr.
        _ep = (self.config.get("freqai", {}) or {}).get("entry_params", {}) or {}
        self.sl_atr: float = float(_ep.get("sl_atr", _SL_ATR))
        self.tp_atr: float = float(_ep.get("tp_atr", _TP_ATR))
        # outside_bar: отступ стопа за low/high в долях ATR14 (стоп = bar_low − off, off = ob_offset_atr×ATR).
        # RR фиксирован 2.0 (TP = entry ± 2×risk) — по конструкции пользователя «тейкпрофит 2RR».
        self.ob_offset_atr: float = float(_ep.get("ob_offset_atr", 0.1))
        # outside_bar: опц. фильтр режима (как ppr_trend) — long только при EMA50>EMA200, short при <.
        self.ob_trend_filter: bool = bool(_ep.get("ob_trend_filter", False))
        # outside_bar: условие закрытия. "open" (дефолт) — close > open пред.свечи (long);
        # "extreme" — строже: close > HIGH пред.свечи (long) / close < LOW пред.свечи (short).
        self.ob_close_mode: str = str(_ep.get("ob_close_mode", "open")).lower()
        # pinbar/outside_bar: фильтр РАЗМЕРА бара (range=high−low) в долях ATR14. 0 = выкл.
        # Напр. min=0.5,max=1.5 → берём только бары среднего размера (не шум, не климакс).
        self.ob_size_min_atr: float = float(_ep.get("ob_size_min_atr", 0.0))
        self.ob_size_max_atr: float = float(_ep.get("ob_size_max_atr", 0.0))
        # 2-фазный выход по SuperTrend (порт v18_4). По умолчанию ВЫКЛ → прежняя фикс-барьерная
        # механика (Фаза 1: ATR-SL + RR×ATR-TP) сохраняется, прежние конфиги не меняются.
        _fr = self.config.get("freqai", {}) or {}
        self.use_supertrend: bool = bool(_fr.get("use_supertrend", False))
        self.supertrend_period: int = int(_fr.get("supertrend_period", 10))
        self.supertrend_multiplier: float = float(_fr.get("supertrend_multiplier", 1.0))

    # ── SuperTrend (порт v18_4 / PinBarH1_v2_0, как НЕ-фича — модель не меняется) ──
    @staticmethod
    def _compute_supertrend(dataframe: DataFrame, period: int, multiplier: float):
        atr_vals = ta.ATR(dataframe, timeperiod=period).values
        hl2 = ((dataframe["high"] + dataframe["low"]) / 2.0).values
        close = dataframe["close"].values
        n = len(dataframe)
        upper_raw = hl2 + multiplier * atr_vals
        lower_raw = hl2 - multiplier * atr_vals
        upper = upper_raw.copy()
        lower = lower_raw.copy()
        st = np.full(n, np.nan)
        direction = np.zeros(n, dtype=int)

        start = 0
        for i in range(n):
            if not np.isnan(atr_vals[i]):
                start = i
                break
        if start >= n - 1:
            return (DataFrame({"st": st}, index=dataframe.index)["st"],
                    DataFrame({"d": direction}, index=dataframe.index)["d"])

        st[start] = upper[start]
        direction[start] = -1
        for i in range(start + 1, n):
            if np.isnan(atr_vals[i]):
                st[i] = st[i - 1]
                direction[i] = direction[i - 1]
                continue
            upper[i] = upper_raw[i] if close[i - 1] > upper[i - 1] else min(upper_raw[i], upper[i - 1])
            lower[i] = lower_raw[i] if close[i - 1] < lower[i - 1] else max(lower_raw[i], lower[i - 1])
            if direction[i - 1] == -1:
                if close[i] > upper[i]:
                    st[i], direction[i] = lower[i], 1
                else:
                    st[i], direction[i] = upper[i], -1
            else:
                if close[i] < lower[i]:
                    st[i], direction[i] = upper[i], -1
                else:
                    st[i], direction[i] = lower[i], 1
        return (DataFrame({"st": st}, index=dataframe.index)["st"],
                DataFrame({"d": direction}, index=dataframe.index)["d"])

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe
        # сырой ATR14 для фикс-барьера confirm_trade_entry (НЕ фича, без %-нормировки)
        dataframe["atr14_raw"] = ta.ATR(dataframe, timeperiod=14)
        if self.use_supertrend:
            st, d = self._compute_supertrend(
                dataframe, self.supertrend_period, self.supertrend_multiplier
            )
            dataframe["supertrend"] = st          # НЕ %- → не фича, модель не меняется
            dataframe["supertrend_dir"] = d
        return dataframe

    # ── custom_stoploss: Фаза 1 = ATR-SL; Фаза 2 (после RR×ATR-TP) = ST breakeven+трейлинг ──
    def custom_stoploss(self, pair: str, trade: "Any", current_time: datetime,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # нет данных → начальный stoploss из конфига (НЕ return 1)

        if self.use_supertrend and info.get("tp_reached"):
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df.empty:
                return None
            entry_price = info["entry_price"]
            st_level = float(df.iloc[-1].get("supertrend", np.nan))
            if np.isnan(st_level) or st_level <= 0:
                sl_price = entry_price                          # breakeven fallback
            elif not trade.is_short:
                sl_price = max(st_level, entry_price)           # после RR-TP не закрываемся в минус
            else:
                sl_price = min(st_level, entry_price)
            if not trade.is_short and sl_price >= current_rate:
                return 1
            if trade.is_short and sl_price <= current_rate:
                return 1
            return stoploss_from_absolute(
                sl_price, current_rate=current_rate,
                is_short=trade.is_short, leverage=trade.leverage,
            )

        # Фаза 1: фикс ATR-стоп из confirm_trade_entry
        return stoploss_from_absolute(
            info["sl_price"], current_rate=current_rate,
            is_short=trade.is_short, leverage=trade.leverage,
        )

    # ── custom_exit: time_exit + переход RR-TP→Фаза2 + supertrend_exit ──────────
    def custom_exit(self, pair: str, trade: "Any", current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        last = df.iloc[-1]
        is_long = not trade.is_short

        # Фаза 2: удержание после RR-TP, выход по развороту ST
        if self.use_supertrend and info.get("tp_reached"):
            st_raw = last.get("supertrend_dir", np.nan)
            st_dir = int(st_raw) if not (st_raw is None or np.isnan(st_raw)) else 0
            if is_long and st_dir != 1:
                return "supertrend_exit"
            if not is_long and st_dir != -1:
                return "supertrend_exit"
            return None

        # Фаза 1: проверка достижения RR×ATR-TP
        tp_hit = (is_long and float(last["high"]) >= info["tp_price"]) or \
                 (not is_long and float(last["low"]) <= info["tp_price"])
        if tp_hit:
            if self.use_supertrend:
                st_raw = last.get("supertrend_dir", np.nan)
                st_dir = int(st_raw) if not (st_raw is None or np.isnan(st_raw)) else 0
                st_confirms = (is_long and st_dir == 1) or (not is_long and st_dir == -1)
                if st_confirms:
                    info["tp_reached"] = True      # → Фаза 2, держим
                    return None
            return "tp_long" if is_long else "tp_short"
        return None

    # ── не-PPR вход: PA-паттерн + ML-гейт traj_slope (+ T2 regime-гейт для D5) ──
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Полная замена PPR-входа: super() НЕ вызываем, колонки инициализируем сами.
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        if dataframe.empty:
            return dataframe

        mode = self.entry_mode
        if mode not in _NON_PPR:
            # подстраховка: если задан PPR-режим — вернуть управление PPR-движку базы
            return super().populate_entry_trend(dataframe, metadata)

        c, h, l, o = (
            dataframe["close"], dataframe["high"], dataframe["low"], dataframe["open"]
        )
        ema50 = c.ewm(span=50, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        bull = ema50 > ema200
        bear = ema50 < ema200

        if mode == "ma_pullback":
            # откат к EMA50 в тренде: цена прокола EMA50 фитилём, но закрытие по тренду
            patt_long = bull & (l < ema50) & (c > ema50)
            patt_short = bear & (h > ema50) & (c < ema50)
        elif mode == "donchian":
            # пробой 20-барного экстремума по направлению тренда
            patt_long = bull & (c > h.rolling(20).max().shift(1))
            patt_short = bear & (c < l.rolling(20).min().shift(1))
        elif mode == "outside_bar":
            # Аутсайд-бар (engulfing) — БЕЗ EMA-фильтра тренда, по конструкции пользователя.
            # Поглощение: тек low < пред low И тек high > пред high.
            engulf = (l < l.shift(1)) & (h > h.shift(1))
            prev_bear = o.shift(1) > c.shift(1)   # пред свеча красная (медвежья)
            prev_bull = c.shift(1) > o.shift(1)   # пред свеча зелёная (бычья)
            # условие закрытия: "open" — за open пред.свечи; "extreme" — за HIGH/LOW пред.свечи (строже)
            if self.ob_close_mode == "extreme":
                long_close = c > h.shift(1)   # закрытие выше HIGH предыдущей (красной)
                short_close = c < l.shift(1)  # закрытие ниже LOW предыдущей (зелёной)
            else:
                long_close = c > o.shift(1)   # закрытие выше OPEN предыдущей (красной)
                short_close = c < o.shift(1)  # закрытие ниже OPEN предыдущей (зелёной)
            # LONG: 1-я свеча красная → аутсайд зелёный, поглощение, close-условие
            patt_long = prev_bear & (c > o) & engulf & long_close
            # SHORT: 1-я свеча зелёная → аутсайд красный, поглощение, close-условие
            patt_short = prev_bull & (c < o) & engulf & short_close
            # опц. фильтр режима EMA50/200: long только в бычьем тренде, short в медвежьем
            if self.ob_trend_filter:
                patt_long = patt_long & bull
                patt_short = patt_short & bear
        elif mode == "pinbar":
            # PinBar + режим рынка (ОБЯЗАТЕЛЕН): long при бычьем тренде, short при медвежьем.
            # long: нижняя тень >= тело×2 И >= верхняя тень×2 (длинный нижний фитиль = отвергли низ).
            body = (c - o).abs()
            upper_wick = h - np.maximum(c, o)
            lower_wick = np.minimum(c, o) - l
            bull_pin = (lower_wick >= 2.0 * body) & (lower_wick >= 2.0 * upper_wick)
            bear_pin = (upper_wick >= 2.0 * body) & (upper_wick >= 2.0 * lower_wick)
            patt_long = bull & bull_pin    # тень вниз + режим лонг
            patt_short = bear & bear_pin   # тень вверх + режим шорт
            # опц. фильтр размера всего пинбара: range ∈ [min,max]×ATR14
            if self.ob_size_min_atr > 0 or self.ob_size_max_atr > 0:
                atr14 = ta.ATR(dataframe, timeperiod=14)
                rng = h - l
                size_ok = rng == rng  # всё True по индексу
                if self.ob_size_min_atr > 0:
                    size_ok = size_ok & (rng >= self.ob_size_min_atr * atr14)
                if self.ob_size_max_atr > 0:
                    size_ok = size_ok & (rng <= self.ob_size_max_atr * atr14)
                patt_long = patt_long & size_ok
                patt_short = patt_short & size_ok
        else:  # pa_trend — разворотная свеча (pin | outside) по направлению тренда
            body = (c - o).abs()
            rng = (h - l).replace(0, np.nan)
            upper_wick = h - np.maximum(c, o)   # верхний фитиль
            lower_wick = np.minimum(c, o) - l   # нижний фитиль
            small_body = body <= rng / 3.0      # тело ≤ 1/3 диапазона свечи
            bull_pin = small_body & (lower_wick >= 2.0 * body)  # длинный нижний фитиль
            bear_pin = small_body & (upper_wick >= 2.0 * body)  # длинный верхний фитиль
            outside = (h > h.shift(1)) & (l < l.shift(1))       # поглощение диапазона
            bull_out = outside & (c > o)
            bear_out = outside & (c < o)
            patt_long = bull & (bull_pin | bull_out)
            patt_short = bear & (bear_pin | bear_out)

        # ML-гейт: do_predict + знак/магнитуда предсказания traj_slope (&-fwd_sharpe)
        ts = "&-fwd_sharpe"
        if ts not in dataframe.columns or "do_predict" not in dataframe.columns:
            return dataframe  # нет ML-колонок → не входим (как v25_mlrr; PPR-fallback убран)
        ok = dataframe["do_predict"] == 1
        dataframe.loc[
            patt_long & ok & (dataframe[ts] > self.min_sharpe_long), "enter_long"
        ] = 1
        dataframe.loc[
            patt_short & ok & (dataframe[ts] < -self.min_sharpe_short), "enter_short"
        ] = 1

        # T2-гейт (только D5, regime_persistence): прямой/инверсия как у DT-A.
        # off ⇔ dt_min_vol_expand=0.0 (regime_pers всегда >0) и dt_max_vol_expand=None.
        t2 = self._t2_col
        if self.dt_second_target == "regime_persistence" and t2 in dataframe.columns:
            keep = dataframe[t2] > self.dt_min_vol_expand
            if self.dt_max_vol_expand is not None:
                keep &= dataframe[t2] < self.dt_max_vol_expand
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        return dataframe

    # ── фикс ATR-барьер вместо структурного стопа PPR (эталон v25_mlrr) ─────────
    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        """Фиксированный ATR-барьер: SL=1×ATR14, TP=2×ATR14 (RR 2:1).
        trade_data[temp_key] совместима с базовыми custom_stoploss/custom_exit/order_filled."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last = df.iloc[-1]
        entry_price = float(last["close"])
        atr = float(last["atr14_raw"]) if "atr14_raw" in df.columns else 0.0
        if atr <= 0:
            return False

        if self.entry_mode in _STRUCT_STOP:
            # Структурный стоп за low/high бара + отступ (ob_offset_atr×ATR); вход = close; TP = 2×risk.
            off = self.ob_offset_atr * atr
            if side == "long":
                sl_price = float(last["low"]) - off
                risk = entry_price - sl_price
                tp_price = entry_price + 2.0 * risk
            else:
                sl_price = float(last["high"]) + off
                risk = sl_price - entry_price
                tp_price = entry_price - 2.0 * risk
        elif side == "long":
            sl_price = entry_price - self.sl_atr * atr
            tp_price = entry_price + self.tp_atr * atr
            risk = entry_price - sl_price
        else:
            sl_price = entry_price + self.sl_atr * atr
            tp_price = entry_price - self.tp_atr * atr
            risk = sl_price - entry_price
        if risk <= 0:
            return False

        # ключ как в базе (pair_side_timestamp) → order_filled перенесёт на trade.id,
        # bot_loop_start почистит устаревшие (86400).
        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "side": side, "entry_time": None,
        }
        return True
